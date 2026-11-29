"""Candidate selection, calibration and one sealed context challenge."""

from pathlib import Path
import shutil

import numpy as np
from scipy.special import log_softmax

from .constants import LABELS, MODEL_REVISION
from .context_data import CASUALTY, MISSING, NON, OFFER, REQUEST, RECIPE, ContextError, final_seal, role_data
from .context_pilot import (
    compute, ensure_parent, evaluate_pairs, evaluate_texts,
    load_trained, policy_values, require_selection, run_path, run_receipt, save_once,
)
from .demo import LOCK_SHA256, READINESS_SHA256, DemoPredictor
from .evaluation import _classification, _fit_temperature, _probability_metrics
from .evaluation_lock import checked_json, private_at
from .evaluation_models import asset_inventory
from .provenance import sha256_file
from .transformer_data import is_digest


PACKAGE = ("model.safetensors", "policy.json", "acceptance.json")
CHALLENGE_GATES = {
    "false_alerts_reduced_at_least_10_points", "paired_accuracy_improved",
    "incident_exact_category_recall_preserved", "no_new_incidents_marked_non_humanitarian",
}
REGRESSION_GATES = {"macro_f1", "requests_recall", "casualty_recall", "missing_found_misses"}


def regression_gates(baseline, current):
    base, new = baseline["classes"], current["classes"]

    def delta(label):
        name = LABELS[label]
        return new[name]["recall"] - base[name]["recall"]

    epsilon = 1e-12
    return {
        "macro_f1": current["macro_f1"] - baseline["macro_f1"] >= -.01 - epsilon,
        "requests_recall": delta(REQUEST) >= -.02 - epsilon,
        "casualty_recall": delta(CASUALTY) >= -.02 - epsilon,
        "missing_found_misses": delta(MISSING) >= 0,
    }


def pair_outcomes(truth, predicted, kinds=None):
    correct = (truth == predicted).reshape(-1, 2)
    non_humanitarian = truth == NON
    outcomes = {
        "both_correct": correct.all(axis=1),
        "false_alerts": predicted[non_humanitarian] != NON,
        "incident_correct": (truth == predicted)[~non_humanitarian],
        "incidents_marked_non_humanitarian": predicted[~non_humanitarian] == NON,
    }
    if kinds is not None:
        for kind in sorted(set(kinds)):
            outcomes[f"{kind}_false_alerts"] = outcomes["false_alerts"][np.array(kinds) == kind]
    return outcomes


def pair_summary(outcomes):
    return {key: {"count": int(values.sum()), "total": len(values), "rate": float(values.mean())}
            for key, values in outcomes.items()}


def validation(predictor, original, challenge, check):
    truth, texts = original
    original_scores = evaluate_texts(predictor, texts, check).argmax(axis=1)
    truth_new, logits, _ = evaluate_pairs(predictor, challenge, check)
    kinds = [pair["kind"] for pair in challenge]
    return {"original": _classification(truth, original_scores),
            "contrast": pair_summary(pair_outcomes(truth_new, logits.argmax(axis=1), kinds))}


def original_selection(inputs):
    rows, texts = role_data(inputs.frozen, "model_selection")
    return np.array([row.y_true for row in rows], dtype=np.int64), texts


def choose(reports):
    baseline, control = reports["baseline"], reports["control"]

    def count(name, key):
        return reports[name]["contrast"][key]["count"]

    eligible = [name for name in ("context200", "context400")
                if all(regression_gates(baseline["original"], reports[name]["original"]).values())
                and count(name, "both_correct") > max(count("baseline", "both_correct"),
                                                       count("control", "both_correct"))]
    return min(eligible, key=lambda name: (-count(name, "both_correct"),
                                           count(name, "fiction_false_alerts"), RECIPE["runs"][name]), default=None)


def select(inputs):
    with compute(inputs, "select") as (check, attempt):
        parent = ensure_parent(inputs)
        original = original_selection(inputs)
        challenge = inputs.roles["selection"]
        receipts = {run: run_receipt(inputs, run) for run in RECIPE["runs"]}
        reports = {"baseline": validation(parent.restore(), original, challenge, check)}
        for run in RECIPE["runs"]:
            predictor = load_trained(parent.model_directory, run_path(inputs, run, "model.safetensors"))
            reports[run] = validation(predictor, original, challenge, check)
        winner = choose(reports)
        result = {
            "manifest_sha256": inputs.sha256, "winner": winner,
            "decision": "repeat_selected_recipe" if winner else "retain_current_desk",
            "runs": reports, "model_sha256": {run: item["model_sha256"] for run, item in receipts.items()},
            "regression_gates": {run: regression_gates(reports["baseline"]["original"], reports[run]["original"])
                                 for run in RECIPE["runs"]},
        }
        receipt = save_once(inputs.path("selection-report.json"), result)
        attempt.update(artifact_sha256={"selection": receipt})
        return {"selection_sha256": receipt, **result}


def policy_assessment(truth, logits, temperature, threshold, truncated=None):
    scores, confidence = _probability_metrics(truth, logits.argmax(axis=1), log_softmax(logits / temperature, axis=1))
    review = confidence < threshold
    scores.update({"reviewed": int(review.sum()), "total": len(review), "review_rate": float(review.mean())})
    if truncated is not None:
        extra = truncated & ~review
        scores.update({"truncated": int(truncated.sum()), "additional_review": int(extra.sum()),
                       "review_rate_with_truncation": float((review | truncated).mean())})
    return scores


def fit_policy(inputs, predictor, model_sha256, check):
    truths, logits = {}, {}
    for role in ("calibration", "policy"):
        rows, texts = role_data(inputs.frozen, role)
        truths[role] = np.array([row.y_true for row in rows], dtype=np.int64)
        logits[role] = evaluate_texts(predictor, texts, check)
    check()
    temperature = _fit_temperature(logits["calibration"], truths["calibration"])
    confidence = np.sort(np.exp(log_softmax(logits["policy"] / temperature, axis=1).max(axis=1)))
    threshold = float(confidence[20 * len(confidence) // 100])
    role_reports = {
        role: {
            "raw": policy_assessment(truths[role], logits[role], 1., threshold),
            "calibrated": policy_assessment(truths[role], logits[role], temperature, threshold),
        } for role in truths
    }
    return {
        "schema_version": 1, "model_sha256": model_sha256, "manifest_sha256": inputs.sha256,
        "temperature": temperature, "threshold": threshold,
        "roles": {role: inputs.frozen.descriptor["files"][f"roles/{role}.jsonl"] for role in truths},
        "development": role_reports,
    }


def lock_candidate(inputs, selection_sha256):
    selection = require_selection(inputs, selection_sha256)
    winner = selection["winner"]
    receipt, repeat = (run_receipt(inputs, run) for run in (winner, "repeat"))
    if (receipt["model_sha256"] != selection["model_sha256"][winner] or repeat["recipe"] != winner
            or repeat["selection_sha256"] != selection_sha256 or repeat["seed"] != RECIPE["repeat_seed"]):
        raise ContextError("The selected run or consistency repeat does not match validation.")
    with compute(inputs, "lock") as (check, attempt):
        parent = ensure_parent(inputs)
        original = original_selection(inputs)
        repeated = validation(load_trained(parent.model_directory, run_path(inputs, "repeat", "model.safetensors")),
                              original, inputs.roles["selection"], check)
        predictor = load_trained(parent.model_directory, run_path(inputs, winner, "model.safetensors"))
        policy = fit_policy(inputs, predictor, receipt["model_sha256"], check)
        policy_sha256 = save_once(inputs.path("policy.json"), policy)
        lock = {
            "manifest_sha256": inputs.sha256, "selection_sha256": selection_sha256, "winner": winner,
            "model_sha256": receipt["model_sha256"], "policy_sha256": policy_sha256,
            "repeat_model_sha256": repeat["model_sha256"], "repeat_validation": repeated,
            "repeat_regression_gates": regression_gates(selection["runs"]["baseline"]["original"],
                                                        repeated["original"]),
            "repeat_beat_baseline_and_control_on_pairs": all(
                repeated["contrast"]["both_correct"]["count"] > selection["runs"][name]["contrast"]["both_correct"]["count"]
                for name in ("baseline", "control")
            ),
        }
        lock_sha256 = save_once(inputs.path("candidate-lock.json"), lock)
        attempt.update(artifact_sha256={"candidate_lock": lock_sha256, "policy": policy_sha256})
        return {"candidate_lock_sha256": lock_sha256, **lock}


def pair_intervals(baseline, candidate, seed=42):
    """Bootstrap differences by scenario, using the same draw for both models."""
    rng = np.random.default_rng(seed)
    draws_by_size = {count: rng.integers(count, size=(2000, count))
                     for count in sorted({len(base) for base in baseline.values()})}
    return {key: np.quantile((candidate[key].astype(float) - base)[draws_by_size[len(base)]].mean(axis=1),
                             [.025, .975]).tolist()
            for key, base in baseline.items()}


def regression_intervals(truth, events, baseline, candidate, check):
    """Resample matched predictions within the original event/category strata."""
    rng = np.random.default_rng(RECIPE["seed"])
    group_indices = [np.flatnonzero((events == event) & (truth == label))
                     for event in sorted(set(events)) for label in range(len(LABELS))]
    group_indices = [indices for indices in group_indices if len(indices)]
    changes = []
    for index in range(1000):
        if index % 50 == 0:
            check()
        sample = np.concatenate([rng.choice(group, len(group)) for group in group_indices])
        base = _classification(truth[sample], baseline[sample])
        new = _classification(truth[sample], candidate[sample])
        changes.append([new["macro_f1"] - base["macro_f1"], *(
            new["classes"][label]["recall"] - base["classes"][label]["recall"] for label in LABELS
        )])
    bounds = np.quantile(changes, [.025, .975], axis=0).T.tolist()
    return dict(zip(("macro_f1", *LABELS), bounds, strict=True))


def challenge_gates(baseline, candidate):
    def count(outcomes, key):
        return int(outcomes[key].sum())

    new_non = candidate["incidents_marked_non_humanitarian"] & ~baseline["incidents_marked_non_humanitarian"]
    fiction = "fiction_false_alerts"
    return {
        "false_alerts_reduced_at_least_10_points": (
            10 * (count(baseline, fiction) - count(candidate, fiction)) >= len(baseline[fiction])
        ),
        "paired_accuracy_improved": count(candidate, "both_correct") > count(baseline, "both_correct"),
        "incident_exact_category_recall_preserved": (
            count(candidate, "incident_correct") >= count(baseline, "incident_correct")
        ),
        "no_new_incidents_marked_non_humanitarian": not bool(new_non.any()),
    }


def diagnostics(inputs, base, candidate, base_policy, policy, check):
    by_kind = {kind: [pair for pair in inputs.roles["diagnostics"] if pair["kind"] == kind]
               for kind in ("request_offer", "truncation")}
    result = {}
    for name, predictor, (temperature, threshold) in (("baseline", base, policy_values(base_policy)),
                                                    ("candidate", candidate, (policy["temperature"], policy["threshold"]))):
        truth, scores, _ = evaluate_pairs(predictor, by_kind["request_offer"], check)
        predicted = scores.argmax(axis=1)
        req_offer = {"requests_classed_as_offers": int(((truth == REQUEST) & (predicted == OFFER)).sum()),
                     "offers_classed_as_requests": int(((truth == OFFER) & (predicted == REQUEST)).sum()),
                     "classification": _classification(truth, predicted, display=True)}
        truth, scores, truncated = evaluate_pairs(predictor, by_kind["truncation"], check, truncation=True)
        if not (truncated.reshape(-1, 2).sum(axis=1) == 1).all():
            raise ContextError("Each diagnostic needs one message on each side of the 128-token boundary.")
        results = policy_assessment(truth, scores, temperature, threshold, truncated)
        results["humanitarian_predictions"] = {
            "within_limit": int(((scores.argmax(axis=1) != NON) & ~truncated).sum()),
            "beyond_limit": int(((scores.argmax(axis=1) != NON) & truncated).sum()),
        }
        observed_truth, observed, _ = evaluate_pairs(predictor, inputs.roles["observed"], check)
        result[name] = {"request_offer": req_offer, "truncation": results,
                        "observed_checks_correct": int((observed_truth == observed.argmax(axis=1)).sum())}
    return result


def evaluate_final(inputs, lock_sha256, seal_sha256):
    if not is_digest(lock_sha256):
        raise ContextError("Supply the independently retained candidate lock SHA-256.")
    lock = checked_json(inputs.path("candidate-lock.json"), lock_sha256)
    if lock["manifest_sha256"] != inputs.sha256:
        raise ContextError("Candidate lock does not authorize this challenge.")
    selection = require_selection(inputs, lock["selection_sha256"])
    winner = lock["winner"]
    receipt = run_receipt(inputs, winner)
    policy = checked_json(inputs.path("policy.json"), lock["policy_sha256"])
    if (winner != selection["winner"] or lock["model_sha256"] != receipt["model_sha256"]
            or policy["model_sha256"] != receipt["model_sha256"] or policy["manifest_sha256"] != inputs.sha256):
        raise ContextError("Candidate lock, policy and weights disagree.")
    if not is_digest(seal_sha256):
        raise ContextError("Supply the independently retained final challenge seal SHA-256.")
    seal = final_seal(inputs.path("final-seal.json"), seal_sha256, inputs.sha256)
    with compute(inputs, "final") as (check, attempt):
        output = inputs.path("acceptance.json")
        if output.exists():
            result = checked_json(output, sha256_file(output))
            if (result["candidate_lock_sha256"], result["final_seal_sha256"]) != (lock_sha256, seal_sha256):
                raise ContextError("A different candidate already opened the final challenge.")
        else:
            # Persist the candidate identity before opening the private challenge.
            save_once(inputs.path("challenge-open.json"), {"candidate_lock_sha256": lock_sha256,
                                                          "final_seal_sha256": seal_sha256})
            challenge, agreements = inputs.open_final(seal)
            parent = ensure_parent(inputs)
            base = parent.restore()
            candidate = load_trained(parent.model_directory, run_path(inputs, winner, "model.safetensors"))
            truth, base_scores, truncated = evaluate_pairs(base, challenge, check, truncation=True)
            _, new_scores, _ = evaluate_pairs(candidate, challenge, check)
            kinds = [pair["kind"] for pair in challenge]
            base_outcomes = pair_outcomes(truth, base_scores.argmax(axis=1), kinds)
            new_outcomes = pair_outcomes(truth, new_scores.argmax(axis=1), kinds)
            gates = challenge_gates(base_outcomes, new_outcomes)
            regression = selection["regression_gates"][winner]
            accepted = all(gates.values()) and all(regression.values())
            rows, texts = role_data(inputs.frozen, "model_selection")
            base_original = evaluate_texts(base, texts, check).argmax(axis=1)
            new_original = evaluate_texts(candidate, texts, check).argmax(axis=1)
            original_labels = np.array([row.y_true for row in rows])
            base_classes = _classification(original_labels, base_original)
            new_classes = _classification(original_labels, new_original)
            result = {
                "manifest_sha256": inputs.sha256, "candidate_lock_sha256": lock_sha256,
                "model_sha256": lock["model_sha256"], "policy_sha256": lock["policy_sha256"],
                "challenge_sha256": seal["challenge_sha256"], "final_seal_sha256": seal_sha256,
                "independent_labels_matching_reconciled": agreements,
                "decision": "accepted_for_local_trial" if accepted else "retain_current_desk", "gates": gates,
                "baseline": pair_summary(base_outcomes), "candidate": pair_summary(new_outcomes),
                "challenge_paired_difference_95_percent_intervals": pair_intervals(base_outcomes, new_outcomes),
                "regression_gates": regression,
                "original_paired_difference_95_percent_intervals": regression_intervals(
                    original_labels, np.array([row.event_id for row in rows]), base_original, new_original, check,
                ),
                "original_classification": {
                    "baseline": base_classes, "candidate": new_classes,
                    "macro_f1_change": new_classes["macro_f1"] - base_classes["macro_f1"],
                    "per_class_change": {
                        label: {metric: new_classes["classes"][label][metric] - base_classes["classes"][label][metric]
                                for metric in ("precision", "recall", "f1", "predicted_count")}
                        for label in LABELS
                    },
                },
                "challenge_policy": {
                    "baseline": policy_assessment(truth, base_scores, *policy_values(parent.policy), truncated),
                    "candidate": policy_assessment(truth, new_scores, policy["temperature"], policy["threshold"], truncated),
                },
                "diagnostics": diagnostics(inputs, base, candidate, parent.policy, policy, check),
            }
            check()
            save_once(output, result)
        acceptance_sha256 = sha256_file(output)
        bundle = None
        if result["decision"] == "accepted_for_local_trial":
            bundle = export_bundle(inputs, winner, lock, acceptance_sha256)
        attempt.update(artifact_sha256={"acceptance": acceptance_sha256})
        return {"acceptance_sha256": acceptance_sha256, "bundle": bundle, **result}


def export_bundle(inputs, winner, lock, acceptance_sha256):
    directory = inputs.path("candidate-bundle")
    directory.mkdir(exist_ok=True)
    files = dict(zip(PACKAGE, (lock["model_sha256"], lock["policy_sha256"], acceptance_sha256), strict=True))
    for name, source in zip(PACKAGE, (run_path(inputs, winner, PACKAGE[0]), inputs.path(PACKAGE[1]),
                                     inputs.path(PACKAGE[2])), strict=True):
        target = inputs.path(f"candidate-bundle/{name}")
        if not target.exists():
            temporary = inputs.path(f"candidate-bundle/.pending-{name}")
            shutil.copyfile(source, temporary)
            temporary.replace(target)
        if sha256_file(target) != files[name]:
            raise ContextError("Candidate bundle member does not match acceptance.")
    manifest = {"schema_version": 1, "model_revision": MODEL_REVISION, "labels": list(LABELS),
                "parent": inputs.manifest["parent"], "files": files}
    bundle_sha256 = save_once(inputs.path("candidate-bundle/bundle.json"), manifest)
    return {"path": directory.relative_to(inputs.root).as_posix(), "sha256": bundle_sha256}


def open_candidate(root, bundle, expected):
    if not is_digest(expected):
        raise ContextError("Supply the independently retained candidate bundle SHA-256.")
    root = Path(root).resolve()
    directory = private_at(root, bundle)
    manifest = checked_json(private_at(root, (directory / "bundle.json").relative_to(root)), expected)
    if manifest.get("schema_version") == 2:
        from .guarded_demo import open_guarded_candidate

        return open_guarded_candidate(root, directory, manifest)
    files = manifest["files"]
    if (manifest["schema_version"] != 1 or manifest["model_revision"] != MODEL_REVISION
            or manifest["labels"] != list(LABELS) or files.keys() != set(PACKAGE)):
        raise ContextError("Candidate bundle has the wrong schema or label contract.")
    paths = {name: private_at(root, (directory / name).relative_to(root)) for name in files}
    if any(not is_digest(files[name]) or sha256_file(path) != files[name] for name, path in paths.items()):
        raise ContextError("Candidate bundle has a mismatched model, policy or acceptance receipt.")
    acceptance = checked_json(paths["acceptance.json"], files["acceptance.json"])
    policy = checked_json(paths["policy.json"], files["policy.json"])
    if (acceptance["decision"] != "accepted_for_local_trial"
            or acceptance["gates"] != dict.fromkeys(CHALLENGE_GATES, True)
            or acceptance["regression_gates"] != dict.fromkeys(REGRESSION_GATES, True)
            or acceptance["policy_sha256"] != files["policy.json"]
            or acceptance["model_sha256"] != files["model.safetensors"]
            or policy["model_sha256"] != files["model.safetensors"]
            or policy["manifest_sha256"] != acceptance["manifest_sha256"]
            or not np.isfinite(policy["temperature"]) or not 0 < policy["temperature"]
            or not 0 <= policy["threshold"] <= 1):
        raise ContextError("Candidate acceptance and policy do not authorize these weights.")
    model_directory, runtime = asset_inventory(root, "cpu")
    parent = manifest["parent"]
    if (parent["assets"] != runtime["assets"] or parent["model_revision"] != MODEL_REVISION
            or parent["course_lock_sha256"] != LOCK_SHA256 or parent["course_readiness_sha256"] != READINESS_SHA256
            or parent["epoch"] != 3 or parent["seed"] != 42):
        raise ContextError("Candidate bundle tokenizer and parent binding differ from the local pinned assets.")
    tokenizer, model, device = load_trained(model_directory, paths["model.safetensors"])
    return DemoPredictor(tokenizer, model, device, policy["temperature"], policy["threshold"], review_truncated=True)
