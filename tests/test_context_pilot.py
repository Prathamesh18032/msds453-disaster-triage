from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from disaster_triage import context_evaluation as evaluation
from disaster_triage import context_pilot as pilot
from disaster_triage.constants import LABELS, MODEL_REVISION
from disaster_triage.context_data import CASUALTY, NON, ContextError, check_inventory
from disaster_triage.demo import LOCK_SHA256, READINESS_SHA256, suggestions
from disaster_triage.evaluation import _classification
from disaster_triage.provenance import save_json, sha256_file


def test_choose_requires_regression_and_beating_control_then_breaks_ties():
    truth = np.tile(np.arange(len(LABELS)), 50)
    original = _classification(truth, truth)

    def report(both, alerts, metrics=original):
        return {"original": metrics, "contrast": {"both_correct": {"count": both},
                                                  "fiction_false_alerts": {"count": alerts}}}

    reports = {"baseline": report(24, 20), "control": report(25, 19),
               "context200": report(25, 8), "context400": report(26, 8)}
    assert evaluation.choose(reports) == "context400"
    reports["context200"] = report(26, 8)
    assert evaluation.choose(reports) == "context200"
    reports["context200"] = report(26, 9)
    assert evaluation.choose(reports) == "context400"
    later = truth.copy()
    later[np.flatnonzero(truth == CASUALTY)[:2]] = NON
    reports["context400"] = report(50, 0, _classification(truth, later))
    assert evaluation.choose(reports) == "context200"


def test_final_gate_rejects_new_non_humanitarian_miss_even_with_equal_recall():
    truth = np.array([NON, CASUALTY] * 10)
    frozen = truth.copy()
    frozen[[0, 2, 4, 7]] = [CASUALTY, CASUALTY, CASUALTY, NON]
    candidate = truth.copy()
    candidate[9] = NON
    a = evaluation.pair_outcomes(truth, frozen, ["fiction"] * 10)
    b = evaluation.pair_outcomes(truth, candidate, ["fiction"] * 10)
    gates = evaluation.challenge_gates(a, b)
    assert not gates.pop("no_new_incidents_marked_non_humanitarian")
    assert all(gates.values())
    assert evaluation.pair_intervals(a, b) == evaluation.pair_intervals(a, b)


def test_overlap_and_lock_guards_run_before_final_open(tmp_path):
    with pytest.raises(ContextError, match="overlaps"):
        check_inventory({"seen": {"kind": "fiction", "messages": ["a" * 64, "b" * 64]}}, {"seen"}, set())
    inputs = SimpleNamespace(
        sha256="a" * 64, path=lambda name: tmp_path / name,
        open_final=lambda *args: pytest.fail("challenge opened before candidate lock"),
    )
    with pytest.raises(ContextError, match="lock SHA-256"):
        evaluation.evaluate_final(inputs, None, None)
    wrong = save_json(tmp_path / "candidate-lock.json", {"manifest_sha256": "f" * 64})
    with pytest.raises(ContextError, match="does not authorize"):
        evaluation.evaluate_final(inputs, wrong, None)


def test_truncation_override_preserves_confidence_and_category():
    logits = np.zeros((2, len(LABELS)))
    logits[:, CASUALTY] = 9
    base = suggestions(logits, [False, True], 1., .5)
    candidate = suggestions(logits, [False, True], 1., .5, review_truncated=True)
    assert base[0] == candidate[0]
    assert candidate[1] == {**base[1], "needs_review": True}
    assert base[1]["needs_review"] is False


def test_bundle_binds_policy_model_review_and_local_tokenizer(tmp_path, monkeypatch):
    directory = tmp_path / "artifacts" / "test-bundle"
    directory.mkdir(parents=True)
    (directory / "model.safetensors").write_bytes(b"synthetic model")
    weights = sha256_file(directory / "model.safetensors")
    policy = {"model_sha256": weights, "manifest_sha256": "a" * 64, "temperature": 1., "threshold": .55}
    acceptance = {
        "decision": "accepted_for_local_trial", "manifest_sha256": policy["manifest_sha256"],
        "gates": dict.fromkeys(evaluation.CHALLENGE_GATES, True),
        "regression_gates": dict.fromkeys(evaluation.REGRESSION_GATES, True),
        "model_sha256": weights, "policy_sha256": save_json(directory / "policy.json", policy),
    }
    files = {"model.safetensors": weights, "policy.json": acceptance["policy_sha256"],
             "acceptance.json": save_json(directory / "acceptance.json", acceptance)}
    assets = {"tokenizer.json": "c" * 64}
    parent = {"assets": assets, "model_revision": MODEL_REVISION, "course_lock_sha256": LOCK_SHA256,
              "course_readiness_sha256": READINESS_SHA256, "epoch": 3, "seed": 42}
    bundle = save_json(directory / "bundle.json", {
        "schema_version": 1, "model_revision": MODEL_REVISION, "labels": list(LABELS),
        "files": files, "parent": parent,
    })
    monkeypatch.setattr(evaluation, "asset_inventory", lambda *_: (tmp_path, {"assets": assets}))
    monkeypatch.setattr(evaluation, "load_trained", lambda *_: (object(), object(), object()))
    relative = directory.relative_to(tmp_path)
    predictor = evaluation.open_candidate(tmp_path, relative, bundle)
    assert predictor.review_truncated and predictor.threshold == .55
    with pytest.raises(ValueError, match="retained digest"):
        evaluation.open_candidate(tmp_path, relative, "4" * 64)
    save_json(directory / "policy.json", {**policy, "threshold": .42})
    with pytest.raises(ContextError, match="mismatched"):
        evaluation.open_candidate(tmp_path, relative, bundle)


def test_timed_pilot_checkpoints_and_resumes_with_same_recipe(tmp_path, monkeypatch):
    import torch
    from disaster_triage import transformer

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.classifier = torch.nn.Linear(1, len(LABELS))

        def forward(self, input_ids):
            return SimpleNamespace(logits=self.classifier(input_ids))

    previous = torch.are_deterministic_algorithms_enabled()
    recipe = {**pilot.RECIPE, "updates": 3, "pilot_updates": 2}
    monkeypatch.setattr(pilot, "RECIPE", recipe)
    rows = [SimpleNamespace(row_id=f"fixture-{i}", y_true=i) for i in range(len(LABELS))]
    inputs = SimpleNamespace(
        manifest={"parent": {"checkpoint_sha256": "a" * 64}}, sha256="b" * 64,
        frozen=None, path=lambda name: tmp_path / name,
        roles={"train": []}, subset=[], sample=[row.row_id for row in rows],
    )
    parent = SimpleNamespace(restore=lambda: (None, Tiny(), torch.device("cpu")))
    monkeypatch.setattr(pilot, "ensure_parent", lambda _: parent)
    monkeypatch.setattr(pilot, "role_data", lambda *_: (rows, list(range(len(rows)))))
    monkeypatch.setattr(transformer, "encode_role", lambda _tokenizer, texts: (texts, 0))
    monkeypatch.setattr(transformer, "batch_inputs", lambda _tokenizer, encoded, indices, _device: {
        "input_ids": torch.tensor([[float(encoded[i])] for i in indices]),
    })
    try:
        with monkeypatch.context() as interrupt:
            interrupt.setattr(pilot, "trained_updates", lambda *_: 10**15)
            with pytest.raises(ContextError, match="forecast"):
                pilot.train(inputs, "control", None)
        assert (tmp_path / "models/control/rolling.pt").exists()
        receipt = pilot.train(inputs, "control", None)
        assert receipt == pilot.run_receipt(inputs, "control")
        assert receipt["updates"] == 3 and receipt["counts"] == [1] * len(LABELS)
        ledger = pilot.budget_summary(Path(tmp_path) / "ledger")
        assert sorted(record["status"] for record in ledger["attempts"]) == ["completed", "failed"]
    finally:
        torch.use_deterministic_algorithms(previous)
