"""Budgeted, offline commands for the separate context follow-up."""

from contextlib import contextmanager, suppress
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
import fcntl
import os
import tempfile
import time

import numpy as np

from .accounting import Attempt, budget_summary, identity
from .constants import LABELS, MODEL_REVISION
from .context_data import (
    FILES, RECIPE, ContextError, ContextInputs, check_inventory, freeze, nested_subset,
    original_sample, pairs, read_record, require_development_review, role_data,
)
from .demo import LOCK_SHA256, READINESS_SHA256, demo_inputs
from .evaluation_lock import checked_json, digest, private_at
from .provenance import json_bytes, save_json, sha256_file
from .transformer_data import FREEZE_SHA256, is_digest

VERSIONS = ("torch", "transformers", "tokenizers", "numpy", "scipy", "safetensors")


@dataclass(frozen=True)
class Parent:
    run: dict
    config: dict
    checkpoint: Path
    model_directory: Path
    assets: dict
    policy: dict

    @classmethod
    def verify(cls, root):
        run, config, checkpoint, directory, runtime, policy = demo_inputs(root)
        return cls(run, config, checkpoint, directory, runtime["assets"], policy)

    def binding(self):
        return {
            "checkpoint_sha256": self.run["parents"]["checkpoint"][1],
            "training_config_sha256": self.run["parents"]["training_config"][1],
            "course_lock_sha256": LOCK_SHA256, "course_readiness_sha256": READINESS_SHA256,
            "model_revision": MODEL_REVISION, "assets": self.assets,
            "epoch": self.run["epoch"], "seed": self.run["seed"],
        }

    def restore(self):
        from .evaluation_models import load_distilbert

        return load_distilbert(self.run, self.config, self.checkpoint, self.model_directory, "cpu")


def ensure_parent(inputs):
    parent = Parent.verify(inputs.root)
    if parent.binding() != inputs.manifest["parent"]:
        raise ContextError("Manifest does not bind the accepted checkpoint and tokenizer.")
    return parent


def save_once(path, value):
    if path.exists() and path.read_bytes() != json_bytes(value):
        raise ContextError("A different result already exists for this experiment identity.")
    return save_json(path, value)


def prepare(root, experiment):
    root = Path(root).resolve()
    directory = private_at(root, f"artifacts/context/{identity(experiment)}")
    if not all(private_at(root, (directory / name).relative_to(root)).is_file() for name in FILES):
        raise ContextError("Reviewed draft files, the two observed examples and the final inventory are required.")
    identities, messages, files = set(), set(), {}
    for role in ("train", "selection", "diagnostics", "observed"):
        name = f"{role}.json"
        path = directory / name
        record = read_record(path)
        pairs(record, role, identities, messages)
        files[name] = digest(record)
    files["review.json"] = sha256_file(directory / "review.json")
    inventory = read_record(directory / "final-inventory.json")
    check_inventory(inventory, identities, messages)
    files["final-inventory.json"] = save_json(directory / "final-inventory.json", inventory)
    require_development_review(directory, files)
    for role in ("train", "selection", "diagnostics", "observed"):
        path = directory / f"{role}.json"
        record = read_record(path)
        if digest(record) != files[path.name]:
            raise ContextError("A reviewed input changed during preparation.")
        if path.read_bytes() != json_bytes(record):
            save_json(path, record)
    sample = original_sample(freeze(root))
    files["original-sample.json"] = save_once(
        private_at(root, (directory / "original-sample.json").relative_to(root)), {"row_ids": sample},
    )
    subset = nested_subset(read_record(directory / "train.json")["pairs"])
    manifest = {
        "experiment": experiment, "schema_version": 1, "recipe": RECIPE, "labels": list(LABELS),
        "freeze_sha256": FREEZE_SHA256, "files": files, "subset_sha256": digest(subset),
        "parent": Parent.verify(root).binding(),
    }
    return {"manifest_sha256": save_once(private_at(root, (directory / "manifest.json").relative_to(root)), manifest),
            "original_training_rows": len(sample), "nested_context_messages": 2 * len(subset)}


def validate(inputs):
    ensure_parent(inputs)
    for role in ("train", "model_selection", "calibration", "policy"):
        role_data(inputs.frozen, role)
    return {"status": "ready", "manifest_sha256": inputs.sha256, "original_training_rows": len(inputs.sample),
            "invented_messages": {role: sum(len(pair["messages"]) for pair in values)
                                  for role, values in inputs.roles.items()},
            "final_challenge": "sealed"}


@contextmanager
def compute(inputs, stage, *, seed=42):
    root = inputs.path("ledger")
    root.mkdir(exist_ok=True)
    with inputs.path("ledger/active.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ContextError("Another follow-up operation is already running.") from None
        summary = budget_summary(root)
        if summary["unresolved_attempts"]:
            raise ContextError("The follow-up ledger has an unresolved attempt. Reconcile it before resuming.")
        remaining = RECIPE["seconds_cap"] - summary["active_job_hours"] * 3600
        if remaining <= 0:
            raise ContextError("The four-hour follow-up compute budget is exhausted.")
        metadata = {
            "seed": seed, "device": "cpu", "config_sha256": inputs.sha256,
            "model_revision": MODEL_REVISION, "versions": {name: version(name) for name in VERSIONS},
            "parent_checkpoint_sha256": inputs.manifest["parent"]["checkpoint_sha256"],
        }
        with Attempt(root, stage, metadata=metadata) as attempt:
            deadline = attempt.started + remaining

            def check():
                left = deadline - time.monotonic()
                if left <= 0:
                    raise ContextError("The four-hour follow-up compute budget is exhausted.")
                return left

            yield check, attempt


def flatten(pairs_):
    from .data_policy import text_views

    messages = [message for pair in pairs_ for message in pair["messages"]]
    return ([text_views(message["text"])[1] for message in messages],
            np.array([LABELS.index(message["label"]) for message in messages], dtype=np.int64))


def evaluate_texts(predictor, texts, check):
    from .evaluation_models import BATCH
    from .transformer import encode_role, infer

    tokenizer, model, device = predictor[:3]
    check()
    encoded, _ = encode_role(tokenizer, texts)
    logits = infer(model, tokenizer, encoded, range(len(encoded)), BATCH, device, check_deadline=check)
    return logits.astype(np.float64)


def evaluate_pairs(predictor, pairs_, check, *, truncation=False):
    texts, truth = flatten(pairs_)
    scores = evaluate_texts(predictor, texts, check)
    over_limit = None
    if truncation:
        lengths = predictor[0](texts, truncation=False, verbose=False, return_length=True)["length"]
        over_limit = np.array(lengths) > RECIPE["max_tokens"]
    return truth, scores, over_limit


def run_path(inputs, run, name):
    return inputs.path(f"models/{run}/{name}")


def run_receipt(inputs, run):
    receipt = read_record(run_path(inputs, run, "run.json"))
    if (receipt["manifest_sha256"] != inputs.sha256 or receipt["run"] != run
            or receipt["updates"] != RECIPE["updates"]
            or sha256_file(run_path(inputs, run, "model.safetensors")) != receipt["model_sha256"]):
        raise ContextError("Finished run does not match its experiment or checkpoint.")
    return receipt


def _checkpoint(path, value, write):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix="pending-", suffix=path.suffix)
    os.close(fd)
    try:
        write(value, name)
        with open(name, "rb") as saved:
            os.fsync(saved.fileno())
        os.replace(name, path)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(name)


def _batches(size, seed, updates):
    random = np.random.default_rng(seed)
    indices = np.empty(0, dtype=np.int64)
    for _ in range(updates):
        if len(indices) < RECIPE["effective_batch"]:
            indices = np.concatenate((indices, random.permutation(size)))
        batch, indices = indices[:RECIPE["effective_batch"]], indices[RECIPE["effective_batch"]:]
        yield batch


def trained_updates(inputs, finished_run):
    if finished_run == "repeat":
        return RECIPE["updates"]
    return RECIPE["updates"] * (
        2 + sum(run != finished_run and not run_path(inputs, run, "run.json").exists()
                for run in RECIPE["runs"])
    )


def train(inputs, run, selection_sha256):
    import torch
    from safetensors.torch import save_file
    from .loss import Batch, class_weights, optimizer_window
    from .runtime import seed_runtime
    from .transformer import batch_inputs, encode_role

    if run == "repeat":
        selection = require_selection(inputs, selection_sha256)
        recipe, seed = selection["winner"], RECIPE["repeat_seed"]
    else:
        recipe, seed = run, RECIPE["seed"]
    with compute(inputs, f"train-{run}", seed=seed) as (check, attempt):
        if run_path(inputs, run, "run.json").exists():
            receipt = run_receipt(inputs, run)
            if (receipt["recipe"], receipt["seed"], receipt["selection_sha256"]) != (
                recipe, seed, selection_sha256 if run == "repeat" else None
            ):
                raise ContextError("Finished run does not match the authorized recipe.")
            return receipt
        parent = ensure_parent(inputs)
        tokenizer, model, device = parent.restore()
        seed_runtime(seed, device)
        torch.use_deterministic_algorithms(True)
        rows, original_texts = role_data(inputs.frozen, "train")
        selected = {row.row_id: (text, row.y_true) for row, text in zip(rows, original_texts, strict=True)}
        texts, targets = zip(*(selected[row_id] for row_id in inputs.sample), strict=True)
        new_pairs = {"control": [], "context200": inputs.subset, "context400": inputs.roles["train"]}[recipe]
        new_texts, new_targets = flatten(new_pairs)
        labels = torch.tensor([*targets, *new_targets], dtype=torch.long)
        counts = labels.bincount(minlength=len(LABELS)).tolist()
        weights = class_weights(counts).to(device)
        encoded, _ = encode_role(tokenizer, [*texts, *new_texts])
        optimizer = torch.optim.AdamW(model.parameters(), lr=RECIPE["learning_rate"])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        binding = {"manifest_sha256": inputs.sha256, "run": run, "recipe": recipe, "seed": seed,
                   "counts": counts, "selection_sha256": selection_sha256 if run == "repeat" else None,
                   "versions": attempt.metadata["versions"]}
        state_path = run_path(inputs, run, "rolling.pt")
        state_path.parent.mkdir(parents=True, exist_ok=True)
        completed, rate = 0, None
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            if (state["binding"] != binding or not RECIPE["pilot_updates"] <= state["step"] <= RECIPE["updates"]
                    or not np.isfinite(state["seconds_per_update"]) or state["seconds_per_update"] <= 0):
                raise ContextError("Rolling checkpoint does not match this training run.")
            completed, rate = state["step"], state["seconds_per_update"]
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            torch.set_rng_state(state["rng"])
            del state
        updates = RECIPE["updates"]
        pilot = RECIPE["pilot_updates"]
        if rate and completed < updates and rate * (trained_updates(inputs, run) - completed) * 1.25 > check():
            raise ContextError("Measured CPU forecast exceeds the follow-up budget.")
        model.train()
        start = time.monotonic()
        attempts = _batches(len(labels), seed, updates)
        for step, batch in enumerate(attempts, 1):
            if step <= completed:
                continue
            check()
            physical = RECIPE["physical_batch"]
            window = [Batch(batch_inputs(tokenizer, encoded, idx, device), labels[idx].to(device))
                      for idx in (batch[:physical], batch[physical:])]
            optimizer_window(model, window, weights, optimizer, scheduler)
            if step == pilot:
                rate = (time.monotonic() - start) / pilot
            if step == pilot or step % 50 == 0:
                _checkpoint(state_path, {"binding": binding, "step": step, "seconds_per_update": rate,
                                         "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                         "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state()}, torch.save)
                attempt.update(progress={"optimizer_steps": step})
            if step == pilot and rate * (trained_updates(inputs, run) - step) * 1.25 > check():
                raise ContextError("Measured CPU forecast exceeds the follow-up budget.")
        check()
        model_path = run_path(inputs, run, "model.safetensors")
        _checkpoint(model_path, {key: tensor.contiguous() for key, tensor in model.state_dict().items()}, save_file)
        receipt = {**binding, "updates": updates, "weights": weights.tolist(),
                   "seconds_per_update": rate, "model_sha256": sha256_file(model_path)}
        receipt_sha = save_once(run_path(inputs, run, "run.json"), receipt)
        attempt.update(progress={"optimizer_steps": updates}, artifact_sha256={"receipt": receipt_sha})
        return receipt


def load_trained(model_directory, path):
    import torch
    from safetensors.torch import load_file
    from .transformer import distilbert_assets

    device = torch.device("cpu")
    tokenizer, model = distilbert_assets(model_directory, {"attention": "eager"}, device)
    weights = load_file(path, device="cpu")
    if any(tensor.dtype != torch.float32 or not torch.isfinite(tensor).all() for tensor in weights.values()):
        raise ContextError("The candidate checkpoint must contain finite FP32 weights.")
    model.load_state_dict(weights, strict=True)
    return tokenizer, model, device


def require_selection(inputs, expected):
    if not is_digest(expected):
        raise ContextError("Supply the independently retained selection SHA-256.")
    report = checked_json(inputs.path("selection-report.json"), expected)
    if report["manifest_sha256"] != inputs.sha256 or report["winner"] not in ("context200", "context400"):
        raise ContextError("Selection did not authorize a winning contextual recipe.")
    return report


def policy_values(policy):
    return policy["temperature"], next(item["threshold"] for item in policy["thresholds"]
                                       if item["review_percent"] == 20)


def prepare_draft(root, experiment):
    root = Path(root).resolve()
    directory = private_at(root, f"artifacts/context/{identity(experiment)}")
    identities, messages = set(), set()
    counts = {}
    for role in ("train", "selection", "diagnostics"):
        path = private_at(root, (directory / f"{role}.json").relative_to(root))
        result = pairs(read_record(path), role, identities, messages)
        counts[role] = sum(len(pair["messages"]) for pair in result)
    inventory = read_record(private_at(root, (directory / "final-inventory.json").relative_to(root)))
    check_inventory(inventory, identities, messages)
    counts["final_blind_inventory"] = 2 * len(inventory)
    sample = original_sample(freeze(root))
    sample_sha256 = save_once(
        private_at(root, (directory / "original-sample.json").relative_to(root)), {"row_ids": sample},
    )
    return {"status": "awaiting_reviews", "invented_messages": counts,
            "original_training_rows": len(sample), "original_sample_sha256": sample_sha256}


def command(args):
    if args.context_action == "prepare":
        if args.draft:
            return prepare_draft(args.root, args.experiment)
        return prepare(args.root, args.experiment)
    inputs = ContextInputs(args.root, args.experiment, args.manifest_sha256)
    if args.context_action == "validate":
        return validate(inputs)
    if args.context_action == "train":
        return train(inputs, args.run, args.selection_sha256)
    from .context_evaluation import evaluate_final, lock_candidate, select

    if args.stage == "select":
        return select(inputs)
    if args.stage == "lock":
        return lock_candidate(inputs, args.selection_sha256)
    return evaluate_final(inputs, args.lock_sha256, args.final_seal_sha256)
