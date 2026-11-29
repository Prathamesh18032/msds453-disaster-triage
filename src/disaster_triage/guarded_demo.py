"""Offline preview of the accepted, locally evaluated context guard."""

from dataclasses import dataclass
import math

import numpy as np

from .constants import LABELS, MODEL_REVISION
from .context_data import NON, ContextError
from .context_evaluation import CHALLENGE_GATES, REGRESSION_GATES
from .context_pilot import Parent, load_trained
from .demo import encode_demo_messages, suggestions
from .evaluation_lock import checked_json, private_at
from .evaluation_models import BATCH
from .provenance import sha256_file
from .transformer_data import is_digest

BUNDLE_KIND = "guarded-context-local-trial"
BUNDLE_FILES = {"model.safetensors", "confirmation.joblib", "policy.json", "lock.json", "result.json"}
TRIAL_RESULT_SHA256 = "eae6f296ae0139f6cb5a7a2ebf4f1b0c24f290803abecbd590dbf7bbea1c9215"


def guarded_logits(reference, revised, confirmation, *, probability, margin):
    """Keep a humanitarian reference label if a new non-humanitarian call lacks support."""
    reference = np.asarray(reference, dtype=np.float64)
    revised = np.asarray(revised, dtype=np.float64)
    confirmation = np.asarray(confirmation, dtype=np.float64)
    if (reference.shape != revised.shape or revised.ndim != 2 or revised.shape[1] != len(LABELS)
            or confirmation.shape != (len(revised),)
            or not all(np.isfinite(values).all() for values in (reference, revised, confirmation))
            or not ((0 <= confirmation) & (confirmation <= 1)).all()):
        raise ContextError("Invalid guarded model scores.")

    humanitarian = revised.copy()
    humanitarian[:, NON] = -np.inf
    revised_margin = revised[:, NON] - humanitarian.max(axis=1)
    keep_reference = ((reference.argmax(axis=1) != NON) & (revised.argmax(axis=1) == NON)
                      & ((confirmation < probability) | (revised_margin < margin)))
    return np.where(keep_reference[:, None], reference, revised)


@dataclass(frozen=True)
class GuardedPredictor:
    tokenizer: object
    reference: object
    revised: object
    verifier: object
    device: object
    probability: float
    margin: float
    temperature: float
    threshold: float

    context_review: bool = False

    @property
    def display_name(self):
        return "DistilBERT · Context review" if self.context_review else "DistilBERT · Guarded context"

    def predict(self, messages):
        from .transformer import infer

        texts, encoded, truncated = encode_demo_messages(self.tokenizer, messages)
        indices = range(len(encoded))
        reference = infer(self.reference, self.tokenizer, encoded, indices, BATCH, self.device)
        revised = infer(self.revised, self.tokenizer, encoded, indices, BATCH, self.device)
        confirmation = self.verifier.predict_proba(texts)[:, 1]
        logits = guarded_logits(reference, revised, confirmation, probability=self.probability, margin=self.margin)
        predictions = suggestions(logits, truncated, self.temperature, self.threshold, review_truncated=True)
        if self.context_review:
            from .context_review import review_context

            return [review_context(text, prediction, score, self.probability)
                    for text, prediction, score in zip(texts, predictions, confirmation, strict=True)]
        return predictions


def open_guarded_candidate(root, directory, manifest):
    """Verify the local trial receipt before opening the exact trusted model components."""
    if (manifest.keys() != {"schema_version", "kind", "model_revision", "labels", "parent", "files"}
            or manifest["schema_version"] != 2 or manifest["kind"] != BUNDLE_KIND
            or manifest["model_revision"] != MODEL_REVISION or manifest["labels"] != list(LABELS)
            or manifest["files"].keys() != BUNDLE_FILES):
        raise ContextError("Guarded bundle has the wrong schema or label contract.")
    files = manifest["files"]
    if files["result.json"] != TRIAL_RESULT_SHA256:
        raise ContextError("The guarded bundle does not identify the trusted local trial result.")
    paths = {name: private_at(root, (directory / name).relative_to(root)) for name in files}
    if any(not is_digest(files[name]) or sha256_file(path) != files[name] for name, path in paths.items()):
        raise ContextError("A guarded bundle component does not match its digest.")

    result = checked_json(paths["result.json"], files["result.json"])
    lock = checked_json(paths["lock.json"], files["lock.json"])
    policy = checked_json(paths["policy.json"], files["policy.json"])
    if (result["evaluation_mode"] != "assistant_adjudicated_context_challenge"
            or result["meets_scoring_thresholds"] is not True
            or result["challenge_gates"] != dict.fromkeys(CHALLENGE_GATES, True)
            or result["original"]["gates"] != dict.fromkeys(REGRESSION_GATES, True)
            or result["opening"]["candidate_lock_sha256"] != files["lock.json"]
            or result["guard_manifest_sha256"] != lock["guard_manifest_sha256"]
            or policy["manifest_sha256"] != lock["guard_manifest_sha256"]
            or policy["selection_sha256"] != lock["selection_sha256"]
            or result["policy_sha256"] != lock["policy_sha256"] or lock["policy_sha256"] != files["policy.json"]
            or result["weights_sha256"] != lock["candidate_weights_sha256"]
            or lock["candidate_weights_sha256"] != files["model.safetensors"]
            or policy["model_sha256"] != files["model.safetensors"]
            or result["confirmation_sha256"] != lock["confirmation_sha256"]
            or lock["confirmation_sha256"] != files["confirmation.joblib"]):
        raise ContextError("Guarded bundle components disagree with the locked trial result.")
    parameters = lock["parameters"]
    if (parameters.keys() != {"probability", "margin"}
            or not 0 <= parameters["probability"] <= 1
            or not math.isfinite(parameters["margin"]) or parameters["margin"] < 0
            or not math.isfinite(policy["temperature"]) or policy["temperature"] <= 0
            or not 0 <= policy["threshold"] <= 1):
        raise ContextError("Guarded bundle contains invalid decision thresholds.")

    parent = Parent.verify(root)
    if (manifest["parent"] != parent.binding()
            or lock["parent_weights_sha256"] != manifest["parent"]["checkpoint_sha256"]):
        raise ContextError("Guarded bundle does not match the approved baseline or tokenizer.")
    tokenizer, reference, device = parent.restore()
    _, revised, _ = load_trained(parent.model_directory, paths["model.safetensors"])

    # The pinned result binds this exact local estimator before deserialization.
    import joblib
    verifier = joblib.load(paths["confirmation.joblib"])
    if list(verifier.classes_) != [0, 1]:
        raise ContextError("The guarded confirmer has the wrong class order.")
    return GuardedPredictor(tokenizer, reference, revised, verifier, device,
                            parameters["probability"], parameters["margin"],
                            policy["temperature"], policy["threshold"])
