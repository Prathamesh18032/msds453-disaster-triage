from types import SimpleNamespace

import joblib
import numpy as np
import pytest

from disaster_triage import guarded_demo
from disaster_triage.constants import LABELS, MODEL_REVISION
from disaster_triage.context_data import NON, ContextError
from disaster_triage.context_evaluation import CHALLENGE_GATES, REGRESSION_GATES, open_candidate
from disaster_triage.provenance import save_json, sha256_file


def test_guard_requires_both_confirmation_and_margin_for_a_new_nonhumanitarian_call():
    reference = np.zeros((5, len(LABELS)))
    revised = reference.copy()
    reference[:, 0] = 1
    reference[3, NON] = 2
    revised[:, NON] = [.5, 1, .25, 1, 0]
    revised[4, 2] = 1
    confirmation = [.6, .59, .8, .2, .2]
    result = guarded_demo.guarded_logits(reference, revised, confirmation, probability=.6, margin=.5)
    np.testing.assert_array_equal(result, [revised[0], reference[1], reference[2], revised[3], revised[4]])


def test_guarded_predictor_passes_full_preprocessed_text_to_verifier_and_flags_truncation(monkeypatch):
    from disaster_triage import transformer

    reference = object()
    revised = object()
    monkeypatch.setattr(guarded_demo, "encode_demo_messages",
                        lambda *args: (["clean one", "clean two"], ["short", "truncated"], [False, True]))

    def fake_infer(model, tokenizer, encoded, indices, batch, device):
        assert encoded == ["short", "truncated"]
        logits = np.zeros((2, len(LABELS)))
        logits[:, 0 if model is reference else NON] = 10
        return logits

    def confirm(texts):
        assert texts == ["clean one", "clean two"]
        return np.asarray([[.41, .59], [.2, .8]])

    monkeypatch.setattr(transformer, "infer", fake_infer)
    predictor = guarded_demo.GuardedPredictor(object(), reference, revised, SimpleNamespace(predict_proba=confirm),
                                              "cpu", .6, .5, 1, .5)
    results = predictor.predict(["one", "two"])
    assert [entry["category"] for entry in results] == [LABELS[0], LABELS[NON]]
    assert [entry["needs_review"] for entry in results] == [False, True]
    assert [entry["truncated"] for entry in results] == [False, True]


def test_guarded_bundle_dispatch_and_tampering_checks(tmp_path, monkeypatch):
    directory = tmp_path / "artifacts" / "test-bundle"
    directory.mkdir(parents=True)
    (directory / "model.safetensors").write_bytes(b"synthetic candidate")
    (directory / "confirmation.joblib").write_bytes(b"synthetic estimator")
    weights = sha256_file(directory / "model.safetensors")
    confirmation = sha256_file(directory / "confirmation.joblib")
    parent = {"checkpoint_sha256": "pinned base"}
    selection = "a" * 64
    guard_manifest = "b" * 64
    policy = save_json(directory / "policy.json", {
        "model_sha256": weights, "manifest_sha256": guard_manifest, "selection_sha256": selection,
        "temperature": 1.25, "threshold": .55,
    })
    lock = save_json(directory / "lock.json", {
        "guard_manifest_sha256": guard_manifest, "selection_sha256": selection, "policy_sha256": policy,
        "candidate_weights_sha256": weights, "confirmation_sha256": confirmation,
        "parent_weights_sha256": parent["checkpoint_sha256"], "parameters": {"probability": .6, "margin": .5},
    })
    result = save_json(directory / "result.json", {
        "evaluation_mode": "assistant_adjudicated_context_challenge", "meets_scoring_thresholds": True,
        "challenge_gates": dict.fromkeys(CHALLENGE_GATES, True),
        "original": {"gates": dict.fromkeys(REGRESSION_GATES, True)},
        "opening": {"candidate_lock_sha256": lock}, "guard_manifest_sha256": guard_manifest,
        "policy_sha256": policy, "weights_sha256": weights, "confirmation_sha256": confirmation,
    })
    manifest = {
        "schema_version": 2, "kind": guarded_demo.BUNDLE_KIND, "model_revision": MODEL_REVISION,
        "labels": list(LABELS), "parent": parent, "files": {
            "model.safetensors": weights, "confirmation.joblib": confirmation, "policy.json": policy,
            "lock.json": lock, "result.json": result,
        },
    }
    digest = save_json(directory / "bundle.json", manifest)
    relative = directory.relative_to(tmp_path)
    deserialized = []
    reference = object()
    revised = object()
    monkeypatch.setattr(guarded_demo, "TRIAL_RESULT_SHA256", result)
    monkeypatch.setattr(guarded_demo.Parent, "verify", lambda root: SimpleNamespace(
        binding=lambda: parent, restore=lambda: (object(), reference, "cpu"), model_directory=tmp_path,
    ))
    monkeypatch.setattr(guarded_demo, "load_trained", lambda *_: (object(), revised, "cpu"))
    monkeypatch.setattr(joblib, "load", lambda path: deserialized.append(path) or SimpleNamespace(classes_=[0, 1]))

    predictor = open_candidate(tmp_path, relative, digest)
    assert predictor.reference is reference and predictor.revised is revised
    assert (predictor.temperature, predictor.threshold) == (1.25, .55)
    assert deserialized == [directory / "confirmation.joblib"]
    deserialized.clear()

    (directory / "confirmation.joblib").write_bytes(b"changed estimator")
    with pytest.raises(ContextError, match="component does not match"):
        open_candidate(tmp_path, relative, digest)
    manifest["files"]["confirmation.joblib"] = sha256_file(directory / "confirmation.joblib")
    new_digest = save_json(directory / "bundle.json", manifest)
    with pytest.raises(ContextError, match="disagree with the locked trial result"):
        open_candidate(tmp_path, relative, new_digest)
    assert deserialized == []
