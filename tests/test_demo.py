import io
import json
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import log_softmax

from disaster_triage import demo
from disaster_triage.constants import LABELS
from disaster_triage.provenance import save_json, sha256_file


def test_suggestions_use_fixed_label_order_and_accept_threshold_ties():
    logits = np.zeros((2, len(LABELS)), dtype=np.float32)
    logits[0, LABELS.index("requests_or_urgent_needs")] = 3
    temperature = 1.25
    threshold = float(np.exp(log_softmax(logits[0].astype(np.float64) / temperature).max()))
    results = demo.suggestions(logits, [False, True], temperature, threshold)
    assert results[0] == {
        "category": "requests_or_urgent_needs", "confidence": threshold,
        "needs_review": False, "truncated": False,
    }
    assert results[1] == {
        "category": LABELS[0], "confidence": pytest.approx(0.1),
        "needs_review": True, "truncated": True,
    }


def test_demo_applies_transformer_cleanup_and_reports_per_message_truncation(monkeypatch):
    from disaster_triage import transformer

    seen = []

    def encode_role(tokenizer, texts):
        seen.extend(texts)
        return [texts[0]], int(texts[0] == "roads")

    def infer(model, tokenizer, encoded, indices, batch_size, device):
        assert encoded == seen
        assert list(indices) == [0, 1]
        assert batch_size == demo.BATCH
        return np.zeros((len(encoded), len(LABELS)))

    monkeypatch.setattr(transformer, "encode_role", encode_role)
    monkeypatch.setattr(transformer, "infer", infer)
    predictor = demo.DemoPredictor(object(), object(), "cpu", 1.0, 0.2)
    result = predictor.predict(["&lt; help @viewer HTTPS://example.com", " roads "])
    assert seen == ["< help USER URL", "roads"]
    assert [item["truncated"] for item in result] == [False, True]


def test_open_predictor_binds_checkpoints_and_policy_without_a_corpus(tmp_path, monkeypatch):
    campaign = tmp_path / "artifacts" / "evaluation" / demo.CAMPAIGN
    checkpoint = tmp_path / "artifacts" / "checkpoint.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"synthetic state")
    config = tmp_path / "artifacts" / "config.json"
    model_config = {"labels": list(LABELS)}
    config_sha = save_json(config, model_config)
    run = {
        "model_family": "distilbert", "seed": 42,
        "parents": {
            "training_config": ["artifacts/config.json", config_sha],
            "checkpoint": ["artifacts/checkpoint.pt", sha256_file(checkpoint)],
        },
    }
    lock_sha = save_json(campaign / "selection-lock.json", {"runs": {demo.PREDICTOR: run}})
    assets = {"tokenizer.json": "synthetic asset digest"}
    inference_sha = save_json(campaign / "inference-configs" / "seed42.json", {
        "selection_lock_sha256": lock_sha, "parent_provenance": run, "labels": list(LABELS),
        "runtime": {"assets": assets},
    })
    policy = {
        "run": {"config_sha256": inference_sha, "run_id": f"{demo.CAMPAIGN}-{demo.PREDICTOR}"},
        "temperature": 1.25,
        "thresholds": [{"review_percent": 20, "threshold": 0.5}],
    }
    policy_path = campaign / "policies" / "seed42.json"
    policy_sha = save_json(policy_path, policy)
    readiness_sha = save_json(campaign / "readiness.json", {
        "selection_lock_sha256": lock_sha,
        "configs": {"seed42": inference_sha}, "policies": {"seed42": policy_sha},
    })
    monkeypatch.setattr(demo, "LOCK_SHA256", lock_sha)
    monkeypatch.setattr(demo, "READINESS_SHA256", readiness_sha)
    monkeypatch.setattr(demo, "asset_inventory", lambda root, backend: (root, {"assets": assets}))

    def load_distilbert(run_arg, config_arg, checkpoint_arg, root, backend):
        assert (run_arg, config_arg, checkpoint_arg, root, backend) == (
            run, model_config, checkpoint, tmp_path.resolve(), "cpu",
        )
        return object(), object(), "cpu"

    monkeypatch.setattr(demo, "load_distilbert", load_distilbert)
    assert not (tmp_path / "data").exists()
    predictor = demo.open_demo_predictor(tmp_path)
    assert (predictor.temperature, predictor.threshold) == (1.25, 0.5)
    checkpoint.write_bytes(b"mismatched state")
    with pytest.raises(ValueError, match="checkpoint does not match"):
        demo.open_demo_predictor(tmp_path)
    policy_path.write_text("{}")
    with pytest.raises(ValueError, match="independently retained digest"):
        demo.open_demo_predictor(tmp_path)


class MemoryConnection:
    """Exercise the HTTP request parser and handlers without a loopback socket."""

    def __init__(self, request):
        self.request = io.BytesIO(request)
        self.response = io.BytesIO()

    def makefile(self, mode, size):
        assert mode == "rb"
        return self.request

    def settimeout(self, timeout):
        pass

    def sendall(self, data):
        self.response.write(data)


def request(method, target, *, body=None, predictor=None, scene=None, model_name=demo.MODEL, **headers):
    fields = {"Host": "127.0.0.1:8765", **headers}
    if body is not None:
        fields.setdefault("Content-Type", "application/json")
        fields.setdefault("Content-Length", str(len(body)))
    wire_headers = "".join(f"{name}: {value}\r\n" for name, value in fields.items())
    raw = f"{method} {target} HTTP/1.1\r\n{wire_headers}\r\n".encode("ascii")
    connection = MemoryConnection(raw + (body or b""))
    server = SimpleNamespace(server_port=8765, predictor=predictor, scene=scene,
                             predict_lock=Lock(), model_name=model_name)
    demo.DemoHandler(connection, ("127.0.0.1", 61321), server)
    response_headers, response_body = connection.response.getvalue().split(b"\r\n\r\n", 1)
    status = int(response_headers.split()[1])
    return status, response_headers, response_body


def test_http_classifies_batches_and_reports_readiness():
    messages = ["Please send water.", "The bridge is blocked."]
    predictions = [
        {"category": LABELS[7], "confidence": 0.8, "truncated": False, "needs_review": False},
        {"category": LABELS[2], "confidence": 0.4, "truncated": False, "needs_review": True},
    ]

    def predict(submitted):
        assert submitted == messages
        return predictions

    ready = SimpleNamespace(predict=predict)
    status, headers, raw = request("GET", "/api/status", predictor=ready)
    assert status == 200
    assert b"Cache-Control: no-store" in headers
    assert json.loads(raw) == {"ready": True, "model": demo.MODEL, "labels": list(LABELS)}
    _, _, candidate_status = request("GET", "/api/status", predictor=ready, model_name="DistilBERT · Context pilot")
    assert json.loads(candidate_status)["model"] == "DistilBERT · Context pilot"
    body = json.dumps({"messages": messages}).encode()
    status, _, raw = request("POST", "/api/predict", body=body, predictor=ready)
    assert status == 200
    assert json.loads(raw) == {"predictions": predictions}
    status, _, raw = request("GET", "/api/status")
    assert status == 200
    assert not json.loads(raw)["ready"]
    status, _, raw = request("POST", "/api/predict", body=body)
    assert status == 503
    assert json.loads(raw) == {"error": demo.MODEL_UNAVAILABLE}


@pytest.mark.parametrize("request_body", [
    {},
    {"messages": []},
    {"messages": [123]},
    {"messages": ["  "]},
    {"messages": ["�" * (demo.MAX_CHARACTERS + 1)]},
    {"messages": ["one"] * (demo.MAX_MESSAGES + 1)},
    {"messages": ["\ud800"]},
    {"messages": ["one"], "path": "artifacts"},
])
def test_http_rejects_invalid_messages(request_body):
    status, _, raw = request("POST", "/api/predict", body=json.dumps(request_body).encode())
    assert status == 400
    assert "error" in json.loads(raw)


def test_http_allows_only_explicit_assets_and_the_local_origin(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "ASSET_DIRECTORY", tmp_path)
    (tmp_path / "index.html").write_bytes(b"<title>Desk</title>")
    (tmp_path / "scene.jpg").write_bytes(b"local scene")
    (tmp_path / "private.json").write_text("{}")
    status, headers, raw = request("GET", "/")
    assert (status, raw) == (200, b"<title>Desk</title>")
    assert b"Content-Type: text/html" in headers
    assert request("GET", "/private.json")[0] == 404
    assert request("GET", "/scene.jpg")[0] == 404
    status, headers, body = request("GET", "/scene.jpg", scene=b"local scene")
    assert (status, body) == (200, b"local scene")
    assert b"Content-Type: image/jpeg" in headers
    status, _, raw = request("POST", "/api/predict", body=b'{"messages":["one"]}',
                             Origin="https://outside.example")
    assert status == 403
    assert "error" in json.loads(raw)
