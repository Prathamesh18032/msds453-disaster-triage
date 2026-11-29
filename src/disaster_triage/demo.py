"""Offline message suggestions and a loopback-only demonstration server."""

from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.special import log_softmax

from .constants import LABELS
from .data_policy import text_views
from .evaluation_lock import checked_json, private_at
from .evaluation_models import BATCH, asset_inventory, load_distilbert
from .provenance import sha256_file

CAMPAIGN = "slice-8-2026-11-22"
PREDICTOR = "seed42"
MODEL = "DistilBERT · Seed 42"
LOCK_SHA256 = "3f563b6b919341a8d9eb97ce3be394182290ad59f5579d798edd401b94da3c33"
READINESS_SHA256 = "233c055ee387ffb2ee8bedd0fb3941fe4a9bccb5f0e2524ab635acbed942d2e5"
ASSET_DIRECTORY = files("disaster_triage").joinpath("demo_assets")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/desk.css": ("desk.css", "text/css; charset=utf-8"),
    "/desk.js": ("desk.js", "text/javascript; charset=utf-8"),
}
MAX_MESSAGES = 12
MAX_CHARACTERS = 600
MAX_REQUEST_BYTES = 128 * 1024
MODEL_UNAVAILABLE = "The saved model is unavailable. Check the local Slice 8 assets and restart the desk."


def suggestions(logits, truncated, temperature, threshold, *, review_truncated=False):
    """Apply the accepted model's calibration and review rule in input order."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (len(truncated), len(LABELS)) or not np.isfinite(logits).all():
        raise ValueError("Invalid DistilBERT score shape or values.")
    probabilities = np.exp(log_softmax(logits / temperature, axis=1))
    results = []
    for distribution, was_truncated in zip(probabilities, truncated, strict=True):
        index = int(distribution.argmax())
        confidence = float(distribution[index])
        results.append({
            "category": LABELS[index],
            "confidence": confidence,
            "needs_review": confidence < threshold or (review_truncated and bool(was_truncated)),
            "truncated": bool(was_truncated),
        })
    return results


def encode_demo_messages(tokenizer, messages):
    from .transformer import encode_role

    texts = [text_views(message)[1] for message in messages]
    encoded, truncated = [], []
    for text in texts:
        inputs, count = encode_role(tokenizer, [text])
        encoded.extend(inputs)
        truncated.append(count > 0)
    return texts, encoded, truncated


@dataclass(frozen=True)
class DemoPredictor:
    tokenizer: object
    model: object
    device: object
    temperature: float
    threshold: float
    review_truncated: bool = False

    def predict(self, messages):
        from .transformer import infer

        _, encoded, truncated = encode_demo_messages(self.tokenizer, messages)
        logits = infer(self.model, self.tokenizer, encoded, range(len(encoded)), BATCH, self.device)
        return suggestions(logits, truncated, self.temperature, self.threshold,
                           review_truncated=self.review_truncated)


def demo_inputs(root):
    """Verify the accepted model, tokenizer and policy without loading a dataset."""
    root = Path(root).resolve()
    campaign = f"artifacts/evaluation/{CAMPAIGN}"
    lock = checked_json(private_at(root, f"{campaign}/selection-lock.json"), LOCK_SHA256)
    readiness = checked_json(private_at(root, f"{campaign}/readiness.json"), READINESS_SHA256)
    run = lock["runs"][PREDICTOR]
    config_digest = readiness["configs"][PREDICTOR]
    inference = checked_json(
        private_at(root, f"{campaign}/inference-configs/{PREDICTOR}.json"),
        config_digest,
    )
    policy = checked_json(
        private_at(root, f"{campaign}/policies/{PREDICTOR}.json"),
        readiness["policies"][PREDICTOR],
    )
    if (readiness["selection_lock_sha256"] != LOCK_SHA256
            or inference["selection_lock_sha256"] != LOCK_SHA256
            or inference["parent_provenance"] != run
            or inference["labels"] != list(LABELS)
            or policy["run"]["config_sha256"] != config_digest
            or policy["run"]["run_id"] != f"{CAMPAIGN}-{PREDICTOR}"
            or (run["model_family"], run["seed"]) != ("distilbert", 42)):
        raise ValueError("The saved inference configuration and policy do not identify the locked model.")
    config_name, expected_config_sha = run["parents"]["training_config"]
    config = checked_json(private_at(root, config_name), expected_config_sha)
    checkpoint_name, expected_checkpoint_sha = run["parents"]["checkpoint"]
    checkpoint = private_at(root, checkpoint_name)
    if sha256_file(checkpoint) != expected_checkpoint_sha:
        raise ValueError("The checkpoint does not match the locked model.")
    model_directory, runtime = asset_inventory(root, "cpu")
    if runtime["assets"] != inference["runtime"]["assets"]:
        raise ValueError("The local tokenizer or base model does not match the locked assets.")
    return run, config, checkpoint, model_directory, runtime, policy


def open_demo_predictor(root):
    """Open the accepted model and its saved confidence policy."""
    run, config, checkpoint, model_directory, _, policy = demo_inputs(root)
    tokenizer, model, device = load_distilbert(run, config, checkpoint, model_directory, "cpu")
    threshold = next(item["threshold"] for item in policy["thresholds"] if item["review_percent"] == 20)
    return DemoPredictor(tokenizer, model, device, policy["temperature"], threshold)


def extract_messages(raw):
    request = json.loads(raw.decode("utf-8"))
    if not isinstance(request, dict) or request.keys() != {"messages"}:
        raise ValueError("Send an object with a messages array.")
    messages = request["messages"]
    if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_MESSAGES:
        raise ValueError(f"Send between 1 and {MAX_MESSAGES} messages.")
    for message in messages:
        if not isinstance(message, str) or not message.strip() or len(message) > MAX_CHARACTERS:
            raise ValueError(f"Messages must be non-empty text of up to {MAX_CHARACTERS} characters.")
        try:
            message.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("Messages must use valid Unicode text.") from None
    return messages


class DemoServer(ThreadingHTTPServer):
    def __init__(self, port, predictor, scene, *, model_name=MODEL):
        self.predictor = predictor
        self.model_name = model_name
        self.scene = scene
        self.predict_lock = Lock()
        super().__init__(("127.0.0.1", port), DemoHandler)


class DemoHandler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, format, *args):
        # A malformed request can contain pasted message text in its target.
        pass

    def _send(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status, body):
        self._send(status, "application/json; charset=utf-8", json.dumps(body).encode("utf-8"))

    def _local_request(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self._json(HTTPStatus.FORBIDDEN, {"error": "Open the desk on its local URL."})
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{host}":
            self._json(HTTPStatus.FORBIDDEN, {"error": "Open the desk directly before classifying messages."})
            return False
        return True

    def do_GET(self):
        if not self._local_request():
            return
        if self.path == "/api/status":
            ready = self.server.predictor is not None
            body = {"ready": ready, "model": self.server.model_name, "labels": list(LABELS)}
            if not ready:
                body["error"] = MODEL_UNAVAILABLE
            self._json(HTTPStatus.OK, body)
            return
        if self.path == "/scene.jpg" and self.server.scene is not None:
            self._send(HTTPStatus.OK, "image/jpeg", self.server.scene)
            return
        asset = STATIC.get(self.path)
        if asset is not None:
            name, content_type = asset
            try:
                content = ASSET_DIRECTORY.joinpath(name).read_bytes()
            except FileNotFoundError:
                pass
            else:
                self._send(HTTPStatus.OK, content_type, content)
                return
        self._json(HTTPStatus.NOT_FOUND, {"error": "Page not found."})

    def do_POST(self):
        if not self._local_request():
            return
        if self.path != "/api/predict":
            self._json(HTTPStatus.NOT_FOUND, {"error": "Page not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._json(HTTPStatus.LENGTH_REQUIRED, {"error": "Send a fixed-length request."})
            return
        if not 0 < length <= MAX_REQUEST_BYTES:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Keep the message batch within the size limit."})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Send messages as JSON."})
            return
        try:
            messages = extract_messages(self.rfile.read(length))
        except (TimeoutError, UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Send a valid UTF-8 JSON message batch."})
            return
        except ValueError as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        if self.server.predictor is None:
            self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": MODEL_UNAVAILABLE})
            return
        with self.server.predict_lock:
            try:
                predictions = self.server.predictor.predict(messages)
            except (ValueError, RuntimeError, OSError, TypeError, IndexError):
                self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Classification failed. Try the batch again."})
                return
        self._json(HTTPStatus.OK, {"predictions": predictions})


def serve_demo(root, port, *, candidate=None, candidate_sha256=None, review_context=False):
    if review_context and candidate is None:
        raise ValueError("Context review requires a guarded candidate bundle.")
    model_name = MODEL
    if candidate is not None:
        from .context_evaluation import open_candidate

        predictor = open_candidate(root, candidate, candidate_sha256)
        if review_context:
            from dataclasses import replace
            from .guarded_demo import GuardedPredictor

            if not isinstance(predictor, GuardedPredictor):
                raise ValueError("Context review requires a guarded candidate bundle.")
            predictor = replace(predictor, context_review=True)
        model_name = getattr(predictor, "display_name", "DistilBERT · Context pilot")
    else:
        try:
            predictor = open_demo_predictor(root)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, ImportError, EOFError):
            predictor = None
    try:
        scene = private_at(Path(root).resolve(), "artifacts/demo/scene.jpg").read_bytes()
    except (OSError, ValueError):
        scene = None
    with DemoServer(port, predictor, scene, model_name=model_name) as server:
        print(f"Disaster Triage Desk is available at http://127.0.0.1:{server.server_port}", flush=True)
        if predictor is None:
            print(MODEL_UNAVAILABLE, flush=True)
        server.serve_forever()
