"""GestureFlow app server: serves the Sayandeep-trained MLP and the Frontend.

Run from anywhere:

    Backend\\.venv\\Scripts\\python.exe Backend\\gesture_api.py

then open http://127.0.0.1:8000 . The first start trains the paper's tanh MLP
(128-64-32) on the 7,800-sample Sayandeep training CSV and caches it under
``Backend/app_model/``; later starts load that cache. Pass ``--retrain`` to fit
it again.

The browser (MediaPipe Hands) sends the 21 landmarks and 21 world landmarks of
each detected hand. The 122 features are then built here with the *same*
functions the data collector uses, so training and live prediction cannot drift.

Endpoints
    GET  /api/health    model information and the hand pattern each letter was seen with
    POST /api/predict   {"session": "...", "hands": [{"side", "landmarks", "world"}]}
    POST /api/reset     {"session": "..."}   forget the finger-smoothing history
"""

import argparse
import json
import math
import mimetypes
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    # Keep the package name stable (Backend.model_train_test) for the pickled model.
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

# The server only needs collection_data's feature maths, never the camera. Stubbing
# OpenCV and MediaPipe here skips their very slow import (tens of seconds on a cold start).
from unittest import mock
for _name in ("cv2", "mediapipe"):
    sys.modules.setdefault(_name, mock.MagicMock())

from Backend import collection_data as cd
from Backend import model_train_test as mt
from Backend.merge_dataset import FEATURE_COLUMNS

FRONTEND_DIR = ROOT / "Frontend"
MODEL_DIR = Path(__file__).resolve().parent / "app_model"
MODEL_FILE = MODEL_DIR / "gestureflow_mlp.joblib"
TRAIN_USER = "Sayandeep(Train)"
EXPECTED_TRAIN_ROWS = 7800
PATTERN_NAMES = {1: "left", 2: "right", 3: "both"}
MAX_BODY_BYTES = 1_000_000
SESSION_TTL_SECONDS = 120

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/octet-stream", ".data")
mimetypes.add_type("application/octet-stream", ".binarypb")
mimetypes.add_type("application/octet-stream", ".tflite")


# --------------------------------------------------------------------------- model

def find_training_frame(explicit_csv=None):
    """Return (merged DataFrame, source description) for the 7,800-sample signer."""
    candidates = [Path(explicit_csv)] if explicit_csv else [
        ROOT / "Result" / "merged_dataset" / f"{TRAIN_USER}_merged.csv",
        ROOT / "Backend" / "merged_dataset" / f"{TRAIN_USER}_merged.csv",
    ]
    for path in candidates:
        if path.is_file():
            frame, _, _ = mt.load_merged_csv(path)
            return frame, str(path)
    if explicit_csv:
        raise FileNotFoundError(f"Training CSV not found: {explicit_csv}")

    # Fall back to the raw per-letter CSVs that ship with the data.
    folder = ROOT / "Resource" / TRAIN_USER / f"{TRAIN_USER}_Dataset"
    parts = []
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        path = folder / f"{letter}.csv"
        if path.is_file():
            part = pd.read_csv(path, encoding="utf-8-sig").loc[:, FEATURE_COLUMNS].copy()
            part[mt.LABEL_COLUMN] = letter
            parts.append(part)
    if not parts:
        raise FileNotFoundError(
            f"No training data found. Looked for {candidates[0]} and {folder}."
        )
    merged = pd.concat(parts, ignore_index=True)
    temp = MODEL_DIR / "_merged_fallback.csv"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(temp, index=False)
    frame, _, _ = mt.load_merged_csv(temp)
    temp.unlink()
    return frame, str(folder)


def train_model(explicit_csv=None):
    from sklearn.preprocessing import LabelEncoder
    from threadpoolctl import threadpool_limits

    started = time.time()
    frame, source = find_training_frame(explicit_csv)
    print(f"Training the MLP on {len(frame)} rows from {source} ...", flush=True)
    if len(frame) != EXPECTED_TRAIN_ROWS:
        print(f"  note: expected {EXPECTED_TRAIN_ROWS} rows, found {len(frame)}", flush=True)

    features = FEATURE_COLUMNS
    encoder = LabelEncoder()
    y = encoder.fit_transform(frame[mt.LABEL_COLUMN])
    patterns = mt.hand_patterns(frame[features])
    if (patterns == 0).any():
        raise ValueError("Training data contains a row with no hand landmarks.")
    support = np.zeros((4, len(encoder.classes_)), dtype=bool)
    support[patterns, y] = True

    with threadpool_limits(limits=1):
        estimator = mt.build_model(features).fit(frame[features], y)
    model = mt.GestureFlowModel(estimator, support)
    train_accuracy = float((estimator.predict(frame[features]) == y).mean())

    bundle = {
        "model": model,
        "letters": encoder.classes_.tolist(),
        "rows": int(len(frame)),
        "source": source,
        "params": dict(mt.MODEL_PARAMS),
        "iterations": int(estimator.named_steps["classifier"].n_iter_),
        "train_accuracy": train_accuracy,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_FILE)
    print(f"Done in {time.time() - started:.0f}s. Saved {MODEL_FILE}", flush=True)
    return bundle


def load_bundle(retrain=False, explicit_csv=None):
    if MODEL_FILE.is_file() and not retrain:
        print(f"Loading cached model {MODEL_FILE}", flush=True)
        return joblib.load(MODEL_FILE)  # only ever load files this app wrote
    return train_model(explicit_csv)


# ------------------------------------------------------------------- landmarks -> row

class _Point:
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class _Hand:
    """Looks like a MediaPipe hand (``.landmark[i].x/.y/.z``) to the collector code."""

    def __init__(self, points):
        self.landmark = [_Point(*p) for p in points]


def _clean_points(raw, name):
    if not isinstance(raw, list) or len(raw) != 21:
        raise ValueError(f"{name} must hold 21 landmarks")
    points = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError(f"every {name} landmark needs [x, y, z]")
        x, y, z = (float(v) for v in item)
        if not all(math.isfinite(v) for v in (x, y, z)):
            raise ValueError(f"{name} contains a non-finite value")
        points.append((x, y, z))
    return points


def parse_hands(payload):
    """Return {side: (hand, world)} from the request, like the collector's ``detected``."""
    raw_hands = payload.get("hands")
    if not isinstance(raw_hands, list) or len(raw_hands) > 2:
        raise ValueError("'hands' must be a list of at most two hands")
    detected = {}
    for item in raw_hands:
        side = item.get("side") if isinstance(item, dict) else None
        if side not in ("Left", "Right"):
            raise ValueError("each hand needs side 'Left' or 'Right'")
        detected[side] = (
            _Hand(_clean_points(item.get("landmarks"), "landmarks")),
            _Hand(_clean_points(item.get("world"), "world")),
        )
    return detected


def build_row(detected, states):
    """Same row layout as Backend/collection_data.py (122 ordered features)."""
    row = [0] * len(cd.COLUMN_INDEX)
    for side, (hand, _world) in detected.items():
        finger_status, position = states[side]
        cd.add_hand_to_row(row, side, hand, finger_status, position)
    cd.add_wrist_distance(row, detected)
    cd.add_cross_hand_finger_distances(row, detected)
    return row


# ------------------------------------------------------------------ fast inference

class FastModel:
    """The trained pipeline re-expressed in plain numpy (about 100x faster per frame).

    It reads the fitted imputer, scaler, one-hot encoder and MLP weights out of the
    saved model, so it gives the same probabilities as ``GestureFlowModel`` without
    building a DataFrame for every camera frame. Nothing here is trained or saved.
    """

    def __init__(self, model):
        pipe = model.estimator
        pre = pipe.named_steps["preprocessor"]
        mlp = pipe.named_steps["classifier"]
        (_, num_pipe, num_cols), (_, cat_pipe, cat_cols) = pre.transformers_[:2]
        index = {name: i for i, name in enumerate(FEATURE_COLUMNS)}
        self.num_idx = [index[c] for c in num_cols]
        self.cat_idx = [index[c] for c in cat_cols]
        self.median = num_pipe.named_steps["imputer"].statistics_.astype(float)
        self.mean = num_pipe.named_steps["scaler"].mean_
        self.scale = num_pipe.named_steps["scaler"].scale_
        self.n_num = len(num_cols)
        encoder = cat_pipe.named_steps["onehot"]
        self.cat_maps, offset = [], self.n_num
        for categories in encoder.categories_:
            self.cat_maps.append({str(c): offset + i for i, c in enumerate(categories)})
            offset += len(categories)
        self.width = offset
        self.weights = [w.astype(np.float64) for w in mlp.coefs_]
        self.biases = [b.astype(np.float64) for b in mlp.intercepts_]
        self.hand_support = model.hand_support
        left, right = ([index[c] for c in cols] for cols in mt.HAND_COORDS)
        self.left_idx, self.right_idx = left, right

    def pattern(self, row):
        left = any(row[i] != 0 for i in self.left_idx)
        right = any(row[i] != 0 for i in self.right_idx)
        return int(left) + 2 * int(right)

    def proba(self, row):
        x = np.zeros(self.width)
        num = np.array([row[i] for i in self.num_idx], dtype=float)
        num = np.where(np.isnan(num), self.median, num)
        x[: self.n_num] = (num - self.mean) / self.scale
        for i, lookup in zip(self.cat_idx, self.cat_maps):
            slot = lookup.get(mt.category_text(row[i]))
            if slot is not None:
                x[slot] = 1.0
        a = x
        last = len(self.weights) - 1
        for k, (w, b) in enumerate(zip(self.weights, self.biases)):
            a = a @ w + b
            if k < last:
                a = np.tanh(a)
        a = np.exp(a - a.max())
        return a / a.sum()

# --------------------------------------------------------------------- the predictor

class Predictor:
    def __init__(self, bundle):
        self.bundle = bundle
        self.model = bundle["model"]
        self.letters = bundle["letters"]
        self.fast = FastModel(self.model)
        self._sessions = {}
        self._lock = threading.Lock()
        self._predict_lock = threading.Lock()

    # finger smoothing: one pair of trackers per browser session (majority of last 5)
    def _trackers(self, session):
        now = time.time()
        with self._lock:
            for key in [k for k, v in self._sessions.items() if now - v["seen"] > SESSION_TTL_SECONDS]:
                del self._sessions[key]
            entry = self._sessions.setdefault(
                session, {"trackers": {s: cd.FingerTracker() for s in ("Left", "Right")}, "seen": now}
            )
            entry["seen"] = now
            return entry["trackers"]

    def reset(self, session):
        with self._lock:
            self._sessions.pop(session, None)

    def hand_rules(self):
        support = self.model.hand_support
        rules = {}
        for index, letter in enumerate(self.letters):
            rules[letter] = [PATTERN_NAMES[p] for p in (1, 2, 3) if support[p, index]]
        return rules

    def health(self):
        b = self.bundle
        return {
            "status": "ready",
            "trained_on": TRAIN_USER.replace("(Train)", ""),
            "rows": b["rows"],
            "letters": self.letters,
            "hands_for_letter": self.hand_rules(),
            "model": {
                "type": "MLPClassifier",
                "hidden_layers": list(b["params"]["hidden_layer_sizes"]),
                "activation": b["params"]["activation"],
                "iterations": b["iterations"],
                "trained_at": b["trained_at"],
            },
        }

    def predict(self, payload):
        session = str(payload.get("session") or "default")[:64]
        detected = parse_hands(payload)
        trackers = self._trackers(session)

        states = {}
        for side, (_hand, world) in detected.items():
            states[side] = trackers[side].update(world)
        for side in trackers:
            if side not in detected:
                trackers[side].reset()

        if not detected:
            return {"status": "no_hand"}
        if any(state[0] is None for state in states.values()):
            return {"status": "not_ready", "hands": sorted(detected)}

        row = build_row(detected, states)
        pattern = self.fast.pattern(row)
        proba = self.fast.proba(row)
        order = np.argsort(proba)[::-1]
        winner = int(order[0])
        accepted = bool(self.model.hand_support[pattern, winner])

        letter = self.letters[winner]
        result = {
            "status": "ok",
            "letter": letter,
            "confidence": round(float(proba[winner]), 4),
            "percent": round(float(proba[winner]) * 100, 1),
            "accepted": accepted,
            "pattern": PATTERN_NAMES[pattern],
            "hands": sorted(detected),
            "top": [
                {"letter": self.letters[int(i)], "p": round(float(proba[i]), 4)}
                for i in order[:3]
            ],
            "fingers": {
                side: {name: int(states[side][0][name]) for name in cd.FINGER_NAMES}
                for side in detected
            },
        }
        if not accepted:
            # The top letter was never seen with this hand pattern in training; the
            # model counts that as an error, so report it instead of guessing.
            result["expected_hands"] = self.hand_rules()[letter]
            for index in order:
                if self.model.hand_support[pattern, int(index)]:
                    result["suggestion"] = {
                        "letter": self.letters[int(index)],
                        "p": round(float(proba[index]), 4),
                    }
                    break
        return result


# ------------------------------------------------------------------------------ HTTP

def make_handler(predictor):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GestureFlow/1.0"
        protocol_version = "HTTP/1.1"   # keep the connection open between frames

        def log_message(self, fmt, *args):  # keep the console quiet
            pass

        def _send(self, status, body, content_type, extra=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, data):
            self._send(status, json.dumps(data).encode("utf-8"), "application/json",
                       {"Cache-Control": "no-store"})

        def do_OPTIONS(self):
            self._send(HTTPStatus.NO_CONTENT, b"", "text/plain")

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == "/api/health":
                return self._json(HTTPStatus.OK, predictor.health())
            if path.startswith("/api/"):
                return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
            self._static(path)

        def _static(self, path):
            relative = "index.html" if path in ("", "/") else path.lstrip("/")
            target = (FRONTEND_DIR / relative).resolve()
            if FRONTEND_DIR.resolve() not in target.parents or not target.is_file():
                return self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")
            content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if content_type.startswith("text/") or content_type == "application/json":
                content_type += "; charset=utf-8"
            cache = "no-cache" if target.suffix in (".html", ".css", ".js") and "vendor" not in target.parts \
                else "public, max-age=86400"
            self._send(HTTPStatus.OK, target.read_bytes(), content_type, {"Cache-Control": cache})

        def do_POST(self):
            path = urlparse(self.path).path
            if path not in ("/api/predict", "/api/reset"):
                return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_BODY_BYTES:
                    raise ValueError("request body missing or too large")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("request body must be a JSON object")
                if path == "/api/reset":
                    predictor.reset(str(payload.get("session") or "default")[:64])
                    return self._json(HTTPStatus.OK, {"status": "reset"})
                return self._json(HTTPStatus.OK, predictor.predict(payload))
            except (ValueError, TypeError, AttributeError, json.JSONDecodeError) as exc:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # never let one frame crash the server
                return self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="interface to listen on (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--retrain", action="store_true", help="fit the model again instead of loading the cache")
    parser.add_argument("--train-csv", help="merged training CSV (default: the Sayandeep(Train) merged CSV)")
    args = parser.parse_args(argv)

    predictor = Predictor(load_bundle(args.retrain, args.train_csv))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(predictor))
    print(f"\nGestureFlow is running:  http://{args.host}:{args.port}   (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
