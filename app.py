"""
EMOLYSE — Emotion Detection (Python)
=====================================
Python equivalent of the EMOLYSE browser app.

Pipeline (mirrors the JS version):
  1. Load image (file path, URL, or webcam capture)
  2. Detect all faces — OpenCV DNN (SSD MobileNet) or Haar cascade fallback
  3. Per face: run DeepFace FER2013 expression classifier (7 classes)
  4. Draw colour-coded bounding boxes + labels on the image
  5. Print a per-face results table + short analytical insight
  6. Optionally save the annotated image

Dependencies:
    pip install deepface opencv-python-headless numpy pillow
    (use opencv-python instead of opencv-python-headless if you need cv2.imshow)

Quick start:
    python emolyse.py --image path/to/photo.jpg
    python emolyse.py --image path/to/photo.jpg --save result.jpg
    python emolyse.py --webcam                   # capture one frame from webcam
    python emolyse.py --webcam --live            # real-time loop (press Q to quit)
"""

from __future__ import annotations

import argparse
import base64
import sys
import time
from pathlib import Path

try:
    import cv2
    import numpy as np
    from deepface import DeepFace
except ImportError:
    cv2 = None
    np = None
    DeepFace = None

try:
    from flask import Flask, jsonify, request, send_from_directory
except ImportError:
    Flask = None
    jsonify = None
    request = None
    send_from_directory = None

BASE_DIR = Path(__file__).resolve().parent


def ensure_ml_deps() -> None:
    if cv2 is None or np is None or DeepFace is None:
        raise RuntimeError(
            "Missing ML dependencies. Install with: "
            "pip install deepface opencv-python-headless numpy pillow"
        )

# ── Emotion metadata (mirrors EMOTION_META in the JS) ──────────────────────
EMOTION_META = {
    "happy":     {"label": "Happy",     "emoji": "😊", "color": (76, 168, 201)},   # gold (BGR)
    "sad":       {"label": "Sad",       "emoji": "😢", "color": (237, 149, 100)},   # blue
    "angry":     {"label": "Angry",     "emoji": "😠", "color": (20, 20, 220)},    # red
    "fearful":   {"label": "Fearful",   "emoji": "😨", "color": (190, 43, 138)},   # purple
    "disgusted": {"label": "Disgusted", "emoji": "🤢", "color": (34, 139, 34)},    # green
    "surprised": {"label": "Surprised", "emoji": "😲", "color": (0, 140, 255)},   # orange
    "neutral":   {"label": "Neutral",   "emoji": "😐", "color": (136, 136, 136)},  # grey
    "fear":      {"label": "Fearful",   "emoji": "😨", "color": (190, 43, 138)},   # alias
    "disgust":   {"label": "Disgusted", "emoji": "🤢", "color": (34, 139, 34)},    # alias
}

# Colour palette for multiple faces (BGR) — mirrors FACE_COLORS in JS
FACE_COLORS = [
    (76, 168, 201),   # gold
    (237, 149, 100),  # cornflower blue
    (20, 20, 220),    # crimson
    (34, 139, 34),    # forest green
    (190, 43, 138),   # blue-violet
    (0, 140, 255),    # dark orange
    (170, 178, 32),   # teal
    (147, 105, 255),  # hot pink
]


# ── Insight builder (mirrors buildShortInsight in JS) ──────────────────────
INSIGHT_MAP = {
    "happy":     "Zygomaticus major activation typical of genuine (Duchenne) smiling.",
    "sad":       "Corrugator supercilii raise and depressor anguli oris (lip-corner depression) are the primary cues.",
    "angry":     "Brow lowering and orbicularis oris compression are the dominant discriminating features.",
    "fearful":   "Inner brow raise and widened palpebral fissures drive this classification.",
    "fear":      "Inner brow raise and widened palpebral fissures drive this classification.",
    "disgusted": "Nasal wrinkling and upper-lip retraction are the primary cues.",
    "disgust":   "Nasal wrinkling and upper-lip retraction are the primary cues.",
    "surprised": "Raised outer brows, widened eyes and dropped jaw are the canonical action-unit markers.",
    "neutral":   "Minimal activation across all emotion-specific landmark groups.",
}

def build_insight(sorted_emotions: list[dict]) -> str:
    top    = sorted_emotions[0]
    second = sorted_emotions[1] if len(sorted_emotions) > 1 else None

    key       = top["key"]
    prob      = top["prob"]
    certainty = "strong" if prob > 0.70 else "moderate" if prob > 0.40 else "subtle"
    label     = EMOTION_META.get(key, {}).get("label", key.capitalize())

    base = f"{certainty.capitalize()} {label.lower()} detected — " + INSIGHT_MAP.get(
        key, f"{label} classified by the FER2013 expression network."
    )

    if second and second["prob"] > 0.10:
        sec_label = EMOTION_META.get(second["key"], {}).get("label", second["key"].capitalize())
        base += f" Secondary signal: {sec_label.lower()} ({second['prob']*100:.0f}%)."

    return base


# ── Core detection ──────────────────────────────────────────────────────────
def detect_emotions(img_bgr: np.ndarray) -> list[dict]:
    """
    Run DeepFace on *img_bgr* and return a list of per-face result dicts:
        {
          "region":      {"x", "y", "w", "h"},
          "face_conf":   float (0–1),  # detection confidence when available
          "emotions":    [{"key", "prob", "label", "emoji", "color"}, ...],  # sorted desc
          "dominant":    str,
        }
    Returns [] when no faces are found.
    """
    ensure_ml_deps()
    try:
        results = DeepFace.analyze(
            img_bgr,
            actions=["emotion"],
            enforce_detection=True,
            detector_backend="opencv",   # fast; swap to "retinaface" for accuracy
            silent=True,
        )
    except Exception:
        # Fallback: skip face enforcement (catches edge cases)
        try:
            results = DeepFace.analyze(
                img_bgr,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="skip",
                silent=True,
            )
        except Exception as e:
            print(f"[EMOLYSE] Detection failed: {e}")
            return []

    if not isinstance(results, list):
        results = [results]

    faces = []
    for r in results:
        raw_emotions = r.get("emotion", {})            # {"happy": 87.3, "sad": 2.1, …}
        region       = r.get("region", {"x": 0, "y": 0, "w": img_bgr.shape[1], "h": img_bgr.shape[0]})
        face_conf    = r.get("face_confidence", 1.0)

        # Normalise keys (DeepFace sometimes returns "fear"/"disgust" instead of "fearful"/"disgusted")
        sorted_em = sorted(
            [
                {
                    "key":   k,
                    "prob":  v / 100.0,        # DeepFace gives percentages
                    "label": EMOTION_META.get(k, {}).get("label", k.capitalize()),
                    "emoji": EMOTION_META.get(k, {}).get("emoji", "🔮"),
                    "color": EMOTION_META.get(k, {}).get("color", (200, 200, 200)),
                }
                for k, v in raw_emotions.items()
            ],
            key=lambda x: x["prob"],
            reverse=True,
        )

        faces.append({
            "region":    region,
            "face_conf": face_conf,
            "emotions":  sorted_em,
            "dominant":  sorted_em[0]["key"] if sorted_em else "neutral",
        })

    # Sort left-to-right (mirrors JS: detections.sort by box.x)
    faces.sort(key=lambda f: f["region"].get("x", 0))
    return faces


# ── Annotate image ──────────────────────────────────────────────────────────
def annotate_image(img_bgr: np.ndarray, faces: list[dict]) -> np.ndarray:
    """Draw colour-coded bounding boxes + label badges on a copy of *img_bgr*."""
    ensure_ml_deps()
    out   = img_bgr.copy()
    h, w  = out.shape[:2]
    lw    = max(2, int(w * 0.003))          # line width scales with image size
    cs    = max(14, int(w * 0.022))         # corner accent size
    fs    = max(0.4, w * 0.0008)           # font scale

    for idx, face in enumerate(faces):
        color  = FACE_COLORS[idx % len(FACE_COLORS)]
        reg    = face["region"]
        x, y   = int(reg["x"]), int(reg["y"])
        bw, bh = int(reg["w"]), int(reg["h"])

        # Bounding box
        cv2.rectangle(out, (x, y), (x + bw, y + bh), color, lw)

        # Corner accents (heavier lines at each corner, mirrors JS)
        accent_lw = max(lw + 2, int(lw * 1.4))
        for (cx, cy, dx, dy) in [(x, y, 1, 1), (x+bw, y, -1, 1), (x, y+bh, 1, -1), (x+bw, y+bh, -1, -1)]:
            cv2.line(out, (cx, cy), (cx + dx * cs, cy), color, accent_lw)
            cv2.line(out, (cx, cy), (cx, cy + dy * cs), color, accent_lw)

        # Label badge
        top       = face["emotions"][0]
        conf_str  = f"{top['prob']*100:.1f}%"
        label_str = f"FACE {idx+1}  {top['label'].upper()}  {conf_str}"

        (tw, th), baseline = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        badge_y = max(0, y - th - baseline - 8)
        cv2.rectangle(out, (x, badge_y), (x + tw + 12, badge_y + th + baseline + 8), color, -1)
        cv2.putText(out, label_str, (x + 6, badge_y + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (10, 10, 10), 1, cv2.LINE_AA)

    return out


# ── Pretty console output ───────────────────────────────────────────────────
BAR_WIDTH = 30

def print_results(faces: list[dict]) -> None:
    sep = "─" * 62
    print(f"\n{'═'*62}")
    print(f"  EMOLYSE  ·  {len(faces)} face{'s' if len(faces)!=1 else ''} detected")
    print(f"{'═'*62}")

    for idx, face in enumerate(faces):
        color_name = ["Gold","Blue","Red","Green","Purple","Orange","Teal","Pink"][idx % 8]
        print(f"\n  [{color_name}] FACE {idx+1}  ·  detection confidence: {face['face_conf']*100:.0f}%")
        print(f"  {sep}")

        for e in face["emotions"]:
            bar_filled = int(e["prob"] * BAR_WIDTH)
            bar        = "█" * bar_filled + "░" * (BAR_WIDTH - bar_filled)
            pct        = f"{e['prob']*100:5.1f}%"
            print(f"  {e['emoji']}  {e['label']:<12}  {bar}  {pct}")

        top     = face["emotions"][0]
        insight = build_insight(face["emotions"])
        print(f"\n  ✦ Insight")
        # Word-wrap at ~58 chars
        words, line = insight.split(), ""
        for word in words:
            if len(line) + len(word) + 1 > 58:
                print(f"    {line}")
                line = word
            else:
                line = (line + " " + word).strip()
        if line:
            print(f"    {line}")

    print(f"\n{'═'*62}\n")


# ── Webcam helpers ──────────────────────────────────────────────────────────
def capture_from_webcam(device: int = 0) -> np.ndarray | None:
    """Grab a single frame from the webcam."""
    ensure_ml_deps()
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        print("[EMOLYSE] Could not open webcam.")
        return None
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def live_webcam_loop(device: int = 0, save_dir: str | None = None) -> None:
    """
    Real-time emotion detection loop.
    Press 'Q' to quit, 'S' to save the current annotated frame.
    """
    ensure_ml_deps()
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        print("[EMOLYSE] Could not open webcam.")
        return

    print("[EMOLYSE] Live mode — press Q to quit, S to save frame.")
    frame_count = 0
    annotated   = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        # Run inference every 10 frames for performance
        if frame_count % 10 == 1:
            faces = detect_emotions(frame)
            if faces:
                annotated = annotate_image(frame, faces)
                print_results(faces)
            else:
                annotated = frame.copy()
                cv2.putText(annotated, "No face detected", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2)
        else:
            annotated = frame if annotated is None else annotated

        cv2.imshow("EMOLYSE — Live", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s") and annotated is not None:
            ts   = int(time.time())
            path = Path(save_dir or ".") / f"emolyse_live_{ts}.jpg"
            cv2.imwrite(str(path), annotated)
            print(f"[EMOLYSE] Frame saved → {path}")

    cap.release()
    cv2.destroyAllWindows()


def color_to_hex(color: tuple[int, int, int]) -> str:
    """Convert OpenCV BGR tuples to CSS hex strings for the web API."""
    b, g, r = color
    return f"#{r:02X}{g:02X}{b:02X}"


def canonical_emotion_key(key: str) -> str:
    return {"fear": "fearful", "disgust": "disgusted"}.get(key, key)


def face_to_api(face: dict, idx: int) -> dict:
    emotions = [
        {
            "key": canonical_emotion_key(e["key"]),
            "prob": float(e["prob"]),
            "label": EMOTION_META.get(canonical_emotion_key(e["key"]), {}).get("label", e["label"]),
            "emoji": EMOTION_META.get(canonical_emotion_key(e["key"]), {}).get("emoji", e["emoji"]),
            "color": color_to_hex(e["color"]),
        }
        for e in face["emotions"]
    ]
    return {
        "index": idx + 1,
        "region": {
            "x": int(face["region"].get("x", 0)),
            "y": int(face["region"].get("y", 0)),
            "w": int(face["region"].get("w", 0)),
            "h": int(face["region"].get("h", 0)),
        },
        "face_conf": float(face.get("face_conf", 1.0)),
        "dominant": canonical_emotion_key(face["dominant"]),
        "emotions": emotions,
        "insight": build_insight(emotions) if emotions else "",
    }


def data_url_to_bgr(data_url: str) -> np.ndarray:
    ensure_ml_deps()
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    try:
        raw = base64.b64decode(data_url, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image payload.") from exc
    img_arr = np.frombuffer(raw, dtype=np.uint8)
    img_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode image payload.")
    return img_bgr


def encode_image(img_bgr: np.ndarray) -> str:
    ensure_ml_deps()
    ok, buf = cv2.imencode(".jpg", img_bgr)
    if not ok:
        raise ValueError("Could not encode annotated image.")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


def create_app() -> "Flask":
    if Flask is None:
        raise RuntimeError("Missing Flask. Install with: pip install flask")

    app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")

    @app.get("/")
    def index():
        return send_from_directory(BASE_DIR, "main.html")

    @app.get("/api/health")
    def health():
        return jsonify({
            "ok": True,
            "ml_ready": cv2 is not None and np is not None and DeepFace is not None,
            "dependencies": {
                "flask": True,
                "opencv": cv2 is not None,
                "numpy": np is not None,
                "deepface": DeepFace is not None,
            },
        })

    @app.post("/api/analyze")
    def analyze_api():
        try:
            payload = request.get_json(silent=True) or {}
            image = payload.get("image")
            if not image:
                return jsonify({"ok": False, "error": "Missing image data URL."}), 400

            img_bgr = data_url_to_bgr(image)
            faces = detect_emotions(img_bgr)
            annotated = annotate_image(img_bgr, faces) if faces else img_bgr

            return jsonify({
                "ok": True,
                "face_count": len(faces),
                "faces": [face_to_api(face, idx) for idx, face in enumerate(faces)],
                "annotated_image": encode_image(annotated),
            })
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 503
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": f"Analysis failed: {exc}"}), 500

    return app


# ── Main ────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="EMOLYSE — facial emotion detection (Python port of the browser app)"
    )
    parser.add_argument("--serve", action="store_true", help="Start the Flask web/API server")
    parser.add_argument("--host", default="127.0.0.1", help="Flask host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Flask port (default: 5000)")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")

    src = parser.add_mutually_exclusive_group(required=False)
    src.add_argument("--image",  metavar="PATH", help="Path to an image file")
    src.add_argument("--webcam", action="store_true", help="Capture a single frame from webcam")

    parser.add_argument("--live",   action="store_true", help="Real-time webcam loop (use with --webcam)")
    parser.add_argument("--save",   metavar="PATH",      help="Save annotated image to this path")
    parser.add_argument("--device", type=int, default=0, help="Webcam device index (default: 0)")
    args = parser.parse_args()

    if args.serve:
        create_app().run(host=args.host, port=args.port, debug=args.debug)
        return

    if not args.image and not args.webcam:
        parser.error("one of --serve, --image, or --webcam is required")

    ensure_ml_deps()

    # ── Live webcam loop ──
    if args.webcam and args.live:
        live_webcam_loop(device=args.device, save_dir=str(Path(args.save).parent) if args.save else None)
        return

    # ── Single image / single webcam frame ──
    if args.image:
        img_path = Path(args.image)
        if not img_path.exists():
            print(f"[EMOLYSE] File not found: {img_path}")
            sys.exit(1)
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"[EMOLYSE] Could not read image: {img_path}")
            sys.exit(1)
    else:
        print("[EMOLYSE] Capturing from webcam…")
        img_bgr = capture_from_webcam(args.device)
        if img_bgr is None:
            sys.exit(1)

    print("[EMOLYSE] Running emotion detection…")
    faces = detect_emotions(img_bgr)

    if not faces:
        print("[EMOLYSE] No faces found — try a clearer photo or a different angle.")
        sys.exit(0)

    # Print results table
    print_results(faces)

    # Annotate and show / save
    annotated = annotate_image(img_bgr, faces)

    if args.save:
        out_path = Path(args.save)
        cv2.imwrite(str(out_path), annotated)
        print(f"[EMOLYSE] Annotated image saved → {out_path}")
    else:
        # Try to display; headless environments will skip
        try:
            cv2.imshow("EMOLYSE — Result", annotated)
            print("[EMOLYSE] Press any key to close the preview window.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("[EMOLYSE] Display unavailable — use --save to export the annotated image.")


if __name__ == "__main__":
    main()