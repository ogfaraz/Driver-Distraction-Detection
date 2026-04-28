"""
Driver Distraction Detection — PC Compatible
=============================================
Classifies driver behaviour in real time from a webcam feed using a
TensorFlow Lite model.  Works on any machine with a webcam and Python 3.7+.

Usage:
    python detect.py
    python detect.py --camera 1 --resolution 640x480 --threshold 0.6
    python detect.py --model trained_models/model_mobinetv2_optimsize.tflite

Press Q to quit.
"""

import os
import sys
import time
import argparse
import importlib.util
from threading import Thread

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLASSES = [
    "safe driving",
    "texting - right",
    "talking on the phone - right",
    "texting - left",
    "talking on the phone - left",
    "operating the radio",
    "drinking",
    "reaching behind",
    "hair and makeup",
    "talking to passenger",
]

# Indices considered distracted (everything except index 0 = safe driving)
DISTRACTED_INDICES = set(range(1, len(CLASSES)))

INPUT_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
INPUT_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Threaded video stream
# ---------------------------------------------------------------------------

class VideoStream:
    """Reads frames from a webcam in a background thread to maximise FPS."""

    def __init__(self, src: int = 0, resolution: tuple = (640, 480), framerate: int = 30):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  resolution[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        self.cap.set(cv2.CAP_PROP_FPS, framerate)

        if not self.cap.isOpened():
            sys.exit(f"[ERROR] Cannot open camera index {src}. "
                     "Try a different --camera value.")

        self.grabbed, self.frame = self.cap.read()
        self.stopped = False

    def start(self) -> "VideoStream":
        Thread(target=self._update, daemon=True).start()
        return self

    def _update(self):
        while not self.stopped:
            self.grabbed, self.frame = self.cap.read()

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.cap.release()


# ---------------------------------------------------------------------------
# TFLite interpreter loader
# ---------------------------------------------------------------------------

def load_interpreter(model_path: str):
    """Load a TFLite model.  Uses tflite-runtime if available, else TensorFlow."""
    if not os.path.isfile(model_path):
        sys.exit(f"[ERROR] Model file not found: {model_path}")

    pkg = importlib.util.find_spec("tflite_runtime")
    if pkg:
        from tflite_runtime.interpreter import Interpreter
    else:
        try:
            from tensorflow.lite.python.interpreter import Interpreter
        except ImportError:
            sys.exit(
                "[ERROR] Neither tflite-runtime nor tensorflow is installed.\n"
                "Install one:  pip install tflite-runtime   OR   pip install tensorflow"
            )

    interp = Interpreter(model_path=model_path)
    interp.allocate_tensors()
    return interp


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    base           = os.path.dirname(os.path.abspath(__file__))
    default_models = os.path.join(base, "trained_models")

    parser = argparse.ArgumentParser(
        description="Driver Distraction Detection — real-time webcam inference"
    )
    parser.add_argument(
        "--model",
        default=os.path.join(default_models, "model_mobinetv2_optimsize.tflite"),
        help="Path to the .tflite model file (default: trained_models/model_mobinetv2_optimsize.tflite)",
    )
    parser.add_argument(
        "--labels",
        default=os.path.join(default_models, "labels.txt"),
        help="Path to the labels text file (default: trained_models/labels.txt)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Minimum confidence to display a prediction (default: 0.5)",
    )
    parser.add_argument(
        "--resolution",
        default="1280x720",
        help="Camera resolution as WxH (default: 1280x720)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Overlay helpers
# ---------------------------------------------------------------------------

def draw_overlay(frame: np.ndarray, label: str, conf: float,
                 distracted: bool, fps: float, im_w: int, im_h: int):
    """Draw status bar, prediction text, and FPS on the frame (in-place)."""
    color      = (0, 0, 220) if distracted else (0, 200, 0)
    status_str = "DISTRACTED" if distracted else "SAFE"
    text       = f"{status_str}: {label}  ({conf * 100:.1f}%)"

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (im_w, 65), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, text, (12, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (12, im_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # Parse resolution
    try:
        im_w, im_h = (int(v) for v in args.resolution.lower().split("x"))
    except ValueError:
        sys.exit("[ERROR] --resolution must be in WxH format, e.g. 1280x720")

    # Load label map
    if not os.path.isfile(args.labels):
        sys.exit(f"[ERROR] Labels file not found: {args.labels}")
    with open(args.labels, "r") as fh:
        labels = [line.strip() for line in fh if line.strip()]
    if labels and labels[0] == "???":
        labels.pop(0)

    # Load TFLite model
    interpreter    = load_interpreter(args.model)
    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    model_h        = input_details[0]["shape"][1]
    model_w        = input_details[0]["shape"][2]
    is_float       = input_details[0]["dtype"] == np.float32

    # Start camera stream
    vs  = VideoStream(src=args.camera, resolution=(im_w, im_h)).start()
    time.sleep(1)

    freq = cv2.getTickFrequency()
    fps  = 0.0

    print(f"[INFO] Model : {os.path.basename(args.model)}")
    print(f"[INFO] Camera: index {args.camera}  |  Resolution: {im_w}x{im_h}")
    print("[INFO] Running — press Q to quit.")

    while True:
        t1    = cv2.getTickCount()
        frame = vs.read()

        if frame is None:
            continue

        # ── Pre-process ──────────────────────────────────────────────────
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (model_w, model_h))
        data    = np.expand_dims(resized, axis=0)

        if is_float:
            data = (data.astype(np.float32) / 255.0 - INPUT_MEAN) / INPUT_STD

        # ── Inference ────────────────────────────────────────────────────
        interpreter.set_tensor(input_details[0]["index"], data)
        interpreter.invoke()
        scores = interpreter.get_tensor(output_details[0]["index"])[0]

        pred  = int(np.argmax(scores))
        conf  = float(scores[pred])
        label = labels[pred] if pred < len(labels) else f"class_{pred}"

        distracted = pred in DISTRACTED_INDICES

        # ── Draw ─────────────────────────────────────────────────────────
        draw_overlay(frame, label, conf, distracted, fps, im_w, im_h)
        cv2.imshow("Driver Distraction Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        fps = freq / (cv2.getTickCount() - t1)

    vs.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
