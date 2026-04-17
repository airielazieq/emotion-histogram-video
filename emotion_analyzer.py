#!/usr/bin/env python3
"""
Video Emotion Analysis System
- Extracts frames at 2 fps from input video
- Detects faces with any Ultralytics YOLO face model (YOLOv8 / v9 / v10 / v11 / v12)
- Classifies emotions with the FER+ ONNX model (no TensorFlow required)
- Maps binary emotion flags per frame into a pandas DataFrame / CSV
- Plots a histogram of overall emotion counts
"""

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer
from ultralytics import YOLO
from pathlib import Path
import argparse
import warnings
import sys

warnings.filterwarnings("ignore")

# ── Constants ─────────────────────────────────────────────────────────────────
FPS_TARGET = 2
EMOTIONS   = ["angry", "fear", "happy", "neutral", "sad"]

EMOTION_COLORS = {
    "angry":   "#E74C3C",
    "fear":    "#9B59B6",
    "happy":   "#F1C40F",
    "neutral": "#3498DB",
    "sad":     "#1ABC9C",
}

# HSEmotion outputs 8 classes — map to our 5
# Uses EfficientNet-B2 trained on AffectNet (450k images, balanced)
# which properly discriminates fear from surprise unlike FER+
HSEMOTION_MAP = {
    "Anger":    "angry",
    "Contempt": "angry",
    "Disgust":  "angry",
    "Fear":     "fear",
    "Happiness":"happy",
    "Neutral":  "neutral",
    "Sadness":  "sad",
    "Surprise": "neutral",
}


# ── HSEmotion ONNX classifier ─────────────────────────────────────────────────

def load_emotion_model() -> HSEmotionRecognizer:
    """
    Load EfficientNet-B2 emotion model via hsemotion-onnx.
    Model weights are downloaded automatically on first use (~25 MB).
    Trained on AffectNet — significantly better fear/surprise separation
    than FER+ which had only ~4% fear samples and near-zero fear recall.
    """
    print("[model] Loading HSEmotion EfficientNet-B2 (AffectNet) ...")
    recognizer = HSEmotionRecognizer(model_name="enet_b2_8")
    print("[model] Emotion model loaded.")
    return recognizer


def classify_emotion(recognizer: HSEmotionRecognizer, face_bgr: np.ndarray) -> str:
    """Classify emotion from a BGR face crop. Returns one of the 5 EMOTIONS."""
    # HSEmotionRecognizer expects an RGB image
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    emotion, _ = recognizer.predict_emotions(face_rgb, logits=False)
    return HSEMOTION_MAP.get(emotion, "neutral")


# ── Face detection ────────────────────────────────────────────────────────────

def load_face_model(weights_path: str) -> YOLO:
    print(f"[model] Loading Ultralytics YOLO face model: {weights_path}")
    model = YOLO(weights_path)
    print(f"[model] Loaded OK")
    return model


def detect_faces(model: YOLO, frame_bgr: np.ndarray,
                 conf_thresh: float = 0.40,
                 iou_thresh:  float = 0.45) -> list:
    """
    Run Ultralytics YOLO inference on a BGR frame.
    Returns list of (x1, y1, x2, y2) bounding boxes in original image coords.
    """
    h, w    = frame_bgr.shape[:2]
    results = model(frame_bgr, conf=conf_thresh, iou=iou_thresh,
                    imgsz=640, verbose=False)
    boxes = []
    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            continue
        for box in r.boxes.xyxy.cpu().numpy():
            x1 = max(0, int(box[0]))
            y1 = max(0, int(box[1]))
            x2 = min(w, int(box[2]))
            y2 = min(h, int(box[3]))
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
    return boxes


# ── Frame extraction ──────────────────────────────────────────────────────────

def extract_frames(video_path: str, fps_target: int = FPS_TARGET) -> tuple:
    """
    Sample frames at fps_target per second.
    Returns (frames, src_fps, duration)
      frames — list of (frame_idx, timestamp_sec, bgr_ndarray)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    src_fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_f  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_f / src_fps
    interval = max(1, round(src_fps / fps_target))

    frames, idx = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % interval == 0:
            frames.append((idx, round(idx / src_fps, 4), frame))
        idx += 1

    cap.release()
    print(f"[video] {src_fps:.2f} fps  |  {duration:.1f}s  |  "
          f"{len(frames)} frames sampled at {fps_target} fps")
    return frames, src_fps, duration


# ── Core pipeline ─────────────────────────────────────────────────────────────

def process_video(video_path: str,
                  likes: int,
                  face_model: YOLO,
                  emo_recognizer: HSEmotionRecognizer,
                  output_dir: str = "output",
                  conf_thresh: float = 0.40) -> pd.DataFrame:
    """
    Full pipeline for one video.
    Saves <video_name>_emotions.csv and returns the DataFrame.

    DataFrame columns:
      video, likes, frame_idx, timestamp, faces_detected,
      angry, fear, happy, neutral, sad
    """
    out  = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(video_path).stem

    print(f"\n{'='*60}")
    print(f"  Video : {video_path}")
    print(f"  Likes : {likes:,}")
    print(f"{'='*60}")

    frames, _, _ = extract_frames(video_path)
    n       = len(frames)
    records = []

    for i, (fidx, ts, bgr) in enumerate(frames):
        print(f"\r[scan] Frame {i+1:>4}/{n}  t={ts:7.2f}s", end="", flush=True)

        row: dict = {
            "video":          name,
            "likes":          likes,
            "frame_idx":      fidx,
            "timestamp":      ts,
            "faces_detected": 0,
            "angry":          0,
            "fear":           0,
            "happy":          0,
            "neutral":        0,
            "sad":            0,
        }

        boxes = detect_faces(face_model, bgr, conf_thresh)
        row["faces_detected"] = len(boxes)

        if boxes:
            # Use the largest face by area
            x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2]-b[0]) * (b[3]-b[1]))
            crop = bgr[y1:y2, x1:x2]
            if crop.size > 0:
                emotion      = classify_emotion(emo_recognizer, crop)
                row[emotion] = 1    # binary flag: 1 = emotion present this frame

        records.append(row)

    print(f"\n[scan] Complete — {n} frames processed, "
          f"{sum(r['faces_detected'] > 0 for r in records)} had a face.")

    df = pd.DataFrame(records, columns=[
        "video", "likes", "frame_idx", "timestamp",
        "faces_detected", "angry", "fear", "happy", "neutral", "sad",
    ])

    csv_path = out / f"{name}_emotions.csv"
    df.to_csv(csv_path, index=False)
    print(f"[csv]  Saved → {csv_path}")

    return df


# ── Histogram ─────────────────────────────────────────────────────────────────

def plot_histogram(df: pd.DataFrame,
                   video_name: str,
                   likes: int,
                   output_dir: str = "output") -> None:
    """
    Two-panel histogram:
      Left  — raw frame counts per emotion
      Right — percentage of face-detected frames per emotion
    Saves <video_name>_histogram.png to output_dir.
    """
    out   = Path(output_dir)
    total = len(df)
    faced = int(df["faces_detected"].gt(0).sum())

    counts = df[EMOTIONS].sum().astype(int)
    pcts   = (counts / max(faced, 1) * 100).round(1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Emotion Analysis — {video_name}\n"
        f"Likes: {likes:,}   |   Frames sampled: {total}   |   "
        f"Frames with face: {faced}",
        fontsize=13, fontweight="bold",
    )

    x      = np.arange(len(EMOTIONS))
    colors = [EMOTION_COLORS[e] for e in EMOTIONS]
    bar_kw = dict(edgecolor="black", linewidth=0.7, width=0.55)

    # Left — raw counts
    bars1 = ax1.bar(x, counts.values, color=colors, **bar_kw)
    ax1.set_xticks(x)
    ax1.set_xticklabels([e.capitalize() for e in EMOTIONS], fontsize=11)
    ax1.set_ylabel("Frames with Emotion Present", fontsize=11)
    ax1.set_title("Emotion Frame Counts", fontsize=12, pad=10)
    ax1.set_ylim(0, max(counts.max() * 1.18, 1))
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    ax1.set_axisbelow(True)
    for bar, val in zip(bars1, counts.values):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.08, str(val),
                 ha="center", va="bottom", fontsize=11, fontweight="bold")

    # Right — percentages
    bars2 = ax2.bar(x, pcts.values, color=colors, **bar_kw)
    ax2.set_xticks(x)
    ax2.set_xticklabels([e.capitalize() for e in EMOTIONS], fontsize=11)
    ax2.set_ylabel("% of Frames with Face Detected", fontsize=11)
    ax2.set_title("Emotion Distribution (%)", fontsize=12, pad=10)
    ax2.set_ylim(0, max(pcts.max() * 1.18, 1))
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    ax2.set_axisbelow(True)
    for bar, val in zip(bars2, pcts.values):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3, f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=11, fontweight="bold")

    legend = [
        mpatches.Patch(facecolor=EMOTION_COLORS[e], edgecolor="black",
                       label=e.capitalize())
        for e in EMOTIONS
    ]
    fig.legend(handles=legend, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.04), fontsize=10)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    png_path = out / f"{video_name}_histogram.png"
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    print(f"[plot] Saved → {png_path}")
    plt.show()


# ── Summary ───────────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame) -> None:
    faced = int(df["faces_detected"].gt(0).sum())
    print(f"\n{'='*60}")
    print("  EMOTION SUMMARY")
    print(f"  {'Emotion':<12} {'Count':>6}   {'% of faced frames':>18}")
    print(f"  {'-'*40}")
    for e in EMOTIONS:
        c   = int(df[e].sum())
        pct = c / max(faced, 1) * 100
        print(f"  {e.capitalize():<12} {c:>6}   {pct:>17.1f}%")
    print(f"{'='*60}\n")


# ── Path resolution ───────────────────────────────────────────────────────────

VIDEOS_DIR = Path("videos")
MODELS_DIR = Path("models")

def resolve_path(name: str, search_dir: Path) -> Path:
    """
    Return the path to use for a file argument.
    Checks the given value as-is first, then looks inside search_dir/.
    This lets users pass bare filenames (e.g. myvideo.mp4) without a folder prefix.
    """
    p = Path(name)
    if p.exists():
        return p
    candidate = search_dir / p.name
    if candidate.exists():
        return candidate
    return p   # return original so the error message shows what was asked for


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Video emotion analysis — Ultralytics YOLO face + HSEmotion (AffectNet)"
    )
    parser.add_argument("--video",   required=True,                help="Video filename or path (searched in videos/)")
    parser.add_argument("--likes",   required=True,  type=int,     help="Number of likes for this video")
    parser.add_argument("--weights", default="yolov12m-face.pt",   help="YOLO face weights filename or path (searched in models/)")
    parser.add_argument("--output",  default="output",             help="Output directory for CSV and histogram")
    parser.add_argument("--conf",    default=0.40,   type=float,   help="Face detection confidence threshold")
    parser.add_argument("--iou",     default=0.45,   type=float,   help="NMS IoU threshold")
    args = parser.parse_args()

    video_path   = resolve_path(args.video,   VIDEOS_DIR)
    weights_path = resolve_path(args.weights, MODELS_DIR)

    if not video_path.exists():
        sys.exit(
            f"[error] Video not found: {args.video}\n"
            f"  Looked in: ./{args.video}  and  videos/{args.video}"
        )
    if args.likes < 0:
        sys.exit("[error] --likes must be >= 0")
    if not weights_path.exists():
        sys.exit(
            f"[error] Weights not found: {args.weights}\n"
            f"  Looked in: ./{args.weights}  and  models/{args.weights}\n"
            "  Download from: https://github.com/akanametov/yolo-face/releases"
        )

    face_model     = load_face_model(str(weights_path))
    emo_recognizer = load_emotion_model()

    df = process_video(
        video_path=str(video_path),
        likes=args.likes,
        face_model=face_model,
        emo_recognizer=emo_recognizer,
        output_dir=args.output,
        conf_thresh=args.conf,
    )

    print_summary(df)
    plot_histogram(df, video_path.stem, args.likes, args.output)
    print(f"[done] All outputs saved to: {args.output}/")


if __name__ == "__main__":
    main()
