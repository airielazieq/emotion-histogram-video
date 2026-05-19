#!/usr/bin/env python3
"""
Video Emotion Analysis System
- Extracts frames at 2 fps from input video
- Detects faces with any Ultralytics YOLO face model (YOLOv8 / v9 / v10 / v11 / v12)
- Classifies emotions with HSEmotion ONNX model (no TensorFlow required)
- Maps binary emotion flags per frame into a pandas DataFrame / CSV
- Plots a histogram of overall emotion counts
- Saves top 5 most emotionally expressive frames with face bounding boxes and labels
"""

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer
from ultralytics import YOLO
from pathlib import Path
from typing import Optional
import argparse
import hashlib
import json
import warnings
import sys

warnings.filterwarnings("ignore")

# â”€â”€ Constants â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
FPS_TARGET = 2
TOP_N      = 5
EMOTIONS   = [
    "anger", "contempt", "disgust", "fear",
    "happiness", "neutral", "sadness", "surprise",
]
DEFAULT_CONF_THRESH = 0.40
DEFAULT_IOU_THRESH = 0.45
DEFAULT_DETECTOR_IMGSZ = 640
DEFAULT_MIN_GAP_RATIO = 0.10
DEFAULT_NON_NEUTRAL_BOOST = 0.35
DEFAULT_EXTRA_FACE_BONUS = 0.15
DEFAULT_SHOW_PLOT = False
DEFAULT_INPUT_DIR = Path(r"C:\Users\PC04\Desktop\video-download-fyp\downloads")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

EMOTION_COLORS = {
    "anger":    "#E74C3C",
    "contempt": "#8E6E53",
    "disgust":  "#27AE60",
    "fear":     "#9B59B6",
    "happiness":"#F1C40F",
    "neutral":  "#3498DB",
    "sadness":  "#1ABC9C",
    "surprise": "#E67E22",
}

# BGR equivalents for OpenCV drawing
EMOTION_COLORS_BGR = {
    "anger":    (60,  76,  231),
    "contempt": (83,  110, 142),
    "disgust":  (96,  174, 39),
    "fear":     (182, 89,  155),
    "happiness":(15,  196, 241),
    "neutral":  (219, 152, 52),
    "sadness":  (156, 188, 26),
    "surprise": (34,  126, 230),
}

# HSEmotion outputs 8 classes. Keep the full AffectNet vocabulary.
# Uses EfficientNet-B2 trained on AffectNet (450k images, balanced)
# which properly discriminates fear from surprise unlike FER+
HSEMOTION_MAP = {
    "Anger":    "anger",
    "Contempt": "contempt",
    "Disgust":  "disgust",
    "Fear":     "fear",
    "Happiness":"happiness",
    "Neutral":  "neutral",
    "Sadness":  "sadness",
    "Surprise": "surprise",
}


# â”€â”€ HSEmotion ONNX classifier â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def load_emotion_model() -> HSEmotionRecognizer:
    """
    Load EfficientNet-B2 emotion model via hsemotion-onnx.
    Model weights are downloaded automatically on first use (~25 MB).
    Trained on AffectNet â€” significantly better fear/surprise separation
    than FER+ which had only ~4% fear samples and near-zero fear recall.
    """
    print("[model] Loading HSEmotion EfficientNet-B2 (AffectNet) ...")
    recognizer = HSEmotionRecognizer(model_name="enet_b2_8")
    print("[model] Emotion model loaded.")
    return recognizer


def classify_emotion(recognizer: HSEmotionRecognizer,
                     face_bgr: np.ndarray) -> tuple:
    """
    Classify emotion from a BGR face crop.
    Returns (emotion, confidence) where confidence is in [0, 1].
    """
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    emotion, scores = recognizer.predict_emotions(face_rgb, logits=False)
    confidence = float(np.max(scores))
    return HSEMOTION_MAP.get(emotion, "neutral"), confidence


# â”€â”€ Face detection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def load_face_model(weights_path: str) -> YOLO:
    print(f"[model] Loading Ultralytics YOLO face model: {weights_path}")
    model = YOLO(weights_path)
    print(f"[model] Loaded OK")
    return model


def detect_faces(model: YOLO, frame_bgr: np.ndarray,
                 conf_thresh: float = DEFAULT_CONF_THRESH,
                 iou_thresh: float = DEFAULT_IOU_THRESH,
                 detector_imgsz: int = DEFAULT_DETECTOR_IMGSZ) -> list:
    """
    Run Ultralytics YOLO inference on a BGR frame.
    Returns list of (x1, y1, x2, y2) bounding boxes in original image coords.
    """
    h, w    = frame_bgr.shape[:2]
    results = model(frame_bgr, conf=conf_thresh, iou=iou_thresh,
                    imgsz=detector_imgsz, verbose=False)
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


# â”€â”€ Frame extraction â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def extract_frames(video_path: str, fps_target: int = FPS_TARGET) -> tuple:
    """
    Sample frames at fps_target per second.
    Returns (frames, src_fps, duration)
      frames â€” list of (frame_idx, timestamp_sec, bgr_ndarray)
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


# â”€â”€ Top frame scoring & selection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def score_frame(num_faces: int,
                emotion: str,
                confidence: float,
                non_neutral_boost: float = DEFAULT_NON_NEUTRAL_BOOST,
                extra_face_bonus: float = DEFAULT_EXTRA_FACE_BONUS) -> float:
    """
    Score a frame for emotional expressiveness.
    Non-neutral emotions and higher confidence give a better score.
    Multiple faces add a smaller bonus (each additional face matters less).
    """
    base = confidence + (non_neutral_boost if emotion != "neutral" else 0.0)
    return base * (1.0 + extra_face_bonus * (num_faces - 1))


def select_top_frames(frame_scores: list, n: int = TOP_N,
                      min_gap_ratio: float = DEFAULT_MIN_GAP_RATIO) -> list:
    """
    Select top n frames with temporal diversity so selected frames are
    spread across the video rather than clustered in one scene.

    frame_scores â€” list of (timestamp, score, frame_idx, boxes)
    min_gap_ratio â€” minimum time gap as a fraction of total video duration
                    (floor: 2 s to handle very short clips)
    Returns entries sorted chronologically.
    """
    if not frame_scores:
        return []

    max_ts  = max(fs[0] for fs in frame_scores)
    min_gap = max(max_ts * min_gap_ratio, 2.0)

    sorted_frames = sorted(frame_scores, key=lambda x: x[1], reverse=True)
    selected: list = []
    for ts, score, fidx, boxes in sorted_frames:
        if len(selected) >= n:
            break
        if all(abs(ts - s[0]) >= min_gap for s in selected):
            selected.append((ts, score, fidx, boxes))

    selected.sort(key=lambda x: x[0])
    return selected


# â”€â”€ Top frame rendering â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _draw_face_label(frame: np.ndarray,
                     x1: int, y1: int, x2: int, y2: int,
                     emotion: str, confidence: float) -> None:
    """Draw a coloured bounding box and emotion label onto a frame in-place."""
    color     = EMOTION_COLORS_BGR[emotion]
    box_thick = max(2, min(4, (x2 - x1) // 80))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thick)

    label = f"{emotion.capitalize()} {confidence:.0%}"
    font  = cv2.FONT_HERSHEY_DUPLEX
    scale = max(0.45, min(0.80, (x2 - x1) / 200))
    (tw, th), bl = cv2.getTextSize(label, font, scale, 1)
    pad = 4

    # Place label above the box; fall back to below when near frame top
    if y1 >= th + bl + 2 * pad:
        bg_y1, bg_y2 = y1 - th - bl - 2 * pad, y1
        text_y       = y1 - bl - pad
    else:
        bg_y1, bg_y2 = y2, y2 + th + bl + 2 * pad
        text_y       = y2 + th + pad

    bg_x2 = min(frame.shape[1], x1 + tw + 2 * pad)
    cv2.rectangle(frame, (x1, bg_y1), (bg_x2, bg_y2), color, -1)
    cv2.putText(frame, label, (x1 + pad, text_y),
                font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def save_top_frames(top_frames: list,
                    frames_dict: dict,
                    face_model: YOLO,
                    emo_recognizer: HSEmotionRecognizer,
                    video_name: str,
                    output_dir,
                    conf_thresh: float = DEFAULT_CONF_THRESH,
                    iou_thresh: float = DEFAULT_IOU_THRESH,
                    detector_imgsz: int = DEFAULT_DETECTOR_IMGSZ) -> None:
    """
    For each selected top frame:
      - Re-detect ALL faces and classify each one's emotion
      - Draw coloured bounding boxes with emotion + confidence labels
      - Overlay a rank badge (#1 â€¦ #5) and timestamp
      - Save as {video_name}_top{rank}.png
    Then stitch all frames into a single composite grid PNG.
    """
    out      = Path(output_dir)
    rendered = []   # (rank, timestamp, annotated_bgr)

    for rank, (ts, score, fidx, _) in enumerate(top_frames, 1):
        frame = frames_dict[fidx].copy()

        boxes = detect_faces(
            face_model,
            frame,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            detector_imgsz=detector_imgsz
        )
        face_count = 0
        for box in boxes:
            x1, y1, x2, y2 = box
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            emotion, confidence = classify_emotion(emo_recognizer, crop)
            _draw_face_label(frame, x1, y1, x2, y2, emotion, confidence)
            face_count += 1

        # â”€â”€ Rank badge â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        badge = f" #{rank}  t={ts:.1f}s "
        font, scale, thick = cv2.FONT_HERSHEY_DUPLEX, 0.85, 1
        (bw, bh), bl = cv2.getTextSize(badge, font, scale, thick)
        pad = 6
        cv2.rectangle(frame, (0, 0), (bw + 2 * pad, bh + bl + 2 * pad),
                      (20, 20, 20), -1)
        cv2.putText(frame, badge, (pad, bh + pad),
                    font, scale, (255, 255, 255), thick, cv2.LINE_AA)

        img_path = out / f"{video_name}_top{rank}.png"
        cv2.imwrite(str(img_path), frame)
        rendered.append((rank, ts, frame))
        print(f"[top{rank}]  Saved â†’ {img_path}  "
              f"(t={ts:.1f}s  score={score:.3f}  faces={face_count})")

    if rendered:
        _save_grid(rendered, video_name, output_dir)


def _save_grid(rendered: list, video_name: str, output_dir) -> None:
    """Stitch all annotated top frames into a single composite PNG grid."""
    n    = len(rendered)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols,
                             figsize=(cols * 6.5, rows * 4.8),
                             squeeze=False)
    fig.suptitle(f"Top {n} Emotionally Expressive Frames â€” {video_name}",
                 fontsize=15, fontweight="bold", y=1.01)

    for i, (rank, ts, bgr) in enumerate(rendered):
        ax = axes[i // cols][i % cols]
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(f"#{rank}  Â·  t = {ts:.1f}s",
                     fontsize=11, fontweight="bold")
        ax.axis("off")

    # Hide unused subplot slots
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")

    plt.tight_layout()
    grid_path = Path(output_dir) / f"{video_name}_top_frames.png"
    plt.savefig(grid_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[grid]  Saved composite â†’ {grid_path}")


# â”€â”€ Core pipeline â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def process_video(video_path: str,
                  likes: int,
                  face_model: YOLO,
                  emo_recognizer: HSEmotionRecognizer,
                  output_dir: str = "output",
                  conf_thresh: float = DEFAULT_CONF_THRESH,
                  iou_thresh: float = DEFAULT_IOU_THRESH,
                  fps_target: int = FPS_TARGET,
                  top_n: int = TOP_N,
                  detector_imgsz: int = DEFAULT_DETECTOR_IMGSZ,
                  min_gap_ratio: float = DEFAULT_MIN_GAP_RATIO,
                  non_neutral_boost: float = DEFAULT_NON_NEUTRAL_BOOST,
                  extra_face_bonus: float = DEFAULT_EXTRA_FACE_BONUS) -> pd.DataFrame:
    """
    Full pipeline for one video.
    Saves:
      <video_name>_emotions.csv        â€” per-frame emotion data
      <video_name>_top{1-5}.png        â€” top expressive frames with annotated faces
      <video_name>_top_frames.png      â€” composite grid of all top frames
    Returns the DataFrame.
    """
    out  = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(video_path).stem

    print(f"\n{'='*60}")
    print(f"  Video : {video_path}")
    print(f"  Likes : {likes:,}")
    print(f"{'='*60}")

    frames, _, _ = extract_frames(video_path, fps_target=fps_target)
    n            = len(frames)
    records      = []
    frame_scores = []   # (timestamp, score, frame_idx, boxes)
    frames_dict  = {}   # frame_idx â†’ bgr (reference, no extra memory copy)

    for i, (fidx, ts, bgr) in enumerate(frames):
        print(f"\r[scan] Frame {i+1:>4}/{n}  t={ts:7.2f}s", end="", flush=True)
        frames_dict[fidx] = bgr

        row: dict = {
            "video":          name,
            "likes":          likes,
            "frame_idx":      fidx,
            "timestamp":      ts,
            "faces_detected": 0,
            "faces_classified": 0,
            "dominant_emotion": "",
            "dominant_confidence": 0.0,
        }
        for emotion in EMOTIONS:
            row[emotion] = 0
            row[f"dominant_{emotion}"] = 0

        boxes = detect_faces(
            face_model,
            bgr,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            detector_imgsz=detector_imgsz
        )
        row["faces_detected"] = len(boxes)

        face_predictions = []
        for x1, y1, x2, y2 in boxes:
            crop = bgr[y1:y2, x1:x2]
            if crop.size > 0:
                emotion, confidence = classify_emotion(emo_recognizer, crop)
                if emotion not in EMOTIONS:
                    emotion = "neutral"
                row[emotion] += 1
                face_predictions.append((emotion, confidence))

        row["faces_classified"] = len(face_predictions)
        if face_predictions:
            dominant_emotion, dominant_confidence = max(
                face_predictions,
                key=lambda item: (
                    row[item[0]],
                    item[1],
                    -EMOTIONS.index(item[0]),
                )
            )
            row["dominant_emotion"] = dominant_emotion
            row["dominant_confidence"] = round(dominant_confidence, 4)
            row[f"dominant_{dominant_emotion}"] = 1
            frame_scores.append(
                (ts, score_frame(
                    len(face_predictions),
                    dominant_emotion,
                    dominant_confidence,
                    non_neutral_boost=non_neutral_boost,
                    extra_face_bonus=extra_face_bonus
                ), fidx, boxes)
            )

        if False and boxes:
            # Largest face â†’ CSV / histogram (preserves original behaviour)
            x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2]-b[0]) * (b[3]-b[1]))
            crop = bgr[y1:y2, x1:x2]
            if crop.size > 0:
                emotion, confidence = classify_emotion(emo_recognizer, crop)
                row[emotion] = 1
                frame_scores.append(
                    (ts, score_frame(
                        len(boxes),
                        emotion,
                        confidence,
                        non_neutral_boost=non_neutral_boost,
                        extra_face_bonus=extra_face_bonus
                    ), fidx, boxes)
                )

        records.append(row)

    print(f"\n[scan] Complete â€” {n} frames processed, "
          f"{sum(r['faces_detected'] > 0 for r in records)} had a face.")

    df = pd.DataFrame(records, columns=[
        "video", "likes", "frame_idx", "timestamp",
        "faces_detected", "faces_classified",
        *EMOTIONS,
        "dominant_emotion", "dominant_confidence",
        *[f"dominant_{emotion}" for emotion in EMOTIONS],
    ])

    csv_path = out / f"{name}_emotions.csv"
    df.to_csv(csv_path, index=False)
    print(f"[csv]  Saved â†’ {csv_path}")

    # â”€â”€ Top N emotionally expressive frames â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    top_frames = select_top_frames(
        frame_scores,
        n=top_n,
        min_gap_ratio=min_gap_ratio
    )
    if top_frames:
        print(f"\n[top]  Selecting top {top_n} emotionally expressive frames â€¦")
        save_top_frames(top_frames, frames_dict, face_model, emo_recognizer,
                        name, out, conf_thresh, iou_thresh, detector_imgsz)
    else:
        print("[top]  No frames with detected faces â€” skipping top-frame export.")

    return df


# â”€â”€ Histogram â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _plot_histogram_file(counts: pd.Series,
                         denominator: int,
                         video_name: str,
                         likes: int,
                         total_frames: int,
                         denominator_label: str,
                         title: str,
                         output_path: Path,
                         show_plot: bool) -> None:
    pcts = (counts / max(denominator, 1) * 100).round(1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"{title} - {video_name}\n"
        f"Likes: {likes:,}   |   Frames sampled: {total_frames}   |   "
        f"{denominator_label}: {denominator}",
        fontsize=13, fontweight="bold",
    )

    x = np.arange(len(EMOTIONS))
    colors = [EMOTION_COLORS[e] for e in EMOTIONS]
    labels = [e.capitalize() for e in EMOTIONS]
    bar_kw = dict(edgecolor="black", linewidth=0.7, width=0.55)

    bars1 = ax1.bar(x, counts.values, color=colors, **bar_kw)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right", fontsize=10)
    ax1.set_ylabel("Count", fontsize=11)
    ax1.set_title("Raw Counts", fontsize=12, pad=10)
    ax1.set_ylim(0, max(float(counts.max()) * 1.18, 1))
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    ax1.set_axisbelow(True)
    for bar, val in zip(bars1, counts.values):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.08, str(int(val)),
                 ha="center", va="bottom", fontsize=10, fontweight="bold")

    bars2 = ax2.bar(x, pcts.values, color=colors, **bar_kw)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, ha="right", fontsize=10)
    ax2.set_ylabel(f"% of {denominator_label}", fontsize=11)
    ax2.set_title("Distribution (%)", fontsize=12, pad=10)
    ax2.set_ylim(0, max(float(pcts.max()) * 1.18, 1))
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    ax2.set_axisbelow(True)
    for bar, val in zip(bars2, pcts.values):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3, f"{float(val):.1f}%",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")

    legend = [
        mpatches.Patch(facecolor=EMOTION_COLORS[e], edgecolor="black",
                       label=e.capitalize())
        for e in EMOTIONS
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.05), fontsize=10)

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"[plot] Saved -> {output_path}")
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_histogram(df: pd.DataFrame,
                   video_name: str,
                   likes: int,
                   output_dir: str = "output",
                   show_plot: bool = DEFAULT_SHOW_PLOT) -> None:
    """
    Two-panel histogram:
      Left  â€” raw frame counts per emotion
      Right â€” percentage of face-detected frames per emotion
    Saves <video_name>_histogram.png to output_dir.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    total = len(df)

    all_counts = df[EMOTIONS].sum().astype(int)
    classified_faces = int(df["faces_classified"].sum())
    _plot_histogram_file(
        counts=all_counts,
        denominator=classified_faces,
        video_name=video_name,
        likes=likes,
        total_frames=total,
        denominator_label="classified faces",
        title="All Captured Emotions",
        output_path=out / f"{video_name}_all_emotions_histogram.png",
        show_plot=show_plot,
    )

    dominant_cols = [f"dominant_{emotion}" for emotion in EMOTIONS]
    dominant_counts = df[dominant_cols].sum().astype(int)
    dominant_counts.index = EMOTIONS
    dominant_frames = int(df["dominant_emotion"].ne("").sum())
    _plot_histogram_file(
        counts=dominant_counts,
        denominator=dominant_frames,
        video_name=video_name,
        likes=likes,
        total_frames=total,
        denominator_label="frames with classified face",
        title="Dominant Emotion Per Frame",
        output_path=out / f"{video_name}_dominant_emotion_histogram.png",
        show_plot=show_plot,
    )
    return

    out   = Path(output_dir)
    total = len(df)
    faced = int(df["faces_detected"].gt(0).sum())

    counts = df[EMOTIONS].sum().astype(int)
    pcts   = (counts / max(faced, 1) * 100).round(1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Emotion Analysis â€” {video_name}\n"
        f"Likes: {likes:,}   |   Frames sampled: {total}   |   "
        f"Frames with face: {faced}",
        fontsize=13, fontweight="bold",
    )

    x      = np.arange(len(EMOTIONS))
    colors = [EMOTION_COLORS[e] for e in EMOTIONS]
    bar_kw = dict(edgecolor="black", linewidth=0.7, width=0.55)

    # Left â€” raw counts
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

    # Right â€” percentages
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
    print(f"[plot] Saved â†’ {png_path}")
    if show_plot:
        plt.show()
    else:
        plt.close()


# â”€â”€ Summary â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def print_summary(df: pd.DataFrame) -> None:
    classified_faces = int(df["faces_classified"].sum())
    dominant_frames = int(df["dominant_emotion"].ne("").sum())

    print(f"\n{'='*60}")
    print("  ALL CAPTURED EMOTIONS")
    print(f"  {'Emotion':<12} {'Faces':>6}   {'% of classified faces':>22}")
    print(f"  {'-'*46}")
    for e in EMOTIONS:
        c = int(df[e].sum())
        pct = c / max(classified_faces, 1) * 100
        print(f"  {e.capitalize():<12} {c:>6}   {pct:>21.1f}%")

    print(f"\n  DOMINANT EMOTION PER FRAME")
    print(f"  {'Emotion':<12} {'Frames':>6}   {'% of dominant frames':>22}")
    print(f"  {'-'*46}")
    for e in EMOTIONS:
        c = int(df[f"dominant_{e}"].sum())
        pct = c / max(dominant_frames, 1) * 100
        print(f"  {e.capitalize():<12} {c:>6}   {pct:>21.1f}%")
    print(f"{'='*60}\n")
    return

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


# â”€â”€ Path resolution â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def compute_evaluation_metrics(df: pd.DataFrame, likes: int) -> dict:
    """
    Compute run-level evaluation metrics from the per-frame output table.
    These metrics evaluate pipeline coverage/consistency, not model accuracy
    against ground-truth labels.
    """
    total_frames = int(len(df))
    faced_frames = int(df["faces_detected"].gt(0).sum())
    no_face_frames = total_frames - faced_frames
    multi_face_frames = int(df["faces_detected"].gt(1).sum())
    classified_faces = int(df["faces_classified"].sum())
    classified_frames = int(df["faces_classified"].gt(0).sum())

    face_counts_series = df[EMOTIONS].sum().astype(int)
    face_counts = {e: int(face_counts_series[e]) for e in EMOTIONS}
    dominant_cols = [f"dominant_{emotion}" for emotion in EMOTIONS]
    dominant_counts_series = df[dominant_cols].sum().astype(int)
    dominant_counts = {
        e: int(dominant_counts_series[f"dominant_{e}"]) for e in EMOTIONS
    }

    denom_total = max(total_frames, 1)
    denom_faced = max(faced_frames, 1)
    denom_classified_faces = max(classified_faces, 1)
    denom_classified_frames = max(classified_frames, 1)

    emotion_pct_of_faces = {
        e: round((face_counts[e] / denom_classified_faces) * 100, 2)
        for e in EMOTIONS
    }
    dominant_pct_of_frames = {
        e: round((dominant_counts[e] / denom_classified_frames) * 100, 2)
        for e in EMOTIONS
    }

    non_neutral_faces = int(sum(face_counts[e] for e in EMOTIONS if e != "neutral"))
    non_neutral_dominant_frames = int(
        sum(dominant_counts[e] for e in EMOTIONS if e != "neutral")
    )
    dominant_emotion = (
        max(dominant_counts, key=dominant_counts.get)
        if dominant_counts else "neutral"
    )
    dominant_count = dominant_counts.get(dominant_emotion, 0)

    probs = np.array(
        [dominant_counts[e] / denom_classified_frames for e in EMOTIONS],
        dtype=float
    )
    probs = probs[probs > 0]
    entropy_bits = float(-np.sum(probs * np.log2(probs))) if probs.size else 0.0
    max_entropy = float(np.log2(len(EMOTIONS)))
    entropy_norm = (entropy_bits / max_entropy) if max_entropy > 0 else 0.0

    return {
        "total_sampled_frames": total_frames,
        "frames_with_face": faced_frames,
        "frames_without_face": no_face_frames,
        "face_detection_rate_pct": round((faced_frames / denom_total) * 100, 2),
        "no_face_rate_pct": round((no_face_frames / denom_total) * 100, 2),
        "multi_face_frames": multi_face_frames,
        "multi_face_rate_pct": round((multi_face_frames / denom_total) * 100, 2),
        "classified_faces": classified_faces,
        "frames_with_classified_face": classified_frames,
        "classification_coverage_of_faced_pct": round((classified_frames / denom_faced) * 100, 2),
        "emotion_labeled_frames": classified_frames,
        "label_coverage_of_faced_pct": round((classified_frames / denom_faced) * 100, 2),
        "unlabeled_faced_frames": max(0, faced_frames - classified_frames),
        "one_hot_integrity_rate_pct": round((df[dominant_cols].sum(axis=1).isin([0, 1]).sum() / denom_total) * 100, 2),
        "emotion_counts": face_counts,
        "emotion_face_counts": face_counts,
        "emotion_pct_of_classified_faces": emotion_pct_of_faces,
        "emotion_pct_of_faced_frames": emotion_pct_of_faces,
        "dominant_emotion_counts": dominant_counts,
        "dominant_emotion_pct_of_classified_frames": dominant_pct_of_frames,
        "dominant_emotion": dominant_emotion,
        "dominant_emotion_share_pct": round((dominant_count / denom_classified_frames) * 100, 2),
        "non_neutral_frames": non_neutral_dominant_frames,
        "non_neutral_faces": non_neutral_faces,
        "non_neutral_share_of_faced_pct": round((non_neutral_dominant_frames / denom_classified_frames) * 100, 2),
        "non_neutral_share_of_classified_faces_pct": round((non_neutral_faces / denom_classified_faces) * 100, 2),
        "emotion_entropy_bits": round(entropy_bits, 4),
        "normalized_emotion_entropy": round(entropy_norm, 4),
        "likes": int(likes),
        "likes_per_faced_frame": round(likes / denom_faced, 4),
        "likes_per_non_neutral_frame": round(likes / max(non_neutral_dominant_frames, 1), 4),
    }

    total_frames = int(len(df))
    faced_frames = int(df["faces_detected"].gt(0).sum())
    no_face_frames = total_frames - faced_frames
    multi_face_frames = int(df["faces_detected"].gt(1).sum())

    counts_series = df[EMOTIONS].sum().astype(int)
    counts = {e: int(counts_series[e]) for e in EMOTIONS}

    row_sums = df[EMOTIONS].sum(axis=1)
    labeled_frames = int(row_sums.eq(1).sum())
    unlabeled_faced_frames = max(0, faced_frames - labeled_frames)
    one_hot_valid_frames = int(row_sums.isin([0, 1]).sum())

    denom_total = max(total_frames, 1)
    denom_faced = max(faced_frames, 1)

    emotion_pct_of_faced = {
        e: round((counts[e] / denom_faced) * 100, 2) for e in EMOTIONS
    }
    non_neutral_count = int(sum(counts[e] for e in EMOTIONS if e != "neutral"))
    dominant_emotion = max(counts, key=counts.get) if counts else "neutral"
    dominant_count = counts.get(dominant_emotion, 0)

    probs = np.array([counts[e] / denom_faced for e in EMOTIONS], dtype=float)
    probs = probs[probs > 0]
    entropy_bits = float(-np.sum(probs * np.log2(probs))) if probs.size else 0.0
    max_entropy = float(np.log2(len(EMOTIONS)))
    entropy_norm = (entropy_bits / max_entropy) if max_entropy > 0 else 0.0

    return {
        "total_sampled_frames": total_frames,
        "frames_with_face": faced_frames,
        "frames_without_face": no_face_frames,
        "face_detection_rate_pct": round((faced_frames / denom_total) * 100, 2),
        "no_face_rate_pct": round((no_face_frames / denom_total) * 100, 2),
        "multi_face_frames": multi_face_frames,
        "multi_face_rate_pct": round((multi_face_frames / denom_total) * 100, 2),
        "emotion_labeled_frames": labeled_frames,
        "label_coverage_of_faced_pct": round((labeled_frames / denom_faced) * 100, 2),
        "unlabeled_faced_frames": unlabeled_faced_frames,
        "one_hot_integrity_rate_pct": round((one_hot_valid_frames / denom_total) * 100, 2),
        "emotion_counts": counts,
        "emotion_pct_of_faced_frames": emotion_pct_of_faced,
        "dominant_emotion": dominant_emotion,
        "dominant_emotion_share_pct": round((dominant_count / denom_faced) * 100, 2),
        "non_neutral_frames": non_neutral_count,
        "non_neutral_share_of_faced_pct": round((non_neutral_count / denom_faced) * 100, 2),
        "emotion_entropy_bits": round(entropy_bits, 4),
        "normalized_emotion_entropy": round(entropy_norm, 4),
        "likes": int(likes),
        "likes_per_faced_frame": round(likes / denom_faced, 4),
        "likes_per_non_neutral_frame": round(likes / max(non_neutral_count, 1), 4),
    }


def save_evaluation_metrics(metrics: dict,
                            video_name: str,
                            output_dir: str = "output") -> tuple:
    """Save evaluation metrics as JSON and markdown files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / f"{video_name}_evaluation_metrics.json"
    md_path = out / f"{video_name}_evaluation_metrics.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    lines = [
        f"# Evaluation Metrics - {video_name}",
        "",
        "## Coverage",
        f"- Total sampled frames: {metrics['total_sampled_frames']}",
        f"- Frames with face: {metrics['frames_with_face']} ({metrics['face_detection_rate_pct']:.2f}%)",
        f"- Frames without face: {metrics['frames_without_face']} ({metrics['no_face_rate_pct']:.2f}%)",
        f"- Multi-face frames: {metrics['multi_face_frames']} ({metrics['multi_face_rate_pct']:.2f}%)",
        "",
        "## Label Quality",
        f"- Emotion-labeled frames: {metrics['emotion_labeled_frames']}",
        f"- Label coverage of faced frames: {metrics['label_coverage_of_faced_pct']:.2f}%",
        f"- Unlabeled faced frames: {metrics['unlabeled_faced_frames']}",
        f"- One-hot integrity rate: {metrics['one_hot_integrity_rate_pct']:.2f}%",
        "",
        "## Emotion Distribution",
        f"- Dominant emotion: {metrics['dominant_emotion']} ({metrics['dominant_emotion_share_pct']:.2f}%)",
        f"- Non-neutral share of faced frames: {metrics['non_neutral_share_of_faced_pct']:.2f}%",
        f"- Emotion entropy (bits): {metrics['emotion_entropy_bits']:.4f}",
        f"- Normalized emotion entropy: {metrics['normalized_emotion_entropy']:.4f}",
        "",
        "### Counts",
    ]
    for emotion in EMOTIONS:
        lines.append(f"- {emotion}: {metrics['emotion_counts'][emotion]}")
    lines.extend([
        "",
        "### Percentage of faced frames",
    ])
    for emotion in EMOTIONS:
        lines.append(f"- {emotion}: {metrics['emotion_pct_of_faced_frames'][emotion]:.2f}%")
    lines.extend([
        "",
        "## Engagement-normalized Indicators",
        f"- Likes: {metrics['likes']}",
        f"- Likes per faced frame: {metrics['likes_per_faced_frame']:.4f}",
        f"- Likes per non-neutral frame: {metrics['likes_per_non_neutral_frame']:.4f}",
        "",
        "_Note: These metrics describe pipeline output quality and distribution. They are not ground-truth model accuracy metrics._",
        "",
    ])
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def print_evaluation_metrics(metrics: dict) -> None:
    """Print compact evaluation metrics in terminal."""
    print(f"{'='*60}")
    print("  EVALUATION METRICS")
    print(f"  {'-'*40}")
    print(f"  Face detection rate      : {metrics['face_detection_rate_pct']:.2f}%")
    print(f"  Label coverage (faced)   : {metrics['label_coverage_of_faced_pct']:.2f}%")
    print(f"  One-hot integrity        : {metrics['one_hot_integrity_rate_pct']:.2f}%")
    print(f"  Dominant emotion         : {metrics['dominant_emotion']} ({metrics['dominant_emotion_share_pct']:.2f}%)")
    print(f"  Non-neutral share (faced): {metrics['non_neutral_share_of_faced_pct']:.2f}%")
    print(f"  Emotion entropy (norm)   : {metrics['normalized_emotion_entropy']:.4f}")
    print(f"{'='*60}\n")


def load_env_file(env_path: str = ".env") -> dict:
    """
    Load simple KEY=VALUE pairs from a .env file.
    - Ignores blank lines and lines starting with '#'
    - Accepts optional 'export KEY=VALUE' prefix
    - Keeps first parsing pass lightweight (no external dependency)
    """
    path = Path(env_path)
    if not path.exists():
        return {}

    parsed = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            parsed[key] = value
    return parsed


def _as_int(value: str, name: str, min_value: Optional[int] = None) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"[config] {name} must be an integer, got: {value}") from exc
    if min_value is not None and parsed < min_value:
        raise ValueError(f"[config] {name} must be >= {min_value}, got: {parsed}")
    return parsed


def _as_float(value: str, name: str,
              min_value: Optional[float] = None,
              max_value: Optional[float] = None) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"[config] {name} must be a number, got: {value}") from exc
    if min_value is not None and parsed < min_value:
        raise ValueError(f"[config] {name} must be >= {min_value}, got: {parsed}")
    if max_value is not None and parsed > max_value:
        raise ValueError(f"[config] {name} must be <= {max_value}, got: {parsed}")
    return parsed


def _as_bool(value: str, name: str) -> bool:
    lowered = value.strip().lower()
    truthy = {"1", "true", "yes", "y", "on"}
    falsy = {"0", "false", "no", "n", "off"}
    if lowered in truthy:
        return True
    if lowered in falsy:
        return False
    raise ValueError(f"[config] {name} must be a boolean, got: {value}")


def build_runtime_config(env_path: str = ".env") -> dict:
    """
    Build all tunable runtime parameters from .env.
    """
    env = load_env_file(env_path)

    cfg = {
        "fps_target": _as_int(env.get("EHV_FPS_TARGET", str(FPS_TARGET)),
                              "EHV_FPS_TARGET", min_value=1),
        "top_n": _as_int(env.get("EHV_TOP_N", str(TOP_N)),
                         "EHV_TOP_N", min_value=1),
        "conf_thresh": _as_float(env.get("EHV_CONF_THRESH", str(DEFAULT_CONF_THRESH)),
                                 "EHV_CONF_THRESH", min_value=0.0, max_value=1.0),
        "iou_thresh": _as_float(env.get("EHV_IOU_THRESH", str(DEFAULT_IOU_THRESH)),
                                "EHV_IOU_THRESH", min_value=0.0, max_value=1.0),
        "detector_imgsz": _as_int(env.get("EHV_DETECTOR_IMGSZ", str(DEFAULT_DETECTOR_IMGSZ)),
                                  "EHV_DETECTOR_IMGSZ", min_value=64),
        "min_gap_ratio": _as_float(env.get("EHV_MIN_GAP_RATIO", str(DEFAULT_MIN_GAP_RATIO)),
                                   "EHV_MIN_GAP_RATIO", min_value=0.0, max_value=1.0),
        "non_neutral_boost": _as_float(
            env.get("EHV_NON_NEUTRAL_BOOST", str(DEFAULT_NON_NEUTRAL_BOOST)),
            "EHV_NON_NEUTRAL_BOOST", min_value=0.0
        ),
        "extra_face_bonus": _as_float(
            env.get("EHV_EXTRA_FACE_BONUS", str(DEFAULT_EXTRA_FACE_BONUS)),
            "EHV_EXTRA_FACE_BONUS", min_value=0.0
        ),
        "show_plot": _as_bool(env.get("EHV_SHOW_PLOT", str(DEFAULT_SHOW_PLOT)),
                              "EHV_SHOW_PLOT"),
        "input_dir": env.get("EHV_INPUT_DIR", str(DEFAULT_INPUT_DIR)),
    }
    return cfg


VIDEOS_DIR = DEFAULT_INPUT_DIR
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


def discover_videos(input_dir: Path) -> list[Path]:
    """Return supported video files from input_dir in stable name order."""
    if not input_dir.exists():
        return []
    return sorted(
        [
            path for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        ],
        key=lambda path: path.name.lower()
    )


def synthesize_likes(video_path: Path) -> int:
    """Generate deterministic placeholder likes until real labels exist."""
    stat = video_path.stat()
    seed = f"{video_path.name}|{stat.st_size}".encode("utf-8")
    digest = hashlib.sha256(seed).hexdigest()
    return 100 + (int(digest[:8], 16) % 50000)


def run_analysis_for_video(video_path: Path,
                           likes: int,
                           args,
                           cfg: dict,
                           face_model: YOLO,
                           emo_recognizer: HSEmotionRecognizer) -> pd.DataFrame:
    df = process_video(
        video_path=str(video_path),
        likes=likes,
        face_model=face_model,
        emo_recognizer=emo_recognizer,
        output_dir=args.output,
        conf_thresh=cfg["conf_thresh"],
        iou_thresh=cfg["iou_thresh"],
        fps_target=cfg["fps_target"],
        top_n=cfg["top_n"],
        detector_imgsz=cfg["detector_imgsz"],
        min_gap_ratio=cfg["min_gap_ratio"],
        non_neutral_boost=cfg["non_neutral_boost"],
        extra_face_bonus=cfg["extra_face_bonus"],
    )

    print_summary(df)
    metrics = compute_evaluation_metrics(df, likes)
    print_evaluation_metrics(metrics)
    metrics_json, metrics_md = save_evaluation_metrics(
        metrics, video_path.stem, args.output
    )
    print(f"[metrics] Saved JSON -> {metrics_json}")
    print(f"[metrics] Saved MD   -> {metrics_md}")
    return df


# â”€â”€ Entry point â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Video emotion analysis â€” Ultralytics YOLO face + HSEmotion (AffectNet)"
    )
    parser.add_argument("--env-file", default=".env",
                        help="Path to .env file for parameter tuning")
    parser.add_argument("--input-dir", default=None,
                        help="Directory to batch-process when --video is omitted")
    parser.add_argument("--video",   default=None,                 help="Video filename or path (searched in input dir)")
    parser.add_argument("--likes",   default=None,  type=int,      help="Number of likes; omitted means synthesize per video")
    parser.add_argument("--weights", default="yolov12m-face.pt",   help="YOLO face weights filename or path (searched in models/)")
    parser.add_argument("--output",  default="output",             help="Output directory for CSV, histogram, and top frames")
    parser.add_argument("--conf",    default=None,   type=float,   help="Face detection confidence threshold")
    parser.add_argument("--iou",     default=None,   type=float,   help="NMS IoU threshold")
    parser.add_argument("--fps",     default=None,   type=int,     help="Frame sampling rate (frames/sec)")
    parser.add_argument("--top-n",   default=None,   type=int,     help="Number of top expressive frames to export")
    parser.add_argument("--imgsz",   default=None,   type=int,     help="YOLO detector image size")
    parser.add_argument("--min-gap-ratio", default=None, type=float,
                        help="Min temporal gap ratio for top frame diversity")
    parser.add_argument("--non-neutral-boost", default=None, type=float,
                        help="Score boost for non-neutral emotion frames")
    parser.add_argument("--extra-face-bonus", default=None, type=float,
                        help="Per-additional-face scoring bonus multiplier")
    parser.add_argument("--show-plot", default=None, choices=["true", "false"],
                        help="Override plot display behavior after saving histogram")
    args = parser.parse_args()

    try:
        cfg = build_runtime_config(args.env_file)
    except ValueError as exc:
        sys.exit(str(exc))

    if args.conf is not None:
        cfg["conf_thresh"] = _as_float(str(args.conf), "--conf", 0.0, 1.0)
    if args.iou is not None:
        cfg["iou_thresh"] = _as_float(str(args.iou), "--iou", 0.0, 1.0)
    if args.fps is not None:
        cfg["fps_target"] = _as_int(str(args.fps), "--fps", 1)
    if args.top_n is not None:
        cfg["top_n"] = _as_int(str(args.top_n), "--top-n", 1)
    if args.imgsz is not None:
        cfg["detector_imgsz"] = _as_int(str(args.imgsz), "--imgsz", 64)
    if args.min_gap_ratio is not None:
        cfg["min_gap_ratio"] = _as_float(str(args.min_gap_ratio), "--min-gap-ratio", 0.0, 1.0)
    if args.non_neutral_boost is not None:
        cfg["non_neutral_boost"] = _as_float(str(args.non_neutral_boost), "--non-neutral-boost", 0.0)
    if args.extra_face_bonus is not None:
        cfg["extra_face_bonus"] = _as_float(str(args.extra_face_bonus), "--extra-face-bonus", 0.0)
    if args.show_plot is not None:
        cfg["show_plot"] = _as_bool(args.show_plot, "--show-plot")

    if args.input_dir is not None:
        cfg["input_dir"] = args.input_dir
    input_dir = Path(cfg["input_dir"])

    if args.likes is not None and args.likes < 0:
        sys.exit("[error] --likes must be >= 0")

    weights_path = resolve_path(args.weights, MODELS_DIR)
    if not weights_path.exists():
        sys.exit(
            f"[error] Weights not found: {args.weights}\n"
            f"  Looked in: ./{args.weights}  and  models/{args.weights}\n"
            "  Download from: https://github.com/akanametov/yolo-face/releases"
        )

    if args.video:
        video_paths = [resolve_path(args.video, input_dir)]
        if not video_paths[0].exists():
            sys.exit(
                f"[error] Video not found: {args.video}\n"
                f"  Looked in: ./{args.video}  and  {input_dir / Path(args.video).name}"
            )
    else:
        video_paths = discover_videos(input_dir)
        if not video_paths:
            sys.exit(
                f"[error] No videos found in: {input_dir}\n"
                f"  Supported extensions: {', '.join(sorted(VIDEO_EXTENSIONS))}"
            )

    face_model     = load_face_model(str(weights_path))
    emo_recognizer = load_emotion_model()

    print(f"[input] Processing {len(video_paths)} video(s) from: {input_dir}")
    all_dfs = []
    total_likes = 0
    for video_path in video_paths:
        likes = args.likes if args.likes is not None else synthesize_likes(video_path)
        total_likes += likes
        if args.likes is None:
            print(f"[likes] Synthesized {likes:,} likes for {video_path.name}")
        df = run_analysis_for_video(
            video_path=video_path,
            likes=likes,
            args=args,
            cfg=cfg,
            face_model=face_model,
            emo_recognizer=emo_recognizer,
        )
        all_dfs.append(df)

    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        combined_csv = Path(args.output) / "all_videos_emotions.csv"
        combined_csv.parent.mkdir(parents=True, exist_ok=True)
        combined_df.to_csv(combined_csv, index=False)
        print(f"[csv]  Saved combined CSV -> {combined_csv}")
        print_summary(combined_df)
        plot_histogram(
            combined_df,
            "all_videos",
            total_likes,
            args.output,
            cfg["show_plot"],
        )

    print(f"[done] Overall histogram outputs saved to: {args.output}/")
    return


if __name__ == "__main__":
    main()
