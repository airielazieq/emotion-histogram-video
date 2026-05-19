# Codebase Reference (Emotion Histogram Video)

_Last updated: 2026-05-15_

## 1) Repository Snapshot

- Primary implementation: `emotion_analyzer.py`
- Supporting files: `README.md`, `requirements.txt`, `.gitignore`
- Runtime directories:
- `videos/` input videos (ignored)
- `models/` face model weights (ignored)
- `output/` generated CSV/PNG artifacts (ignored)

## 2) Purpose

This project analyzes video frames to detect faces, infer the dominant emotion per sampled frame, and export:

- Per-frame binary emotion labels to CSV
- Emotion distribution histogram PNG
- Top-N emotionally expressive frames with annotations + a composite grid

## 3) End-to-End Pipeline

Implemented in `emotion_analyzer.py`:

1. Resolve input video path from direct path or `videos/`
2. Resolve YOLO weights path from direct path or `models/`
3. Load YOLO face detector (`ultralytics.YOLO`)
4. Load HSEmotion ONNX recognizer (`enet_b2_8`)
5. Sample frames at fixed target FPS (`FPS_TARGET = 2`)
6. For each sampled frame:
- Detect all faces
- Choose largest face only for CSV/histogram label
- Classify emotion on that crop
- Store one-hot row for `[angry, fear, happy, neutral, sad]`
- Compute expressiveness score for top-frame ranking
7. Save `<video>_emotions.csv`
8. Select top expressive frames with temporal spacing and annotate all detected faces in those selected frames
9. Save `<video>_top1..top5.png` and `<video>_top_frames.png`
10. Compute evaluation metrics from frame-level output
11. Save `<video>_evaluation_metrics.json` and `<video>_evaluation_metrics.md`
12. Plot and save `<video>_histogram.png`
13. Print terminal summary tables

## 4) Core Data Contracts

### Emotion vocabulary

Canonical output emotion set:

- `angry`, `fear`, `happy`, `neutral`, `sad`

HSEmotion 8-class outputs are mapped via `HSEMOTION_MAP`:

- `Anger`, `Contempt`, `Disgust` -> `angry`
- `Fear` -> `fear`
- `Happiness` -> `happy`
- `Neutral` -> `neutral`
- `Sadness` -> `sad`
- `Surprise` -> `neutral`

### CSV schema

Columns (fixed order):

- `video`, `likes`, `frame_idx`, `timestamp`, `faces_detected`, `angry`, `fear`, `happy`, `neutral`, `sad`

Behavior:

- Exactly one emotion column is set to `1` when a usable largest face exists.
- All emotion columns remain `0` if no face is detected (or crop is empty).

### Histogram calculations

- Left panel: raw count of each emotion from CSV one-hot columns
- Right panel: `%` = `emotion_count / faced_frames * 100`, where `faced_frames = count(faces_detected > 0)`

## 5) CLI Contract

`python emotion_analyzer.py --video <file> --likes <int> [--weights <file>] [--output <dir>] [--conf <float>] [--iou <float>]`

Runtime tuning can also be sourced from `.env` (or another file via `--env-file`), with CLI flags taking precedence.

Key `.env` parameters:

- `EHV_FPS_TARGET`
- `EHV_TOP_N`
- `EHV_MIN_GAP_RATIO`
- `EHV_CONF_THRESH`
- `EHV_IOU_THRESH`
- `EHV_DETECTOR_IMGSZ`
- `EHV_NON_NEUTRAL_BOOST`
- `EHV_EXTRA_FACE_BONUS`
- `EHV_SHOW_PLOT`

Arguments:

- `--video` required
- `--likes` required and must be `>= 0`
- `--weights` default `yolov12m-face.pt`
- `--output` default `output`
- `--conf` default `0.40`
- `--iou` default `0.45`

## 6) Important Implementation Notes

- `extract_frames()` uses `interval = round(src_fps / FPS_TARGET)` and samples by frame index modulo.
- Scoring for top frames (`score_frame`) boosts:
- non-neutral emotion (`+0.35` before scaling)
- multiple faces (`* (1 + 0.15 * (num_faces - 1))`)
- Top frame selection enforces minimum time gap:
- `max(video_max_timestamp * 0.10, 2.0)` seconds
- Top-frame rendering re-runs face detection and classifies each face (not just largest face).
- Evaluation metrics are computed from the final DataFrame and include:
- face-detection coverage
- one-hot label integrity and label coverage
- dominant emotion and distribution entropy
- engagement-normalized values (`likes_per_faced_frame`, `likes_per_non_neutral_frame`)

## 7) Findings and Risks (for future modifications)

### Functional issues

1. `--iou` argument is parsed but not wired through pipeline calls.
- `detect_faces` accepts `iou_thresh`, but `process_video()` and `save_top_frames()` only pass `conf_thresh`.
- Current behavior effectively always uses default `iou=0.45`.

2. `plot_histogram()` calls `plt.show()` unconditionally.
- In headless/server environments this may block or fail.

### Data/analysis caveats

3. Largest-face-only labeling may hide multi-person emotion context.
- CSV/histogram represent one dominant face per frame, not all faces.

4. Mapping `Surprise -> neutral` is a deliberate semantic collapse.
- This can mask surprise-heavy reactions in downstream analysis.

5. Fixed 2 FPS sampling may miss brief expressions.
- Useful for speed, but reduces temporal sensitivity.

### Performance/maintainability notes

6. Full frames are cached in `frames_dict` for all sampled frames.
- Needed for top-frame export, but memory usage scales with video length/resolution.

7. No automated tests present.
- Behavior changes should be validated with at least one known sample video.

## 8) Safe-Change Checklist

Before editing this codebase, verify:

1. Keep CSV column names/order stable unless intentionally versioning outputs.
2. Preserve emotion vocabulary and mapping assumptions unless analysis requirements change.
3. If changing detection/classification logic, re-check both:
- CSV generation path
- Top-frame rendering path
4. If introducing new CLI args, ensure they are actually propagated to call sites.
5. If running in non-GUI contexts, avoid mandatory `plt.show()`.
6. Keep path-resolution behavior (`videos/`, `models/`) intact for UX.

## 9) High-Value Next Refactors (when requested)

1. Wire `--iou` through `process_video()` and `save_top_frames()` into `detect_faces()`.
2. Add `--no-show` (or default non-interactive save-only mode) for histogram plotting.
3. Add minimal regression tests around:
- path resolution
- emotion mapping
- CSV schema/columns
4. Optionally support all-face aggregation mode in addition to largest-face mode.

## 10) Dependency Baseline

From `requirements.txt`:

- `ultralytics>=8.0.0`
- `opencv-python>=4.5.0`
- `numpy>=1.21.0`
- `pandas>=1.3.0`
- `matplotlib>=3.4.0`
- `onnxruntime>=1.12.0`
- `hsemotion-onnx>=0.3.0`

## 11) Git Ignore Behavior

Ignored artifacts include:

- Video assets in `videos/`
- Model weights (`*.pt`, `*.onnx`, `models/*.pt`, `models/*.onnx`)
- Generated outputs under `output/`
- Python env/build and IDE files
