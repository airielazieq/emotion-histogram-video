# Video Emotion Analyzer

Analyzes facial emotions in videos and maps them per-frame to a CSV, then plots a histogram of overall emotion distribution. Built as part of a Final Year Project studying the relationship between viewer emotions and social media engagement (likes).

---

## How It Works

```
Video file
    │
    ▼
Extract frames @ 2 fps (OpenCV)
    │
    ▼
Detect faces (Ultralytics YOLO face model)
    │
    ▼
Classify emotion on largest face (HSEmotion — EfficientNet-B2)
    │
    ▼
Binary emotion flags per frame → pandas DataFrame → CSV
    │
    ▼
Histogram plot (counts + percentages)
```

**Emotions detected:** `anger`, `contempt`, `disgust`, `fear`, `happiness`, `neutral`, `sadness`, `surprise`

Each frame produces a binary row — `1` if that emotion is dominant on the face that frame, `0` otherwise.

---

## Project Structure

```
.
├── emotion_analyzer.py   # Main script
├── requirements.txt
├── models/               # Place .pt face model weights here
│   └── yolov12m-face.pt  # (not tracked by git)
├── videos/               # Place input videos here
│   └── myvideo.mp4       # (not tracked by git)
└── output/               # Generated CSVs and histogram PNGs (not tracked)
```

---

## Setup

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Download a YOLO face model**

Place the `.pt` file inside the `models/` folder.

| Model | Size | Speed | Accuracy |
|---|---|---|---|
| `yolov8n-face.pt` | 6 MB | Fastest | Good |
| `yolov8s-face.pt` | 22 MB | Fast | Better |
| `yolov12m-face.pt` | 42 MB | Moderate | Best |

Download from: https://github.com/akanametov/yolo-face/releases

The emotion model (`enet_b2_8`) downloads automatically (~25 MB) on first run.

---

## Usage

By default, the script batch-processes videos from:

```text
C:\Users\PC04\Desktop\video-download-fyp\downloads
```

Run without `--video` to process every supported video in that folder. Likes are synthesized deterministically until real like labels are available:

```bash
python emotion_analyzer.py
```

You can still analyze one video and/or provide real likes:

```bash
python emotion_analyzer.py --video myvideo.mp4 --likes 4200
```

The script searches the input directory automatically. Same for weights in `models/`.

**All arguments:**

| Argument | Default | Description |
|---|---|---|
| `--input-dir` | `C:\Users\PC04\Desktop\video-download-fyp\downloads` | Directory used for batch input |
| `--video` | *(optional)* | Video filename or path |
| `--likes` | *(optional)* | Number of likes; omitted means synthesize likes |
| `--weights` | `yolov12m-face.pt` | YOLO face model filename or path |
| `--output` | `output` | Output directory |
| `--conf` | `0.40` | Face detection confidence threshold |
| `--iou` | `0.45` | NMS IoU threshold |

---

## Output

For each video, the per-frame CSV, metrics, and top-frame images are saved to `output/`. Histograms are generated once after all videos are processed, using the combined rows from every video.

**`<video_name>_emotions.csv`** — per-frame emotion table. Emotion columns count all classified faces in the frame, while `dominant_*` columns store the single dominant emotion for that frame:

| video | likes | frame_idx | timestamp | faces_detected | faces_classified | happiness | neutral | dominant_emotion | dominant_happiness |
|---|---|---|---|---|---|---|---|---|---|
| myvideo | 4200 | 0 | 0.0 | 2 | 2 | 1 | 1 | happiness | 1 |

**`all_videos_emotions.csv`** — combined per-frame emotion table across all processed videos.

**`all_videos_all_emotions_histogram.png`** — all emotions captured across all classified faces, totalled up across every video.

**`all_videos_dominant_emotion_histogram.png`** — dominant emotion per frame across every video.

---

## Model & Dataset Choices

### Face Detection — Ultralytics YOLO (YOLOv8–v12)

The system accepts any Ultralytics-compatible face model. YOLOv12m-face is used by default as it offers the best accuracy-to-speed tradeoff for real-world video at medium resolution (1080p).

### Emotion Recognition — HSEmotion (EfficientNet-B2, AffectNet)

Three candidate emotion datasets were evaluated before settling on AffectNet:

#### FER+ (Microsoft, 2016)
- 35k images, 8 classes, re-annotated FER2013 with 10 crowdworkers per image
- **Rejected** — fear class is only ~4% of training data; model achieves ~30–40% recall on fear and almost always confuses it with "surprise". In practice, fear is never predicted.

#### FER2013 (ICML 2013)
- 35k images, 7 classes, web-scraped via Google Image Search
- Fear is ~9% of training data — better than FER+, but still heavily imbalanced vs happiness (29%)
- Fear accuracy ~45–55%; fear-surprise confusion remains high
- Low image quality (48×48 grayscale, noisy labels)
- **Rejected** — marginal improvement over FER+ but same structural problem

#### AffectNet (ICCV 2017) — ✓ Selected
- ~450k real-world images, manually annotated by experts
- Substantially more balanced class distribution across all 8 emotions
- Fear accuracy ~65–70% with proper fear/surprise discrimination
- EfficientNet-B2 (`enet_b2_8`) trained on AffectNet is delivered via the `hsemotion-onnx` package
- No TensorFlow dependency — runs via ONNX Runtime

The key failure mode of FER+ and FER2013 for this project: fear and surprise share near-identical facial action units (AU1+2+5 raised brows, AU27 open mouth). A model with insufficient fear training samples collapses the two classes, and any downstream mapping of surprise→neutral silently erases all fear signal.

---

## Requirements

```
ultralytics>=8.0.0
opencv-python>=4.5.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
onnxruntime>=1.12.0
hsemotion-onnx>=0.3.0
```

Python 3.9+ recommended. No TensorFlow required.
