# 🎯 AI-Based Real-Time Multi-Face Recognition System

A real-time, multi-face recognition system built with **InsightFace (SCRFD + ArcFace)**, **FAISS**, and **OpenCV** — optimised for **macOS Apple Silicon (M1/M2)**. Detects, tracks, and identifies multiple faces simultaneously from a live webcam feed with low latency using a background recognition worker thread.

---

## 🧠 System Architecture

```
Camera Feed
    │
    ▼
FaceDetector (SCRFD)        ← detects bounding boxes + 5-pt landmarks
    │
    ▼
IOUTracker                  ← assigns stable Track IDs across frames
    │
    ├──► RegistrationManager ← captures 20 images, generates embeddings, saves to FAISS
    │
    └──► RecognitionWorker   ← background thread: ArcFace → FAISS search → label tracks
                │
                ▼
           FaceIndex (FAISS IndexFlatIP)
                │
                ▼
           Drawer (OpenCV HUD + bounding boxes)
```

---

## ✨ Features

- **Multi-face detection** via SCRFD (buffalo_l) — handles multiple faces simultaneously
- **Landmark-aligned ArcFace embeddings** (512-dim, L2-normalised) for robust recognition
- **IOU-based tracker** assigns persistent Track IDs across frames without deep learning
- **FAISS IndexFlatIP** for fast cosine similarity search across all registered embeddings
- **Background recognition thread** — inference never blocks the main rendering loop
- **Live registration** — press `R` to register an unknown face in real time (20 images, blur-filtered)
- **On-screen HUD** — FPS, face count, registered people count, threshold display
- **Apple Silicon optimised** — runs entirely on CPU via ONNX Runtime (no CUDA required)

---

## 🗂️ Project Structure

```
face-recognition-system/
├── dataset/                   # Face images captured during registration
│   └── <person_name>/
│       ├── 1.jpg
│       └── ... (up to 20.jpg)
├── embeddings/
│   ├── face.index             # FAISS index (512-dim ArcFace embeddings)
│   └── names.pkl              # Parallel list of names for each embedding row
├── venv/                      # Python virtual environment
├── main.py                    # Single-file implementation — all components here
└── requirements.txt           # Python dependencies
```

---

## ⚙️ Tech Stack

| Component | Technology |
|---|---|
| Face Detection | InsightFace SCRFD (`buffalo_l`) |
| Face Recognition | ArcFace (`w600k_r50.onnx`) |
| Vector Search | FAISS `IndexFlatIP` (cosine similarity) |
| Tracking | Custom IOU-based multi-object tracker |
| Inference Runtime | ONNX Runtime (CPU — Apple Silicon compatible) |
| Camera & Drawing | OpenCV |
| Language | Python 3.10+ |

---

## 🚀 Getting Started

### Prerequisites

- macOS with Apple Silicon (M1/M2) or Intel
- Python 3.10+
- Webcam

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/sujalpapalkar/face-recognition-system.git
cd face-recognition-system

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note for Apple Silicon:** InsightFace will download the `buffalo_l` model bundle (~300MB) on first run to `~/.insightface/models/buffalo_l/`. This is a one-time download.

### Run

```bash
python main.py
```

---

## 🎮 Usage

| Key | Action |
|---|---|
| `R` | Register an unknown face (prompts for name in terminal) |
| `Q` | Quit the application |

### Registering a New Face

1. Position the person's face clearly in the camera frame.
2. Press `R` — the system detects the first UNKNOWN face.
3. Enter the person's name in the terminal and press Enter.
4. Slowly move the face to vary the angle — the system captures 20 quality images (blur-filtered).
5. Once complete, the face is registered and labelled in real time.

---

## 🔧 Configuration

All tuneable parameters are centralised in the `Config` dataclass at the top of `main.py`:

```python
@dataclass
class Config:
    # Recognition threshold (cosine similarity — raise to reduce false positives)
    REC_THRESH: float        = 0.4

    # Number of images captured per person during registration
    CAPTURE_COUNT: int       = 20

    # Blur filter — images below this Laplacian variance are discarded
    BLUR_THRESH: float       = 100.0

    # Minimum face bounding box side in pixels to accept during registration
    MIN_FACE_SIZE: int       = 80

    # Cooldown between re-recognition attempts per track (seconds)
    RECOGNITION_COOLDOWN: float = 1.0

    # IOU threshold for matching detections to existing tracks
    IOU_THRESH: float        = 0.3

    # Frames a track can go undetected before being dropped
    MAX_LOST_FRAMES: int     = 30
```

---

## 🧩 Key Components

### `FaceDetector`
Wraps InsightFace's SCRFD model. Returns bounding boxes, confidence scores, and 5-point facial landmarks for every detected face per frame.

### `IOUTracker`
Pure-Python IOU tracker. Matches new detections to existing tracks by bounding box overlap, assigns stable Track IDs, and drops tracks that haven't been matched for `MAX_LOST_FRAMES` frames.

### `ArcFaceEmbedder`
Loads `w600k_r50.onnx` from the buffalo_l bundle. Uses landmark-based alignment (`insightface.utils.face_align.norm_crop`) for full-frame inputs, and direct resize for cropped inputs (fallback / background worker).

### `FaceIndex`
FAISS `IndexFlatIP` store. Each registered person has up to 20 individual embeddings (no averaging) for better pose/lighting coverage. Persisted to `embeddings/face.index` + `embeddings/names.pkl`.

### `RegistrationManager`
Handles the live registration flow — quality-filters frames (blur check, minimum face size), generates embeddings, saves crops to `dataset/<name>/`, and inserts all embeddings into FAISS on completion.

### `RecognitionWorker`
Daemon thread that runs ArcFace + FAISS search off the main loop. Accepts frames via a bounded queue (drops if busy), respects per-track `RECOGNITION_COOLDOWN`, and pushes `(track_id, name, confidence)` results back.

---

## 📊 Performance

| Metric | Value (M1 MacBook Air) |
|---|---|
| Detection | SCRFD @ 640×640 input |
| Embedding dimension | 512-dim L2-normalised |
| Similarity metric | Cosine (inner product on normalised vectors) |
| Recognition threshold | 0.4 (configurable) |
| Images per person | 20 (multi-embedding, no averaging) |
| Recognition latency | Non-blocking (background thread) |

---

## 📦 Requirements

```
insightface
onnxruntime
faiss-cpu
opencv-python
numpy
```

> For Apple Silicon, install `onnxruntime` (not `onnxruntime-gpu`) — the CPU provider works correctly on M1/M2.

---

## 🛠️ Troubleshooting

**Camera not opening**
- Go to System Preferences → Privacy & Security → Camera and grant Terminal / VS Code access.

**ArcFace model not found**
- Run the detector at least once — it auto-downloads the buffalo_l bundle to `~/.insightface/models/`.

**Low FPS**
- Reduce `FRAME_WIDTH` / `FRAME_HEIGHT` in `Config`, or increase `RECOGNITION_COOLDOWN` to reduce background inference frequency.

**Too many false positives / negatives**
- Increase `REC_THRESH` (e.g. `0.5`) to be stricter, or decrease it (e.g. `0.35`) to be more lenient.

---

## 👨‍💻 Author

**Sujal Papalkar** — [@sujalpapalkar](https://github.com/sujalpapalkar)

