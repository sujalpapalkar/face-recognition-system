# =============================================================================
# AI-Based Real-Time Multi-Face Recognition System
# Platform: macOS Apple Silicon (M1/M2)
# =============================================================================

import os
import cv2
import numpy as np
import pickle
import threading
import queue
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# ── CONFIG ────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    # Paths
    DATASET_DIR: Path        = Path("dataset")
    EMBEDDINGS_DIR: Path     = Path("embeddings")
    INDEX_PATH: Path         = Path("embeddings/face.index")
    NAMES_PATH: Path         = Path("embeddings/names.pkl")

    # Camera
    CAMERA_INDEX: int        = 0
    FRAME_WIDTH: int         = 1280
    FRAME_HEIGHT: int        = 720
    TARGET_FPS: int          = 30

    # Detection (SCRFD)
    DET_SIZE: tuple          = (640, 640)       # SCRFD input size
    DET_THRESH: float        = 0.5              # detection confidence threshold
    NMS_THRESH: float        = 0.4              # non-max suppression threshold

    # Recognition (ArcFace)
    REC_THRESH: float        = 0.4             # cosine similarity threshold (known vs unknown)
    EMBED_DIM: int           = 512             # ArcFace embedding dimension
    RECOGNITION_COOLDOWN: float = 1.0          # seconds between re-recognition per track

    # Registration
    CAPTURE_COUNT: int       = 20              # images to capture per person
    BLUR_THRESH: float       = 100.0           # laplacian variance below this = blurry
    MIN_FACE_SIZE: int       = 80              # minimum face bbox side (px) to register

    # Tracker
    IOU_THRESH: float        = 0.3             # min IOU to match track to detection
    MAX_LOST_FRAMES: int     = 30              # frames before dropping a lost track

    # Display
    FONT: int                = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE: float        = 0.6
    FONT_THICKNESS: int      = 2

CFG = Config()

# Ensure required directories exist
CFG.DATASET_DIR.mkdir(exist_ok=True)
CFG.EMBEDDINGS_DIR.mkdir(exist_ok=True)


# ── DETECTOR ─────────────────────────────────────────────────────────────────

class FaceDetector:
    """
    SCRFD face detector via InsightFace.
    Detects multiple faces with bounding boxes and 5-point landmarks.
    """

    def __init__(self):
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load SCRFD model from InsightFace model zoo."""
        try:
            import insightface
            from insightface.app import FaceAnalysis

            print("[Detector] Loading SCRFD model...")
            # det_name='buffalo_sc' is lightweight SCRFD+ArcFace bundle
            # det_name='buffalo_l' is the larger, more accurate version
            self.app = FaceAnalysis(
                name="buffalo_l",
                allowed_modules=["detection"],   # detection only here; ArcFace loaded separately
                providers=["CPUExecutionProvider"]
            )
            self.app.prepare(ctx_id=0, det_size=CFG.DET_SIZE, det_thresh=CFG.DET_THRESH)
            print("[Detector] SCRFD model loaded successfully.")
        except Exception as e:
            print(f"[Detector] ERROR loading model: {e}")
            raise

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Detect all faces in a frame.

        Args:
            frame: BGR image (H, W, 3)

        Returns:
            List of dicts with keys:
                bbox  : [x1, y1, x2, y2] (int)
                score : float detection confidence
                kps   : (5, 2) landmark array or None
        """
        if frame is None or frame.size == 0:
            return []

        faces = self.app.get(frame)

        results = []
        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            results.append({
                "bbox":  [x1, y1, x2, y2],
                "score": float(face.det_score),
                "kps":   face.kps if hasattr(face, "kps") else None,
            })

        return results


# ── TRACKER ──────────────────────────────────────────────────────────────────

@dataclass
class Track:
    """Represents a single tracked face across frames."""
    track_id:    int
    bbox:        list[int]              # [x1, y1, x2, y2]
    name:        str        = "UNKNOWN"
    confidence:  float      = 0.0
    lost_frames: int        = 0         # frames since last matched detection
    last_seen:   float      = field(default_factory=time.time)
    last_recognized: float  = 0.0      # timestamp of last recognition attempt


class IOUTracker:
    """
    Simple IOU-based multi-face tracker.
    Assigns stable Track IDs across frames without deep learning.
    """

    def __init__(self):
        self._next_id: int       = 0
        self.tracks: list[Track] = []

    def _iou(self, boxA: list[int], boxB: list[int]) -> float:
        """Compute Intersection over Union between two bboxes [x1,y1,x2,y2]."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        inter = max(0, xB - xA) * max(0, yB - yA)
        if inter == 0:
            return 0.0

        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        union = areaA + areaB - inter

        return inter / union if union > 0 else 0.0

    def update(self, detections: list[dict]) -> list[Track]:
        """
        Match detections to existing tracks via IOU.

        Args:
            detections: list of dicts with 'bbox' key from FaceDetector

        Returns:
            Current list of active Track objects
        """
        matched_track_ids = set()
        matched_det_indices = set()

        # Match each detection to the best overlapping track
        for det_idx, det in enumerate(detections):
            best_iou   = CFG.IOU_THRESH
            best_track = None

            for track in self.tracks:
                iou = self._iou(det["bbox"], track.bbox)
                if iou > best_iou:
                    best_iou   = iou
                    best_track = track

            if best_track is not None:
                best_track.bbox        = det["bbox"]
                best_track.lost_frames = 0
                best_track.last_seen   = time.time()
                matched_track_ids.add(best_track.track_id)
                matched_det_indices.add(det_idx)

        # Create new tracks for unmatched detections
        for det_idx, det in enumerate(detections):
            if det_idx not in matched_det_indices:
                new_track = Track(
                    track_id = self._next_id,
                    bbox     = det["bbox"],
                )
                self._next_id += 1
                self.tracks.append(new_track)

        # Age unmatched tracks; remove stale ones
        for track in self.tracks:
            if track.track_id not in matched_track_ids:
                track.lost_frames += 1

        self.tracks = [
            t for t in self.tracks
            if t.lost_frames <= CFG.MAX_LOST_FRAMES
        ]

        return self.tracks


# ── ARCFACE ──────────────────────────────────────────────────────────────────

class ArcFaceEmbedder:
    """
    ArcFace face recognition model via InsightFace.
    Generates 512-dim L2-normalised embeddings from aligned face crops.
    """

    def __init__(self):
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load ArcFace (w600k_r50) from the already-downloaded buffalo_l bundle."""
        try:
            from insightface.model_zoo import get_model

            model_path = (
                Path.home()
                / ".insightface/models/buffalo_l/w600k_r50.onnx"
            )
            if not model_path.exists():
                raise FileNotFoundError(
                    f"ArcFace model not found at {model_path}. "
                    "Run the detector first to trigger the download."
                )

            print("[ArcFace] Loading ArcFace model...")
            self.model = get_model(str(model_path), providers=["CPUExecutionProvider"])
            self.model.prepare(ctx_id=0)
            print("[ArcFace] ArcFace model loaded successfully.")

        except Exception as e:
            print(f"[ArcFace] ERROR loading model: {e}")
            raise

    def _run_inference(self, face_img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Core inference: takes a BGR face crop, returns normalised (512,) embedding.
        Both public methods funnel through here.
        """
        try:
            resized = cv2.resize(face_img_bgr, (112, 112))
            rgb     = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            blob    = (rgb.astype(np.float32) - 127.5) / 128.0
            blob    = blob.transpose(2, 0, 1)[np.newaxis]   # (1, 3, 112, 112)

            # InsightFace exposes the raw ONNX session as model.session
            sess    = self.model.session
            inp     = sess.get_inputs()[0].name
            outputs = sess.run(None, {inp: blob})
            emb     = outputs[0][0]                          # (512,)

            norm = np.linalg.norm(emb)
            if norm == 0:
                return None
            return (emb / norm).astype(np.float32)
        except Exception as e:
            print(f"[ArcFace] Inference error: {e}")
            return None

    def get_embedding(self, frame: np.ndarray, kps: np.ndarray) -> Optional[np.ndarray]:
        """
        Generate embedding for a face in a full frame using its 5-point landmarks.
        Uses insightface's built-in alignment before running inference.

        Args:
            frame : full BGR frame
            kps   : (5, 2) landmark array from SCRFD

        Returns:
            Normalised (512,) float32 array, or None on failure
        """
        if kps is None:
            return None
        try:
            from insightface.utils import face_align
            # align_face returns a 112x112 BGR aligned crop
            aligned = face_align.norm_crop(frame, kps)
            return self._run_inference(aligned)
        except Exception as e:
            print(f"[ArcFace] Alignment error: {e}")
            return None

    def get_embedding_from_crop(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """
        Generate embedding from a pre-cropped face image (no landmarks needed).
        Used by the background recognition worker and registration fallback.

        Args:
            face_img: BGR face crop (any size — will be resized to 112x112)

        Returns:
            Normalised (512,) float32 array, or None on failure
        """
        return self._run_inference(face_img)


# ── FAISS ────────────────────────────────────────────────────────────────────

class FaceIndex:
    """
    FAISS-backed vector store for ArcFace embeddings.

    Storage layout:
        embeddings/face.index  - FAISS IndexFlatIP (inner product = cosine on L2-normed vecs)
        embeddings/names.pkl   - parallel list of names, one entry per embedding row

    One person has multiple embeddings (all 20 captured images stored separately).
    No averaging - more embeddings = better recall across poses/lighting.
    """

    def __init__(self):
        import faiss
        self.faiss = faiss

        self.index: Optional[object] = None   # faiss.IndexFlatIP
        self.names: list[str]        = []     # parallel to index rows

        self._load_or_create()

    def _load_or_create(self) -> None:
        """Load existing index from disk, or create a fresh empty one."""
        if CFG.INDEX_PATH.exists() and CFG.NAMES_PATH.exists():
            print("[FAISS] Loading existing index...")
            self.index = self.faiss.read_index(str(CFG.INDEX_PATH))
            with open(CFG.NAMES_PATH, "rb") as f:
                self.names = pickle.load(f)
            print(f"[FAISS] Loaded {self.index.ntotal} embeddings "
                  f"for {len(set(self.names))} person(s).")
        else:
            print("[FAISS] No existing index found. Creating fresh index.")
            self.index = self.faiss.IndexFlatIP(CFG.EMBED_DIM)
            self.names = []

    def save(self) -> None:
        """Persist index and name list to disk."""
        self.faiss.write_index(self.index, str(CFG.INDEX_PATH))
        with open(CFG.NAMES_PATH, "wb") as f:
            pickle.dump(self.names, f)

    def add(self, name: str, embeddings: list[np.ndarray]) -> None:
        """
        Add all embeddings for one person and save immediately.

        Args:
            name       : person's name string
            embeddings : list of (512,) float32 normalised vectors
        """
        if not embeddings:
            return

        matrix = np.stack(embeddings).astype(np.float32)  # (N, 512)
        self.index.add(matrix)
        self.names.extend([name] * len(embeddings))
        self.save()
        print(f"[FAISS] Added {len(embeddings)} embeddings for '{name}'. "
              f"Index total: {self.index.ntotal}")

    def search(self, embedding: np.ndarray) -> tuple[str, float]:
        """
        Find the closest known face to a query embedding.

        Args:
            embedding: (512,) float32 normalised vector

        Returns:
            (name, similarity) - name is 'UNKNOWN' if below threshold
        """
        if self.index.ntotal == 0:
            return "UNKNOWN", 0.0

        query = embedding.reshape(1, -1).astype(np.float32)
        similarities, indices = self.index.search(query, k=1)

        sim = float(similarities[0][0])
        idx = int(indices[0][0])

        if idx < 0 or sim < CFG.REC_THRESH:
            return "UNKNOWN", sim

        return self.names[idx], sim

    def registered_count(self) -> int:
        """Return number of unique registered people."""
        return len(set(self.names))


# ── REGISTRATION ─────────────────────────────────────────────────────────────

class RegistrationManager:
    """
    Handles registering new faces from the live camera feed.

    Flow:
        1. User presses R when an UNKNOWN face is visible.
        2. Console asks for the person's name.
        3. System captures CAPTURE_COUNT good frames (non-blurry, large enough).
        4. Saves face crops to dataset/<name>/ as 1.jpg ... 20.jpg.
        5. Generates ArcFace embeddings for each image.
        6. Inserts all embeddings into FAISS index.
        7. Updates the track label to the new name immediately.
    """

    def __init__(self, embedder: ArcFaceEmbedder, face_index: FaceIndex):
        self.embedder    = embedder
        self.face_index  = face_index

        self.is_active   = False     # currently capturing?
        self.target_name = ""
        self.target_bbox: Optional[list[int]] = None

        self._captured_imgs:   list[np.ndarray] = []
        self._captured_embeds: list[np.ndarray] = []

    # ── Quality checks ────────────────────────────────────────────────────────

    def _is_blurry(self, img: np.ndarray) -> bool:
        """Return True if Laplacian variance is below blur threshold."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var()) < CFG.BLUR_THRESH

    def _is_too_small(self, bbox: list[int]) -> bool:
        """Return True if the face bbox is smaller than MIN_FACE_SIZE on either side."""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        return w < CFG.MIN_FACE_SIZE or h < CFG.MIN_FACE_SIZE

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self, name: str, bbox: list[int]) -> None:
        """Begin a new registration session for the given name."""
        self.target_name      = name.strip()
        self.target_bbox      = bbox
        self._captured_imgs   = []
        self._captured_embeds = []
        self.is_active        = True
        print(f"[Registration] Starting capture for '{self.target_name}' "
              f"(need {CFG.CAPTURE_COUNT} images)...")

    def process_frame(
        self,
        frame: np.ndarray,
        detections: list[dict],
    ) -> Optional[str]:
        """
        Called every frame while registration is active.
        Tries to capture one good face image per call.

        Returns:
            Completed person's name when CAPTURE_COUNT images are done, else None.
        """
        if not self.is_active:
            return None

        # Find the detection closest to the target bbox
        best_det = self._find_closest_detection(detections)
        if best_det is None:
            return None

        bbox = best_det["bbox"]
        kps  = best_det.get("kps")

        if self._is_too_small(bbox):
            return None

        # Crop face from frame
        x1, y1, x2, y2 = bbox
        # add small padding
        pad = 10
        x1c = max(0, x1 - pad)
        y1c = max(0, y1 - pad)
        x2c = min(frame.shape[1], x2 + pad)
        y2c = min(frame.shape[0], y2 + pad)
        crop = frame[y1c:y2c, x1c:x2c]

        if crop.size == 0:
            return None

        if self._is_blurry(crop):
            return None

        # Generate embedding
        if kps is not None:
            embedding = self.embedder.get_embedding(frame, kps)
        else:
            embedding = self.embedder.get_embedding_from_crop(crop)

        if embedding is None:
            return None

        # Save image to dataset
        person_dir = CFG.DATASET_DIR / self.target_name
        person_dir.mkdir(parents=True, exist_ok=True)
        img_num    = len(self._captured_imgs) + 1
        img_path   = person_dir / f"{img_num}.jpg"
        cv2.imwrite(str(img_path), crop)

        self._captured_imgs.append(crop)
        self._captured_embeds.append(embedding)

        count = len(self._captured_imgs)
        print(f"[Registration] Captured {count}/{CFG.CAPTURE_COUNT} for '{self.target_name}'")

        if count >= CFG.CAPTURE_COUNT:
            return self._finish()

        return None

    def _finish(self) -> str:
        """Finalise registration: add all embeddings to FAISS and reset state."""
        print(f"[Registration] Adding {len(self._captured_embeds)} embeddings "
              f"for '{self.target_name}' to index...")
        self.face_index.add(self.target_name, self._captured_embeds)

        name = self.target_name
        self.is_active        = False
        self.target_name      = ""
        self.target_bbox      = None
        self._captured_imgs   = []
        self._captured_embeds = []

        print(f"[Registration] '{name}' registered successfully!")
        return name

    def cancel(self) -> None:
        """Abort an in-progress registration."""
        print(f"[Registration] Cancelled registration for '{self.target_name}'.")
        self.is_active        = False
        self.target_name      = ""
        self._captured_imgs   = []
        self._captured_embeds = []

    def progress(self) -> int:
        """Return number of images captured so far."""
        return len(self._captured_imgs)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _find_closest_detection(self, detections: list[dict]) -> Optional[dict]:
        """Return the detection with highest IOU against the target bbox."""
        if not detections or self.target_bbox is None:
            return detections[0] if detections else None

        best_iou = -1.0
        best_det = None
        ax1, ay1, ax2, ay2 = self.target_bbox

        for det in detections:
            bx1, by1, bx2, by2 = det["bbox"]
            ix1 = max(ax1, bx1)
            iy1 = max(ay1, by1)
            ix2 = min(ax2, bx2)
            iy2 = min(ay2, by2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter == 0:
                continue
            areaA = (ax2 - ax1) * (ay2 - ay1)
            areaB = (bx2 - bx1) * (by2 - by1)
            iou   = inter / (areaA + areaB - inter)
            if iou > best_iou:
                best_iou = iou
                best_det = det

        return best_det


# ── DRAWING ──────────────────────────────────────────────────────────────────

class Drawer:
    """All OpenCV drawing helpers. Keeps drawing logic out of the main loop."""

    # Colours (BGR)
    GREEN  = (0,   220,  0)
    RED    = (0,   0,    220)
    CYAN   = (220, 220,  0)
    WHITE  = (255, 255,  255)
    BLACK  = (0,   0,    0)
    YELLOW = (0,   200,  200)

    @staticmethod
    def _label_bg(
        frame: np.ndarray,
        text: str,
        x: int,
        y: int,
        color: tuple,
    ) -> None:
        """Draw a filled rectangle behind text for readability."""
        (tw, th), _ = cv2.getTextSize(
            text, CFG.FONT, CFG.FONT_SCALE, CFG.FONT_THICKNESS
        )
        cv2.rectangle(frame, (x, y - th - 6), (x + tw + 4, y + 2), Drawer.BLACK, -1)
        cv2.putText(
            frame, text, (x + 2, y - 2),
            CFG.FONT, CFG.FONT_SCALE, color, CFG.FONT_THICKNESS, cv2.LINE_AA
        )

    @classmethod
    def draw_track(
        cls,
        frame: np.ndarray,
        track: "Track",
        is_registering: bool = False,
    ) -> None:
        """
        Draw bounding box + label for one track.

        Colours:
            Green  — recognised person
            Red    — UNKNOWN
            Cyan   — recognition in progress (just detected, not yet identified)
        """
        x1, y1, x2, y2 = track.bbox

        if is_registering:
            color = cls.CYAN
            label = f"Track{track.track_id} | Registering..."
        elif track.name == "UNKNOWN":
            color = cls.RED
            label = f"Track{track.track_id} | UNKNOWN"
        else:
            color = cls.GREEN
            conf_pct = int(track.confidence * 100)
            label = f"Track{track.track_id} | {track.name} {conf_pct}%"

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label above box (clamp so it doesn't go off-screen)
        label_y = max(y1 - 8, 20)
        cls._label_bg(frame, label, x1, label_y, color)

    @classmethod
    def draw_hud(
        cls,
        frame: np.ndarray,
        fps: float,
        face_count: int,
        registered_count: int,
        registration_active: bool,
        reg_progress: int,
        reg_name: str,
    ) -> None:
        """
        Draw top-left HUD: FPS, face count, registered count, detector name, threshold.
        Draw bottom-left status when registration is active.
        """
        lines = [
            f"FPS: {fps:.1f}",
            f"Faces: {face_count}",
            f"Registered: {registered_count}",
            f"Detector: SCRFD  |  Recogniser: ArcFace",
            f"Threshold: {CFG.REC_THRESH:.2f}",
        ]
        for i, line in enumerate(lines):
            y = 28 + i * 26
            cls._label_bg(frame, line, 10, y, cls.WHITE)

        # Registration progress banner at bottom
        if registration_active:
            msg = f"Registering '{reg_name}'  {reg_progress}/{CFG.CAPTURE_COUNT}  —  move slowly"
            h = frame.shape[0]
            cls._label_bg(frame, msg, 10, h - 16, cls.CYAN)

        # Key hint bottom-right
        hint = "R — register unknown face   |   Q — quit"
        tw, _ = cv2.getTextSize(hint, CFG.FONT, 0.5, 1)[0], None
        x_hint = frame.shape[1] - 480
        cls._label_bg(frame, hint, max(x_hint, 10), frame.shape[0] - 16, cls.YELLOW)


# ── HELPERS ──────────────────────────────────────────────────────────────────

class RecognitionWorker:
    """
    Background thread that runs ArcFace + FAISS search so the main loop
    is never blocked by inference.

    The main loop pushes (frame, detections) onto the input queue.
    Results come back on the output queue as list of (track_id, name, confidence).
    """

    def __init__(self, embedder: ArcFaceEmbedder, face_index: FaceIndex):
        self.embedder   = embedder
        self.face_index = face_index

        self._in_q:  queue.Queue = queue.Queue(maxsize=2)
        self._out_q: queue.Queue = queue.Queue()
        self._stop   = threading.Event()

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray, tracks: list["Track"]) -> None:
        """Non-blocking submit. Drops frame if worker is busy."""
        try:
            self._in_q.put_nowait((frame.copy(), tracks))
        except queue.Full:
            pass

    def results(self) -> list[tuple[int, str, float]]:
        """Drain all pending results. Returns list of (track_id, name, conf)."""
        out = []
        while True:
            try:
                out.append(self._out_q.get_nowait())
            except queue.Empty:
                break
        return out

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                frame, tracks = self._in_q.get(timeout=0.1)
            except queue.Empty:
                continue

            now = time.time()
            for track in tracks:
                # Skip if recognised recently (cooldown)
                if now - track.last_recognized < CFG.RECOGNITION_COOLDOWN:
                    continue

                # Find matching detection kps by bbox proximity — we only have
                # the track object here, so we re-detect landmarks from the crop
                x1, y1, x2, y2 = track.bbox
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)
                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                embedding = self.embedder.get_embedding_from_crop(crop)
                if embedding is None:
                    continue

                name, conf = self.face_index.search(embedding)
                track.last_recognized = now
                self._out_q.put((track.track_id, name, conf))


def open_camera() -> cv2.VideoCapture:
    """Open the default camera with preferred resolution."""
    cap = cv2.VideoCapture(CFG.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CFG.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          CFG.TARGET_FPS)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera index {CFG.CAMERA_INDEX}. "
            "Check camera permissions in System Preferences > Privacy > Camera."
        )
    return cap

# ── MAIN LOOP ────────────────────────────────────────────────────────────────

def main() -> None:
    # ── Initialise all components ─────────────────────────────────────────────
    print("[Init] Starting Face Recognition System...")

    detector     = FaceDetector()
    embedder     = ArcFaceEmbedder()
    tracker      = IOUTracker()
    face_index   = FaceIndex()
    registration = RegistrationManager(embedder, face_index)
    worker       = RecognitionWorker(embedder, face_index)
    drawer       = Drawer()

    print(f"[Init] Registered people: {face_index.registered_count()}")

    cap = open_camera()
    print("[Init] Camera opened. Press R to register | Q to quit.")

    # ── FPS tracking ──────────────────────────────────────────────────────────
    fps        = 0.0
    frame_time = time.time()

    # ── Main loop ─────────────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[Main] Failed to read frame. Retrying...")
            time.sleep(0.05)
            continue

        # FPS
        now        = time.time()
        fps        = 0.9 * fps + 0.1 * (1.0 / max(now - frame_time, 1e-6))
        frame_time = now

        # ── Detection ─────────────────────────────────────────────────────────
        detections = detector.detect(frame)

        # ── Tracking ──────────────────────────────────────────────────────────
        tracks = tracker.update(detections)

        # ── Registration (if active) ──────────────────────────────────────────
        if registration.is_active:
            completed_name = registration.process_frame(frame, detections)
            if completed_name:
                # Update the track that was just registered
                for t in tracks:
                    t.name       = completed_name
                    t.confidence = 1.0

        # ── Background recognition ────────────────────────────────────────────
        if tracks and not registration.is_active:
            worker.submit(frame, tracks)

        # Apply recognition results to tracks
        for track_id, name, conf in worker.results():
            for t in tracks:
                if t.track_id == track_id:
                    t.name       = name
                    t.confidence = conf
                    break

        # ── Drawing ───────────────────────────────────────────────────────────
        for track in tracks:
            is_reg_target = (
                registration.is_active
                and registration.target_bbox is not None
            )
            drawer.draw_track(frame, track, is_registering=is_reg_target)

        drawer.draw_hud(
            frame,
            fps            = fps,
            face_count     = len(tracks),
            registered_count = face_index.registered_count(),
            registration_active = registration.is_active,
            reg_progress   = registration.progress(),
            reg_name       = registration.target_name,
        )

        cv2.imshow("Face Recognition", frame)

        # ── Key handling ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("[Main] Quit requested.")
            break

        elif key == ord('r') and not registration.is_active:
            # Find the first UNKNOWN track to register
            unknown_tracks = [t for t in tracks if t.name == "UNKNOWN"]
            if not unknown_tracks:
                print("[Main] No UNKNOWN face visible. Show an unregistered face first.")
            else:
                # Prompt for name in console (non-blocking via thread)
                target = unknown_tracks[0]

                def _ask_name(track: Track) -> None:
                    time.sleep(0.1)   # let any buffered newline flush first
                    print("\n[Registration] Type the person's name and press Enter: ", end="", flush=True)
                    try:
                        name = input().strip()
                    except EOFError:
                        name = ""
                    if name:
                        registration.start(name, track.bbox)
                    else:
                        print("[Main] Empty name — registration cancelled.")

                threading.Thread(target=_ask_name, args=(target,), daemon=True).start()

    # ── Cleanup ───────────────────────────────────────────────────────────────
    worker.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("[Main] Shutdown complete.")


if __name__ == "__main__":
    main()