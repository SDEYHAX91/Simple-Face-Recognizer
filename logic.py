
import os
import numpy as np
import cv2
from PIL import Image, ImageTk
import random
import string
from datetime import datetime
import pickle
import faiss

class FaceVectorDB:
    """FAISS-backed vector database for face embeddings."""

    DIM = 512
    DB_FILE = "face_db.pkl"
    INDEX_FILE = "face_index.faiss"

    def __init__(self):
        self.index = None
        self.metadata: list[dict] = []   # [{name, timestamp, embedding_id}, ...]
        self._load()

    # ── persistence ──────────────────────────────────────────────────────────
    def _load(self):
        if os.path.exists(self.INDEX_FILE) and os.path.exists(self.DB_FILE):
            try:
                self.index = faiss.read_index(self.INDEX_FILE)
                with open(self.DB_FILE, "rb") as f:
                    self.metadata = pickle.load(f)
                print(f"[DB] Loaded {self.index.ntotal} vectors for "
                      f"{len(set(m['name'] for m in self.metadata))} identities.")
                return
            except Exception as e:
                print(f"[DB] Load failed ({e}), starting fresh.")
        self._init_index()

    def _init_index(self):
        # L2-normalised embeddings → use IndexFlatIP (cosine similarity via dot product)
        self.index = faiss.IndexFlatIP(self.DIM)
        self.metadata = []

    def save(self):
        faiss.write_index(self.index, self.INDEX_FILE)
        with open(self.DB_FILE, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"[DB] Saved {self.index.ntotal} vectors.")

    # ── CRUD ──────────────────────────────────────────────────────────────────
    @staticmethod
    def generate_person_id() -> str:
        """Generate a random 8-character alphanumeric ID prefixed with 'ID-'."""
        chars = string.ascii_uppercase + string.digits
        suffix = ''.join(random.choices(chars, k=8))
        return f"ID-{suffix}"

    def add_embeddings(self, name: str, embeddings: np.ndarray,
                       person_id: str = None):
        """Add N×512 normalised embeddings; returns (count added, person_id)."""
        assert embeddings.ndim == 2 and embeddings.shape[1] == self.DIM
        emb_f32 = embeddings.astype(np.float32)
        # Extra safety normalisation
        norms = np.linalg.norm(emb_f32, axis=1, keepdims=True) + 1e-8
        emb_f32 = emb_f32 / norms
        start_id = self.index.ntotal
        self.index.add(emb_f32)
        ts = datetime.now().isoformat()
        if person_id is None:
            person_id = self.generate_person_id()
        for i in range(len(emb_f32)):
            self.metadata.append({
                "name": name,
                "person_id": person_id,
                "timestamp": ts,
                "embedding_id": start_id + i,
            })
        self.save()
        return len(emb_f32), person_id

    def search(self, query: np.ndarray, top_k: int = 5, threshold: float = 0.4):
        """
        Returns list of (name, person_id, score) tuples above threshold.
        query: 1-D array of 512 floats.
        """
        if self.index.ntotal == 0:
            return []
        q = query.astype(np.float32).reshape(1, -1)
        q /= np.linalg.norm(q) + 1e-8
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            if score >= threshold:
                m = self.metadata[idx]
                results.append((m["name"], m.get("person_id", "N/A"), float(score)))
        return results

    def list_identities(self) -> list[dict]:
        """Return sorted list of unique identities with their person_id."""
        seen = {}
        for m in self.metadata:
            name = m["name"]
            if name not in seen:
                seen[name] = m.get("person_id", "N/A")
        return sorted([{"name": k, "person_id": v} for k, v in seen.items()],
                      key=lambda x: x["name"])

    def count_for(self, name: str) -> int:
        return sum(1 for m in self.metadata if m["name"] == name)

    def delete_identity(self, name: str):
        """Rebuild index without the given identity."""
        keep_ids = [i for i, m in enumerate(self.metadata) if m["name"] != name]
        if not keep_ids:
            self._init_index()
            self.save()
            return
        # Retrieve kept vectors
        keep_ids_arr = np.array(keep_ids, dtype=np.int64)
        kept_vecs = faiss.rev_swig_ptr(self.index.get_xb(),
                                        self.index.ntotal * self.DIM
                                        ).reshape(self.index.ntotal, self.DIM)[keep_ids_arr]
        new_meta = [self.metadata[i] for i in keep_ids]
        self._init_index()
        self.index.add(kept_vecs.astype(np.float32))
        for i, m in enumerate(new_meta):
            m["embedding_id"] = i
        self.metadata = new_meta
        self.save()


# ─── Face Pipeline ────────────────────────────────────────────────────────────
class FacePipeline:
    """
    Wraps Haar Cascade detection + MediaPipe 5-landmark alignment + ArcFace R50 ONNX.
    """

    ARCFACE_INPUT_SIZE = (112, 112)
    # ArcFace canonical 5-point template (112×112 space) — exact InsightFace values
    REF_LANDMARKS = np.array([
        [38.2946, 51.6963],   # left eye
        [73.5318, 51.5014],   # right eye   ← Y differs from symmetric version
        [56.0252, 71.7366],   # nose tip
        [41.5493, 92.3655],   # left mouth corner
        [70.7299, 92.2041],   # right mouth corner  ← Y differs from symmetric version
    ], dtype=np.float32)

    def __init__(self, arcface_model_path: str = "w600k_mbf.onnx",
                 landmarker_path: str = "face_landmarker.task"):
        self.haar_cascade = None
        self.face_landmarker = None
        self.arc_session = None
        self._load_haar_cascade()
        self._load_mediapipe(landmarker_path)
        self._load_arcface(arcface_model_path)

    def _load_haar_cascade(self):
        """Load OpenCV's built-in frontalface Haar Cascade (no external model file needed)."""
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar_cascade = cv2.CascadeClassifier(cascade_path)
            if self.haar_cascade.empty():
                raise RuntimeError("CascadeClassifier is empty — XML not found.")
            print(f"[Pipeline] Haar Cascade loaded from '{cascade_path}'.")
        except Exception as e:
            print(f"[Pipeline] Haar Cascade load error: {e}")

    def _load_mediapipe(self, landmarker_path: str):
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            base_opts = mp_python.BaseOptions(
                model_asset_path=landmarker_path
            )
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_opts,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                running_mode=mp_vision.RunningMode.IMAGE,   # per-frame mode
            )
            self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            print(f"[Pipeline] MediaPipe FaceLandmarker loaded from '{landmarker_path}'.")
        except Exception as e:
            print(f"[Pipeline] MediaPipe FaceLandmarker error: {e}")

    def _load_arcface(self, path):
        try:
            import onnxruntime as ort
            providers = ["CPUExecutionProvider"]
            self.arc_session = ort.InferenceSession(path, providers=providers)
            self.arc_input_name = self.arc_session.get_inputs()[0].name
            print(f"[Pipeline] ArcFace ONNX loaded from '{path}'.")
        except Exception as e:
            print(f"[Pipeline] ArcFace load error: {e}")

    # ── detection ─────────────────────────────────────────────────────────────
    def detect_face(self, frame: np.ndarray):
        """Returns (x1,y1,x2,y2) of the largest face detected by Haar Cascade, or None."""
        if self.haar_cascade is None:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # improve contrast for detection
        faces = self.haar_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return None
        # Pick the largest face by area
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        return (x, y, x + w, y + h)

    # ── landmarks ─────────────────────────────────────────────────────────────
    def get_5_landmarks(self, frame: np.ndarray, box):

        if self.face_landmarker is None:
            return None

        import mediapipe as mp

        # ── crop to detected face region ─────────────────────────────────────
        x1, y1, x2, y2 = box
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        ch, cw = crop.shape[:2]

        # ── run FaceLandmarker on crop ────────────────────────────────────────
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        detection = self.face_landmarker.detect(mp_img)
        if not detection.face_landmarks:
            return None
        lms = detection.face_landmarks[0]   # list of NormalizedLandmark

        # ── helper: centroid of landmark cluster (from landmarks.py) ──────────
        def _centroid(indices):
            pts = np.array([(lms[i].x * cw, lms[i].y * ch) for i in indices])
            return pts.mean(axis=0)   # (x, y) in crop coords

        def _point(idx):
            return np.array([lms[idx].x * cw, lms[idx].y * ch])

        # ── 5-point extraction (478-point FaceLandmarker topology) ───────────
        # Left eye centre  — inner/outer corners + top/bottom arcs
        LEFT_EYE  = [33, 133, 160, 159, 158, 144, 145, 153]
        # Right eye centre
        RIGHT_EYE = [362, 263, 387, 386, 385, 373, 374, 380]
        # Nose tip
        NOSE_TIP  = 4
        # Mouth corners — single stable indices
        LEFT_MOUTH  = 61
        RIGHT_MOUTH = 291

        left_eye   = _centroid(LEFT_EYE)
        right_eye  = _centroid(RIGHT_EYE)
        nose       = _point(NOSE_TIP)
        left_mouth = _point(LEFT_MOUTH)
        right_mouth = _point(RIGHT_MOUTH)

        # ── convert crop coords → full-frame coords ───────────────────────────
        offset = np.array([x1, y1], dtype=np.float32)
        pts = np.array([
            left_eye, right_eye, nose, left_mouth, right_mouth
        ], dtype=np.float32) + offset

        return pts   # shape (5, 2)

    # ── alignment ─────────────────────────────────────────────────────────────
    def align_face(self, frame: np.ndarray, landmarks_5: np.ndarray):
        """
        Align face to 112×112 using 5-point landmarks.

        Mirrors alignment.py exactly:
          cv2.estimateAffinePartial2D(src → dst=ARC_FACE_TEMPLATE)
          then cv2.warpAffine to 112×112.

        Returns (aligned_bgr, M) — or (None, None) if transform estimation fails.
        """
        src = landmarks_5.astype(np.float32)          # (5, 2) full-frame pts
        dst = self.REF_LANDMARKS.copy()                # (5, 2) 112×112 template
        M, _ = cv2.estimateAffinePartial2D(src, dst)
        if M is None:
            return None, None
        aligned = cv2.warpAffine(frame, M, (112, 112))
        return aligned, M

    # ── embedding ─────────────────────────────────────────────────────────────
    def get_embedding(self, aligned_bgr: np.ndarray) -> np.ndarray:
        """Returns normalised 512-D embedding."""
        if self.arc_session is None:
            # Fallback: random unit vector for demo/testing
            v = np.random.randn(512).astype(np.float32)
            return v / (np.linalg.norm(v) + 1e-8)
        img = aligned_bgr.astype(np.float32)
        img = (img - 127.5) / 128.0               # ArcFace normalisation
        img = img.transpose(2, 0, 1)[np.newaxis]   # NCHW
        emb = self.arc_session.run(None, {self.arc_input_name: img})[0][0]
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        return emb.astype(np.float32)

    # ── full pipeline ─────────────────────────────────────────────────────────
    def process_frame(self, frame: np.ndarray):
        """
        Returns dict with keys: box, landmarks, aligned, embedding, or None.
        """
        box = self.detect_face(frame)
        if box is None:
            return None
        lms = self.get_5_landmarks(frame, box)
        if lms is None:
            return {"box": box, "landmarks": None, "aligned": None, "embedding": None}
        aligned, M = self.align_face(frame, lms)
        if aligned is None:
            return {"box": box, "landmarks": lms, "aligned": None, "embedding": None}
        emb = self.get_embedding(aligned)
        return {"box": box, "landmarks": lms, "aligned": aligned, "embedding": emb}
