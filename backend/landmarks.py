"""MediaPipe Face Landmarker (Apache-2.0): 478 landmarks + blendshapes per image."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_MODEL = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"


@dataclass
class FaceDet:
    ok: bool
    pts: np.ndarray | None = None          # (478,2) pixel coords
    z: np.ndarray | None = None            # (478,) relative depth (pixels)
    blend: dict = field(default_factory=dict)
    matrix: np.ndarray | None = None       # 4x4 facial transformation matrix


class Landmarker:
    def __init__(self, model_path: Path = _MODEL):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._lock = threading.Lock()

    def detect(self, bgr: np.ndarray) -> FaceDet:
        """Full image first; if no face (small face in a wide shot), search enlarged crops."""
        d = self._detect(bgr)
        if d.ok:
            return d
        H, W = bgr.shape[:2]
        best = None
        for frac in (0.6, 0.45, 0.33):
            cw, ch = int(W * frac), int(H * frac)
            for fy in np.linspace(0, 1, 3 if frac < 0.6 else 2):
                for fx in np.linspace(0, 1, 3 if frac < 0.6 else 2):
                    x0, y0 = int((W - cw) * fx), int((H - ch) * fy)
                    crop = bgr[y0:y0 + ch, x0:x0 + cw]
                    s = 1000 / max(cw, ch)
                    crop = cv2.resize(crop, (int(cw * s), int(ch * s)), interpolation=cv2.INTER_CUBIC)
                    r = self._detect(crop)
                    if not r.ok:
                        continue
                    # keep the detection whose face is largest and fully inside the crop
                    pts = r.pts / s + np.array([x0, y0])
                    size = np.ptp(pts[:, 0])
                    margin = min(r.pts.min(0).min(), (np.array(crop.shape[1::-1]) - r.pts.max(0)).min())
                    score = size if margin > 5 else size * 0.3
                    if best is None or score > best[0]:
                        best = (score, FaceDet(True, pts, r.z / s, r.blend, r.matrix))
            if best is not None:
                return best[1]
        return d

    def _detect(self, bgr: np.ndarray) -> FaceDet:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with self._lock:
            res = self._lm.detect(img)
        if not res.face_landmarks:
            return FaceDet(False)
        lm = res.face_landmarks[0]
        pts = np.array([[p.x * w, p.y * h] for p in lm], np.float64)
        z = np.array([p.z * w for p in lm], np.float64)
        blend = {}
        if res.face_blendshapes:
            blend = {b.category_name: float(b.score) for b in res.face_blendshapes[0]}
        mat = np.array(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else None
        return FaceDet(True, pts, z, blend, mat)


_inst: Landmarker | None = None


def get_landmarker() -> Landmarker:
    global _inst
    if _inst is None:
        _inst = Landmarker()
    return _inst
