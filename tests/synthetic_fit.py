"""Synthetic check of the multi-view fitter: random FLAME head -> project MediaPipe points into
front/+45/-45 cameras (+noise) -> fit -> report vertex error (mm), overall and on the nose."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.assets import get_assets  # noqa: E402
from backend.fit import Fitter, View  # noqa: E402

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
a = get_assets()
fl = a.flame
beta = rng.normal(0, 1.0, fl.n_shape) * (np.arange(fl.n_shape) < 80)
gt = fl.decode(beta, np.zeros(fl.n_expr))
tri = fl.faces[a.mp_face_idx]
L = np.einsum("lk,lkc->lc", a.mp_bary, gt[tri])
W, H = 1200, 1600
f = 0.72 * H
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
views = []
for name, yaw in [("front", 0), ("right45", 45), ("left45", -45)]:
    # camera looks at the face; head rotated by yaw around y
    Ry = cv2.Rodrigues(np.array([0, np.radians(yaw), 0.0]))[0]
    Rflip = np.diag([1.0, -1.0, -1.0])
    R = Rflip @ Ry
    t = np.array([0.0, 0.02, 0.45])
    pc = L @ R.T + t
    uv = np.stack([K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]], 1)
    uv += rng.normal(0, 1.5, uv.shape)
    views.append(View(name, uv, K, (W, H)))
t0 = time.time()
verts, coef = Fitter(a).fit(views)
dt = time.time() - t0
# compare after removing rigid offset (shape is defined in the canonical frame already)
err = np.linalg.norm(verts - gt, axis=1) * 1000
face = a.masks["face"]
nose = a.masks["nose"]
err0 = np.linalg.norm(fl.v_template - gt, axis=1) * 1000
print(f"fit {dt:.2f}s | face err {err[face].mean():.2f} mm (template {err0[face].mean():.2f}) | "
      f"nose err {err[nose].mean():.2f} mm (template {err0[nose].mean():.2f}) | yaws {[round(v.yaw,1) for v in views]}")
