"""How closely the fitted head reproduces the photos, per face region (landmark reprojection error).

python tests/fit_fidelity.py front.jpg right45.jpg left45.jpg
Prints the mean error in pixels and in % of the inter-ocular distance for eyes, brows, mouth, jaw line
and nose, in every photo. The nose is the only region the editor changes; every other region should match
the photo as closely as the model allows.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.assets import get_assets  # noqa: E402
from backend.fit import FACE_OVAL, NOSE_LMK, Fitter, View  # noqa: E402
from backend.landmarks import get_landmarker  # noqa: E402
from backend.quality import intrinsics, load_image  # noqa: E402

EYE_L = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_R = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
BROWS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]
REGIONS = {"gözler": EYE_L + EYE_R, "kaşlar": BROWS, "dudaklar": LIPS, "çene hattı": list(FACE_OVAL),
           "burun": list(NOSE_LMK)}

a = get_assets()
views = []
for slot, path in zip(["front", "right45", "left45"], sys.argv[1:4]):
    bgr, focal = load_image(Path(path).read_bytes())
    det = get_landmarker().detect(bgr)
    views.append(View(slot, det.pts, intrinsics(bgr, focal), (bgr.shape[1], bgr.shape[0])))
_ft = Fitter(a); verts, _c = _ft.fit(views)
print("eyelid coefs", _c[-_ft.n_lid:] if _ft.n_lid else None)
tri = a.flame.faces[a.mp_face_idx]
L = np.einsum("lk,lkc->lc", a.mp_bary, verts[tri])
for v in views:
    R, _ = cv2.Rodrigues(v.rvec)
    pc = L @ R.T + v.tvec
    uv = (pc[:, :2] / pc[:, 2:]) * [v.K[0, 0], v.K[1, 1]] + [v.K[0, 2], v.K[1, 2]]
    err = np.linalg.norm(uv - v.pts, axis=1)
    io = np.linalg.norm(v.pts[33] - v.pts[263])
    row = "  ".join(f"{k} {err[idx].mean():5.1f}px ({err[idx].mean() / io * 100:4.1f}%)" for k, idx in REGIONS.items())
    print(f"{v.name:8s} {row}")
    if "-v" in sys.argv:
        print("   eye residual (model-photo) px:", {i: tuple(np.round(uv[i] - v.pts[i], 1)) for i in [33, 7, 160, 161, 246, 263, 387, 388, 466]})
