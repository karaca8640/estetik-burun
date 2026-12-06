"""Debug outputs of one reconstruction (off unless NOSESIM_DEBUG=1 or debug=True is passed).

Everything is written next to the run (data/runs/<id>/debug/), never sent anywhere. These files are the
person's own photos and face data: delete the run folder when it is no longer needed."""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

VIEW_COLOURS = [(60, 60, 230), (60, 200, 60), (230, 120, 40), (40, 200, 230), (200, 60, 200),
                (150, 150, 150), (90, 160, 255), (255, 200, 120)]          # BGR, one per photo


def enabled_by_env() -> bool:
    return os.environ.get("NOSESIM_DEBUG", "") not in ("", "0", "false")


class Debug:
    def __init__(self, root: Path | None):
        self.dir = Path(root) if root else None
        self.report: dict = {}
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def __bool__(self):
        return self.dir is not None

    def img(self, name: str, bgr: np.ndarray, max_side: int | None = 1600):
        if not self.dir:
            return
        im = bgr
        if max_side and max(im.shape[:2]) > max_side:
            s = max_side / max(im.shape[:2])
            im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ext = ".png" if name.endswith(".png") else ""
        cv2.imwrite(str(self.dir / (name + ("" if ext else ".jpg"))), im,
                    [] if ext else [cv2.IMWRITE_JPEG_QUALITY, 90])

    def uv(self, name: str, rs: dict, res: int, values: np.ndarray, background=(40, 40, 40), max_side=1024):
        """Texel values (n,3 BGR or n, gray 0..1) painted into a UV image."""
        if not self.dir:
            return
        im = np.zeros((res, res, 3), np.uint8)
        im[:] = background
        v = values
        if v.ndim == 1:
            v = np.repeat(np.clip(v * 255, 0, 255)[:, None], 3, 1)
        im[rs["ys"], rs["xs"]] = np.clip(v, 0, 255).astype(np.uint8)
        self.img(name + ".png", im, max_side)

    def put(self, key: str, value):
        self.report[key] = value

    def write_bytes(self, name: str, data: bytes):
        if self.dir:
            (self.dir / name).write_bytes(data)

    def flush(self):
        if self.dir:
            (self.dir / "report.json").write_text(json.dumps(self.report, indent=1, default=_jsonable))


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


# ---------------------------------------------------------------------------------------------------
# Camera / fit diagnostics

EYE_L = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_R = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
BROWS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]


def landmark_report(assets, verts, views):
    """Per photo: intrinsics, extrinsics, pose angles and the landmark reprojection error per region
    (pixels and % of the inter-ocular distance). Returns (dict, projected model landmarks per view)."""
    from .fit import FACE_OVAL, NOSE_LMK, pitch_from_R, yaw_from_R
    regions = {"eyes": EYE_L + EYE_R, "brows": BROWS, "lips": LIPS, "jaw": list(FACE_OVAL), "nose": list(NOSE_LMK)}
    tri = assets.flame.faces[assets.mp_face_idx]
    L = np.einsum("lk,lkc->lc", assets.mp_bary, verts[tri])
    out, proj = {}, {}
    for v in views:
        R, _ = cv2.Rodrigues(v.rvec)
        pc = L @ R.T + v.tvec
        uv = (pc[:, :2] / pc[:, 2:]) * [v.K[0, 0], v.K[1, 1]] + [v.K[0, 2], v.K[1, 2]]
        err = np.linalg.norm(uv - v.pts, axis=1)
        io = float(np.linalg.norm(v.pts[33] - v.pts[263]))
        cam = -R.T @ v.tvec
        roll = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        out[v.name] = {
            "image_size": list(v.size), "K": v.K.round(2).tolist(),
            "focal_px": round(float(v.K[0, 0]), 1),
            "rvec": np.asarray(v.rvec).ravel().round(5).tolist(), "tvec_m": np.asarray(v.tvec).ravel().round(5).tolist(),
            "R": R.round(5).tolist(), "camera_centre_m": cam.round(4).tolist(),
            "camera_distance_m": round(float(np.linalg.norm(cam)), 3),
            "yaw_deg": round(yaw_from_R(R), 1), "pitch_deg": round(pitch_from_R(R), 1), "roll_deg": round(roll, 1),
            "interocular_px": round(io, 1),
            "reproj_err_px_mean": round(float(err.mean()), 2), "reproj_err_px_p95": round(float(np.percentile(err, 95)), 2),
            "regions": {k: {"px": round(float(err[idx].mean()), 2), "pct_iod": round(float(err[idx].mean() / io * 100), 2)}
                        for k, idx in regions.items()},
        }
        proj[v.name] = uv
    return out, proj


def landmark_overlay(img, det_pts, model_pts):
    """Detected landmarks (green) and the fitted head's landmarks (red), with the error as a line."""
    im = img.copy()
    r = max(1, int(round(max(im.shape[:2]) / 900)))
    for a, b in zip(det_pts, model_pts):
        cv2.line(im, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(im, tuple(np.round(a).astype(int)), r, (0, 220, 0), -1, cv2.LINE_AA)
        cv2.circle(im, tuple(np.round(b).astype(int)), r, (0, 0, 255), -1, cv2.LINE_AA)
    return im


def render_view(fpos, faces, uv, tex, v, W, H, shade=True):
    """Render the fine mesh from a photo's camera: (textured BGR, flat-shaded grey, coverage mask)."""
    from .raster import face_id_buffer, pixel_bary
    R, _ = cv2.Rodrigues(v.rvec)
    pc = fpos @ R.T + v.tvec
    xy = np.stack([v.K[0, 0] * pc[:, 0] / pc[:, 2] + v.K[0, 2], v.K[1, 1] * pc[:, 1] / pc[:, 2] + v.K[1, 2]], 1)
    fc = pc[faces].mean(1)
    fn = np.cross(pc[faces[:, 1]] - pc[faces[:, 0]], pc[faces[:, 2]] - pc[faces[:, 0]])
    front = (fn * fc).sum(1) < 0
    order = np.flatnonzero(front)
    order = order[np.argsort(-fc[order, 2])]
    ids = face_id_buffer(xy, faces, W, H, order)
    ys, xs, f, b = pixel_bary(ids, xy, faces)
    out = np.zeros((H, W, 3), np.uint8)
    grey = np.zeros((H, W, 3), np.uint8)
    t = (b[:, :, None] * uv[faces[f]]).sum(1)
    TH, TW = tex.shape[:2]                                   # atlases need not be square
    mx = (t[:, 0] * TW - 0.5).astype(np.float32)
    my = ((1 - t[:, 1]) * TH - 0.5).astype(np.float32)
    from .texture import _sample
    out[ys, xs] = np.clip(_sample(tex, mx, my).reshape(-1, 3), 0, 255).astype(np.uint8)
    nrm = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12)
    lam = np.clip(-(nrm[f] * fc[f] / np.linalg.norm(fc[f], axis=1, keepdims=True)).sum(1), 0, 1)
    grey[ys, xs] = (60 + 170 * lam)[:, None].astype(np.uint8)
    mask = ids >= 0
    return out, grey, mask


def reprojection_panel(img, tex_render, grey, mask):
    """photo | textured render | photo with the render's outline and a 50 % grey-mesh overlay."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return img
    pad = 40
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
    ph = img[y0:y1, x0:x1]
    rd = tex_render[y0:y1, x0:x1].copy()
    rd[~mask[y0:y1, x0:x1]] = (235, 235, 235)
    ov = ph.copy()
    m = mask[y0:y1, x0:x1]
    ov[m] = (0.5 * ph[m] + 0.5 * grey[y0:y1, x0:x1][m]).astype(np.uint8)
    cnt, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, cnt, -1, (0, 255, 0), 2)
    return np.hstack([ph, rd, ov])
