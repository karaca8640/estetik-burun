"""Small NumPy triangle rasterisers (UV-space coverage and camera z-buffer)."""
from __future__ import annotations

import cv2
import numpy as np


def _tri_pixels(p0, p1, p2, W, H, eps=-1e-4):
    """Pixels whose centres lie inside triangle (2D pixel coords). Returns xs, ys, barycentrics (n,3)."""
    x0 = max(int(np.floor(min(p0[0], p1[0], p2[0]))), 0)
    x1 = min(int(np.ceil(max(p0[0], p1[0], p2[0]))), W - 1)
    y0 = max(int(np.floor(min(p0[1], p1[1], p2[1]))), 0)
    y1 = min(int(np.ceil(max(p0[1], p1[1], p2[1]))), H - 1)
    if x1 < x0 or y1 < y0:
        return None
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    xs, ys = xs.ravel(), ys.ravel()
    d = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
    if abs(d) < 1e-12:
        return None
    a = ((p1[1] - p2[1]) * (xs - p2[0]) + (p2[0] - p1[0]) * (ys - p2[1])) / d
    b = ((p2[1] - p0[1]) * (xs - p2[0]) + (p0[0] - p2[0]) * (ys - p2[1])) / d
    c = 1 - a - b
    m = (a >= eps) & (b >= eps) & (c >= eps)
    if not m.any():
        return None
    bc = np.stack([a[m], b[m], c[m]], 1)
    bc = np.clip(bc, 0, 1)
    bc /= bc.sum(1, keepdims=True)
    return (xs[m] - 0.5).astype(np.int32), (ys[m] - 0.5).astype(np.int32), bc


def raster_uv(vt: np.ndarray, ft: np.ndarray, res: int, order=None) -> dict:
    """For every texel covered by a UV triangle: its face id and barycentric coordinates.
    order: face drawing order; where UV triangles overlap, the face drawn last owns the texel."""
    P = np.stack([vt[:, 0] * res, (1 - vt[:, 1]) * res], 1)
    face = -np.ones((res, res), np.int32)
    bary = np.zeros((res, res, 3), np.float32)
    for fi in (range(len(ft)) if order is None else order):
        a, b, c = ft[fi]
        r = _tri_pixels(P[a], P[b], P[c], res, res)
        if r is None:
            continue
        xs, ys, bc = r
        face[ys, xs] = fi
        bary[ys, xs] = bc
    ys, xs = np.nonzero(face >= 0)
    return {"ys": ys.astype(np.int32), "xs": xs.astype(np.int32), "face": face[ys, xs],
            "bary": bary[ys, xs].astype(np.float32)}


def zbuffer(uvz: np.ndarray, faces: np.ndarray, W: int, H: int) -> np.ndarray:
    """Depth buffer of a mesh already projected to pixels (uvz[:,2] = camera depth)."""
    zb = np.full((H, W), np.inf, np.float64)
    tri = uvz[faces]
    # back-face culling (image y points down => front faces are clockwise)
    e1 = tri[:, 1, :2] - tri[:, 0, :2]
    e2 = tri[:, 2, :2] - tri[:, 0, :2]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    for fi in np.nonzero(np.abs(area) > 1e-9)[0]:
        t = tri[fi]
        if not np.all(np.isfinite(t)) or (t[:, 2] <= 0).any():
            continue
        r = _tri_pixels(t[0], t[1], t[2], W, H, eps=-1e-3)
        if r is None:
            continue
        xs, ys, bc = r
        z = bc @ t[:, 2]
        cur = zb[ys, xs]
        m = z < cur
        zb[ys[m], xs[m]] = z[m]
    return zb


# ---------------------------------------------------------------------------------------------------
# Fast OpenCV rasterisers (painter's algorithm with cv2.fillConvexPoly, ~100x faster than the loops above)

def face_id_buffer(xy: np.ndarray, faces: np.ndarray, W: int, H: int, order: np.ndarray) -> np.ndarray:
    """Pixel -> id of the face drawn last over it (faces drawn in `order`, e.g. far to near). -1 = empty.
    xy: (n,2) pixel coordinates of the vertices (pixel centres at +0.5)."""
    ids = np.full((H, W), -1, np.int32)
    pts = np.round((xy[faces[order]] - 0.5) * 16).astype(np.int32)    # 4 fractional bits
    for fi, p in zip(order.tolist(), pts):
        cv2.fillConvexPoly(ids, p, fi, lineType=cv2.LINE_8, shift=4)
    return ids


def pixel_bary(ids: np.ndarray, xy: np.ndarray, faces: np.ndarray):
    """For every covered pixel: (ys, xs, face id, barycentrics (n,3)) of its centre in that face."""
    ys, xs = np.nonzero(ids >= 0)
    f = ids[ys, xs]
    t = xy[faces[f]]                                           # (n,3,2)
    px = np.stack([xs + 0.5, ys + 0.5], 1)
    v0, v1 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    v2 = px - t[:, 0]
    d = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    b1 = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / d
    b2 = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / d
    bc = np.clip(np.stack([1 - b1 - b2, b1, b2], 1), 0, 1)
    bc /= bc.sum(1, keepdims=True)
    return ys, xs, f, bc


def raster_uv_fast(vt: np.ndarray, ft: np.ndarray, res: int, order=None) -> dict:
    """Same output as raster_uv (texel -> face, barycentrics), drawn with OpenCV."""
    P = np.stack([vt[:, 0] * res, (1 - vt[:, 1]) * res], 1)
    order = np.arange(len(ft)) if order is None else np.asarray(order)
    ids = face_id_buffer(P, ft, res, res, order)
    ys, xs, f, bc = pixel_bary(ids, P, ft)
    return {"ys": ys.astype(np.int32), "xs": xs.astype(np.int32), "face": f.astype(np.int32),
            "bary": bc.astype(np.float32)}
