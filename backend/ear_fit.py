"""Ear geometry from the photos: the FLAME ear is moved / scaled so its outline matches the person's ear.

MediaPipe has no ear landmarks, so after the landmark fit the FLAME ear is wherever the statistical model puts
it - often a few millimetres too high or too large. Then the photos paint hair on the top of the 3D ear (a dark
double rim) or skin streaks next to it. Here the ear seen in the profile photo is segmented (face parsing, ear
class) and the FLAME pinna is scaled and shifted in the image plane of that photo so that its free outline - top
of the helix, tip of the lobe, back of the rim - matches the segmented ear. The front edge (ear root, tragus) is
not used: the parsed ear class runs into the skin there. No rotation, no shape change inside the ear (the photo
does not show the folds well enough). The ear root blends into the head over 15 mm; nothing within 2 cm of the
eyes, nose or lips moves. If the outline is already within 1.5 mm, or the fit does not clearly reduce the error,
nothing changes.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import face_parse

MAX_SCALE_DEV = 0.2          # 0.8 .. 1.2
MAX_SHIFT_M = 0.010
BLEND_M = 0.015


def _raster(xy, faces, shape):
    m = np.zeros(shape, np.uint8)
    tri = np.round(xy[faces] * 4).astype(np.int32)       # 2 bits of sub-pixel precision
    for t in tri:
        cv2.fillConvexPoly(m, t, 1, cv2.LINE_8, 2)
    return m


def _solid(m):
    """Convex hull of the shape. Seen from the side the pinna is an oval outline; the projected pinna faces
    leave the concha open towards the face and the parsed ear class runs into the ear root, so outlines
    (not those inner parts) are compared."""
    pts = cv2.findNonZero(m.astype(np.uint8))
    out = np.zeros(m.shape, np.uint8)
    if pts is not None and len(pts) >= 3:
        cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return out


def _iou(a, b):
    i = np.logical_and(a, b).sum()
    u = np.logical_or(a, b).sum()
    return i / u if u else 0.0


def refine_ears(assets, verts, views, images, log=None, debug=None):
    """Returns (new verts, stats per ear). views must carry rvec / tvec (after the fit)."""
    if not face_parse.available():
        return verts, {}
    m = assets.masks
    F = assets.flame.faces
    out = verts.copy()
    stats = {}
    head_c = verts.mean(0)
    labels = {}
    protect = np.concatenate([m["nose"], m["left_eye_region"], m["right_eye_region"], m["left_eyeball"], m["right_eyeball"], m["lips"]])
    from scipy.spatial import cKDTree
    d_protect, _ = cKDTree(verts[protect]).query(verts)
    for side in ("left_ear", "right_ear"):
        # the pinna (helix, concha, lobe): the FLAME ear region also covers a scalp patch above it
        E = m.get(side.replace("ear", "pinna"), m[side])
        ev = np.zeros(len(verts), bool)
        ev[E] = True
        ear_faces = F[ev[F].all(1)]
        c = verts[E].mean(0)
        n = np.array([np.sign(c[0] - head_c[0]), 0.0, 0.0])          # the ear faces sideways
        # the photo that looks most straight at this ear
        best, bi = 0.0, -1
        for i, v in enumerate(views):
            R, _ = cv2.Rodrigues(v.rvec)
            cam = -R.T @ np.ravel(v.tvec)
            d = cam - c
            cosv = float(n @ d / np.linalg.norm(d))
            if cosv > best:
                best, bi = cosv, i
        if bi < 0 or best < 0.6:
            stats[side] = {"skipped": f"no photo looks at the ear (best cos {best:.2f})"}
            continue
        v, img = views[bi], images[bi]
        H, W = img.shape[:2]
        if bi not in labels:
            labels[bi] = face_parse.parse(img, np.asarray(v.pts, np.float64))[0]
        R, _ = cv2.Rodrigues(v.rvec)
        t = np.ravel(v.tvec)
        pc = verts @ R.T + t

        def proj(Pc):
            return np.stack([v.K[0, 0] * Pc[:, 0] / Pc[:, 2] + v.K[0, 2], v.K[1, 1] * Pc[:, 1] / Pc[:, 2] + v.K[1, 2]], 1)

        xy0 = proj(pc)
        exy = xy0[np.unique(ear_faces)]
        lo, hi = exy.min(0), exy.max(0)
        size = (hi - lo).max()
        x0, y0 = np.maximum(np.floor(lo - 0.8 * size), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(hi + 0.8 * size), [W, H]).astype(int)
        target = np.isin(labels[bi][y0:y1, x0:x1], face_parse.EARS).astype(np.uint8)
        if target.sum() < 200:
            stats[side] = {"skipped": "ear not segmented in " + v.name}
            continue
        # the ear blob that overlaps / is nearest to the projected FLAME ear
        nlab, cc_, st, cen = cv2.connectedComponentsWithStats(target)
        ec = (lo + hi) / 2 - [x0, y0]
        k = 1 + int(np.argmin([np.hypot(*(cen[j] - ec)) - 0.5 * np.sqrt(st[j, 4]) for j in range(1, nlab)]))
        target = (cc_ == k).astype(np.uint8)
        cc3 = pc[E].mean(0)

        def transform(p, Pc_sub):
            s, th, tx, ty = p
            ct, st_ = np.cos(th), np.sin(th)
            Rz = np.array([[ct, -st_, 0], [st_, ct, 0], [0, 0, 1]])
            return cc3 + s * (Pc_sub - cc3) @ Rz.T + [tx, ty, 0]

        uf = np.unique(ear_faces)
        # in a profile photo only the free outline of the pinna is reliable: the top of the helix, the tip of
        # the lobe and the back of the rim. The front edge is the ear root, and the parsed ear class runs
        # into the skin in front of the tragus, so it is not compared.
        nose_x = proj(pc[m["nose"]])[:, 0].mean()
        back = 1.0 if xy0[uf, 0].mean() > nose_x else -1.0
        ty_, tx_ = np.nonzero(target)
        tpts = np.stack([tx_ + x0, ty_ + y0], 1).astype(np.float64)

        def extremes(xy):
            return np.array([np.percentile(xy[:, 1], 0.5), np.percentile(xy[:, 1], 99.5), np.percentile(back * xy[:, 0], 99.5)])

        et = extremes(tpts)
        px_m = v.K[0, 0] / cc3[2]                             # pixels per metre at the ear

        def err_mm(p):
            e = extremes(proj(transform(p, pc[uf])))
            return np.abs(e - et) / px_m * 1000               # top, bottom, back (mm)

        p = np.array([1.0, 0.0, 0.0, 0.0])
        err0 = err_mm(p)
        e0 = extremes(proj(pc[uf]))
        p[0] = np.clip((et[1] - et[0]) / (e0[1] - e0[0]), 1 - MAX_SCALE_DEV, 1 + MAX_SCALE_DEV)
        for _ in range(3):                                     # perspective: a few fixed-point steps
            e1 = extremes(proj(transform(p, pc[uf])))
            p[2] += back * (et[2] - e1[2]) / px_m
            p[3] += ((et[0] + et[1]) / 2 - (e1[0] + e1[1]) / 2) / (v.K[1, 1] / cc3[2])
            p[2:] = np.clip(p[2:], -MAX_SHIFT_M, MAX_SHIFT_M)
        err1 = err_mm(p)
        tsol = _solid(target)
        iou = lambda q: _iou(_solid(_raster(proj(transform(q, pc[uf])) - [x0, y0], np.searchsorted(uf, ear_faces), target.shape)), tsol)
        st_ = {"photo": v.name, "outline_err_mm_before": err0.round(1).tolist(), "outline_err_mm_after": err1.round(1).tolist(),
               "hull_iou_before": round(float(iou(np.array([1.0, 0, 0, 0]))), 3), "hull_iou_after": round(float(iou(p)), 3),
               "scale": round(float(p[0]), 3), "shift_mm": [round(float(p[2] * 1000), 1), round(float(p[3] * 1000), 1)]}
        if err0.max() < 1.5 or err1.mean() > 0.7 * err0.mean():
            st_["applied"] = False                             # already right, or no clear gain
            stats[side] = st_
            continue
        # apply: the ear moves fully, its surroundings fade out over BLEND_M, never near the face features
        d_ear, _ = cKDTree(verts[E]).query(verts)
        w = np.where(ev, 1.0, np.clip(1 - d_ear / BLEND_M, 0, 1))
        w = w * w * (3 - 2 * w)
        w *= np.clip((d_protect - 0.02) / 0.01, 0, 1)
        sel = np.flatnonzero(w > 0)
        newc = transform(p, pc[sel])
        new_world = (newc - t) @ R                                   # camera -> world (R orthonormal)
        out[sel] = verts[sel] + w[sel, None] * (new_world - verts[sel])
        moved = np.linalg.norm(out[E] - verts[E], axis=1) * 1000
        st_.update({"applied": True, "ear_moved_mm_mean": round(float(moved.mean()), 2),
                    "ear_moved_mm_max": round(float(moved.max()), 2), "blended_vertices": int(len(sel))})
        stats[side] = st_
        if debug:
            xy_b = (xy0 - [x0, y0])
            xy_a = (proj(out @ R.T + t) - [x0, y0])
            ov = img[y0:y1, x0:x1].copy()
            ov[target > 0] = (0.5 * ov[target > 0] + [0, 110, 0]).astype(np.uint8)
            for xy, colr in ((xy_b, (0, 0, 255)), (xy_a, (255, 200, 0))):
                msk = _raster(xy, ear_faces, ov.shape[:2])
                cnt, _ = cv2.findContours(msk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(ov, cnt, -1, colr, 2)
            debug.img(f"02b_ear_fit_{side}", ov, None)
    if log:
        log("ear fit: " + "; ".join(f"{k} {v}" for k, v in stats.items()))
    return out, stats
