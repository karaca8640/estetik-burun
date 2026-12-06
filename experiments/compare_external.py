"""Compare face meshes from other systems (VGGTFace / UVFaceFusion, from the Colab notebook) with nosesim,
on the same photos. Everything runs locally.

python experiments/compare_external.py <photo dir> <nosesim_alt_results.zip or folder> [--out dir]
       [--flame-uv-obj head_template_mesh.obj] [--keenface model.glb]

1. nosesim fits FLAME to the photos (cameras + head); this is the common frame.
2. Each external mesh carries FLAME-layout UVs (Pixel3DMM convention). Its vertices are matched to the FLAME
   surface through those UVs (needs FLAME's standard UV template, --flame-uv-obj), then a similarity transform is
   solved on STABLE regions only (forehead, cheeks; not nose / eyes / lips), refined by trimmed ICP.
3. Metrics
   - align_mm      residual on the stable regions (how well the two surfaces agree where they should)
   - region dev    distance of the external surface to the nosesim surface per region, signed along the normal
                   (+ = the external surface is in front of ours). This is a DIFFERENCE, not an error.
   - profile_mm    independent of nosesim: in the two 90 deg photos, the front edge of the head silhouette
                   (photo, GrabCut) vs the mesh silhouette, row by row from the nasion to the upper lip. This is
                   the nose profile the photo shows; lower = closer to the photo.
4. Images: grey renders of all meshes from the photo cameras and a deviation heat map.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import subdiv  # noqa: E402
from backend.assets import get_assets  # noqa: E402
from backend.fit import Fitter, View  # noqa: E402
from backend.landmarks import get_landmarker  # noqa: E402
from backend.quality import intrinsics, load_image  # noqa: E402
from backend.raster import face_id_buffer  # noqa: E402
from backend.texture import person_mask  # noqa: E402

SLOT_FILES = {"front": "ön.jpeg", "right45": "sağ çapraaz.jpeg", "left45": "sol çapraz.jpeg",
              "right90": "sağ.jpeg", "left90": "sol.jpeg"}
WEIGHTS = {"front": 1.0, "right45": 1.0, "left45": 1.0, "right90": 0.8, "left90": 0.8}
DEFAULT_UV_OBJ = ROOT.parent / "_repos/new/STFR-main/STFR-main/registration/align/AlbedoMMFitting/data/head_template_mesh.obj"
# Pixel3DMM UV convention -> FLAME template UV (found by matching both templates, see report)
UV_SHIFT = (-0.0075, 0.0)


# --------------------------------------------------------------------------------------------------- io
def read_obj(p):
    V, VT, F, FT = [], [], [], []
    for line in open(p, encoding="utf-8", errors="ignore"):
        s = line.split()
        if not s:
            continue
        if s[0] == "v":
            V.append([float(x) for x in s[1:4]])
        elif s[0] == "vt":
            VT.append([float(x) for x in s[1:3]])
        elif s[0] == "f":
            a = [x.split("/") for x in s[1:4]]
            F.append([int(x[0]) - 1 for x in a])
            FT.append([int(x[1]) - 1 for x in a])
    return np.array(V), np.array(VT), np.array(F), np.array(FT)


class Results:
    """zip or folder written by the Colab notebook"""

    def __init__(self, path):
        p = Path(path)
        self.z = zipfile.ZipFile(p) if p.suffix == ".zip" else None
        self.root = None if self.z else p

    def names(self):
        if self.z:
            return self.z.namelist()
        return [str(q.relative_to(self.root)).replace("\\", "/") for q in self.root.rglob("*") if q.is_file()]

    def read(self, name):
        return self.z.read(name) if self.z else (self.root / name).read_bytes()

    def meshes(self):
        out = []
        for n in sorted(self.names()):
            if not n.endswith("/result.ply"):
                continue
            repo, views = n.split("/")[:2]
            m = trimesh.load(io.BytesIO(self.read(n)), file_type="ply", process=False)
            if repo == "vggtface":
                t = np.load(io.BytesIO(self.read("vggtface/template.npz")))
                uv = t["uvs"]
            else:
                uv = np.load(io.BytesIO(self.read("UVFaceFusion/template_uvs.npy")))
            if len(uv) != len(m.vertices):
                print(f"  {n}: {len(m.vertices)} vertices but {len(uv)} uvs, skipped")
                continue
            out.append((f"{repo}/{views}", np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), uv))
        return out


# --------------------------------------------------------------------------------------------------- geometry
def uv_to_bary(uv, VT, FT):
    """FLAME uv triangle containing each uv -> (face, barycentric, outside-ness)"""
    tri = VT[FT]
    _, cand = cKDTree(tri.mean(1)).query(uv, k=12)
    bf = np.full(len(uv), -1)
    bb = np.zeros((len(uv), 3))
    be = np.full(len(uv), np.inf)
    for k in range(cand.shape[1]):
        f = cand[:, k]
        a, b, c = tri[f, 0], tri[f, 1], tri[f, 2]
        v0, v1, v2 = b - a, c - a, uv - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01 + 1e-20
        w1 = (d11 * d20 - d01 * d21) / den
        w2 = (d00 * d21 - d01 * d20) / den
        B = np.stack([1 - w1 - w2, w1, w2], 1)
        err = np.clip(-B, 0, None).sum(1)
        m = err < be
        be[m], bf[m], bb[m] = err[m], f[m], B[m]
    return bf, bb, be


def umeyama(X, Y, w=None):
    w = np.ones(len(X)) if w is None else w
    w = w / w.sum()
    mx, my = w @ X, w @ Y
    A, B = X - mx, Y - my
    U, S, Vt = np.linalg.svd((B * w[:, None]).T @ A)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (w @ (A ** 2).sum(1))
    return s, R, my - s * R @ mx


def align(Xe, corr_pts, ok, stable_e, ref_mesh, iters=30):
    """similarity external -> nosesim. init: UV correspondences on stable vertices; refine: trimmed ICP to the
    nosesim surface (closest points), stable vertices only."""
    sel = ok & stable_e
    s, R, t = umeyama(Xe[sel], corr_pts[sel])
    r = np.linalg.norm(s * Xe[sel] @ R.T + t - corr_pts[sel], axis=1)
    keep = r < np.percentile(r, 80)
    s, R, t = umeyama(Xe[sel][keep], corr_pts[sel][keep])
    P = Xe[stable_e]
    for _ in range(iters):
        Y = s * P @ R.T + t
        q, d, _ = trimesh.proximity.closest_point(ref_mesh, Y)
        keep = d < np.percentile(d, 85)
        s, R, t = umeyama(P[keep], q[keep])
    Y = s * P @ R.T + t
    _, d, _ = trimesh.proximity.closest_point(ref_mesh, Y)
    return (s, R, t), float(np.median(d) * 1000)


def project(P, v):
    R, _ = cv2.Rodrigues(v.rvec)
    pc = P @ R.T + np.ravel(v.tvec)
    return np.stack([v.K[0, 0] * pc[:, 0] / pc[:, 2] + v.K[0, 2], v.K[1, 1] * pc[:, 1] / pc[:, 2] + v.K[1, 2]], 1), pc


def silhouette(P, F, v, W, H):
    xy, pc = project(P, v)
    ok = (pc[F, 2] > 0).all(1)
    return face_id_buffer(xy, F, W, H, np.flatnonzero(ok)) >= 0


def grey(P, F, v, W, H):
    from backend.debug import render_view
    tex = np.full((4, 4, 3), 200, np.uint8)
    _, g, m = render_view(P, F, np.zeros((len(P), 2)), tex, v, W, H)
    g[~m] = 235
    return g


def profile_curve(mask, rows, facing_right):
    """front-most x of the silhouette in each row (nan where empty)"""
    out = np.full(len(rows), np.nan)
    for i, y in enumerate(rows):
        xs = np.flatnonzero(mask[y])
        if len(xs):
            out[i] = xs.max() if facing_right else xs.min()
    return out


LMK_GROUPS = {   # MediaPipe face-mesh indices
    "eyes": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
             263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    "brows": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
    "nose": [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 64, 294, 48, 278, 115, 344, 220, 440],
    "lips": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
             78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415],
}
# profile rows between these landmarks (top -> bottom)
PROFILE_SEGMENTS = {"forehead": (151, 9), "nose": (168, 2), "lips": (2, 17), "chin": (17, 152)}


def lmk_from_uv(lm_uv, X, F, uvc):
    """3D landmark positions on an external mesh: find the triangle of the mesh UV that contains each landmark UV"""
    f, b, e = uv_to_bary(lm_uv, uvc, F)
    P = (b[:, :, None] * X[F[f]]).sum(1)
    P[e > 1e-3] = np.nan
    return P


# --------------------------------------------------------------------------------------------------- renders
def novel_view(ref, c, yaw_deg, pitch_deg=0.0, name=None):
    """the reference (front) camera turned around the head centre c"""
    from backend.fit import View as V
    Rf, _ = cv2.Rodrigues(ref.rvec)
    a, b = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Rr = Ry @ Rx
    R = Rf @ Rr
    t = Rf @ (c - Rr @ c) + np.ravel(ref.tvec)
    return V(name or f"yaw{yaw_deg:+.0f}", ref.pts, ref.K, ref.size, 1.0, cv2.Rodrigues(R)[0].ravel(), t)


def _raster(P, F, v):
    """face ids, pixel barycentrics, camera-space points of a mesh seen from view v"""
    from backend.raster import pixel_bary
    W, H = v.size
    xy, pc = project(P, v)
    fc = pc[F].mean(1)
    fn = np.cross(pc[F[:, 1]] - pc[F[:, 0]], pc[F[:, 2]] - pc[F[:, 0]])
    order = np.flatnonzero(((fn * fc).sum(1) < 0) & (pc[F, 2] > 0).all(1))
    order = order[np.argsort(-fc[order, 2])]
    ids = face_id_buffer(xy, F, W, H, order)
    ys, xs, f, b = pixel_bary(ids, xy, F)
    return ids, ys, xs, f, b, pc


def projective_texture(P, F, v_render, photo_views, photos, power=6.0):
    """Texture any mesh the same way: each rendered surface point takes the colour of the photos that see it,
    weighted by cos(view angle)^power, with a depth test per photo. No UVs needed, so every method gets
    exactly the same treatment (this is not nosesim's texture pipeline)."""
    W, H = v_render.size
    ids, ys, xs, f, b, _ = _raster(P, F, v_render)
    X = (b[:, :, None] * P[F[f]]).sum(1)
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    nX = n[f]
    acc = np.zeros((len(X), 3))
    wsum = np.zeros(len(X))
    for pv, img in zip(photo_views, photos):
        pids, pys, pxs, pf, pb, ppc = _raster(P, F, pv)
        depth = np.full(pids.shape, np.inf)
        depth[pys, pxs] = (pb * ppc[F[pf], 2]).sum(1)
        xy, pc = project(X, pv)
        R, _ = cv2.Rodrigues(pv.rvec)
        cam = -R.T @ np.ravel(pv.tvec)
        d = cam - X
        cosv = (nX * d).sum(1) / np.linalg.norm(d, axis=1)
        xi, yi = np.round(xy[:, 0]).astype(int), np.round(xy[:, 1]).astype(int)
        inside = (xi >= 0) & (yi >= 0) & (xi < pv.size[0]) & (yi < pv.size[1]) & (cosv > 0.05)
        vis = np.zeros(len(X), bool)
        vis[inside] = pc[inside, 2] <= depth[yi[inside], xi[inside]] + 0.003
        w = np.where(vis, np.clip(cosv, 0, 1) ** power, 0) * pv.weight
        col = np.concatenate([cv2.remap(img, xy[i:i + 30000, 0].astype(np.float32).reshape(-1, 1),
                                        xy[i:i + 30000, 1].astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3) for i in range(0, len(xy), 30000)])
        acc += w[:, None] * col
        wsum += w
    out = np.full((H, W, 3), 235, np.uint8)
    ok = wsum > 1e-6
    out[ys[ok], xs[ok]] = (acc[ok] / wsum[ok, None]).clip(0, 255).astype(np.uint8)
    out[ys[~ok], xs[~ok]] = (120, 120, 120)
    return out


def own_texture_render(fpos, ffaces, uv, tex, v):
    from backend.debug import render_view
    W, H = v.size
    t, _, m = render_view(fpos, ffaces, uv, tex, v, W, H)
    t[~m] = 235
    return t


# --------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos")
    ap.add_argument("results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--flame-uv-obj", default=str(DEFAULT_UV_OBJ))
    ap.add_argument("--keenface", default=None, help="reference GLB; only rendered for a visual comparison")
    ap.add_argument("--subset", default="front,left45,right45", help="photos of the 3-photo runs (the notebook's no_profiles)")
    ap.add_argument("--own-texture", action="store_true", help="also build nosesim's real texture (ear fit + texture pipeline, ~1 min)")
    args = ap.parse_args()
    out = Path(args.out) if args.out else Path(args.results).with_suffix("").parent / "compare_out"
    out.mkdir(parents=True, exist_ok=True)
    subset = args.subset.split(",")

    a = get_assets()
    Fc = a.flame.faces
    dets, imgs = {}, {}
    for slot, f in SLOT_FILES.items():
        bgr, focal = load_image((Path(args.photos) / f).read_bytes())
        det = get_landmarker().detect(bgr)
        if det.ok:
            dets[slot] = (det.pts, intrinsics(bgr, focal), (bgr.shape[1], bgr.shape[0]))
            imgs[slot] = bgr
    mk = lambda names: [View(s, dets[s][0], dets[s][1], dets[s][2], WEIGHTS[s]) for s in names if s in dets]
    views = mk(SLOT_FILES)                       # reference: all photos, their cameras are the common frame
    verts, _ = Fitter(a).fit(views)
    views3 = mk(subset)
    verts3, _ = Fitter(a).fit(views3)
    vi, ti, nf, first, sub = subdiv.fine_topology(a)
    fine = lambda V: sub["S"] @ V[vi].astype(np.float64)
    ffaces = sub["faces"].astype(np.int64)
    fpos = fine(verts)
    ours = trimesh.Trimesh(fpos, ffaces, process=False)
    lmk_tri = Fc[a.mp_face_idx]
    lmk_of = lambda V: np.einsum("lk,lkc->lc", a.mp_bary, V[lmk_tri])

    region_names = ["nose", "lips", "left_eye_region", "right_eye_region", "forehead", "face"]
    vlab = np.full(a.flame.n_verts, "", object)
    for k in reversed(region_names):
        vlab[a.masks[k]] = k
    stable_v = np.zeros(a.flame.n_verts, bool)
    stable_v[a.masks["face"]] = True
    for k in ("nose", "lips", "left_eye_region", "right_eye_region", "left_eyeball", "right_eyeball"):
        stable_v[a.masks[k]] = False

    Vt, VT, Ft, FT = read_obj(args.flame_uv_obj)
    if len(Vt) != a.flame.n_verts or not np.array_equal(Ft, Fc):
        raise SystemExit("flame-uv-obj is not FLAME's template (same faces)")
    lm_uv = np.einsum("lk,lkc->lc", a.mp_bary, VT[FT[a.mp_face_idx]])

    # ---------------------------------------------------------------- candidates in the common frame
    cands = []          # name, fine/visible mesh (P, F), landmarks (478,3), per-vertex region labels, n photos seen
    cands.append(dict(name="nosesim/all5", P=fpos, F=ffaces, L=lmk_of(verts), seen=list(SLOT_FILES)))
    # nosesim from the subset: similarity onto the reference on the stable vertices (exact correspondences)
    sv = np.flatnonzero(stable_v)
    s_, R_, t_ = umeyama(verts3[sv], verts[sv])
    for _ in range(3):
        r = np.linalg.norm(s_ * verts3[sv] @ R_.T + t_ - verts[sv], axis=1)
        k = sv[r < np.percentile(r, 85)]
        s_, R_, t_ = umeyama(verts3[k], verts[k])
    v3a = s_ * verts3 @ R_.T + t_
    cands.append(dict(name="nosesim/no_profiles", P=fine(v3a), F=ffaces, L=lmk_of(v3a), seen=subset,
                      dev_pts=v3a, dev_lab=vlab, align_mm=float(np.median(np.linalg.norm(v3a[sv] - verts[sv], axis=1)) * 1000)))
    res = Results(args.results)
    for name, X, F, uv in res.meshes():
        uvc = np.c_[uv[:, 0] + UV_SHIFT[0], 1 - uv[:, 1] + UV_SHIFT[1]]
        f, b, e = uv_to_bary(uvc, VT, FT)
        ok = e < 1e-3
        corr = (b[:, :, None] * verts[Ft[f]]).sum(1)
        lab_e = np.where(ok, vlab[Ft[f, np.argmax(b, 1)]], "")
        stab_e = stable_v[Ft[f, np.argmax(b, 1)]] & ok
        (s, R, t), align_mm = align(X, corr, ok, stab_e, ours)
        Xa = s * X @ R.T + t
        cands.append(dict(name=name, P=Xa, F=F, L=lmk_from_uv(lm_uv, Xa, F, uvc),
                          seen=list(SLOT_FILES) if name.endswith("all5") else subset,
                          dev_pts=Xa, dev_lab=lab_e, align_mm=align_mm, scale=float(s)))
        np.save(out / f"{name.replace('/', '_')}_aligned.npy", Xa)
    print("candidates:", [c["name"] for c in cands])

    # ---------------------------------------------------------------- metric 1: profile silhouettes, by segment
    L5 = lmk_of(verts)
    prof = {}
    for v in views:
        if not v.name.endswith("90"):
            continue
        W, H = v.size
        R, _ = cv2.Rodrigues(v.rvec)
        m, _ = person_mask(imgs[v.name], verts, Fc, R, np.ravel(v.tvec), v.K, a.masks["face"], side=max(W, H))
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0
        lxy, lpc = project(L5, v)
        head_c, _ = project(verts.mean(0, keepdims=True), v)
        facing_right = lxy[1, 0] > head_c[0, 0]
        mm_px = float(lpc[1, 2] / v.K[0, 0] * 1000)
        segs = {}
        for seg, (i0, i1) in PROFILE_SEGMENTS.items():
            rows = np.arange(int(min(lxy[i0, 1], lxy[i1, 1])), int(max(lxy[i0, 1], lxy[i1, 1])))
            segs[seg] = (rows, profile_curve(m, rows, facing_right))
        prof[v.name] = (segs, facing_right, mm_px)

    def profile_err(P, F):
        r = {}
        for v in views:
            if v.name not in prof:
                continue
            segs, fr, mm_px = prof[v.name]
            sil = silhouette(P, F, v, *v.size)
            r[v.name] = {}
            for seg, (rows, photo) in segs.items():
                d = np.abs(profile_curve(sil, rows, fr) - photo)
                cov = float(np.isfinite(d).mean()) if len(d) else 0.0
                r[v.name][seg] = {"mm": round(float(np.nanmean(d) * mm_px), 2) if cov > 0.5 else None, "coverage": round(cov, 2)}
        return r

    # ---------------------------------------------------------------- metric 2: landmarks, by region and photo

    def lmk_err(Lm):
        r = {}
        for v in views:
            R, _ = cv2.Rodrigues(v.rvec)
            cam = -R.T @ np.ravel(v.tvec)
            d = cam - L5
            facing = (vis_n * d).sum(1) / np.linalg.norm(d, axis=1) > 0.35        # same landmark set for every method
            xy, pc = project(np.nan_to_num(Lm), v)
            e_mm = np.linalg.norm(xy - v.pts[:len(Lm)], axis=1) * pc[:, 2] / v.K[0, 0] * 1000
            e_mm[~np.isfinite(Lm).all(1)] = np.nan
            r[v.name] = {}
            for g, idx in LMK_GROUPS.items():
                idx = [i for i in idx if facing[i]]
                vals = e_mm[idx]
                r[v.name][g] = round(float(np.nanmedian(vals)), 2) if len(idx) >= 4 and np.isfinite(vals).mean() > 0.6 else None
        return r

    # ---------------------------------------------------------------- pose: each method where its own landmarks fit
    # the photos it saw best (similarity, reference cameras). Without this an external mesh would be judged in
    # the pose that matches nosesim's surface, which favours nosesim.
    from scipy.optimize import least_squares
    vis_n = trimesh.Trimesh(verts, Fc, process=False).face_normals[a.mp_face_idx]
    fit_idx = sorted(set(sum(LMK_GROUPS.values(), [])))

    def facing_set(v):
        R, _ = cv2.Rodrigues(v.rvec)
        d = -R.T @ np.ravel(v.tvec) - L5
        return (vis_n * d).sum(1) / np.linalg.norm(d, axis=1) > 0.35

    def repose(c):
        L = c["L"]
        ok = np.isfinite(L).all(1)
        mu = np.nanmean(L[ok], 0)
        sv_ = [v for v in views if v.name in c["seen"]]
        sel = [np.array([i for i in fit_idx if ok[i] and facing_set(v)[i]]) for v in sv_]

        def tf(p, X):
            Rm, _ = cv2.Rodrigues(p[:3])
            return np.exp(p[6]) * (X - mu) @ Rm.T + mu + p[3:6]

        def resid(p):
            r = []
            for v, idx in zip(sv_, sel):
                xy, pc = project(tf(p, L[idx]), v)
                r.append(((xy - v.pts[idx]) * (pc[:, 2:] / v.K[0, 0]) * 1000).ravel())
            return np.concatenate(r)
        sol = least_squares(resid, np.zeros(7), loss="soft_l1", f_scale=2.0)
        p = sol.x
        c["pose"] = {"rot_deg": round(float(np.degrees(np.linalg.norm(p[:3]))), 2), "shift_mm": np.round(p[3:6] * 1000, 2).tolist(),
                     "scale": round(float(np.exp(p[6])), 4)}
        c["P"], c["L"] = tf(p, c["P"]), tf(p, L)     # dev_pts stay in the surface-aligned pose (shape difference)

    for c in cands:
        repose(c)

    # ---------------------------------------------------------------- per method
    report = {"note": "profile_mm / landmark_mm: lower = closer to the photo. 'held_out' = photos the method did not see. "
                      "deviation_from_nosesim is a difference to nosesim/all5, not an error. nosesim fits MediaPipe landmarks, "
                      "so landmark_mm on SEEN photos favours nosesim; held-out photos and profile silhouettes are the fair tests.",
              "methods": {}}
    for c in cands:
        rep = {"vertices": int(len(c["P"])), "faces": int(len(c["F"])), "photos_seen": c["seen"]}
        if "align_mm" in c:
            rep["align_mm"] = round(c["align_mm"], 2)
        rep["pose_refinement"] = c["pose"]
        if "dev_pts" in c:
            q, d, tri = trimesh.proximity.closest_point(ours, c["dev_pts"])
            sign = np.sign(((c["dev_pts"] - q) * ours.face_normals[tri]).sum(1))
            dev = {}
            for k in region_names:
                m = c["dev_lab"] == k
                if m.sum() > 10:
                    sd = d[m] * sign[m] * 1000
                    dev[k] = {"median_abs_mm": round(float(np.median(np.abs(sd))), 2),
                              "p95_abs_mm": round(float(np.percentile(np.abs(sd), 95)), 2), "mean_signed_mm": round(float(sd.mean()), 2)}
            rep["deviation_from_nosesim"] = dev
        rep["profile_mm"] = profile_err(c["P"], c["F"])
        rep["landmark_mm"] = lmk_err(c["L"])
        # summaries: held-out (photos not seen) and seen
        for tag, names in (("held_out", [v.name for v in views if v.name not in c["seen"]]), ("seen", c["seen"])):
            pm = [rep["profile_mm"][n][sg]["mm"] for n in names if n in rep["profile_mm"] for sg in PROFILE_SEGMENTS
                  if rep["profile_mm"][n][sg]["mm"] is not None]
            lm = {g: [rep["landmark_mm"][n][g] for n in names if rep["landmark_mm"][n][g] is not None] for g in LMK_GROUPS}
            rep[f"summary_{tag}"] = {"profile_by_segment": {sg: round(float(np.mean([rep["profile_mm"][n][sg]["mm"] for n in names
                                                             if n in rep["profile_mm"] and rep["profile_mm"][n][sg]["mm"] is not None] or [np.nan])), 2)
                                                             for sg in PROFILE_SEGMENTS},
                                     "landmark_by_region": {g: round(float(np.mean(x)), 2) if x else None for g, x in lm.items()}}
        report["methods"][c["name"]] = rep
        print(c["name"], json.dumps({k: rep[k] for k in ("summary_held_out", "summary_seen")}))
    (out / "report.json").write_text(json.dumps(report, indent=1))

    # ---------------------------------------------------------------- images: grey + common projective texture
    c0 = verts[a.masks["face"]].mean(0)
    ref = views[[v.name for v in views].index("front")]
    nviews = [novel_view(ref, c0, y) for y in (0, -40, 40, -85, 85)] + [novel_view(ref, c0, 0, -25, "down25")]
    pviews = [v for v in views]
    photos = [imgs[v.name] for v in views]
    own = None
    if args.own_texture:
        from backend import ear_fit, texture
        from backend.quality import TEX_MAX_SIDE
        import dataclasses
        fulls, tviews = [], []
        for v in views:
            full = load_image((Path(args.photos) / SLOT_FILES[v.name]).read_bytes(), TEX_MAX_SIDE)[0]
            sc = full.shape[1] / v.size[0]
            K = v.K.copy()
            K[:2] *= sc
            tviews.append(dataclasses.replace(v, pts=v.pts * sc, K=K, size=(full.shape[1], full.shape[0])))
            fulls.append(full)
        ve, _ = ear_fit.refine_ears(a, verts, tviews, fulls)
        tex, _ = texture.build_texture(a, ve, tviews, fulls)
        own = (fine(ve), sub["uv"], tex)

    def crop_sq(im, P, F, v, size=320):
        sil = silhouette(P, F, v, *v.size)
        ys, xs = np.nonzero(sil)
        if not len(ys):
            return np.full((size, size, 3), 235, np.uint8)
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        half = int(max(np.ptp(ys), np.ptp(xs)) * 0.55) + 10
        pad = cv2.copyMakeBorder(im, half, half, half, half, cv2.BORDER_CONSTANT, value=(235,) * 3)
        return cv2.resize(pad[cy:cy + 2 * half, cx:cx + 2 * half], (size, size), interpolation=cv2.INTER_AREA)

    def label(im, txt):
        im = im.copy()
        cv2.putText(im, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        return im

    for kind in ("grey", "textured"):
        rows = []
        if kind == "textured" and own is not None:
            rows.append(np.hstack([label(crop_sq(own_texture_render(own[0], ffaces, own[1], own[2], nv), fpos, ffaces, nv), "nosesim (own texture)" if j == 0 else "")
                                   for j, nv in enumerate(nviews)]))
        for c in cands:
            tiles = []
            for j, nv in enumerate(nviews):
                im = grey(c["P"], c["F"], nv, *nv.size) if kind == "grey" else projective_texture(c["P"], c["F"], nv, pviews, photos)
                # same framing for all methods: the reference head's silhouette
                tiles.append(label(crop_sq(im, fpos, ffaces, nv), c["name"] if j == 0 else ""))
            rows.append(np.hstack(tiles))
        cv2.imwrite(str(out / f"sheet_{kind}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if args.keenface:
        import subprocess
        tt = Path(__file__).with_name("turntable.py")
        subprocess.run([sys.executable, str(tt), str(out / "keenface_turntable.jpg"), args.keenface], check=False)
    print("->", out)


if __name__ == "__main__":
    main()
