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


# --------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos")
    ap.add_argument("results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--flame-uv-obj", default=str(DEFAULT_UV_OBJ))
    ap.add_argument("--keenface", default=None, help="reference GLB; only rendered for a visual comparison")
    args = ap.parse_args()
    out = Path(args.out) if args.out else Path(args.results).with_suffix("").parent / "compare_out"
    out.mkdir(parents=True, exist_ok=True)

    a = get_assets()
    views, imgs = [], []
    for slot, f in SLOT_FILES.items():
        data = (Path(args.photos) / f).read_bytes()
        bgr, focal = load_image(data)
        det = get_landmarker().detect(bgr)
        if det.ok:
            views.append(View(slot, det.pts, intrinsics(bgr, focal), (bgr.shape[1], bgr.shape[0]), WEIGHTS[slot]))
            imgs.append(bgr)
    verts, _ = Fitter(a).fit(views)
    vi, ti, nf, first, sub = subdiv.fine_topology(a)
    fpos = sub["S"] @ verts[vi].astype(np.float64)
    ffaces = sub["faces"].astype(np.int64)
    ours = trimesh.Trimesh(fpos, ffaces, process=False)
    Fc = a.flame.faces

    # region label per coarse FLAME vertex (for the external vertices through their correspondence)
    region_names = ["nose", "lips", "left_eye_region", "right_eye_region", "forehead", "face"]
    vlab = np.full(a.flame.n_verts, "", object)
    for k in reversed(region_names):
        vlab[a.masks[k]] = k
    stable_v = np.zeros(a.flame.n_verts, bool)
    stable_v[a.masks["face"]] = True
    for k in ("nose", "lips", "left_eye_region", "right_eye_region", "left_eyeball", "right_eyeball"):
        stable_v[a.masks[k]] = False

    Vt, VT, Ft, FT = read_obj(args.flame_uv_obj)
    if len(Vt) != a.flame.n_verts:
        raise SystemExit("flame-uv-obj is not a FLAME (5023 vertex) template")

    res = Results(args.results)
    meshes = res.meshes()
    print(f"{len(meshes)} external meshes: {[m[0] for m in meshes]}")

    # photo silhouettes for the profile metric
    W0, H0 = views[0].size
    lmk_tri = Fc[a.mp_face_idx]
    report = {"nosesim": {}, "external": {}}
    prof_rows, prof_photo, prof_scale, prof_dir = {}, {}, {}, {}
    for v, img in zip(views, imgs):
        if not v.name.endswith("90"):
            continue
        W, H = v.size
        R, _ = cv2.Rodrigues(v.rvec)
        m, s = person_mask(img, verts, Fc, R, np.ravel(v.tvec), v.K, a.masks["face"], side=max(W, H))
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0
        L = np.einsum("lk,lkc->lc", a.mp_bary, verts[lmk_tri])
        lxy, lpc = project(L, v)
        y0, y1 = int(lxy[168, 1]), int(lxy[0, 1])               # nasion .. upper lip
        rows = np.arange(min(y0, y1), max(y0, y1))
        head_c, _ = project(verts.mean(0, keepdims=True), v)
        facing_right = lxy[1, 0] > head_c[0, 0]                  # nose tip right of the head centre
        prof_rows[v.name], prof_dir[v.name] = rows, facing_right
        prof_photo[v.name] = profile_curve(m, rows, facing_right)
        prof_scale[v.name] = float(lpc[1, 2] / v.K[0, 0] * 1000)  # mm per pixel at the nose tip

    def profile_err(P, F):
        r = {}
        for v in views:
            if v.name not in prof_rows:
                continue
            W, H = v.size
            c = profile_curve(silhouette(P, F, v, W, H), prof_rows[v.name], prof_dir[v.name])
            d = np.abs(c - prof_photo[v.name])
            r[v.name] = round(float(np.nanmean(d) * prof_scale[v.name]), 2) if np.isfinite(d).any() else None
        return r

    report["nosesim"] = {"profile_mm": profile_err(fpos, ffaces), "vertices": int(len(fpos)), "faces": int(len(ffaces))}
    print("nosesim profile_mm", report["nosesim"]["profile_mm"])

    renders = {"nosesim": [grey(fpos, ffaces, v, *v.size) for v in views]}
    ours_n = ours.vertex_normals
    for name, X, F, uv in meshes:
        uvc = np.c_[uv[:, 0] + UV_SHIFT[0], 1 - uv[:, 1] + UV_SHIFT[1]]
        f, b, e = uv_to_bary(uvc, VT, FT)
        ok = e < 1e-3
        corr = (b[:, :, None] * verts[Ft[f]]).sum(1)                    # same FLAME faces, our fitted positions
        lab_e = vlab[Ft[f, np.argmax(b, 1)]]
        stab_e = stable_v[Ft[f, np.argmax(b, 1)]] & ok
        (s, R, t), align_mm = align(X, corr, ok, stab_e, ours)
        Xa = s * X @ R.T + t
        q, d, tri = trimesh.proximity.closest_point(ours, Xa)
        sign = np.sign(((Xa - q) * ours.face_normals[tri]).sum(1))
        dev = {}
        for k in region_names:
            m = (lab_e == k) & ok
            if m.sum() > 10:
                sd = d[m] * sign[m] * 1000
                dev[k] = {"median_abs_mm": round(float(np.median(np.abs(sd))), 2),
                          "p95_abs_mm": round(float(np.percentile(np.abs(sd), 95)), 2),
                          "mean_signed_mm": round(float(sd.mean()), 2)}
        rep = {"vertices": int(len(X)), "faces": int(len(F)), "scale": round(float(s), 5),
               "align_mm": round(align_mm, 2), "deviation_from_nosesim": dev, "profile_mm": profile_err(Xa, F)}
        report["external"][name] = rep
        renders[name] = [grey(Xa, F, v, *v.size) for v in views]
        np.save(out / f"{name.replace('/', '_')}_aligned.npy", Xa)
        print(name, json.dumps(rep))

    # contact sheet: rows = methods, columns = photo + grey renders per view (cropped to the head)
    tiles = []
    for v, img in zip(views, imgs):
        W, H = v.size
        m = silhouette(fpos, ffaces, v, W, H)
        ys, xs = np.nonzero(m)
        cy, cx, half = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2, max(np.ptp(ys), np.ptp(xs)) // 2 + 40
        def crop(im):                                   # same square around the head in every row
            p = cv2.copyMakeBorder(im, half, half, half, half, cv2.BORDER_CONSTANT, value=(235,) * 3)
            return cv2.resize(p[cy:cy + 2 * half, cx:cx + 2 * half], (300, 300), interpolation=cv2.INTER_AREA)
        col = [crop(img)] + [crop(r[[q.name for q in views].index(v.name)]) for r in renders.values()]
        tiles.append(np.vstack(col))
    hmax = max(t.shape[0] for t in tiles)
    sheet = np.hstack([cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(235,) * 3) for t in tiles])
    cv2.imwrite(str(out / "compare_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    report["sheet_rows"] = ["photo"] + list(renders)
    if args.keenface:
        import subprocess
        tt = Path(__file__).with_name("turntable.py")
        subprocess.run([sys.executable, str(tt), str(out / "keenface_turntable.jpg"), args.keenface], check=False)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
