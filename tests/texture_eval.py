"""Texture before/after test on the same photos (everything local; nothing is uploaded).

python tests/texture_eval.py <photo dir or 5 files> --baseline path/to/old_texture.py [--loo] [--out dir]

For every photo, the textured head (the fine mesh that the GLB / viewer shows) is rendered from that photo's
camera and compared with the photo inside each face region:
  err   mean colour difference (CIELAB delta E, lower is better)
  sharp gradient energy of the render / of the photo (1.0 = as sharp as the photo; blur < 1)
  edge  correlation of the render's and the photo's edge maps (alignment: double / shifted edges lower it)
  geo   texture-geometry consistency: MediaPipe run on the RENDER; distance of the painted eyes / brows / nose /
        lips to the model's own landmark positions, % of the inter-ocular distance (painted eyelid on the
        geometric eyelid = 0). err/edge reward copying the photo even where the geometry is off; geo does not.
methods: before (baseline file), after (current), after_nowarp (current without the alignment field)
--loo  leave-one-out: the texture is built WITHOUT the photo it is compared with (a held-out view;
       the honest test - with the photo included, a texture can simply copy it).
Also checks that the geometry is bit-identical between the two runs (only the texture may change).
"""
import argparse
import dataclasses
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import subdiv, texture  # noqa: E402
from backend.assets import get_assets  # noqa: E402
from backend.fit import Fitter, View  # noqa: E402
from backend.landmarks import get_landmarker  # noqa: E402
from backend.quality import TEX_MAX_SIDE, intrinsics, load_image  # noqa: E402
from backend.raster import face_id_buffer, pixel_bary  # noqa: E402

SLOT_FILES = {"front": "ön.jpeg", "right45": "sağ çapraaz.jpeg", "left45": "sol çapraz.jpeg",
              "right90": "sağ.jpeg", "left90": "sol.jpeg"}
WEIGHTS = {"front": 1.0, "right45": 1.0, "left45": 1.0, "right90": 0.8, "left90": 0.8}
METHODS = ("before", "after_nowarp", "after")
REGIONS = ["face", "left_eye_region", "right_eye_region", "lips", "nose", "forehead", "left_ear", "right_ear",
           "left_eyeball", "right_eyeball"]          # eye_region masks hold the lids, not the eyeball


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("backend._texture_baseline", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "backend"
    spec.loader.exec_module(mod)
    return mod


def render(fpos, faces, uv, tex, v, W, H, region_of_face):
    R, _ = cv2.Rodrigues(v.rvec)
    pc = fpos @ R.T + v.tvec
    xy = np.stack([v.K[0, 0] * pc[:, 0] / pc[:, 2] + v.K[0, 2], v.K[1, 1] * pc[:, 1] / pc[:, 2] + v.K[1, 2]], 1)
    fc = pc[faces].mean(1)
    fn = np.cross(pc[faces[:, 1]] - pc[faces[:, 0]], pc[faces[:, 2]] - pc[faces[:, 0]])
    cosf = -(fn * fc).sum(1) / (np.linalg.norm(fn, axis=1) * np.linalg.norm(fc, axis=1) + 1e-12)
    order = np.flatnonzero(cosf > 0)
    order = order[np.argsort(-fc[order, 2])]
    ids = face_id_buffer(xy, faces, W, H, order)
    ys, xs, f, b = pixel_bary(ids, xy, faces)
    t = (b[:, :, None] * uv[faces[f]]).sum(1)
    TH, TW = tex.shape[:2]                            # the atlas with the eye texture is not square
    out = np.zeros((H, W, 3), np.uint8)
    out[ys, xs] = np.clip(texture._sample(tex, t[:, 0] * TW - 0.5, (1 - t[:, 1]) * TH - 0.5).reshape(-1, 3), 0, 255)
    reg = np.zeros((H, W), np.int32)                  # bit mask of regions, only well-facing surface (< 60 deg)
    good = cosf[f] > 0.5
    reg[ys[good], xs[good]] = region_of_face[f[good]]
    return out, reg


def metrics(photo, rend, reg):
    lab_p = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB).astype(np.float64) * [100 / 255, 1, 1]
    lab_r = cv2.cvtColor(rend, cv2.COLOR_BGR2LAB).astype(np.float64) * [100 / 255, 1, 1]
    dE = np.linalg.norm(lab_p - lab_r, axis=2)
    def grad(im):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    gp, gr = grad(photo), grad(rend)
    out = {}
    for k, name in enumerate(REGIONS):
        m = (reg >> k) & 1 > 0
        m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # away from the silhouette
        if m.sum() < 400:
            continue
        a, c = gp[m], gr[m]
        corr = float(np.corrcoef(a, c)[0, 1]) if a.std() > 0 and c.std() > 0 else 0.0
        out[name] = {"err": round(float(dE[m].mean()), 2), "sharp": round(float((c ** 2).mean() / max((a ** 2).mean(), 1e-9)), 3),
                     "edge": round(corr, 3), "px": int(m.sum())}
    return out


def lmk_consistency(a, verts, v, rend, photo, mask):
    from backend.debug import BROWS, EYE_L, EYE_R, LIPS
    from backend.fit import NOSE_LMK
    comp = photo.copy()
    comp[mask] = rend[mask]
    det = get_landmarker().detect(comp)
    if not det.ok:
        return None
    tri = a.flame.faces[a.mp_face_idx]
    L = np.einsum("lk,lkc->lc", a.mp_bary, verts[tri])
    R, _ = cv2.Rodrigues(v.rvec)
    pc = L @ R.T + v.tvec
    uv = (pc[:, :2] / pc[:, 2:]) * [v.K[0, 0], v.K[1, 1]] + [v.K[0, 2], v.K[1, 2]]
    io = np.linalg.norm(uv[33] - uv[263])
    out = {}
    for name, idx in (("eyes", EYE_L + EYE_R), ("brows", BROWS), ("lips", LIPS), ("nose", list(NOSE_LMK))):
        out[name] = round(float(np.linalg.norm(det.pts[idx] - uv[idx], axis=1).mean() / io * 100), 2)
    return out


def main():
    global METHODS
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--loo", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", default="", help="texture settings for this run, e.g. PHOTO_ALIGN_MAX_PX:4")
    ap.add_argument("--methods", default=",".join(METHODS), help="subset of " + ",".join(METHODS))
    args = ap.parse_args()
    METHODS = tuple(args.methods.split(","))
    for kv in filter(None, args.set.split(",")):
        k, v = kv.split(":")
        cur = getattr(texture, k)
        setattr(texture, k, type(cur)(int(v)) if isinstance(cur, bool) else type(cur)(v))
    if len(args.photos) == 1 and Path(args.photos[0]).is_dir():
        paths = {s: Path(args.photos[0]) / f for s, f in SLOT_FILES.items()}
    else:
        paths = dict(zip(SLOT_FILES, map(Path, args.photos)))
    a = get_assets()
    views, imgs, fulls = [], [], []
    for slot, pth in paths.items():
        data = pth.read_bytes()
        bgr, focal = load_image(data)
        det = get_landmarker().detect(bgr)
        if not det.ok:
            continue
        views.append(View(slot, det.pts, intrinsics(bgr, focal), (bgr.shape[1], bgr.shape[0]), WEIGHTS[slot]))
        imgs.append(bgr)
        fulls.append(load_image(data, TEX_MAX_SIDE)[0])
    verts, _ = Fitter(a).fit(views)
    tviews = []
    for v, img, full in zip(views, imgs, fulls):
        s = full.shape[1] / img.shape[1]
        K = v.K.copy()
        K[:2] *= s
        tviews.append(dataclasses.replace(v, pts=v.pts * s, K=K, size=(full.shape[1], full.shape[0])))
    base = load_baseline(args.baseline)
    vi, ti, nf, first, sub = subdiv.fine_topology(a)
    fpos = sub["S"] @ verts[vi].astype(np.float64)
    faces = sub["faces"].astype(np.int64)
    uv = sub["uv"].astype(np.float64)
    parent = np.arange(len(faces)) % len(a.flame.faces)
    region_of_face = np.zeros(len(faces), np.int32)
    for k, name in enumerate(REGIONS):
        vm = np.zeros(a.flame.n_verts, bool)
        vm[a.masks[name]] = True
        region_of_face |= vm[a.flame.faces[parent]].all(1).astype(np.int32) << k
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    def build(method, keep):
        t = time.perf_counter()
        if method == "before":
            try:                                     # current interface: full-res views, returns (tex, info)
                tex = base.build_texture(a, verts, [tviews[i] for i in keep], [fulls[i] for i in keep])
            except TypeError:                        # very old interface
                tex = base.build_texture(a, verts, [views[i] for i in keep], [imgs[i] for i in keep])
            if isinstance(tex, tuple):
                tex, uv_m = texture.combined_atlas(tex[0], tex[1] if len(tex) > 1 and isinstance(tex[1], dict) else None, uv)
            else:
                uv_m = uv
        else:
            texture.USE_WARP = method == "after"
            tex, info = texture.build_texture(a, verts, [tviews[i] for i in keep], [fulls[i] for i in keep])
            tex, uv_m = texture.combined_atlas(tex, info, uv)      # own eye texture, if any
            texture.USE_WARP = True
        return (tex, uv_m), time.perf_counter() - t

    results = {"geometry": {"verts_sha": __import__("hashlib").sha1(verts.astype(np.float32).tobytes()).hexdigest()}}
    modes = [("all", None)] + ([("loo", i) for i in range(len(views))] if args.loo else [])
    for mode, held in modes:
        keep = [i for i in range(len(views)) if i != held]
        targets = range(len(views)) if held is None else [held]
        for method in METHODS:
            (tex, uv_m), dt = build(method, keep)
            for i in targets:
                v, img = tviews[i], fulls[i]                    # compared at the photo's full resolution
                rend, reg = render(fpos, faces, uv_m, tex, v, img.shape[1], img.shape[0], region_of_face)
                m = metrics(img, rend, reg)
                m["geo"] = lmk_consistency(a, verts, v, rend, img, reg > 0) if abs(views[i].yaw) < 45 else None
                results.setdefault(mode, {}).setdefault(v.name, {})[method] = m
                if out_dir:
                    ys, xs = np.nonzero(reg)
                    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
                    crop = lambda im: im[max(y0 - 30, 0):y1 + 30, max(x0 - 30, 0):x1 + 30]
                    cv2.imwrite(str(out_dir / f"{mode}_{v.name}_{method}.jpg"), np.hstack([crop(img), crop(rend)]))
            print(f"{mode:4s} {method:6s} built in {dt:5.1f}s", flush=True)
    # summary: mean over views, per region
    for mode in ["all"] + (["loo"] if args.loo else []):
        print(f"\n== {mode} ({'texture includes the photo' if mode == 'all' else 'held-out photo'}) ==")
        print(f"{'region':18s} " + "  ".join(f"{k + ' ' + m:>17s}" for k in ("err", "sharp", "edge") for m in METHODS))
        for name in REGIONS:
            vals = {m: [d[m][name] for d in results[mode].values() if name in d.get(m, {})] for m in METHODS}
            if not all(vals.values()):
                continue
            row = "  ".join(f"{np.mean([r[k] for r in vals[m]]):17.3f}" for k in ("err", "sharp", "edge") for m in METHODS)
            print(f"{name:18s} {row}")
        print("texture-geometry consistency (% inter-ocular, lower = painted features on the model's features):")
        for m in METHODS:
            g = [d[m]["geo"] for d in results[mode].values() if d.get(m, {}).get("geo")]
            if g:
                print(f"  {m:13s} " + "  ".join(f"{k} {np.mean([x[k] for x in g]):5.2f}" for k in g[0]) + f"   ({len(g)} views)")
    if out_dir:
        (out_dir / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
