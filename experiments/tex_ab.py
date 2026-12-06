"""Texture-only A/B runs on the same photos: the fit is computed once and cached, then build_texture is
re-run with different settings and written as GLBs (same geometry) for close-up comparison. Local only.
python experiments/tex_ab.py <photo dir> <out dir> NAME=SETTINGS ...   e.g.  base=USE_PARSING:0 parse=USE_PARSING:1
"""
import dataclasses
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import ear_fit, subdiv, texture  # noqa: E402
from backend.assets import get_assets  # noqa: E402
from backend.debug import Debug  # noqa: E402
from backend.export import write_glb  # noqa: E402
from backend.fit import Fitter, View  # noqa: E402
from backend.landmarks import get_landmarker  # noqa: E402
from backend.quality import TEX_MAX_SIDE, intrinsics, load_image  # noqa: E402

SLOT_FILES = {"front": "ön.jpeg", "right45": "sağ çapraaz.jpeg", "left45": "sol çapraz.jpeg",
              "right90": "sağ.jpeg", "left90": "sol.jpeg"}
WEIGHTS = {"front": 1.0, "right45": 1.0, "left45": 1.0, "right90": 0.8, "left90": 0.8}


def main():
    photos, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    a = get_assets()
    cache = out / "fit_cache_ears.pkl"           # fit + ear outline fit, as in the pipeline
    if cache.exists():
        verts, tviews = pickle.loads(cache.read_bytes())
    else:
        views, imgs = [], []
        for slot, f in SLOT_FILES.items():
            data = (photos / f).read_bytes()
            bgr, focal = load_image(data)
            det = get_landmarker().detect(bgr)
            if det.ok:
                views.append(View(slot, det.pts, intrinsics(bgr, focal), (bgr.shape[1], bgr.shape[0]), WEIGHTS[slot]))
                imgs.append(bgr)
        verts, _ = Fitter(a).fit(views)
        verts, _ = ear_fit.refine_ears(a, verts, views, imgs)
        tviews = []
        for v, img in zip(views, imgs):
            full = load_image((photos / SLOT_FILES[v.name]).read_bytes(), TEX_MAX_SIDE)[0]
            s = full.shape[1] / img.shape[1]
            K = v.K.copy()
            K[:2] *= s
            tviews.append(dataclasses.replace(v, pts=v.pts * s, K=K, size=(full.shape[1], full.shape[0])))
        cache.write_bytes(pickle.dumps((verts, tviews)))
    fulls = [load_image((photos / SLOT_FILES[v.name]).read_bytes(), TEX_MAX_SIDE)[0] for v in tviews]
    vi, ti, nf, first, sub = subdiv.fine_topology(a)
    fpos = sub["S"] @ verts[vi].astype(np.float64)
    fnrm = subdiv.fine_normals(sub, fpos)
    defaults = {k: getattr(texture, k) for k in dir(texture) if k.isupper()}
    for spec in [s for s in sys.argv[3:] if not s.startswith("--")]:
        name, _, settings = spec.partition("=")
        for k, v in defaults.items():
            setattr(texture, k, v)
        for kv in filter(None, settings.split(",")):
            k, v = kv.split(":")
            cur = getattr(texture, k)
            setattr(texture, k, type(cur)(int(v)) if isinstance(cur, bool) else type(cur)(v))
        t = time.time()
        dbg = Debug(out / f"debug_{name}") if "--debug" in sys.argv else None
        tex, info = texture.build_texture(a, verts, tviews, fulls, log=lambda m: print("  ", m), debug=dbg)
        if dbg:
            dbg.flush()
        eye_v = np.zeros(a.flame.n_verts, bool)
        eye_v[np.concatenate([a.masks["left_eyeball"], a.masks["right_eyeball"]])] = True
        eye_f = (sub["S"] @ eye_v[vi].astype(np.float64)) > 0.999
        eye_tris = np.flatnonzero(eye_f[sub["faces"]].all(1))
        write_glb(out / f"{name}.glb", fpos, sub["uv"], sub["faces"], tex, normals=fnrm, roughness=info["roughness"],
                  eye_faces=eye_tris, eye_tex=info.get("eye_tex"), eye_uv=info.get("eye_uv"),
                  eye_mat=info.get("eye_mat"))
        print(f"{name}: {time.time() - t:.1f}s coverage {info['coverage']}")


if __name__ == "__main__":
    main()
