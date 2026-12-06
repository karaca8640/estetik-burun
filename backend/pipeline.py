"""Photo(s) -> personalised, textured FLAME head + viewer payload."""
from __future__ import annotations

import dataclasses
import json
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

import os

from . import anatomy, ear_fit, export, subdiv, texture
from . import debug as dbgmod
from .assets import DATA, get_assets
from .fit import Fitter, View, solve_pnp, yaw_from_R, landmark_weights
from .landmarks import FaceDet, get_landmarker
from .quality import TEX_MAX_SIDE, check_photo, intrinsics, load_image

RUNS = DATA / "runs"
SLOTS = ["front", "right45", "left45", "right90", "left90"]
REQUIRED = ["front", "right45", "left45"]
VIDEO_TEX_MARGIN_DEG = 10.0    # texture: video frames only beyond the photos' yaw range by this much
PROFILE_MIN_YAW = 45.0     # a profile photo measured below this is a misplaced face mesh, not a profile


class PipelineError(Exception):
    def __init__(self, msg, details=None):
        super().__init__(msg)
        self.details = details or {}


def analyse_image(data: bytes, slot: str):
    """Decode + landmarks + quick pose + checks (used by /api/check and the pipeline)."""
    a = get_assets()
    bgr, focal = load_image(data)
    det = get_landmarker().detect(bgr)
    K = intrinsics(bgr, focal)
    yaw = pitch = None
    if det.ok:
        f = Fitter.__new__(Fitter)
        v = View(slot, det.pts, K, (bgr.shape[1], bgr.shape[0]))
        tmpl = _lmk_template(a)
        rvec, tvec = solve_pnp(v, tmpl, landmark_weights(a))
        R, _ = cv2.Rodrigues(rvec)
        yaw = yaw_from_R(R)
    misplaced = slot in ("right90", "left90") and yaw is not None and abs(yaw) < PROFILE_MIN_YAW
    if misplaced:
        # a true profile measured as nearly frontal: MediaPipe put its face mesh on the ear or the hair
        # (seen on full 90° profiles). Fitting to it would bend the whole head, so the photo is not used.
        det = FaceDet(ok=False)
        yaw = None
    errors, warns = check_photo(bgr, det, slot, yaw)
    if misplaced:
        warns[:] = ["Profil fotoğrafında yüz noktaları güvenilir bulunamadı (yüz yerine kulak ya da saç algılandı); "
                    "bu fotoğraf kullanılmayacak. Başınızı biraz daha az çevirip (yaklaşık 75°, karşı gözün kirpikleri "
                    "burnun arkasından hafifçe görünsün) tekrar çekin."]
    return {"bgr": bgr, "K": K, "focal": focal, "det": det, "yaw": yaw, "errors": errors, "warnings": warns}


_TMPL = None


def _lmk_template(a):
    global _TMPL
    if _TMPL is None:
        tri = a.flame.faces[a.mp_face_idx]
        _TMPL = np.einsum("lk,lkc->lc", a.mp_bary, a.flame.v_template[tri])
    return _TMPL


def _eye_openness(pts, near=None):
    """Lid opening / eye width of each eye (MediaPipe 478 points). near: only the wider (nearer) eye."""
    out = []
    for pairs, (c0, c1) in (([(160, 144), (159, 145), (158, 153)], (33, 133)),
                            ([(387, 373), (386, 374), (385, 380)], (263, 362))):
        ap = np.mean([np.linalg.norm(pts[u] - pts[d]) for u, d in pairs])
        wd = np.linalg.norm(pts[c0] - pts[c1])
        out.append((wd, ap / max(wd, 1e-6)))
    if near:
        return [max(out)[1]]
    return [r for _, r in out]


def eye_openness_warning(analysed, tol=0.15):
    """The eye shape is fitted to the front photo (its eyes are on the texture). If the obliques show the
    eyes clearly more open or closed (a smile / squint in one photo), say so: one head cannot match both."""
    f = analysed.get("front")
    if not f or not f["det"].ok:
        return None
    ref = np.mean(_eye_openness(f["det"].pts))
    # an oblique view shortens the eye's width by ~cos(yaw), not its opening: corrected
    others = [_eye_openness(analysed[s]["det"].pts, near=True)[0] * np.cos(np.radians(analysed[s]["yaw"] or 0))
              for s in ("right45", "left45") if s in analysed and analysed[s]["det"].ok]
    if not others or ref <= 0:
        return None
    d = np.mean(others) / ref - 1
    if abs(d) < tol:
        return None
    how = "daha kısık" if d > 0 else "daha açık"
    return (f"Ön fotoğrafta gözler çapraz fotoğraflardakinden belirgin şekilde {how} (yaklaşık %{abs(d) * 100:.0f}). "
            "Göz şekli ön fotoğrafa göre oturtuldu. En doğru sonuç için tüm fotoğrafları aynı rahat, doğal "
            "bakışla (gülümsemeden, gözleri kısmadan) tekrar çekin.")


def video_frames(path: Path, max_frames: int = 8):
    """Pick sharp frames spread over head yaw from a short turning video."""
    a = get_assets()
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idxs = np.linspace(0, max(n - 1, 0), num=min(28, max(n, 1))).astype(int) if n > 0 else []
    cands = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        s = min(1.0, 1280 / max(h, w))
        if s < 1:
            fr = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        det = get_landmarker().detect(fr)
        if not det.ok:
            continue
        K = intrinsics(fr)
        v = View(f"video{i}", det.pts, K, (fr.shape[1], fr.shape[0]))
        rvec, tvec = solve_pnp(v, _lmk_template(a), landmark_weights(a))
        yaw = yaw_from_R(cv2.Rodrigues(rvec)[0])
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(g, cv2.CV_64F).var()
        cands.append((yaw, sharp, fr, det, K, i))
    cap.release()
    # one sharpest frame per 15-degree yaw bin
    best = {}
    for c in cands:
        b = int(np.floor((c[0] + 90) / 15))
        if b not in best or c[1] > best[b][1]:
            best[b] = c
    chosen = sorted(best.values(), key=lambda c: c[0])
    if len(chosen) > max_frames:
        sel = np.linspace(0, len(chosen) - 1, max_frames).astype(int)
        chosen = [chosen[i] for i in sel]
    return chosen


def reconstruct(files: dict, video_path: Path | None = None, progress=lambda s, p: None, debug: bool | None = None,
                tex_res: int | None = None):
    """debug: write every stage to data/runs/<id>/debug (default: NOSESIM_DEBUG env). tex_res: 2048 (default)
    or 4096 (NOSESIM_TEX_RES env); 4096 only adds real detail where the photos have it (see the report)."""
    t0 = time.perf_counter()
    a = get_assets()
    run_id = time.strftime("%H%M%S") + "-" + uuid.uuid4().hex[:6]
    out = RUNS / run_id
    if debug is None:
        debug = dbgmod.enabled_by_env()
    dbg = dbgmod.Debug(out / "debug" if debug else None)
    tex_res = int(tex_res or os.environ.get("NOSESIM_TEX_RES", 0) or a.tex_res)
    timings = {}
    progress("Fotoğraflar kontrol ediliyor", 0.05)
    missing = [s for s in REQUIRED if s not in files]
    if missing:
        names = {"front": "Ön", "right45": "Sağ çapraz", "left45": "Sol çapraz"}
        raise PipelineError("Eksik fotoğraf: " + ", ".join(names[m] for m in missing))
    analysed = {}
    problems = {}
    for slot in SLOTS:
        if slot in files:
            r = analyse_image(files[slot], slot)
            analysed[slot] = r
            if r["errors"] and slot in REQUIRED:
                problems[slot] = r["errors"]
    if problems:
        raise PipelineError("Bazı fotoğraflar kullanılamıyor.", problems)
    # obliques: whichever way the person turned, use both sides
    o1, o2 = analysed["right45"], analysed["left45"]
    if o1["yaw"] is not None and o2["yaw"] is not None and np.sign(o1["yaw"]) == np.sign(o2["yaw"]):
        raise PipelineError("İki çapraz fotoğrafta da baş aynı yöne dönük. Biri sağa, biri sola dönük olmalı.",
                            {"right45": ["Baş yönü diğer çapraz fotoğrafla aynı."]})
    timings["check"] = time.perf_counter() - t0

    views, images, tex_images = [], [], {}
    weights = {"front": 1.0, "right45": 1.0, "left45": 1.0, "right90": 0.8, "left90": 0.8}
    for slot, r in analysed.items():
        if not r["det"].ok:
            continue
        bgr = r["bgr"]
        views.append(View(slot, r["det"].pts, r["K"], (bgr.shape[1], bgr.shape[0]), weights[slot]))
        images.append(bgr)
        # texture: the same photo at its full resolution (fit and landmarks stay on the 1600 px copy)
        full, _ = load_image(files[slot], TEX_MAX_SIDE)
        tex_images[slot] = full if full.shape[1] >= bgr.shape[1] else bgr
        if dbg:
            dbg.write_bytes(f"00_original_{slot}.jpg", files[slot])      # as uploaded
            dbg.img(f"01_preprocessed_{slot}", bgr, None)                # EXIF-rotated, max 1600 px
    used_video = False
    # with both profile photos every side of the head is already photographed sharply: video frames
    # (blurrier, lower resolution) would only add time (the whole run must stay under a minute)
    eye_note = eye_openness_warning(analysed)
    if eye_note:
        analysed["front"]["warnings"].append(eye_note)
    profiles = sum(1 for v in views if v.name in ("right90", "left90"))
    if video_path is not None and profiles == 2:
        analysed["front"]["warnings"].append(
            "İki profil fotoğrafı olduğu için video kullanılmadı (fotoğraflar daha net; süre kısa kalır).")
        video_path = None
    if video_path is not None:
        progress("Video kareleri seçiliyor", 0.15)
        t1 = time.perf_counter()
        for yaw, sharp, fr, det, K, i in video_frames(video_path):
            views.append(View(f"video{i}", det.pts, K, (fr.shape[1], fr.shape[0]), 0.4))
            images.append(fr)
            used_video = True
        timings["video"] = time.perf_counter() - t1

    progress("3D kafa şekli çıkarılıyor", 0.3)
    t1 = time.perf_counter()
    fitter = Fitter(a)
    verts, coef = fitter.fit(views)
    timings["fit"] = time.perf_counter() - t1
    # the ears: MediaPipe has no ear landmarks -> outline of the pinna fitted to the profile photos
    t1 = time.perf_counter()
    verts, ear_stats = ear_fit.refine_ears(a, verts, views, images, log=lambda m: print("  ", m, flush=True), debug=dbg)
    timings["ear_fit"] = time.perf_counter() - t1
    if dbg:
        dbg.put("ear_fit", ear_stats)
    if dbg:
        rep_, mproj = dbgmod.landmark_report(a, verts, views)
        for slot, r in analysed.items():
            if slot in rep_:
                rep_[slot]["focal_source"] = "EXIF" if r.get("focal") else "assumed 0.72 x long side (no EXIF focal length)"
        dbg.put("cameras", rep_)
        for v, img in zip(views, images):
            dbg.img(f"02_landmarks_{v.name}", dbgmod.landmark_overlay(img, v.pts, mproj[v.name]), None)

    progress("Ten dokusu giydiriliyor", 0.65)
    t1 = time.perf_counter()
    # photos get priority for the texture; video frames only fill gaps: a frame turned no further than the
    # photos (plus a margin) adds nothing the photos do not show sharper, but costs texture time
    pyaws = [v.yaw for v in views if not v.name.startswith("video")]
    lo, hi = min(pyaws) - VIDEO_TEX_MARGIN_DEG, max(pyaws) + VIDEO_TEX_MARGIN_DEG
    tex_views, tex_imgs = [], []
    for v, img in zip(views, images):
        if v.name.startswith("video") and lo <= v.yaw <= hi:
            continue
        full = tex_images.get(v.name, img)
        s = full.shape[1] / img.shape[1]                   # intrinsics scale with the image, pose does not
        K = v.K.copy()
        K[:2] *= s
        tv = dataclasses.replace(v, pts=v.pts * s, K=K, size=(full.shape[1], full.shape[0]),
                                 weight=0.25 if v.name.startswith("video") else v.weight)
        tex_views.append(tv)
        tex_imgs.append(full)
    tex, tinfo = texture.build_texture(a, verts, tex_views, tex_imgs, log=lambda m: print("  ", m, flush=True),
                                       debug=dbg, res=tex_res)
    timings["texture"] = time.perf_counter() - t1

    progress("Model hazırlanıyor", 0.85)
    t1 = time.perf_counter()
    pts = anatomy.find_points(a, verts)
    # UV-split coarse mesh; first = a split vertex of each FLAME vertex (anatomy points live on FLAME vertices)
    vi, ti, nf, first, _sub = subdiv.fine_topology(a)
    pos = verts[vi].astype(np.float32)
    uv = a.vt[ti].astype(np.float32)
    # smooth render mesh (Loop subdivision as a linear map of the coarse mesh) + neck/shoulder bust
    sub, fpos, (bP, bC, bF, _) = subdiv.build(a, pos, first, tex)
    out.mkdir(parents=True, exist_ok=True)
    fnrm = subdiv.fine_normals(sub, fpos)                  # seam-free smooth normals (welded vertices)
    cv2.imwrite(str(out / "texture.png"), tex)
    cv2.imwrite(str(out / "texture.jpg"), tex, [cv2.IMWRITE_JPEG_QUALITY, 92])
    # 255 = photographed head-on and sharply, 0 = not in any photo (filled, not real data)
    cv2.imwrite(str(out / "confidence.png"), tinfo["confidence"])
    cv2.imwrite(str(out / "roughness.png"), np.clip(tinfo["roughness"] * 255, 0, 255).astype(np.uint8))
    # eyeball triangles of the render mesh: own glossy material (cornea), in the GLB and the viewer
    eye_v = np.zeros(a.flame.n_verts, bool)
    eye_v[np.concatenate([a.masks["left_eyeball"], a.masks["right_eyeball"]])] = True
    eye_f = (sub["S"] @ eye_v[vi].astype(np.float64)) > 0.999          # fine vertex made only of eyeball vertices
    eye_tris = np.flatnonzero(eye_f[sub["faces"]].all(1)).astype(np.uint32)
    eye_tex, eye_uv = tinfo.get("eye_tex"), tinfo.get("eye_uv")
    if eye_tex is not None:
        cv2.imwrite(str(out / "eye.png"), eye_tex)
        cv2.imwrite(str(out / "eye_mat.png"), tinfo["eye_mat"])      # G = roughness, R = wet (clearcoat)
    export.write_glb(out / "model.glb", fpos, sub["uv"], sub["faces"], tex, normals=fnrm, roughness=tinfo["roughness"],
                     eye_faces=eye_tris, eye_tex=eye_tex, eye_uv=eye_uv, eye_mat=tinfo.get("eye_mat"))
    export.write_obj_zip(out / "model_obj.zip", fpos, sub["uv"], sub["faces"], tex)
    S = sub["S"]
    total = time.perf_counter() - t0
    timings["export"] = time.perf_counter() - t1
    timings["total"] = total
    if dbg:
        f64 = fpos.astype(np.float64)
        sf = sub["faces"].astype(np.int64)
        for v, img in zip(views, images):
            rd, grey, mask = dbgmod.render_view(f64, sf, sub["uv"].astype(np.float64), tex, v, img.shape[1], img.shape[0])
            dbg.img(f"03_reprojection_{v.name}", dbgmod.reprojection_panel(img, rd, grey, mask), 2400)
        dbg.img("tex_40_final_texture", tex, 2048)
        export.write_glb(out / "debug" / "mesh_untextured.glb", fpos, None, sub["faces"], None, normals=fnrm)
        dbg.put("timings_s", {k: round(v, 2) for k, v in timings.items()})
        dbg.put("final_glb", str(out / "model.glb"))
        dbg.flush()
    payload = {
        "id": run_id,
        "positions": export.b64(pos),
        "uvs": export.b64(uv),
        "indices": export.b64(nf.astype(np.uint32)),
        "flameIndex": export.b64(vi.astype(np.uint32)),
        "noseWeight": export.b64(a.nose_soft[vi].astype(np.float32)),
        "nVerts": int(len(pos)),
        "anatomy": {k: int(first[v]) for k, v in pts.items()},
        "views": [{"name": v.name, "yaw": round(float(v.yaw), 1)} for v in views],
        "usedVideo": used_video,
        "timings": {k: round(v, 2) for k, v in timings.items()},
        "texture": {k: v for k, v in tinfo.items() if k not in ("confidence", "roughness", "eye_tex", "eye_uv", "eye_verts", "eye_mat")},
        "warnings": {s: r["warnings"] for s, r in analysed.items() if r["warnings"]},
        "units": "metres (FLAME), editor sliders in mm / degrees",
        "sub": {
            "ptr": export.b64(S.indptr.astype(np.uint32)),
            "col": export.b64(S.indices.astype(np.uint32)),
            "w": export.b64(S.data.astype(np.float32)),
            "uvs": export.b64(sub["uv"]),
            "indices": export.b64(sub["faces"]),
            "flameIndex": export.b64(sub["flame"]),
            "nVerts": int(S.shape[0]),
            "eyeTris": export.b64(eye_tris),
            **({"eyeVerts": export.b64(tinfo["eye_verts"].astype(np.uint32)),
                "eyeUvs": export.b64(eye_uv[tinfo["eye_verts"]].astype(np.float32))} if eye_tex is not None else {}),
        },
        "bust": {
            "positions": export.b64(bP), "colors": export.b64(bC), "indices": export.b64(bF),
        },
    }
    (out / "viewer.json").write_text(json.dumps(payload))
    progress("Hazır", 1.0)
    return payload
