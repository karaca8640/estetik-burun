"""FastAPI server: photo checks, reconstruction jobs, model files and the web UI.

Run:  .venv\\Scripts\\python -m uvicorn backend.app:app --port 8000
"""
from __future__ import annotations

import shutil
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .assets import get_assets
from .landmarks import get_landmarker
from .pipeline import RUNS, SLOTS, PipelineError, analyse_image, reconstruct

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Burun Simülasyonu")


@app.middleware("http")
async def _no_cache_ui(request, call_next):
    """The UI is served from disk and changes between runs: never let the browser keep a stale copy."""
    resp = await call_next(request)
    if not request.url.path.startswith("/api/models/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp
JOBS: dict[str, dict] = {}


@app.on_event("startup")
def _warm():
    # load FLAME, UV raster cache and MediaPipe once so the first request is fast
    def w():
        get_assets()
        get_landmarker()
    threading.Thread(target=w, daemon=True).start()


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/check")
async def check(slot: str = Form(...), file: UploadFile = File(...)):
    data = await file.read()
    try:
        r = analyse_image(data, slot)
    except Exception as e:  # unreadable file etc.
        return {"slot": slot, "errors": ["Dosya okunamadı. JPG ya da PNG fotoğraf yükleyin."], "warnings": [],
                "detail": str(e)}
    return {"slot": slot, "errors": r["errors"], "warnings": r["warnings"],
            "yaw": None if r["yaw"] is None else round(r["yaw"], 1)}


@app.post("/api/reconstruct")
async def start(front: UploadFile = File(None), right45: UploadFile = File(None), left45: UploadFile = File(None),
                right90: UploadFile = File(None), left90: UploadFile = File(None), video: UploadFile = File(None),
                tex_res: int = Form(None), debug: bool = Form(None)):
    if tex_res is not None and tex_res not in (2048, 4096):
        raise HTTPException(400, "tex_res 2048 ya da 4096 olmalı")
    ups = {"front": front, "right45": right45, "left45": left45, "right90": right90, "left90": left90}
    files = {k: await u.read() for k, u in ups.items() if u is not None}
    vpath = None
    if video is not None:
        tmp = Path(tempfile.mkdtemp(prefix="nosesim_"))
        vpath = tmp / ("video" + Path(video.filename or "v.mp4").suffix)
        vpath.write_bytes(await video.read())
    jid = uuid.uuid4().hex[:10]
    job = {"id": jid, "state": "running", "step": "Başlıyor", "progress": 0.0, "started": time.time()}
    JOBS[jid] = job

    def run():
        def prog(step, p):
            job["step"], job["progress"] = step, p
        try:
            res = reconstruct(files, vpath, prog, debug=debug, tex_res=tex_res)
            job.update(state="done", result={"id": res["id"], "timings": res["timings"], "warnings": res["warnings"],
                                             "usedVideo": res["usedVideo"], "texture": res.get("texture")})
        except PipelineError as e:
            job.update(state="error", error=str(e), details=e.details)
        except Exception as e:
            traceback.print_exc()
            job.update(state="error", error="Model üretilemedi: " + str(e), details={})
        finally:
            job["elapsed"] = time.time() - job["started"]
            files.clear()  # photos are not kept
            if vpath is not None:
                shutil.rmtree(vpath.parent, ignore_errors=True)

    threading.Thread(target=run, daemon=True).start()
    return {"job": jid}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404)
    out = {k: v for k, v in j.items()}
    out["elapsed"] = j.get("elapsed", time.time() - j["started"])
    return out


@app.get("/api/models")
def models():
    # newest first by file time: run ids are HHMMSS-hash, so sorting by name mixes days
    runs = [p for p in RUNS.glob("*") if (p / "viewer.json").exists()] if RUNS.exists() else []
    return [p.name for p in sorted(runs, key=lambda p: (p / "viewer.json").stat().st_mtime, reverse=True)]


_FILES = {"viewer.json": "application/json", "texture.jpg": "image/jpeg", "texture.png": "image/png",
          "model.glb": "model/gltf-binary", "model_obj.zip": "application/zip", "confidence.png": "image/png",
          "roughness.png": "image/png", "eye.png": "image/png", "eye_mat.png": "image/png"}


@app.get("/api/models/{mid}/{name}")
def model_file(mid: str, name: str):
    if name not in _FILES or "/" in mid or ".." in mid:
        raise HTTPException(404)
    p = RUNS / mid / name
    if not p.exists():
        raise HTTPException(404)
    dl = {"model.glb": f"burun_{mid}_orijinal.glb", "model_obj.zip": f"burun_{mid}_orijinal_obj.zip"}.get(name)
    return FileResponse(p, media_type=_FILES[name], filename=dl)


@app.delete("/api/models/{mid}")
def delete_model(mid: str):
    if "/" in mid or ".." in mid:
        raise HTTPException(404)
    shutil.rmtree(RUNS / mid, ignore_errors=True)
    return {"deleted": mid}


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="ui")
