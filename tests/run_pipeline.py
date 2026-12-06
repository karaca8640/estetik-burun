"""Run the full pipeline from the command line.

python tests/run_pipeline.py front.jpg right45.jpg left45.jpg [--right90 x] [--left90 x] [--video v.mp4]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pipeline import reconstruct  # noqa: E402
from backend.assets import get_assets  # noqa: E402
from backend.landmarks import get_landmarker  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("front"); ap.add_argument("right45"); ap.add_argument("left45")
ap.add_argument("--right90"); ap.add_argument("--left90"); ap.add_argument("--video")
a = ap.parse_args()
t = time.time(); get_assets(); get_landmarker(); print(f"warm-up {time.time() - t:.1f}s")
files = {k: Path(getattr(a, k)).read_bytes() for k in ["front", "right45", "left45", "right90", "left90"] if getattr(a, k)}
t = time.time()
res = reconstruct(files, Path(a.video) if a.video else None, lambda s, p: print(f"  [{p:4.0%}] {s}"))
print(f"done in {time.time() - t:.1f}s -> data/runs/{res['id']}  timings {res['timings']}")
print("views", res["views"], "warnings", res["warnings"])
