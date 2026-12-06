"""Compatibility patches for running VGGTFace / UVFaceFusion on current Colab (Python 3.13, torch 2.1x).

The repos were written for Python <= 3.12, pycolmap 3.10 and torch < 2.6. On Colab today:
  - pycolmap 3.10 has no Python 3.13 wheel; pycolmap >= 3.12 replaced Image(cam_from_world=...) and
    image.registered by rigs / frames, and Image.cam_from_world became a method.
  - open3d has no Python 3.13 wheel; the repos only use it to read / write a triangle mesh.
  - torch >= 2.6 loads checkpoints with weights_only=True; the Pixel3DMM (Lightning) and fusion_net
    checkpoints hold non-tensor objects.
  - pyfacer: some versions have no bbox_scale_factor argument (handled in the notebook).

Usage in the notebook (this file is written next to the repos and run once):
    python colab_compat.py /content            # patches vggtface + UVFaceFusion, writes the open3d shim
Every patch is idempotent and prints what it changed. Nothing here changes the algorithms.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PYCOLMAP_COMPAT = '''"""pycolmap 3.10 / >= 3.12 compatible helpers (written by nosesim colab_compat.py)"""
import pycolmap

NEW = hasattr(pycolmap.Reconstruction, "add_image_with_trivial_frame")
_POSE, _REG = {}, {}


def add_camera(rec, camera):
    (rec.add_camera_with_trivial_rig if NEW else rec.add_camera)(camera)


def new_image(image_id, camera_id, cam_from_world):
    name = f"image_{image_id}"
    if NEW:
        _POSE[image_id], _REG[image_id] = cam_from_world, True
        return pycolmap.Image(name=name, camera_id=camera_id, image_id=image_id)
    return pycolmap.Image(id=image_id, name=name, camera_id=camera_id, cam_from_world=cam_from_world)


def set_points2D(image, pts):
    image.points2D = (pycolmap.Point2DList if NEW else pycolmap.ListPoint2D)(pts)


def set_registered(image, flag):
    if NEW:
        _REG[image.image_id] = flag
    else:
        image.registered = flag


def add_image(rec, image):
    if not NEW:
        rec.add_image(image)
    elif _REG.get(image.image_id, True):
        rec.add_image_with_trivial_frame(image, _POSE[image.image_id])
    else:
        rec.add_image_with_trivial_frame(image)


def cam_from_world(image):
    c = image.cam_from_world
    return c() if callable(c) else c
'''

# minimal open3d replacement: only what the two repos call
OPEN3D_SHIM = '''"""Minimal open3d stand-in (written by nosesim colab_compat.py): triangle mesh read / write via trimesh.
VGGTFace / UVFaceFusion only use o3d.io.read_triangle_mesh, write_triangle_mesh, geometry.TriangleMesh and
utility.Vector3dVector / Vector3iVector. Vertex order is kept (process=False)."""
import types
import numpy as np


class TriangleMesh:
    def __init__(self, vertices=None, triangles=None):
        self.vertices = np.zeros((0, 3)) if vertices is None else np.asarray(vertices, np.float64)
        self.triangles = np.zeros((0, 3), np.int32) if triangles is None else np.asarray(triangles, np.int32)


def _read(path, *a, **k):
    import trimesh
    m = trimesh.load(path, process=False, force="mesh")
    return TriangleMesh(m.vertices, m.faces)


def _write(path, mesh, *a, **k):
    import trimesh
    trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles), process=False).export(path)
    return True


io = types.SimpleNamespace(read_triangle_mesh=_read, write_triangle_mesh=_write)
geometry = types.SimpleNamespace(TriangleMesh=TriangleMesh)
utility = types.SimpleNamespace(Vector3dVector=lambda a: np.asarray(a, np.float64),
                                Vector3iVector=lambda a: np.asarray(a, np.int32))
__version__ = "0.0-shim"
'''


def _sub(path: Path, pairs, flags=0):
    s0 = s = path.read_text(encoding="utf-8")
    for pat, rep in pairs:
        s, n = re.subn(pat, rep, s, flags=flags)
        if n:
            print(f"  {path.name}: {n}x {pat[:50]!r}")
    if s != s0:
        path.write_text(s, encoding="utf-8")
    return s != s0


def patch_pycolmap(repo: Path):
    dep = repo / "third_party/vggt/dependency"
    f = dep / "np_to_pycolmap.py"
    if not f.exists():
        return
    (dep / "_pycolmap_compat.py").write_text(PYCOLMAP_COMPAT, encoding="utf-8")
    _sub(f, [
        (r"^import pycolmap\n(?!from \. import _pycolmap_compat)", "import pycolmap\nfrom . import _pycolmap_compat as _pcc\n"),
        (r"reconstruction\.add_camera\(camera\)", "_pcc.add_camera(reconstruction, camera)"),
        (r"pycolmap\.Image\(\s*id=fidx \+ 1, name=f\"image_\{fidx \+ 1\}\", camera_id=camera\.camera_id, cam_from_world=cam_from_world\s*\)",
         "_pcc.new_image(fidx + 1, camera.camera_id, cam_from_world)"),
        (r"image\.points2D = pycolmap\.ListPoint2D\(points2D_list\)", "_pcc.set_points2D(image, points2D_list)"),
        (r"image\.registered = (True|False)", r"_pcc.set_registered(image, \1)"),
        (r"reconstruction\.add_image\(image\)", "_pcc.add_image(reconstruction, image)"),
        (r"pyimg\.cam_from_world\.matrix\(\)", "_pcc.cam_from_world(pyimg).matrix()"),
    ], flags=re.M)
    for py in repo.glob("*.py"):
        _sub(py, [(r"\bimg\.cam_from_world\.matrix\(\)",
                   "__import__('vggt.dependency._pycolmap_compat', fromlist=['x']).cam_from_world(img).matrix()")])


def write_open3d_shim(shims: Path):
    try:
        import open3d  # noqa: F401  (a real open3d wheel exists for this Python)
        print("  open3d available, no shim")
        return
    except ImportError:
        pass
    (shims / "open3d").mkdir(parents=True, exist_ok=True)
    (shims / "open3d/__init__.py").write_text(OPEN3D_SHIM, encoding="utf-8")
    print("  open3d shim written to", shims / "open3d")


def main(root="/content"):
    root = Path(root)
    for repo in ("vggtface", "UVFaceFusion"):
        if (root / repo).is_dir():
            print(repo)
            patch_pycolmap(root / repo)
    write_open3d_shim(root / "shims")


if __name__ == "__main__":
    main(*sys.argv[1:])
