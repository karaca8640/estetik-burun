"""Mesh packaging: split vertices at UV seams, write GLB / OBJ+MTL+PNG and the viewer payload."""
from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np


def split_by_uv(faces: np.ndarray, ft: np.ndarray):
    """One output vertex per unique (position index, uv index) pair."""
    key = faces.astype(np.int64) * (ft.max() + 1) + ft
    uniq, inv = np.unique(key.ravel(), return_inverse=True)
    vi = uniq // (ft.max() + 1)
    ti = uniq % (ft.max() + 1)
    new_faces = inv.reshape(-1, 3).astype(np.uint32)
    return vi, ti, new_faces


EYE_MATERIAL = {"roughnessFactor": 0.06, "metallicFactor": 0.0}      # wet cornea: sharp highlights


def write_glb(path: Path, pos, uv, faces, tex_bgr, normals=None, roughness=None, eye_faces=None, eye_tex=None,
              eye_uv=None, eye_mat=None):
    """glTF binary with smooth vertex normals (seam-free) and a PBR material: base colour from the photos,
    metallic 0, roughness per face region (skin / T-zone / lips / eyes / hair) when given.
    tex_bgr None: untextured grey mesh (geometry check). eye_faces: eyeballs as their own primitive; with
    eye_tex / eye_uv they use their own texture (texture.eye_texture), else the main one."""
    import trimesh
    from PIL import Image

    if tex_bgr is not None:
        img = Image.fromarray(cv2.cvtColor(tex_bgr, cv2.COLOR_BGR2RGB))
        kw = {}
        if roughness is not None:
            # glTF metallicRoughness texture: G = roughness, B = metallic (0)
            r = np.clip(roughness * 255, 0, 255).astype(np.uint8)
            mr = np.stack([np.zeros_like(r), r, np.zeros_like(r)], -1)
            kw = {"metallicRoughnessTexture": Image.fromarray(mr), "roughnessFactor": 1.0}
        else:
            kw = {"roughnessFactor": 0.6}
        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, metallicFactor=0.0, **kw)
        vis = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    else:
        mat = trimesh.visual.material.PBRMaterial(baseColorFactor=[200, 200, 200, 255], metallicFactor=0.0,
                                                  roughnessFactor=0.6)
        vis = trimesh.visual.TextureVisuals(material=mat)
    def part(fsel, visual, puv=None):
        f = np.asarray(faces)[fsel]
        used, inv = np.unique(f.ravel(), return_inverse=True)
        if isinstance(visual, trimesh.visual.TextureVisuals) and visual.uv is not None:
            visual = trimesh.visual.TextureVisuals(uv=np.asarray(uv if puv is None else puv)[used], material=visual.material)
        m = trimesh.Trimesh(vertices=np.asarray(pos)[used], faces=inv.reshape(-1, 3), visual=visual, process=False)
        if normals is not None:
            m.vertex_normals = np.asarray(normals, np.float64)[used]
        return m

    if eye_faces is not None and len(eye_faces) and tex_bgr is not None:
        # eyeballs as their own primitive: same texture, glossy material (KeenFace-style separate eye material)
        sel = np.zeros(len(faces), bool)
        sel[np.asarray(eye_faces, np.int64)] = True
        eimg = img if eye_tex is None else Image.fromarray(cv2.cvtColor(eye_tex, cv2.COLOR_BGR2RGB))
        ekw = dict(EYE_MATERIAL)
        if eye_mat is not None:
            # glTF metallicRoughness: G = roughness, B = metallic (0); R (wet mask) is ignored by glTF
            ekw = {"metallicRoughnessTexture": Image.fromarray(cv2.cvtColor(eye_mat, cv2.COLOR_BGR2RGB)),
                   "roughnessFactor": 1.0, "metallicFactor": 0.0}
        emat = trimesh.visual.material.PBRMaterial(baseColorTexture=eimg, **ekw)
        scene = trimesh.Scene()
        scene.add_geometry(part(~sel, vis), geom_name="head")
        euv = uv if eye_tex is None or eye_uv is None else eye_uv
        scene.add_geometry(part(sel, trimesh.visual.TextureVisuals(uv=euv, material=emat), euv), geom_name="eyes")
        scene.export(str(path), file_type="glb", include_normals=normals is not None)
        return
    m = trimesh.Trimesh(vertices=pos, faces=faces, visual=vis, process=False,
                        vertex_normals=None if normals is None else np.asarray(normals, np.float64))
    if normals is not None:
        m.vertex_normals = np.asarray(normals, np.float64)
    m.export(str(path), file_type="glb", include_normals=normals is not None)


def write_obj_zip(path: Path, pos, uv, faces, tex_bgr, name="head"):
    buf = io.StringIO()
    buf.write(f"mtllib {name}.mtl\no {name}\n")
    for p in pos:
        buf.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
    for t in uv:
        buf.write(f"vt {t[0]:.6f} {t[1]:.6f}\n")
    buf.write(f"usemtl skin\n")
    for f in faces + 1:
        buf.write(f"f {f[0]}/{f[0]} {f[1]}/{f[1]} {f[2]}/{f[2]}\n")
    mtl = f"newmtl skin\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd {name}.png\n"
    ok, png = cv2.imencode(".png", tex_bgr)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.obj", buf.getvalue())
        z.writestr(f"{name}.mtl", mtl)
        z.writestr(f"{name}.png", png.tobytes())


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")
