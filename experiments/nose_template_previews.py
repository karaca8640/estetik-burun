"""Preview images for the three demo nose template cards (frontend/img/nose/*.png).

Display only: the cards do not change the user's model. The shapes are made once on FLAME's mean head
(no person's data) by fixed edits inside FLAME's nose region (assets.nose_soft: 1 in the nose, smooth falloff
to 0 within 1 cm), rendered grey from the front and from the side.
usage: python experiments/nose_template_previews.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import subdiv  # noqa: E402
from backend.assets import get_assets  # noqa: E402
from backend.debug import render_view  # noqa: E402

OUT = ROOT / "frontend" / "img" / "nose"
SZ = 360


def landmarks(a, v):
    w = a.nose_soft
    nose = np.flatnonzero(w > 0.999)
    tip = nose[np.argmax(v[nose, 2])]
    tri = a.flame.faces[a.mp_face_idx[168]]
    radix = a.mp_bary[168] @ v[tri]
    tri = a.flame.faces[a.mp_face_idx[2]]          # subnasale
    subn = a.mp_bary[2] @ v[tri]
    return w, v[tip], radix, subn


def straight(a, v):
    """Straight dorsum: the midline profile from the radix to the supratip becomes a straight line."""
    w, tip, radix, subn = landmarks(a, v)
    out = v.copy()
    supra = tip + np.array([0, 0.006, -0.002])
    t = np.clip((v[:, 1] - supra[1]) / (radix[1] - supra[1]), 0, 1)
    zline = supra[2] + t * (radix[2] - supra[2])
    mid = np.exp(-(v[:, 0] / 0.006) ** 2)
    band = (v[:, 1] > supra[1] - 0.002) & (v[:, 1] < radix[1]) & (v[:, 2] > radix[2] - 0.004)
    dz = np.where(band, zline - v[:, 2], 0) * mid * w
    out[:, 2] += np.clip(dz, -0.002, 0.0015)
    # slightly narrower bridge, defined lines
    out[:, 0] -= v[:, 0] * 0.08 * w * band
    return out


def upturned(a, v):
    """Upturned tip: the tip and columella move up and slightly back (smooth Gaussian about the tip), a small
    scoop above the tip; the bridge stays."""
    w, tip, radix, subn = landmarks(a, v)
    out = v.copy()
    d = np.linalg.norm((v - tip) * np.array([1.0, 0.8, 1.0]), axis=1)
    f = np.exp(-(d / 0.011) ** 2) * w
    out[:, 1] += 0.0032 * f
    out[:, 2] -= 0.0010 * f
    mid = np.exp(-(v[:, 0] / 0.007) ** 2)
    scoop = np.exp(-((v[:, 1] - (tip[1] + 0.013)) / 0.006) ** 2) * (v[:, 2] > tip[2] - 0.012)
    out[:, 2] -= 0.0009 * scoop * mid * w
    return out


def small_thin(a, v):
    """Small and thin: narrower (x 0.78) and less projected (z 0.85) about the face plane at the alar base."""
    w, tip, radix, subn = landmarks(a, v)
    out = v.copy()
    base_z = subn[2] - 0.004
    out[:, 0] = v[:, 0] * (1 - 0.22 * w)
    out[:, 2] = base_z + (v[:, 2] - base_z) * (1 - 0.15 * w)
    out[:, 2] = np.where(v[:, 2] > base_z, out[:, 2], v[:, 2])
    # shorter: the tip comes up a little
    lower = np.clip((radix[1] - 0.015 - v[:, 1]) / 0.015, 0, 1)
    out[:, 1] += 0.0015 * lower * w
    return out


def shot(fpos, faces, yaw, centre, zoom):
    th = np.radians(yaw)
    Ry = np.array([[np.cos(th), 0, -np.sin(th)], [0, 1, 0], [np.sin(th), 0, np.cos(th)]])
    R = np.diag([1, -1, -1]) @ Ry
    dist = 0.6
    t = np.array([0, 0, dist]) - R @ centre
    f = SZ * dist / 0.26 * zoom
    K = np.array([[f, 0, SZ / 2], [0, f, SZ / 2], [0, 0, 1]])
    uv = np.zeros((len(fpos), 2), np.float32)
    tex = np.full((4, 4, 3), 200, np.uint8)
    _, g, m = render_view(fpos, faces, uv, tex, SimpleNamespace(rvec=cv2.Rodrigues(R)[0], tvec=t, K=K), SZ, SZ)
    g = g.astype(np.float32)
    g = np.where(m[..., None], g, 246).astype(np.uint8)
    return cv2.GaussianBlur(g, (0, 0), 0.6)


def main():
    a = get_assets()
    v0 = np.asarray(a.flame.v_template, np.float64)
    vi, ti, nf, first, sub = subdiv.fine_topology(a)
    faces = sub["faces"].astype(np.int64)
    eyes = np.zeros(a.flame.n_verts, bool)
    eyes[np.concatenate([a.masks["left_eyeball"], a.masks["right_eyeball"]])] = True
    keep = ~((sub["S"] @ eyes[vi].astype(np.float64)) > 0.999)[faces].all(1)     # no eyeball shells
    faces = faces[keep]
    _, tip, radix, subn = landmarks(a, v0)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("duz", straight), ("kalkik", upturned), ("ince", small_thin)):
        v = fn(a, v0)
        fpos = sub["S"] @ v[vi]
        c = (radix + subn) / 2
        front = shot(fpos, faces, 0, c + np.array([0, -0.004, 0]), 2.2)
        prof = shot(fpos, faces, 90, c + np.array([0, -0.004, -0.02]), 2.2)
        cv2.imwrite(str(OUT / f"{name}_on.png"), front)
        cv2.imwrite(str(OUT / f"{name}_profil.png"), prof)
        print(name, "max move (mm):", round(float(np.linalg.norm(v - v0, axis=1).max() * 1000), 2),
              "outside nose region moved:", int(((np.linalg.norm(v - v0, axis=1) > 1e-9) & (a.nose_soft == 0)).sum()))


if __name__ == "__main__":
    main()
