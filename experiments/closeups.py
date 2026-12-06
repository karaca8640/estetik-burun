"""Close-up renders of a GLB (forehead/hairline, both ears, back of the head, neck) for before/after checks.
python experiments/closeups.py out.jpg model.glb [model2.glb ...]   (rows = models)"""
import sys
from types import SimpleNamespace
import cv2
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from turntable import load, merge  # noqa: E402
from backend.debug import render_view  # noqa: E402

# (name, yaw, pitch, centre offset as fraction of head height (x, y), zoom)
SHOTS = [("alin", 0, 10, (0, 0.33), 2.6), ("sag_kulak", 90, 0, (0.0, 0.02), 2.6), ("sol_kulak", -90, 0, (0.0, 0.02), 2.6),
         ("arka", 180, 0, (0, 0.1), 1.4), ("boyun", 30, -5, (0, -0.45), 1.8), ("goz", 0, 0, (0, 0.12), 3.2)]
S = 480


def shot(m, yaw, pitch, centre, scale, zoom):
    pos, faces, uv, tex = m
    th, ph = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(th), 0, -np.sin(th)], [0, 1, 0], [np.sin(th), 0, np.cos(th)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(ph), -np.sin(ph)], [0, np.sin(ph), np.cos(ph)]])
    R = np.diag([1, -1, -1]) @ Rx @ Ry
    dist = 6.0 * scale
    t = np.array([0, 0, dist]) - R @ centre
    f = S * dist / (2.6 * scale) * zoom
    K = np.array([[f, 0, S / 2], [0, f, S / 2], [0, 0, 1]])
    v = SimpleNamespace(rvec=cv2.Rodrigues(R)[0], tvec=t, K=K)
    a, g, msk = render_view(pos, faces, uv, tex, v, S, S)
    a[~msk] = 235
    return a


rows = []
for p in sys.argv[2:]:
    parts = load(p)
    head = max(parts, key=lambda q: len(q[0]))
    m = merge([head])                      # head only, full-res texture
    m = (m[0], m[1], m[2], head[3])
    lo, hi = head[0].min(0), head[0].max(0)
    c0, sc = (lo + hi) / 2, (hi - lo)[1] / 2
    row = []
    for name, yaw, pitch, (ox, oy), z in SHOTS:
        c = c0 + np.array([ox, oy, 0]) * (hi - lo)[1]
        im = shot(m, yaw, pitch, c, sc, z)
        cv2.putText(im, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        row.append(im)
    rows.append(np.hstack(row))
cv2.imwrite(sys.argv[1], np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
