"""Render GLB heads (textured + grey) from 8 directions into one contact sheet. Local only.
usage: python turntable.py out.jpg a.glb [b.glb ...]"""
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from backend.debug import render_view  # noqa: E402

ANGLES = [("on", 0, 0), ("sag45", 45, 0), ("sag90", 90, 0), ("arka", 180, 0), ("sol90", -90, 0), ("sol45", -45, 0),
          ("alt", 0, -60), ("ust", 0, 35)]
W = H = 520


def load(path):
    s = trimesh.load(path)
    geoms = list(s.geometry.values()) if hasattr(s, "geometry") else [s]
    geoms = [g for g in geoms if hasattr(g, "visual")]
    # the head is the biggest mesh; place it with the scene transform
    out = []
    for name, g in s.geometry.items() if hasattr(s, "geometry") else [("m", s)]:
        if not hasattr(g, "visual"):
            continue
        nodes = s.graph.geometry_nodes.get(name, []) if hasattr(s, "graph") else []
        T = s.graph.get(nodes[0])[0] if nodes else np.eye(4)
        v = trimesh.transform_points(g.vertices, T)
        uv = getattr(g.visual, "uv", None)
        mat = getattr(g.visual, "material", None)
        tex = None
        if mat is not None and getattr(mat, "baseColorTexture", None) is not None:
            tex = cv2.cvtColor(np.asarray(mat.baseColorTexture.convert("RGB")), cv2.COLOR_RGB2BGR)
        out.append((v, np.asarray(g.faces), uv, tex))
    return out


def merge(parts):
    """One mesh + one texture atlas (textures side by side, uv remapped) so one depth buffer covers all parts."""
    S = 1024
    texs, slot = [], []
    for pos, faces, uv, tex in parts:          # parts sharing one texture (head + eyes) share one tile
        if uv is None or tex is None:
            tex = np.full((8, 8, 3), 180, np.uint8)
        k = next((i for i, t in enumerate(texs) if t.shape == tex.shape and np.array_equal(t, tex)), None)
        if k is None:
            texs.append(tex); k = len(texs) - 1
        slot.append(k)
    n = len(texs)
    P, F, U, off = [], [], [], 0
    for (pos, faces, uv, tex), k in zip(parts, slot):
        uv = np.full((len(pos), 2), 0.5) if uv is None else np.asarray(uv, np.float64) % 1.0
        U.append(np.stack([(k + uv[:, 0]) / n, uv[:, 1]], 1))
        P.append(pos); F.append(faces + off); off += len(pos)
    tiles = [cv2.resize(t, (S, S), interpolation=cv2.INTER_AREA) for t in texs]
    return np.vstack(P), np.vstack(F).astype(np.int64), np.vstack(U), np.hstack(tiles)


def render(parts, yaw, pitch, centre, scale):
    th, ph = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(th), 0, -np.sin(th)], [0, 1, 0], [np.sin(th), 0, np.cos(th)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(ph), -np.sin(ph)], [0, np.sin(ph), np.cos(ph)]])
    flip = np.diag([1, -1, -1])
    R = flip @ Rx @ Ry
    dist = 6.0 * scale
    t = np.array([0, 0, dist]) - R @ centre
    f = W * dist / (2.6 * scale)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    v = SimpleNamespace(rvec=cv2.Rodrigues(R)[0], tvec=t, K=K)
    pos, faces, uv, tex = parts
    a, g, m = render_view(pos, faces, uv, tex, v, W, H)
    a[~m] = 235; g[~m] = 235
    return a, g


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    rows = []
    for p in paths:
        parts = load(p)
        head = max(parts, key=lambda q: len(q[0]))
        merged = merge(parts)
        lo, hi = head[0].min(0), head[0].max(0)
        centre = (lo + hi) / 2
        scale = (hi - lo)[1] / 2
        tr, gr = [], []
        for name, yaw, pitch in ANGLES:
            a, g = render(merged, yaw, pitch, centre, scale)
            cv2.putText(a, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            tr.append(a)
            gr.append(g)
        rows += [np.hstack(tr), np.hstack(gr)]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
