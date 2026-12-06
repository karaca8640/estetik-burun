"""Butterfly (interpolating) subdivision of the FLAME head as a fixed linear map, plus a simple bust (neck + shoulders).

The editor deforms the coarse mesh (tools, measurements stay exact in mm); the smooth render mesh is
`fine = S @ coarse`, recomputed in the browser on every slider change. Subdivision runs on the FLAME
topology (not the UV-split mesh), so UV seams never open.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _edges(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    es = np.sort(e, 1)
    uniq, inv = np.unique(es, axis=0, return_inverse=True)
    inv = inv.reshape(3, -1).T                      # (F,3): edge id of (ab, bc, ca)
    return uniq, inv


def loop_operator(faces: np.ndarray, n_verts: int):
    """Returns (S (Vf x V) sparse, fine faces (4F x 3), edge_id per face corner-edge). Butterfly weights."""
    F = faces.astype(np.int64)
    E, fe = _edges(F)
    nE = len(E)
    # opposite vertices of every edge (one or two)
    opp = [[] for _ in range(nE)]
    for k, (i, j, o) in enumerate(((0, 1, 2), (1, 2, 0), (2, 0, 1))):
        for f in range(len(F)):
            opp[fe[f, k]].append(F[f, o])
    cnt = np.array([len(o) for o in opp])
    boundary_e = cnt == 1
    rows, cols, vals = [], [], []
    # Interpolating (butterfly) scheme: original vertices stay exactly where they are, so a tool that
    # moves a vertex by 4 mm shows 4 mm on the smooth mesh too; new edge points follow the curvature.
    eid = {(int(E[e, 0]), int(E[e, 1])): e for e in range(nE)}

    def wing(u, w, excl):
        k = eid.get((min(u, w), max(u, w)))
        if k is None:
            return None
        o = [x for x in opp[k] if x != excl]
        return o[0] if len(o) == 1 else None

    for e in range(nE):
        a, b = int(E[e, 0]), int(E[e, 1])
        r = n_verts + e
        if boundary_e[e] or cnt[e] != 2:
            rows += [r, r]; cols += [a, b]; vals += [0.5, 0.5]
            continue
        c, d = int(opp[e][0]), int(opp[e][1])
        ws = [wing(a, c, b), wing(b, c, a), wing(a, d, b), wing(b, d, a)]
        if any(w is None for w in ws):
            rows += [r, r, r, r]; cols += [a, b, c, d]; vals += [0.375, 0.375, 0.125, 0.125]
            continue
        rows += [r] * 8
        cols += [a, b, c, d] + ws
        vals += [0.5, 0.5, 0.125, 0.125, -0.0625, -0.0625, -0.0625, -0.0625]
    for v in range(n_verts):
        rows.append(v); cols.append(v); vals.append(1.0)
    S = sp.csr_matrix((vals, (rows, cols)), shape=(n_verts + nE, n_verts))
    a, b, c = F[:, 0], F[:, 1], F[:, 2]
    eab, ebc, eca = n_verts + fe[:, 0], n_verts + fe[:, 1], n_verts + fe[:, 2]
    fine = np.concatenate([
        np.stack([a, eab, eca], 1), np.stack([eab, b, ebc], 1),
        np.stack([eca, ebc, c], 1), np.stack([eab, ebc, eca], 1)])
    return S, fine, fe


def subdivide_split(faces, ft, vt, n_verts, first_split):
    """Subdivide with UVs. first_split[v] = a coarse split-vertex index holding FLAME vertex v.

    Returns dict: S_split (Nf x Ncoarse_split, CSR), fine uv (Nf,2), fine faces (into split verts),
    fine flame id per split vertex (for seam-free normals), n fine flame verts.
    """
    S, fine_f, fe = loop_operator(faces, n_verts)
    F = faces.astype(np.int64)
    T = ft.astype(np.int64)
    uv = vt.astype(np.float64)
    ua, ub, uc = uv[T[:, 0]], uv[T[:, 1]], uv[T[:, 2]]
    mab, mbc, mca = (ua + ub) / 2, (ub + uc) / 2, (uc + ua) / 2
    fine_uv = np.concatenate([
        np.stack([ua, mab, mca], 1), np.stack([mab, ub, mbc], 1),
        np.stack([mca, mbc, uc], 1), np.stack([mab, mbc, mca], 1)])       # (4F,3,2)
    fid = fine_f.reshape(-1)
    fuv = fine_uv.reshape(-1, 2)
    key = np.stack([fid, np.round(fuv[:, 0] * 2 ** 20).astype(np.int64),
                    np.round(fuv[:, 1] * 2 ** 20).astype(np.int64)], 1)
    uniq, first_idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    split_flame = uniq[:, 0]
    split_uv = fuv[first_idx].astype(np.float32)
    split_faces = inv.reshape(-1, 3).astype(np.uint32)
    # rows of S for each fine split vertex; columns remapped from FLAME ids to coarse split ids
    Ssub = S[split_flame].tocoo()
    S_split = sp.csr_matrix((Ssub.data, (Ssub.row, first_split[Ssub.col])),
                            shape=(len(split_flame), int(first_split.max()) + 1))
    return {"S": S_split, "uv": split_uv, "faces": split_faces,
            "flame": split_flame.astype(np.uint32), "n_flame": int(S.shape[0])}


def boundary_loops(faces):
    E = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    es = np.sort(E, 1)
    u, c = np.unique(es, axis=0, return_counts=True)
    bset = {tuple(x) for x in u[c == 1]}
    nxt = {}
    for a, b in E:                       # keep the face orientation of boundary edges
        if (min(a, b), max(a, b)) in bset:
            nxt[int(a)] = int(b)
    loops, seen = [], set()
    for s in nxt:
        if s in seen:
            continue
        loop, v = [], s
        while v not in seen and v in nxt:
            seen.add(v); loop.append(v); v = nxt[v]
        if len(loop) > 8:
            loops.append(np.array(loop))
    return loops


def make_bust(fine_pos_flame, fine_faces_flame, colour_at, levels=16):
    """Neck-to-shoulders surface attached to the head's neck opening.

    fine_pos_flame: (Vf,3) positions on the fine FLAME topology; colour_at(vids) -> (n,3) RGB 0..1.
    Returns positions (n,3) float32, colours (n,3) float32, faces (m,3) uint32.
    """
    loops = boundary_loops(fine_faces_flame)
    neck = min(loops, key=lambda L: fine_pos_flame[L, 1].mean())
    ring = fine_pos_flame[neck]
    c = ring.mean(0)
    # orient the ring counter-clockwise seen from above, start at the front
    th = np.arctan2(ring[:, 0] - c[0], ring[:, 2] - c[2])
    order = np.argsort(th)
    neck, ring, th = neck[order], ring[order], th[order]
    n = len(ring)
    col0 = colour_at(neck)
    base_col = np.median(col0, 0)
    RX, RZ, cz = 0.205, 0.115, c[2] - 0.02
    s, co = np.sin(th), np.cos(th)
    p = 2.6                                               # superellipse: boxy shoulders
    ex = c[0] + RX * np.sign(s) * np.abs(s) ** (2 / p)
    ez = cz + RZ * np.sign(co) * np.abs(co) ** (2 / p)
    side = np.abs(s) ** 1.5                               # 1 at the shoulders, 0 front/back
    P, C = [], []
    for i in range(levels + 1):
        t = i / levels
        h = 1 - (1 - min(t / 0.6, 1)) ** 2.2             # spread out quickly, like a trapezius
        x = ring[:, 0] * (1 - h) + ex * h
        z = ring[:, 2] * (1 - h) + ez * h
        sm = t * t * (3 - 2 * t)
        drop = 0.028 * t + (0.045 * side + 0.11 * (1 - side)) * sm
        # rounded shoulder cap: below the shoulder line the sides fall away faster
        drop += 0.06 * side * max(0.0, (t - 0.7) / 0.3) ** 2
        y = ring[:, 1] - drop
        P.append(np.stack([x, y, z], 1))
        a = min(t / 0.35, 1)
        C.append(col0 * (1 - a) + base_col * a)
    P = np.concatenate(P).astype(np.float32)
    C = np.concatenate(C).astype(np.float32)
    faces = []
    for i in range(levels):
        r0, r1 = i * n, (i + 1) * n
        for j in range(n):
            a, b = r0 + j, r0 + (j + 1) % n
            c2, d = r1 + j, r1 + (j + 1) % n
            faces += [[a, c2, b], [b, c2, d]]
    faces = np.array(faces, np.uint32)
    # match the head's winding (normals pointing outward)
    v0, v1, v2 = P[faces[:, 0]], P[faces[:, 1]], P[faces[:, 2]]
    nrm = np.cross(v1 - v0, v2 - v0)
    out = (v0 + v1 + v2) / 3 - np.array([c[0], (v0[:, 1] + v1[:, 1] + v2[:, 1]).mean() / 3 * 0 + 0, cz])
    out[:, 1] = 0
    if (nrm * out).sum() < 0:
        faces = faces[:, [0, 2, 1]]
    return P, C, faces, neck


_CACHE: dict = {}


def cached_subdivision(assets, first_split):
    """Topology-only, so computed once per process."""
    if "sub" not in _CACHE:
        _CACHE["sub"] = subdivide_split(assets.flame.faces, assets.ft, assets.vt, assets.flame.n_verts, first_split)
    return _CACHE["sub"]


def build(assets, pos_split, first_split, tex_bgr):
    """Fine render mesh + bust for one fitted head. pos_split: coarse split positions (N,3)."""
    sub = cached_subdivision(assets, first_split)
    fpos = (sub["S"] @ pos_split.astype(np.float64)).astype(np.float32)
    nf = sub["n_flame"]
    flame_pos = np.zeros((nf, 3), np.float32)
    flame_pos[sub["flame"]] = fpos
    pick = np.full(nf, -1, np.int64)
    pick[sub["flame"]] = np.arange(len(sub["flame"]))
    faces_flame = sub["flame"][sub["faces"]].astype(np.int64)
    H, W = tex_bgr.shape[:2]

    def colour_at(vids):
        uv = sub["uv"][pick[vids]]
        x = np.clip((uv[:, 0] * W).astype(int), 0, W - 1)
        y = np.clip(((1 - uv[:, 1]) * H).astype(int), 0, H - 1)
        # average a small neighbourhood (the texture is noisy right at the neck rim)
        acc = np.zeros((len(vids), 3))
        for dy in (-6, 0, 6):
            for dx in (-6, 0, 6):
                acc += tex_bgr[np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)][:, ::-1]
        c = acc / 9 / 255.0
        # three.js treats vertex colours as linear, the texture as sRGB
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    bust = make_bust(flame_pos, faces_flame, colour_at)
    return sub, fpos, bust


def fine_topology(assets):
    """(vi, first, sub): the UV-split coarse mesh (vi = FLAME vertex of each split vertex, first = a split
    vertex of each FLAME vertex) and its cached subdivision. Topology only: computed once per process."""
    if "topo" not in _CACHE:
        from .export import split_by_uv
        vi, ti, nf = split_by_uv(assets.flame.faces, assets.ft)
        first = np.full(assets.flame.n_verts, -1, np.int64)
        order = np.arange(len(vi))[::-1]
        first[vi[order]] = order
        sub = cached_subdivision(assets, first)
        _CACHE["topo"] = (vi, ti, nf, first, sub)
    return _CACHE["topo"]


def fine_normals(sub, fpos):
    """Smooth vertex normals of the fine split mesh, accumulated on the welded (FLAME) vertices so that
    both copies of a vertex on a UV seam get the same normal (no shading seam)."""
    fl = sub["flame"].astype(np.int64)
    F = fl[sub["faces"].astype(np.int64)]
    V = np.zeros((sub["n_flame"], 3))
    V[fl] = fpos
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])     # area weighted
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    return vn[fl].astype(np.float32)
