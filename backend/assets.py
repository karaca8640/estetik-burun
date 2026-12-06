"""Static assets: FLAME, MediaPipe->FLAME embedding, region masks, UV layout, caches."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from .flame import Flame

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"


class Assets:
    def __init__(self, tex_res: int = 2048):
        self.flame = Flame(MODELS / "flame2023_Open.pkl")
        fl = self.flame
        e = np.load(DATA / "mediapipe_embedding_open.npz")
        self.mp_face_idx = e["face_idx"].astype(np.int64)
        self.mp_bary = e["bary"].astype(np.float64)
        self.mp_spread_mm = e["spread_mm"].astype(np.float64) if "spread_mm" in e.files else np.ones(478)
        m = np.load(DATA / "region_masks_open.npz")
        self.masks = {k: m[k].astype(np.int64) for k in m.files if k != "source"}
        uv = np.load(DATA / "uv_layout_open.npz")
        self.vt = uv["vt"].astype(np.float64)
        self.ft = uv["ft"].astype(np.int64)
        self.uv_labels = uv["labels"] if "labels" in uv.files else None
        self.tex_res = tex_res
        self.edges = self._edges(fl.faces)
        self.adj = self._adjacency(fl.v_template)
        self.nose_soft = self._nose_soft()
        # FLAME's ear region masks also cover a patch of scalp above / in front of the ear; the pinna (the
        # ear itself) is the part that stands off the skull
        for side in ("left", "right"):
            if f"{side}_ear" in self.masks:
                self.masks[f"{side}_pinna"] = self._pinna(self.masks[f"{side}_ear"])
        self.raster = self._uv_raster(tex_res)

    # ------------------------------------------------------------------
    @staticmethod
    def _edges(f):
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        e = np.sort(e, 1)
        return np.unique(e, axis=0)

    def _adjacency(self, v):
        e = self.edges
        d = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
        n = len(v)
        A = sp.coo_matrix((np.r_[d, d], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
        return A.tocsr()

    def _nose_soft(self, falloff_m: float = 0.010) -> np.ndarray:
        """1 inside FLAME's nose region, smooth geodesic falloff to 0 within `falloff_m` outside."""
        nose = self.masks["nose"]
        # extend the region up the midline to the nasion (radix), which FLAME's nose mask stops short of
        v = self.flame.v_template
        tri = self.flame.faces[self.mp_face_idx[168]]
        p168 = self.mp_bary[168] @ v[tri]
        top = v[nose, 1].max()
        eyes = np.concatenate([self.masks.get(k, np.zeros(0, np.int64)) for k in ("left_eyeball", "right_eyeball")])
        radix = np.nonzero((np.abs(v[:, 0]) < 0.007) & (v[:, 1] >= top - 0.002) & (v[:, 1] <= p168[1] + 0.008)
                           & (v[:, 2] > p168[2] - 0.006))[0]
        radix = np.setdiff1d(radix, eyes)
        nose = np.union1d(nose, radix)
        dist = dijkstra(self.adj, directed=False, indices=nose, min_only=True, limit=falloff_m * 1.5)
        t = np.clip(dist / falloff_m, 0, 1)
        w = 0.5 * (1 + np.cos(np.pi * t))
        w[~np.isfinite(dist)] = 0
        w[nose] = 1
        # never move eyeballs
        for k in ("left_eyeball", "right_eyeball"):
            if k in self.masks:
                w[self.masks[k]] = 0
        return w

    def _pinna(self, ear: np.ndarray, max_thickness_m: float = 0.010) -> np.ndarray:
        """The pinna inside FLAME's ear mask (which also covers a patch of scalp above / in front of it).
        The helix and lobe are thin: a ray cast inwards from them leaves the surface within a centimetre (the
        skull patch: several centimetres). The pinna is the mask vertices inside the outline of those thin
        parts seen from the side (adds the concha)."""
        import trimesh
        from scipy.spatial import Delaunay
        from .flame import vertex_normals
        v = np.asarray(self.flame.v_template, np.float64)
        n = vertex_normals(v, self.flame.faces)
        mesh = trimesh.Trimesh(v, self.flame.faces, process=False)
        o = v[ear] - n[ear] * 1e-4
        loc, ri, _ = mesh.ray.intersects_location(o, -n[ear], multiple_hits=False)
        d = np.full(len(ear), np.inf)
        d[ri] = np.linalg.norm(loc - o[ri], axis=1)
        thin = d < max_thickness_m
        if thin.sum() < 20:
            return ear
        inside = Delaunay(v[ear[thin]][:, 1:]).find_simplex(v[ear][:, 1:]) >= 0
        return ear[inside | thin]

    def laplacian(self, idx: np.ndarray) -> sp.csr_matrix:
        """Uniform graph Laplacian restricted to the vertex subset idx (boundary rows keep full degree)."""
        n = self.flame.n_verts
        A = (self.adj > 0).astype(np.float64)
        sub = A[idx][:, idx]
        deg = np.asarray(A[idx].sum(1)).ravel()
        return (sp.diags(deg) - sub).tocsr()

    # ------------------------------------------------------------------
    def _uv_raster(self, res: int):
        cache = DATA / f"uv_raster_{res}_v2.npz"
        if cache.exists():
            z = np.load(cache)
            return {k: z[k] for k in z.files}
        from .raster import raster_uv
        # FLAME's UV layout overlaps the outer lips / moustache with the inside of the mouth: where UV
        # triangles overlap, the texel belongs to the most forward-facing (outer, photographed) surface
        V, F = self.flame.v_template, self.flame.faces
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        r = raster_uv(self.vt, self.ft, res, order=np.argsort(n[:, 2], kind="stable"))
        np.savez_compressed(cache, **r)
        return r


@lru_cache(maxsize=1)
def get_assets() -> Assets:
    return Assets()
