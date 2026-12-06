"""FLAME 2023 Open head model (CC-BY-4.0) - minimal loader and linear decoder.

We only need the identity (shape) and expression blendshapes: the photos are taken
with a neutral expression and the head pose is handled by a per-view rigid camera
transform, so FLAME's skinning/joints are not used. Units are metres (FLAME native).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

N_SHAPE = 300
N_EXPR = 100


def _dense(x, dtype=np.float32):
    if hasattr(x, "toarray"):
        x = x.toarray()
    if hasattr(x, "r"):  # chumpy object (older FLAME releases)
        x = x.r
    return np.asarray(x, dtype=dtype)


class Flame:
    def __init__(self, pkl_path: str | Path, n_shape: int = 150, n_expr: int = 40):
        with open(pkl_path, "rb") as fh:
            d = pickle.load(fh, encoding="latin1")
        self.v_template = _dense(d["v_template"])  # (V,3)
        sd = _dense(d["shapedirs"])  # (V,3,400)
        self.n_shape, self.n_expr = n_shape, n_expr
        self.shapedirs = sd[:, :, :n_shape]
        self.exprdirs = sd[:, :, N_SHAPE:N_SHAPE + n_expr]
        self.faces = _dense(d["f"], np.int64).astype(np.int32)
        self.n_verts = self.v_template.shape[0]

    def basis(self) -> np.ndarray:
        """(V*3, n_shape+n_expr) linear basis."""
        b = np.concatenate([self.shapedirs, self.exprdirs], axis=2)
        return b.reshape(self.n_verts * 3, -1)

    def decode(self, beta: np.ndarray, psi: np.ndarray | None = None) -> np.ndarray:
        v = self.v_template + np.einsum("vck,k->vc", self.shapedirs, beta[: self.n_shape])
        if psi is not None:
            v = v + np.einsum("vck,k->vc", self.exprdirs, psi[: self.n_expr])
        return v


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    return vn
