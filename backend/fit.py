"""Multi-view FLAME fitting to MediaPipe landmarks (CPU, PyTorch).

Stage A  per-view rigid pose from the mean head (OpenCV PnP)
Stage B  joint optimisation of identity/expression coefficients + all view poses
Stage C  nose-only free-form refinement (per-vertex offsets with Laplacian smoothing),
         so the nose is the person's nose and not FLAME's statistical average.
All views share one head shape; every landmark is reprojected with a pinhole camera.
"""
from __future__ import annotations

import math
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .assets import Assets

torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

FACE_OVAL = np.array([10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
                      377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109])
# MediaPipe nose landmarks (dorsum, tip, columella, alae, nostrils)
NOSE_LMK = np.array([168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 45, 275, 44, 274, 220, 440, 115, 344,
                     48, 278, 64, 294, 98, 327, 97, 326, 99, 328, 240, 460, 75, 305, 79, 309, 166, 392,
                     218, 438, 237, 457, 239, 459, 241, 461, 242, 462, 141, 370, 125, 354, 51, 281,
                     3, 248, 196, 419, 122, 351, 188, 412, 174, 399, 217, 437, 198, 420, 131, 360,
                     134, 363, 236, 456, 102, 331, 49, 279, 209, 429, 129, 358, 203, 423, 59, 289, 60, 290,
                     20, 250, 238, 458, 8, 9])
IRIS = np.arange(468, 478)
# eyelids, lips: the person's eye opening and mouth must match the photo (only the nose is editable)
EYE_LMK = np.array([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
                    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466])
LIP_LMK = np.array([61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
                    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415])


@dataclass
class View:
    name: str
    pts: np.ndarray          # (478,2) px
    K: np.ndarray            # 3x3
    size: tuple              # (w,h)
    weight: float = 1.0
    rvec: np.ndarray | None = None
    tvec: np.ndarray | None = None
    yaw: float = 0.0


def rodrigues_t(r: torch.Tensor) -> torch.Tensor:
    th = torch.sqrt((r * r).sum() + 1e-12)
    k = r / th
    Kx = torch.zeros(3, 3, dtype=r.dtype)
    Kx[0, 1], Kx[0, 2] = -k[2], k[1]
    Kx[1, 0], Kx[1, 2] = k[2], -k[0]
    Kx[2, 0], Kx[2, 1] = -k[1], k[0]
    return torch.eye(3, dtype=r.dtype) + torch.sin(th) * Kx + (1 - torch.cos(th)) * (Kx @ Kx)


def yaw_from_R(R: np.ndarray) -> float:
    """Head yaw in degrees (+ = head turned to the subject's left, right cheek towards camera)."""
    fwd = R @ np.array([0.0, 0.0, 1.0])
    return math.degrees(math.atan2(fwd[0], -fwd[2]))


def pitch_from_R(R: np.ndarray) -> float:
    fwd = R @ np.array([0.0, 0.0, 1.0])
    return math.degrees(math.atan2(-fwd[1], -fwd[2]))


def landmark_weights(assets: Assets) -> np.ndarray:
    w = np.ones(478)
    sp = assets.mp_spread_mm
    w = 1.0 / (1.0 + (np.clip(sp, 0, 50) / 3.0) ** 2)
    w[~np.isfinite(sp)] = 0.0
    w[FACE_OVAL] *= 0.6                      # jaw line: keep the person's jaw shape
    w[NOSE_LMK] *= 3.0
    w[EYE_LMK] *= 3.0
    w[LIP_LMK] *= 2.0
    w[IRIS] = 0.0
    return w


EYE_FRONT_WEIGHT = 4.0
EYE_CORNERS = np.array([33, 133, 263, 362])
LID_FOLD_TOL = 4
# (upper, lower) lid point pairs: MediaPipe's 33-side eye, then the 263-side eye
LID_PAIRS = [(160, 144), (159, 145), (158, 153), (387, 373), (386, 374), (385, 380)]


def _eye_view_weights(views, Rs):
    """Weight of each photo for the eye opening: the most frontal photo (the one the eye texture is taken
    from) counts EYE_FRONT_WEIGHT times, the others once."""
    yaws = [abs(yaw_from_R(R)) for R in Rs]
    w = np.ones(len(views))
    if len(views) > 1:
        w[int(np.argmin(yaws))] = EYE_FRONT_WEIGHT
    return w


def solve_pnp(view: View, lmk3d: np.ndarray, w: np.ndarray):
    sel = np.nonzero(w > 0.3)[0]
    sel = np.setdiff1d(sel, FACE_OVAL)
    obj = lmk3d[sel].astype(np.float64)
    img = view.pts[sel].astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, view.K, None, flags=cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(obj, img, view.K, None, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE)
    return rvec.reshape(3), tvec.reshape(3)


class Fitter:
    def __init__(self, assets: Assets):
        a = assets
        self.a = a
        fl = a.flame
        F = fl.faces
        tri = F[a.mp_face_idx]                                   # (478,3)
        bary = a.mp_bary                                         # (478,3)
        # landmark template + linear basis restricted to the landmark points
        self.l_tmpl = np.einsum("lk,lkc->lc", bary, fl.v_template[tri])
        B = np.concatenate([fl.shapedirs, fl.exprdirs], axis=2)  # (V,3,K)
        # optional eyelid blendshapes (left, right): FLAME's expression space barely closes the upper lid,
        # so hooded / half-closed eyes come out too open without them
        lid_dir = Path(__file__).resolve().parents[1] / "data" / "eyelids"
        self.n_lid = 0
        if (lid_dir / "l_eyelid.npy").exists() and (lid_dir / "r_eyelid.npy").exists():
            lids = np.stack([np.load(lid_dir / "l_eyelid.npy"), np.load(lid_dir / "r_eyelid.npy")], axis=2)
            if lids.shape[0] == B.shape[0]:
                B = np.concatenate([B, lids.astype(B.dtype)], axis=2)
                self.n_lid = 2
        self.l_basis = np.einsum("lk,lkcn->lcn", bary, B[tri])   # (478,3,K)
        self.B = B
        self.tri = tri
        self.bary = bary
        self.w_lmk = landmark_weights(a)
        self.nS, self.nE = fl.n_shape, fl.n_expr + self.n_lid

    # ------------------------------------------------------------------
    def init_poses(self, views: list[View]):
        for v in views:
            v.rvec, v.tvec = solve_pnp(v, self.l_tmpl, self.w_lmk)
            R, _ = cv2.Rodrigues(v.rvec)
            v.yaw = yaw_from_R(R)

    def fit(self, views: list[View], iters: int = 350, refine_iters: int = 200, log=None):
        self.init_poses(views)
        dt = torch.float64
        nV = len(views)
        coef = torch.zeros(self.nS + self.nE, dtype=dt, requires_grad=True)
        rv = torch.tensor(np.stack([v.rvec for v in views]), dtype=dt, requires_grad=True)
        tv = torch.tensor(np.stack([v.tvec for v in views]), dtype=dt, requires_grad=True)
        Lt = torch.tensor(self.l_tmpl, dtype=dt)
        Lb = torch.tensor(self.l_basis, dtype=dt)
        obs = [torch.tensor(v.pts, dtype=dt) for v in views]
        Ks = [torch.tensor(v.K, dtype=dt) for v in views]
        # normalise residuals by the face size in each image (inter-ocular distance)
        scales = []
        for v in views:
            io = np.linalg.norm(v.pts[33] - v.pts[263])
            scales.append(max(io, 1e-3))
        wl = torch.tensor(self.w_lmk, dtype=dt)
        vw = torch.tensor([v.weight for v in views], dtype=dt)

        # visibility of each landmark in each view (refreshed during the fit)
        lmk_norm = self._landmark_normals(np.zeros(self.nS + self.nE))

        def visibility(c_np, R_list, t_list):
            P = self.l_tmpl + np.einsum("lcn,n->lc", self.l_basis, c_np)
            N = self._landmark_normals(c_np)
            vis = []
            for R, t in zip(R_list, t_list):
                pc = P @ R.T + t
                nc = N @ R.T
                d = -pc / np.linalg.norm(pc, axis=1, keepdims=True)
                cosv = (nc * d).sum(1)
                vis.append(np.clip((cosv - 0.05) / 0.25, 0, 1))
            return torch.tensor(np.stack(vis), dtype=dt)

        def Rt_np():
            Rs = [cv2.Rodrigues(r)[0] for r in rv.detach().numpy()]
            return Rs, list(tv.detach().numpy())

        vis = visibility(np.zeros(self.nS + self.nE), *Rt_np())
        reg_s = torch.ones(self.nS, dtype=dt) * 2e-4
        reg_e = torch.ones(self.nE, dtype=dt) * 2e-3

        def loss_fn(c, rvv, tvv, vis_, shape_only_weight=1.0):
            P = Lt + torch.einsum("lcn,n->lc", Lb, c)
            tot = 0.0
            for i in range(nV):
                R = rodrigues_t(rvv[i])
                pc = P @ R.T + tvv[i]
                K = Ks[i]
                u = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]
                vv = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
                r = torch.stack([u, vv], 1) - obs[i]
                r = r / scales[i]
                e = torch.sqrt((r * r).sum(1) + 1e-8)
                rho = 0.05 * 0.05 * (torch.sqrt(1 + (e / 0.05) ** 2) - 1)   # pseudo-Huber
                tot = tot + vw[i] * (wl * vis_[i] * rho).sum()
            tot = tot + (reg_s * c[: self.nS] ** 2).sum() + (reg_e * c[self.nS:] ** 2).sum()
            return tot

        # Stage A': poses only (mean shape) so the coefficients start from sensible cameras
        opt = torch.optim.Adam([rv, tv], lr=0.01)
        for it in range(60):
            opt.zero_grad()
            l = loss_fn(coef, rv, tv, vis)
            l.backward()
            opt.step()

        # Stage B: shape + expression + poses
        opt = torch.optim.Adam([{"params": [coef], "lr": 0.05}, {"params": [rv], "lr": 0.004},
                                {"params": [tv], "lr": 0.002}])
        for it in range(iters):
            if it % 50 == 0 and it:
                vis = visibility(coef.detach().numpy(), *Rt_np())
            opt.zero_grad()
            l = loss_fn(coef, rv, tv, vis)
            l.backward()
            opt.step()
        c_np = coef.detach().numpy().copy()
        Rs, ts = Rt_np()
        if log:
            log(f"fit loss {l.item():.5f}")

        verts = self.a.flame.v_template + np.einsum("vcn,n->vc", self.B, c_np)
        verts = self.refine_face(verts, views, Rs, ts, refine_iters, scales)
        if self.n_lid:
            # on the final face: the free-form stage moves the lids with their surroundings, an opening
            # chosen before it would not survive
            verts, c_np = self._fit_eyelids(verts, c_np, views, Rs, ts)
        verts = self.refine_nose(verts, views, Rs, ts, refine_iters, scales)
        for v, R, t in zip(views, Rs, ts):
            v.rvec = cv2.Rodrigues(R)[0].reshape(3)
            v.tvec = t
            v.yaw = yaw_from_R(R)
        return verts, c_np

    # ------------------------------------------------------------------
    def _fit_eyelids(self, verts, c_np, views, Rs, ts):
        """Per-eye lid closure by direct search on that eye's lid landmarks only (the joint fit trades the
        lids against everything else and leaves hooded eyes too open). Target: the eye OPENING (distance of
        upper to lower lid at three points), which does not depend on where the eye sits in the photo (a
        pose compromise of a few pixels); the most frontal photo, whose eyes the texture shows, dominates.
        The lid shape blendshape moves the whole lid coherently (no folded thin triangles)."""
        a = self.a
        tri = a.flame.faces[a.mp_face_idx]
        eye_sets = (EYE_LMK[16:], EYE_LMK[:16])        # l_eyelid moves MediaPipe's 263-side eye, r_eyelid the 33-side
        pair_sets = (LID_PAIRS[3:], LID_PAIRS[:3])
        base_c = c_np.copy()
        ew = _eye_view_weights(views, Rs)
        Tm = a.flame.v_template
        nt_l = np.cross(Tm[a.flame.faces[:, 1]] - Tm[a.flame.faces[:, 0]], Tm[a.flame.faces[:, 2]] - Tm[a.flame.faces[:, 0]])
        for k, lm in enumerate(eye_sets):
            pairs = pair_sets[k]
            pos = {int(x): n for n, x in enumerate(lm)}
            j = self.nS + self.nE - self.n_lid + k
            best = (np.inf, base_c[j])
            # fold guard: the lid crease rolls a few triangles over naturally; pushed far, the lid shape
            # folds tens of them (a broken lid) -> values turning more than LID_FOLD_TOL over are skipped
            Fa = a.flame.faces
            fs = np.abs(self.B[:, :, j]).sum(1)[Fa].max(1) > 0
            Fl = Fa[fs]
            def turned(V):
                n = np.cross(V[Fl[:, 1]] - V[Fl[:, 0]], V[Fl[:, 2]] - V[Fl[:, 0]])
                return int(((n * nt_l[fs]).sum(1) < 0).sum())
            n_ref = turned(verts)
            for val in np.linspace(-0.6, 1.8, 49):
                if turned(verts + (val - c_np[j]) * self.B[:, :, j]) > n_ref + LID_FOLD_TOL:
                    continue
                Vt = verts[tri[lm]] + (val - c_np[j]) * self.B[tri[lm], :, j]
                L = np.einsum("lk,lkc->lc", a.mp_bary[lm], Vt)
                e = 0.0
                for v, R, t, w_eye in zip(views, Rs, ts, ew):
                    if abs(yaw_from_R(R)) > 50:  # profile: the far eye is hidden, its points are guesses
                        continue
                    pc = L @ R.T + t
                    uv = (pc[:, :2] / pc[:, 2:]) * [v.K[0, 0], v.K[1, 1]] + [v.K[0, 2], v.K[1, 2]]
                    io = np.linalg.norm(v.pts[33] - v.pts[263])
                    ap_m = np.array([np.linalg.norm(uv[pos[u]] - uv[pos[d]]) for u, d in pairs])
                    ap_p = np.array([np.linalg.norm(v.pts[u] - v.pts[d]) for u, d in pairs])
                    pos_err = np.mean(np.linalg.norm(uv - v.pts[lm], axis=1))
                    e += v.weight * w_eye * (np.mean(np.abs(ap_m - ap_p)) + 0.1 * pos_err) / io
                if e < best[0]:
                    best = (e, val)
            base_c[j] = best[1]
        V = verts.copy()
        for k in range(self.n_lid):
            j = self.nS + self.nE - self.n_lid + k
            V += (base_c[j] - c_np[j]) * self.B[:, :, j]
        return V, base_c

    def _landmark_normals(self, c_np):
        fl = self.a.flame
        P = self.a.flame.v_template[self.tri] + np.einsum("lkcn,n->lkc", self.B[self.tri], c_np)
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)

    def refine_nose(self, verts, views, Rs, ts, iters, scales):
        """Free-form nose refinement: per-vertex offsets in the nose region, smoothness-regularised."""
        lw = self.w_lmk.copy()
        lw[NOSE_LMK] *= 2.0
        return self._refine_region(verts, views, Rs, ts, iters, scales, self.a.nose_soft, lw)

    def face_soft(self):
        """Soft weight over the face (eyes, lids, brows, lips, cheeks, jaw line), 1 inside, smooth falloff
        at the mask border so the free-form offsets never leave a step in the surface."""
        if getattr(self, "_face_soft", None) is None:
            a = self.a
            w = np.zeros(a.flame.n_verts)
            core = np.concatenate([a.masks["face"], a.masks["eye_region"]])
            w[core] = 1.0
            A = (a.adj > 0).astype(np.float64)
            deg = np.asarray(A.sum(1)).ravel() + 1e-9
            for _ in range(6):                                   # erode-and-blur: border fades to 0
                w = np.minimum(w, (A @ w) / deg)
            for _ in range(4):
                w = 0.5 * w + 0.5 * (A @ w) / deg
            ib = np.zeros(a.flame.n_verts, bool)
            ib[np.concatenate([a.masks["left_eyeball"], a.masks["right_eyeball"]])] = True
            w[ib] = 0.0                                          # the eyeballs stay rigid
            # lips: thin folded geometry (mouth slit); free-form offsets flip triangles there, so the
            # lips keep the FLAME expression fit and fade smoothly into the refined face around them
            lp = np.zeros(a.flame.n_verts)
            lp[a.masks["lips"]] = 1.0
            for _ in range(3):
                lp = np.maximum(lp, (A @ lp) / deg)
            w *= 1.0 - lp
            self._face_soft = w
        return self._face_soft

    def refine_face(self, verts, views, Rs, ts, iters, scales):
        """Free-form refinement of the whole face (except the nose, refined on its own afterwards), so eye
        opening, lids, lips and jaw line follow the photos instead of FLAME's statistical average."""
        lw = self.w_lmk.copy()
        lw[NOSE_LMK] = 0.0
        lw[LIP_LMK] = 0.0
        # the eyes follow the most frontal photo: photos are often taken with a slightly different eye
        # opening (a smile / squint in one); one geometry cannot match all, and the eye texture comes from
        # that photo, so lids and texture then agree
        # opening (the lid blendshape above); free-form offsets on the thin lid folded it, and the fold
        # guard could only keep part of them -> only the eye corners guide the free-form stage here
        lids = np.setdiff1d(EYE_LMK, EYE_CORNERS)
        lw[lids] = 0.0
        boost = np.ones((len(views), len(lw)))
        boost[:, EYE_CORNERS] = _eye_view_weights(views, Rs)[:, None]
        return self._refine_region(verts, views, Rs, ts, iters, scales, self.face_soft(), lw * 3.0, lap_w=3e2, lr=1e-3,
                                   view_boost=boost)

    def _refine_region(self, verts, views, Rs, ts, iters, scales, region, lw, lap_w=2e3, lr=3e-4, view_boost=None):
        if iters <= 0:
            return verts
        a = self.a
        dt = torch.float64
        idx = np.nonzero(region > 1e-3)[0]
        wreg = torch.tensor(region[idx], dtype=dt)
        # uniform Laplacian on the sub-mesh
        L = a.laplacian(idx)
        Lt = torch.sparse_coo_tensor(np.vstack(L.nonzero()), L.data, L.shape, dtype=dt, check_invariants=False)
        V0 = torch.tensor(verts, dtype=dt)
        delta = torch.zeros(len(idx), 3, dtype=dt, requires_grad=True)
        tri = torch.tensor(self.tri, dtype=torch.long)
        bary = torch.tensor(self.bary, dtype=dt)
        # landmarks to use: those whose triangle touches the region
        touch = np.isin(self.tri, idx).any(1)
        lw = lw.copy()
        lw[~touch] = 0
        lw = torch.tensor(lw, dtype=dt)
        obs = [torch.tensor(v.pts, dtype=dt) for v in views]
        Rt = [torch.tensor(R, dtype=dt) for R in Rs]
        tt = [torch.tensor(t, dtype=dt) for t in ts]
        Ks = [torch.tensor(v.K, dtype=dt) for v in views]
        # visibility from the global fit
        Vn = verts
        nrm = np.cross(Vn[self.tri[:, 1]] - Vn[self.tri[:, 0]], Vn[self.tri[:, 2]] - Vn[self.tri[:, 0]])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        P0 = np.einsum("lk,lkc->lc", self.bary, Vn[self.tri])
        vis = []
        for R, t in zip(Rs, ts):
            pc = P0 @ R.T + t
            d = -pc / np.linalg.norm(pc, axis=1, keepdims=True)
            vis.append(np.clip(((nrm @ R.T) * d).sum(1) / 0.3, 0, 1))
        vis = np.stack(vis)
        if view_boost is not None:
            vis = vis * view_boost
        vis = torch.tensor(vis, dtype=dt)
        opt = torch.optim.Adam([delta], lr=lr)
        idx_t = torch.tensor(idx, dtype=torch.long)
        for it in range(iters):
            opt.zero_grad()
            V = V0.index_add(0, idx_t, delta * wreg[:, None])
            P = (V[tri] * bary[:, :, None]).sum(1)
            tot = 0.0
            for i, v in enumerate(views):
                pc = P @ Rt[i].T + tt[i]
                K = Ks[i]
                u = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]
                w_ = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
                r = (torch.stack([u, w_], 1) - obs[i]) / scales[i]
                tot = tot + v.weight * (lw * vis[i] * (r * r).sum(1)).sum()
            lap = torch.sparse.mm(Lt, delta)
            tot = tot + lap_w * (lap * lap).sum() + 1.0 * (delta * delta).sum()
            tot.backward()
            opt.step()
        D = (delta.detach() * wreg[:, None]).numpy()
        return self._unfold(verts, idx, D)

    def _unfold(self, verts, idx, D, max_rounds=12):
        """Fold guard: no triangle may turn over (> ~80 degrees) relative to the mesh before refinement.
        Where one does (thin eyelid / lip triangles), the offsets of its corners are halved until none do."""
        F = self.a.flame.faces
        def nrm(V):
            n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            l = np.linalg.norm(n, axis=1, keepdims=True)
            return n / np.maximum(l, 1e-15), l[:, 0]
        n0, a0 = nrm(verts)
        nt, _ = nrm(self.a.flame.v_template)               # FLAME's rest orientation
        ok0 = a0 > 1e-12
        ok_t = (n0 * nt).sum(1) > 0                          # not already turned over before refinement
        scale = np.ones(len(idx))
        pos_in = np.full(len(verts), -1)
        pos_in[idx] = np.arange(len(idx))
        for _ in range(max_rounds):
            V = verts.copy()
            V[idx] += D * scale[:, None]
            n1, _ = nrm(V)
            bad = ok0 & (((n0 * n1).sum(1) < 0.15) | (ok_t & ((n1 * nt).sum(1) < 0.05)))
            bv = np.unique(F[bad])
            bv = pos_in[bv][pos_in[bv] >= 0]
            if len(bv) == 0:
                break
            scale[bv] *= 0.5
        return V
