"""Skin texture from the person's own photos (no other person's texture, nothing generated).

Pipeline (algorithms after Waechter, Moehrle & Goesele, "Let There Be Color!", ECCV 2014 - the method of
mvs-texturing, BSD-3; re-implemented here, no code copied):
 1. texels are placed on the surface that is actually rendered: the subdivided (fine) mesh, with the same
    UV-overlap rule as the coarse layout (outer lips over the mouth interior)
 2. per photo, full-resolution visibility: depth buffer of the fine mesh (OpenCV painter's algorithm),
    occlusion boundaries (depth jumps: ear rim, nose side, chin) are not trusted
 3. per fine face, a quality for every photo: projected area x image gradient (sharp, close, head-on),
    angles over 75 degrees rejected; photometric outliers (hair over an ear, a highlight) dropped
 4. one photo per face (MRF: data term + Potts smoothness, ICM) - photos are never averaged, so detail
    stays sharp and slightly misregistered photos cannot double an edge; eyes and mouth from one photo each
 5. exposure gains per photo (least squares over overlaps) and global seam levelling: a smooth per-vertex
    colour offset per photo makes both sides of every seam agree without blurring anything
 6. unseen texels are filled (hair / skin / ear rules) and get confidence 0 in the confidence map
 Face parsing (BiSeNet, face_parse.py) labels every photo pixel (skin, hair, ear, eye, lip, neck, cloth,
 background): a texel never takes background / clothing pixels, only ear texels take ear pixels, ear texels
 never take hair, and a photo whose label (hair vs skin) disagrees with the other photos on a face is not
 used there (misregistration at the hairline). Hair / skin on the scalp comes from these labels.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import face_parse, subdiv
from .assets import DATA
from .debug import VIEW_COLOURS, Debug
from .raster import face_id_buffer, pixel_bary, raster_uv_fast

COS_MAX_ANGLE = np.cos(np.radians(75))      # steeper views smear the texture
VIS_TOL = 0.0025                            # m: texel vs depth buffer
EDGE_JUMP = 0.010                           # m: depth jump marking an occlusion boundary
EDGE_RADIUS = 3                             # px around it not trusted (registration error of a few px)
USE_WARP = True                             # landmark alignment field (False: for ablation tests)
USE_PHOTO_ALIGN = False                     # dense photo-to-photo alignment (tested: sharper, but held-out colour error worse -> off)
PHOTO_ALIGN_MAX_PX = 8.0                    # largest correction it may add (photo pixels)
PHOTO_ALIGN_SIGMA_M = 0.006                 # smoothness of the correction on the surface (m)
PHOTO_ALIGN_PRIOR = 0.05                    # evidence needed before it moves anything (share of the best)
TEXEL_FALLBACK = False                      # texels of unselected faces seen well in a photo come from it
                                            # (tested: +264 texels, held-out left-eye error 13.88 -> 14.08 -> off)
TEXEL_FALLBACK_COS = 0.5                    # ... if that photo looks at them at least this head-on
SCALP_KEEP_SKIN = True                      # steep scalp texels parsed as skin (real forehead above FLAME's hairline) kept
FEATHER_M = 0.004                           # photo -> fill transition width outside the face (m); 0 = hard
GOOD_OPEN_PX = 8                            # photographed specks / sawtooth tips outside the face smaller than this
                                            # (UV px at 2048) become fill (morphological opening); 0 = off
EAR_HIDDEN_BLEND_M = 0.004                  # hidden ear: nearest photographed ear colour -> the ear's median over this
GUTTER_PX = 8                               # UV islands extended by their own edge texels (no foreign colour at seams)
SEAM_MODE = "twoband"                       # or "leveling" (Waechter et al. global seam levelling)
SEAM_FINE_SIGMA_M = 0.0025                  # two-band: width of the fine-detail cross-fade at a seam (m)
HAIR_FILL_POOL_M = 0.012                    # hair fill: beyond ~this from photographed hair, texels copy random
                                            # texels of the whole dense-hair source (no extruded stripes); 0 = off
SKIN_FILL_FAR_CAP = 1.0                     # skin fill far from photographed skin: share of the person's median skin
                                            # tone (0.9 left 10 % of the nearest side's tone: a seam where the side switches)
MRF_LAMBDA = 0.8                            # Potts smoothness of the per-face photo choice
SUBST_MIN_QUALITY = 0.3                     # parsing: replacement photo needs this share of the best quality
HAIR_BLEND_BEST = 0.04                      # parsed hair seen worse than this fades into the hair fill
HAIR_GRAZING_MIN = 0.015                    # head-on-ness (W_old) down to which parsed hair is kept
USE_PARSING = True                          # face parsing gates which photo pixels a texel may take
                                            # (False: colour heuristics only, for A/B tests)


def _project(P, R, t, K):
    pc = P @ R.T + t
    u = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]
    v = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
    return np.stack([u, v, pc[:, 2]], 1), pc


def _sample(img, x, y):
    """Bilinear sampling of many points (cv2.remap needs maps smaller than 32767 per side)."""
    n = len(x)
    cols = 4096
    rows = (n + cols - 1) // cols
    pad = rows * cols - n
    mx = np.pad(x.astype(np.float32), (0, pad)).reshape(rows, cols)
    my = np.pad(y.astype(np.float32), (0, pad)).reshape(rows, cols)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ch = 1 if out.ndim == 2 else out.shape[2]
    return out.reshape(-1, ch)[:n].astype(np.float64).squeeze()


def edge_dilate(img: np.ndarray, mask: np.ndarray, px: int):
    """Extend every UV island by `px` texels with the colour of its nearest own edge texel (the usual bake
    'margin'). Bilinear / mip sampling at an island border then only meets the island's own colours; the
    pyramid fill alone mixed in neighbouring islands (dark dots along the forehead / hairline seam)."""
    from scipy.ndimage import distance_transform_edt
    d, (iy, ix) = distance_transform_edt(mask == 0, return_indices=True)
    grow = (mask == 0) & (d <= px)
    out = img.copy()
    out[grow] = img[iy[grow], ix[grow]]
    m2 = mask.copy()
    m2[grow] = 1
    return out, m2


def push_pull_fill(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill texels where mask==0 with a smooth pyramid interpolation of known texels."""
    img = img.astype(np.float32)
    w = mask.astype(np.float32)
    pyr = [(img * w[..., None], w)]
    while min(pyr[-1][1].shape) > 4:
        c, ww = pyr[-1]
        c2 = cv2.resize(c, (c.shape[1] // 2, c.shape[0] // 2), interpolation=cv2.INTER_AREA)
        w2 = cv2.resize(ww, (ww.shape[1] // 2, ww.shape[0] // 2), interpolation=cv2.INTER_AREA)
        pyr.append((c2, w2))
    c, ww = pyr[-1]
    col = c / np.maximum(ww, 1e-6)[..., None]
    for c, ww in reversed(pyr[:-1]):
        up = cv2.resize(col, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        known = c / np.maximum(ww, 1e-6)[..., None]
        a = np.clip(ww * 4, 0, 1)[..., None]
        col = known * a + up * (1 - a)
    out = img.copy()
    m = mask == 0
    out[m] = col[m]
    return out


def person_mask(img, verts, faces, R, t, K, face_vidx, side=420):
    """Foreground (person) mask of a photo, at reduced scale. GrabCut seeded by the fitted head:
    projected face = sure person, rest of projected head = probably person, far away = background.
    Returns (mask uint8 0/1, scale)."""
    H, W = img.shape[:2]
    s = side / max(H, W)
    Ks = K.copy()
    Ks[:2] *= s
    w, h = int(W * s), int(H * s)
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    uvz, _ = _project(verts, R, t, Ks)
    ok = (uvz[faces, 2] > 0).all(1)
    head = (face_id_buffer(uvz[:, :2], faces, w, h, np.flatnonzero(ok)) >= 0).astype(np.uint8)
    fp = uvz[face_vidx, :2]
    face = np.zeros((h, w), np.uint8)
    hull = cv2.convexHull(np.round(fp).astype(np.int32))
    cv2.fillConvexPoly(face, hull, 1)
    face = cv2.erode(face, np.ones((5, 5), np.uint8)) & head
    k = max(3, int(0.06 * max(w, h))) | 1
    near = cv2.dilate(head, np.ones((k, k), np.uint8))
    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    gc[near > 0] = cv2.GC_PR_BGD
    gc[head > 0] = cv2.GC_PR_FGD
    gc[face > 0] = cv2.GC_FGD
    if (gc == cv2.GC_BGD).sum() < 50:
        return np.ones((h, w), np.uint8), s
    bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(small, gc, None, bg, fg, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.ones((h, w), np.uint8), s
    m = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.erode(m, np.ones((3, 3), np.uint8))        # keep away from mixed edge pixels
    return m, s


# ---------------------------------------------------------------------------------------------------
_FINE: dict = {}


def fine_raster(assets, res: int) -> dict:
    """Texel -> fine (subdivided) face + barycentrics, for the mesh that is rendered and exported.
    Where FLAME's UV islands overlap (outer lips / mouth interior), the most forward-facing surface owns
    the texel, as in the coarse layout. Cached on disk (topology only)."""
    if res in _FINE:
        return _FINE[res]
    vi, ti, nf, first, sub = subdiv.fine_topology(assets)
    Fc = assets.flame.faces
    cache = DATA / f"uv_raster_fine_{res}_v1.npz"
    if cache.exists():
        z = np.load(cache)
        r = {k: z[k] for k in z.files}
    else:
        V = assets.flame.v_template
        n = np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        parent = np.arange(len(sub["faces"])) % len(Fc)
        order = np.argsort(n[parent, 2], kind="stable")
        r = raster_uv_fast(sub["uv"].astype(np.float64), sub["faces"].astype(np.int64), res, order)
        np.savez_compressed(cache, **r)
    r["parent"] = r["face"] % len(Fc)                     # coarse FLAME face (region masks)
    _FINE[res] = r
    return r


def _face_adjacency(sub):
    """Pairs of fine faces sharing an edge (on the welded mesh, so across UV seams too)."""
    if "adj" in _FINE:
        return _FINE["adj"]
    F = sub["flame"].astype(np.int64)[sub["faces"].astype(np.int64)]
    nF = len(F)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e.sort(1)
    fid = np.tile(np.arange(nF), 3)
    key = e[:, 0] * (F.max() + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    k, f = key[o], fid[o]
    same = k[1:] == k[:-1]
    a, b = f[:-1][same], f[1:][same]
    adj = np.concatenate([np.stack([a, b], 1), np.stack([b, a], 1)])
    _FINE["adj"] = adj
    return adj


def _exposure_gains(cols_med, ref=0):
    """cols_med[(i, j)] = (median colour of i, of j, n) over texels both photos see well.
    Least squares in log space: g_i * c_i = g_j * c_j for every overlapping pair, g_ref = 1."""
    nv = 1 + max(max(k) for k in cols_med) if cols_med else 1
    gains = np.ones((nv, 3))
    if not cols_med:
        return gains
    rows, rhs, wts = [], [], []
    for (i, j), (ci, cj, n) in cols_med.items():
        r = np.zeros(nv)
        r[i], r[j] = 1, -1
        rows.append(r)
        rhs.append(np.log(np.maximum(cj, 1)) - np.log(np.maximum(ci, 1)))
        wts.append(np.sqrt(n))
    r = np.zeros(nv)
    r[ref] = 1
    rows.append(r)
    rhs.append(np.zeros(3))
    wts.append(1e3)
    A = np.array(rows) * np.array(wts)[:, None]
    b = np.array(rhs) * np.array(wts)[:, None]
    lg, *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.clip(np.exp(lg), 0.75, 1.33)


def _seam_leveling(sub, fpos, lab, views, images, gains, nv, log):
    """Global seam levelling (Waechter et al. 2014, sec. 5): for every welded fine vertex and every photo
    used by a face around it, a colour offset g. Seams: both photos' colours + offsets agree at the
    vertex. Inside one photo's patch: offsets of neighbouring vertices agree (smooth, low frequency).
    Solved as sparse least squares; returns (keys sorted, offsets (n,3)) with key = vertex * nv + label."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import factorized
    fl = sub["flame"].astype(np.int64)
    F = fl[sub["faces"].astype(np.int64)]
    V = np.zeros((sub["n_flame"], 3))
    V[fl] = fpos
    sel = np.flatnonzero(lab >= 0)
    corner_v = F[sel].ravel()
    corner_l = np.repeat(lab[sel], 3)
    keys = np.unique(corner_v * nv + corner_l)
    nvar = len(keys)
    kv, kl = keys // nv, keys % nv
    # vertex colour seen by each photo (blurred: robust to a pixel or two of misregistration)
    cvl = np.zeros((nvar, 3))
    for i, (v, img) in enumerate(zip(views, images)):
        m = kl == i
        if not m.any():
            continue
        R, _ = cv2.Rodrigues(v.rvec)
        uvz, _ = _project(V[kv[m]], R, v.tvec, v.K)
        blur = cv2.GaussianBlur(img, (0, 0), 2.5)
        cvl[m] = _sample(blur, uvz[:, 0] - 0.5, uvz[:, 1] - 0.5).reshape(-1, 3) * gains[i]
    # seam equations: every pair of labels meeting at a vertex
    o = np.argsort(kv, kind="stable")
    starts = np.flatnonzero(np.r_[True, kv[o][1:] != kv[o][:-1]])
    cnt = np.diff(np.r_[starts, len(o)])
    ra, rb = [], []
    for c in range(2, int(cnt.max()) + 1 if len(cnt) else 0):
        st = starts[cnt == c]
        for p in range(c):
            for q in range(p + 1, c):
                ra.append(o[st + p])
                rb.append(o[st + q])
    ra = np.concatenate(ra) if ra else np.zeros(0, np.int64)
    rb = np.concatenate(rb) if rb else np.zeros(0, np.int64)
    d = cvl[rb] - cvl[ra]                                   # g_a - g_b = c_b - c_a
    # misregistered seam samples (beard edge in one photo, skin in the other) must not spread blotches
    dn = np.linalg.norm(d, axis=1)
    ws = 1.0 / (1.0 + (dn / 30.0) ** 2)
    d = np.clip(d, -40, 40)
    # smoothness inside a patch: the three edges of every labelled face (weight 1/lambda, lambda = 0.1)
    fk = F[sel] * nv + lab[sel][:, None]
    fi = np.searchsorted(keys, fk)
    ea = np.concatenate([fi[:, 0], fi[:, 1], fi[:, 2]])
    eb = np.concatenate([fi[:, 1], fi[:, 2], fi[:, 0]])
    ns, ne = len(ra), len(ea)
    wsm = np.sqrt(10.0)
    rows = np.r_[np.arange(ns), np.arange(ns), ns + np.arange(ne), ns + np.arange(ne)]
    cols = np.r_[ra, rb, ea, eb]
    vals = np.r_[ws, -ws, np.full(ne, wsm), np.full(ne, -wsm)]
    A = sp.csr_matrix((vals, (rows, cols)), shape=(ns + ne, nvar))
    M = (A.T @ A + sp.identity(nvar) * 1e-4).tocsc()
    solve = factorized(M)
    b = np.zeros((ns + ne, 3))
    b[:ns] = d * ws[:, None]
    Atb = A.T @ b
    g = np.stack([solve(Atb[:, k]) for k in range(3)], 1)
    if log:
        log(f"seam levelling: {nvar} vertex/photo offsets, {ns} seam constraints, "
            f"median |offset| {np.median(np.abs(g)):.1f}, p99 {np.percentile(np.abs(g), 99):.1f} (0-255)")
    return keys, g



def _pinna_v(assets, verts, root_m=0.0):
    """Vertex mask of the ear pinnae (helix, concha, lobe; not the scalp patch the FLAME ear region also
    covers), optionally grown by root_m metres over the head (the ear root)."""
    m = assets.masks
    idx = np.concatenate([m.get("left_pinna", m["left_ear"]), m.get("right_pinna", m["right_ear"])])
    v = np.zeros(len(verts), bool)
    v[idx] = True
    if root_m > 0:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(verts[idx]).query(verts, distance_upper_bound=root_m)
        v |= np.isfinite(d)
    return v

def _fill_3d(assets, verts, P, pf, col, good, src=None, feather_holes=None, feather=0.012, prior_map=None, grain=False, only=None):
    """Colour unseen texels from their nearest photographed neighbours in 3D (not in UV space,
    so UV island seams stay invisible). Very far regions fade to a hair / skin prior.

    src: texels allowed as colour source (clean skin; beard / shadow texels would spread as grey smears).
    feather_holes: unseen texels whose rim is feathered: photographed texels closer than `feather`
    metres fade into the fill colour, so there is no hard photo edge (beard line, sideburn)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    m = assets.masks
    ear_t = _pinna_v(assets, verts)[assets.flame.faces[pf]].any(1)
    base = good if src is None else (good & src)
    if base.sum() < 300:
        base = good
    kidx = np.flatnonzero(base & ~ear_t)                  # ears are seen at grazing angles, often red-lit
    if len(kidx) > 60_000:
        kidx = rng.choice(kidx, 60_000, replace=False)
    Pk, Ck = P[kidx], col[kidx]
    tree = cKDTree(Pk)
    _, nn = tree.query(Pk, k=16, workers=-1)
    uidx = np.flatnonzero(~good if only is None else (~good & only))
    out = col.copy()
    if len(uidx) == 0:
        return out
    if grain:
        # hair: copy single real texels from a jittered 3D position, so the fill keeps the hair's own
        # grain (curls, light/dark strands) instead of a flat, painted-on colour
        # per 2 mm voxel: its 24 nearest hair texels; every texel copies a random one of them
        key = np.floor(P[uidx] / 0.002).astype(np.int64)
        uk, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        cen = np.zeros((len(uk), 3))
        np.add.at(cen, inv, P[uidx])
        cen /= np.bincount(inv, minlength=len(uk))[:, None]
        dv, nv = tree.query(cen, k=24, workers=-1)
        pick = rng.integers(0, 24, len(uidx))
        c = Ck[nv[inv, pick]]
        dm = dv[inv, :1]
        if HAIR_FILL_POOL_M > 0:
            # far from the photo edge the 24 nearest texels of every voxel are the same edge texels, so the
            # edge pattern was extruded into parallel stripes across the crown. There, a random texel of the
            # whole source instead (the person's own hair grain, no direction)
            far = rng.integers(0, len(Ck), len(uidx))
            t = np.clip((dm - 0.4 * HAIR_FILL_POOL_M) / (0.6 * HAIR_FILL_POOL_M), 0, 1)
            t = t * t * (3 - 2 * t)
            c = c * (1 - t) + Ck[far] * t
        prior = prior_map[uidx] if prior_map is not None else np.median(Ck, 0)
        a = np.clip((dm - 0.03) / 0.06, 0, 0.35)
        out[uidx] = c * (1 - a) + prior * a
        return out
    Ck = Ck[nn].mean(1)                                    # smoothed: no streaks from single texels
    # the skin fill is smooth: evaluate it once per 1.5 mm voxel and share it between the texels inside
    key = np.floor(P[uidx] / 0.0015).astype(np.int64)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    cen = np.zeros((len(uk), 3))
    np.add.at(cen, inv, P[uidx])
    cen /= np.bincount(inv, minlength=len(uk))[:, None]
    d, nn = tree.query(cen, k=8, workers=-1)
    w = 1.0 / (d + 0.002) ** 2
    c = ((Ck[nn] * w[..., None]).sum(1) / w.sum(1, keepdims=True))[inv]
    d = d[inv]
    # small holes inside photographed skin (under the nose, eyelid folds): exact per texel, so the fill
    # shows no 1.5 mm blocks in close-up
    close = np.flatnonzero(d[:, 0] < 0.006)
    if len(close):
        d2, nn2 = tree.query(P[uidx[close]], k=8, workers=-1)
        w2 = 1.0 / (d2 + 0.002) ** 2
        c[close] = (Ck[nn2] * w2[..., None]).sum(1) / w2.sum(1, keepdims=True)
        d[close] = d2
    # prior for regions far from anything photographed: clean skin (hair is removed, like a scan base mesh)
    lum = np.array([0.114, 0.587, 0.299])
    L = col[good] @ lum
    prior = np.median(col[good][(L > np.percentile(L, 50))], 0)
    if prior_map is not None:                     # per-texel prior (hair colour on the scalp, skin elsewhere)
        prior = prior_map[uidx]
    dm = d[:, 0:1]
    a = np.clip((dm - 0.015) / 0.03, 0, SKIN_FILL_FAR_CAP)
    out[uidx] = c * (1 - a) + prior * a
    if feather_holes is not None and feather > 0 and (feather_holes & ~good).any():
        ht = cKDTree(P[feather_holes & ~good][::3])
        gidx = np.flatnonzero(good)
        dh, _ = ht.query(P[gidx], k=1, distance_upper_bound=feather, workers=-1)
        near = np.isfinite(dh)
        if near.any():
            gi = gidx[near]
            t = np.clip(dh[near] / feather, 0, 1)
            keep = (t * t * (3 - 2 * t))[:, None]               # smoothstep: photo fully kept at `feather`
            d2, nn2 = tree.query(P[gi], k=8, workers=-1)
            w2 = 1.0 / (d2 + 0.002) ** 2
            c2 = (Ck[nn2] * w2[..., None]).sum(1) / w2.sum(1, keepdims=True)
            out[gi] = col[gi] * keep + c2 * (1 - keep)
    return out


_LUM = np.array([0.114, 0.587, 0.299])     # BGR


def _zones(assets, verts, P, pf):
    """Texel zones from the fitted head: scalp (where hair grows), face skin, eyeballs."""
    m = assets.masks
    eye_y = verts[np.concatenate([m["left_eyeball"], m["right_eyeball"]]), 1].mean()
    brow = verts[m["forehead"], 1].min()
    fv = np.zeros(len(verts), bool)
    fv[m["face"]] = True
    face_t = fv[assets.flame.faces[pf]].all(1)
    # hair may be anywhere above the eyes, except the inner face below the forehead (brows, eyes)
    scalp = (P[:, 1] > eye_y) & ~(face_t & (P[:, 1] < brow + 0.008))
    F = assets.flame.faces[pf]
    def tmask(idx):
        v = np.zeros(len(verts), bool)
        v[idx] = True
        return v[F].all(1)
    eyeL, eyeR = tmask(m["left_eyeball"]), tmask(m["right_eyeball"])
    face = tmask(m["face"]) & ~scalp
    return scalp & ~eyeL & ~eyeR, face, eyeL, eyeR



def _hair_mask(col, good, P, scalp, face):
    """Hair texels on the scalp: far from the skin colour model (Lab, from clean face skin)."""
    from scipy.spatial import cKDTree
    lab = cv2.cvtColor(np.clip(col, 0, 255).astype(np.uint8)[None], cv2.COLOR_BGR2LAB)[0].astype(np.float64)
    Y = col @ _LUM
    sk = good & face
    if sk.sum() < 2000:
        return np.zeros(len(col), bool)
    sk &= Y > np.percentile(Y[sk], 40)
    mu = lab[sk].mean(0)
    cov = np.cov(lab[sk].T) + np.eye(3) * 4
    d = lab - mu
    m2 = np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d)
    cand = good & scalp
    if cand.sum() == 0:
        return np.zeros(len(col), bool)
    hair = np.zeros(len(col), bool)
    hair[cand] = (m2[cand] > 5.5) | (lab[cand, 0] < mu[0] - 24)
    # smooth in 3D so sparse curls become one region, then grow 3 mm (no dark fringe left behind)
    ci = np.flatnonzero(cand)
    tree = cKDTree(P[ci])
    _, nn = tree.query(P[ci], k=12, workers=-1)
    frac = hair[ci][nn].mean(1)
    hair[:] = False
    hair[ci[frac > 0.25]] = True
    if hair.any():
        ht = cKDTree(P[hair])
        dd, _ = ht.query(P[ci], k=1, distance_upper_bound=0.005, workers=-1)
        hair[ci[np.isfinite(dd)]] = True
    return hair



def _landmark_warp(assets, verts, vn, v, R, dmin, W, H):
    """Small 2D alignment field of one photo (pixels), from its landmark residuals.

    The fitted head cannot match every photo exactly (a few pixels at the eyes and lips, more in the
    oblique / profile photos). Sampled as it is, the photo's eyelid or lip line lands a few millimetres off the
    model's -> squashed-looking eyes, doubled lip / moustache edges where two photos meet. Here every
    visible inner-face landmark (eyes, brows, nose, lips; not the silhouette-dependent jaw line) says where
    its model point actually is in the photo; a smooth Gaussian field (sigma ~ 12 mm on the face, fading to
    zero away from the landmarks, ears / hair untouched) moves the sampling position accordingly.
    The geometry is not changed. Returns (fx, fy) full-resolution maps: sample the photo at (u-fx, v-fy)."""
    from .fit import FACE_OVAL
    tri = assets.flame.faces[assets.mp_face_idx]
    L = np.einsum("lk,lkc->lc", assets.mp_bary, verts[tri])
    Ln = np.einsum("lk,lkc->lc", assets.mp_bary, vn[tri])
    uvz, pc = _project(L, R, v.tvec, v.K)
    res = uvz[:, :2] - v.pts
    cosl = ((Ln @ R.T) * (-pc / np.linalg.norm(pc, axis=1, keepdims=True))).sum(1)
    xi = np.clip(uvz[:, 0].astype(int), 0, W - 1)
    yi = np.clip(uvz[:, 1].astype(int), 0, H - 1)
    ok = (cosl > 0.3) & (uvz[:, 2] <= dmin[yi, xi] + 0.004) & (np.linalg.norm(res, axis=1) < 25)
    ok[FACE_OVAL] = False
    ok[468:] = False                                     # iris points: gaze, not anatomy
    n = np.linalg.norm(res, axis=1, keepdims=True)
    res = res * np.minimum(1, 15 / np.maximum(n, 1e-9))
    stats = {"landmarks": int(ok.sum()), "mean_px": round(float(n[ok].mean()), 2) if ok.any() else 0,
             "p95_px": round(float(np.percentile(n[ok], 95)), 2) if ok.any() else 0}
    if ok.sum() < 20:
        return None, None, stats
    sig = 0.012 * v.K[0, 0] / float(np.median(uvz[ok, 2]))
    step = 6
    gy, gx = np.mgrid[0:H:step, 0:W:step].astype(np.float64)
    g = np.stack([gx.ravel() + 0.5, gy.ravel() + 0.5], 1)
    p, r = uvz[ok, :2], res[ok]
    num = np.zeros((len(g), 2))
    den = np.full(len(g), np.exp(-2.0))                  # fades to 0 beyond ~2 sigma from any landmark
    for k in range(0, len(p), 64):
        d2 = ((g[:, None, :] - p[None, k:k + 64]) ** 2).sum(-1)
        w = np.exp(-d2 / (2 * sig * sig))
        num += w @ r[k:k + 64]
        den += w.sum(1)
    f = (num / den[:, None]).reshape(gx.shape + (2,)).astype(np.float32)
    fx = cv2.resize(f[..., 0], (W, H), interpolation=cv2.INTER_LINEAR)
    fy = cv2.resize(f[..., 1], (W, H), interpolation=cv2.INTER_LINEAR)
    return fx, fy, stats


def _lowpass(P, cols, wts, cell=0.004, sigma=0.010):
    """Per input: its values smoothed over the head surface (Gaussian, sigma metres, weighted) and the
    smoothed weight itself. Normalised convolution on a 3D grid."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    lo = P.min(0) - 3 * sigma
    idx = np.floor((P - lo) / cell).astype(np.int64)
    shape = tuple(idx.max(0) + 2)
    flat = np.ravel_multi_index(idx.T, shape)
    coords = ((P - lo) / cell - 0.5).T
    sg = sigma / cell
    lows, wl = [], []
    for c, w in zip(cols, wts):
        ws = np.bincount(flat, w, np.prod(shape)).reshape(shape)
        wt = map_coordinates(gaussian_filter(ws, sg, mode="constant"), coords, order=1, mode="nearest")
        L = np.zeros_like(c)
        for k in range(c.shape[1]):
            cs = np.bincount(flat, w * c[:, k], np.prod(shape)).reshape(shape)
            L[:, k] = map_coordinates(gaussian_filter(cs, sg, mode="constant"), coords, order=1, mode="nearest")
        L /= np.maximum(wt, 1e-9)[:, None]
        L[wt < 1e-9] = c[wt < 1e-9]
        lows.append(L)
        wl.append(wt)
    return lows, wl


def _norm_gray(img):
    """local contrast normalised grey (exposure / white balance differences between photos do not count)"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu = cv2.GaussianBlur(g, (0, 0), 6)
    sd = np.sqrt(cv2.GaussianBlur((g - mu) ** 2, (0, 0), 6)) + 4.0
    return np.clip(128 + 40 * (g - mu) / sd, 0, 255).astype(np.uint8)


def _photo_align(pre, views, images, fpos, fF, fnrm, log=None):
    """Dense alignment of the photos to each other, on top of the landmark field.

    Between the landmarks (cheeks, nose sides, hairline, ears) the photos can still disagree by a few pixels
    where the fitted head is not exact. Where two photos are blended this gives double edges and blur. Here
    every photo is compared with its neighbour closer to the front (front photo = reference, 45 deg photos ->
    front, 90 deg -> the 45 deg on its side): the neighbour photo is carried into this photo's camera through
    the fitted surface, and optical flow (DIS, on contrast-normalised grey) between the two says where this
    photo actually shows each surface point. The flow is checked forward-backward, smoothed on the surface
    scale (PHOTO_ALIGN_SIGMA_M), limited to PHOTO_ALIGN_MAX_PX and fades to zero outside the shared area.
    Only the sampling positions change; the geometry does not. Updates pre[i]["fx"/"fy"] in place."""
    from .fit import yaw_from_R
    nv = len(views)
    yaw = [abs(yaw_from_R(p["R"])) for p in pre]
    order = list(np.argsort(yaw))
    c0 = fpos.mean(0)
    cam = [-p["R"].T @ np.ravel(v.tvec) for p, v in zip(pre, views)]
    dirs = [(c - c0) / np.linalg.norm(c - c0) for c in cam]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    stats = {}
    done = [order[0]]
    for i in order[1:]:
        r = max(done, key=lambda j: float(dirs[i] @ dirs[j]))
        done.append(i)
        pi, pr = pre[i], pre[r]
        H, W = images[i].shape[:2]
        ys, xs, f, b = pi["ys"], pi["xs"], pi["f"], pi["b"]
        X = (b[:, :, None] * fpos[fF[f]]).sum(1)
        n = (b[:, :, None] * fnrm[fF[f]]).sum(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        ci = ((cam[i] - X) * n).sum(1) / np.linalg.norm(cam[i] - X, axis=1)
        cr = ((cam[r] - X) * n).sum(1) / np.linalg.norm(cam[r] - X, axis=1)
        uvz, _ = _project(X, pr["R"], views[r].tvec, views[r].K)
        Hr, Wr = images[r].shape[:2]
        xi = np.clip(uvz[:, 0].astype(int), 0, Wr - 1)
        yi = np.clip(uvz[:, 1].astype(int), 0, Hr - 1)
        ok = (ci > 0.35) & (cr > 0.35) & (uvz[:, 0] >= 1) & (uvz[:, 0] < Wr - 1) & (uvz[:, 1] >= 1) & (uvz[:, 1] < Hr - 1)
        ok &= uvz[:, 2] <= pr["dmin"][yi, xi] + VIS_TOL
        if ok.sum() < 2000:
            stats[views[i].name] = {"skipped": "little overlap with " + views[r].name}
            continue
        ys, xs, uvz = ys[ok], xs[ok], uvz[ok]
        su, sv = uvz[:, 0], uvz[:, 1]
        if pr["fx"] is not None:                                   # the neighbour's own correction
            su = su - _sample(pr["fx"], su - 0.5, sv - 0.5)
            sv = sv - _sample(pr["fy"], uvz[:, 0] - 0.5, sv - 0.5)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        h, w = y1 - y0, x1 - x0
        S = np.zeros((h, w, 3), np.uint8)
        S[ys - y0, xs - x0] = np.clip(_sample(images[r], su - 0.5, sv - 0.5), 0, 255).astype(np.uint8)
        M = np.zeros((h, w), np.uint8)
        M[ys - y0, xs - x0] = 1
        # this photo, sampled through its current (landmark) field
        gx, gy = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        mx, my = gx.copy(), gy.copy()
        if pi["fx"] is not None:
            mx -= pi["fx"][y0:y1, x0:x1]
            my -= pi["fy"][y0:y1, x0:x1]
        Pw = cv2.remap(images[i], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a_, b_ = _norm_gray(S), _norm_gray(Pw)
        fw = dis.calc(a_, b_, None)
        bw = dis.calc(b_, a_, None)
        # forward-backward check: S(x) ~ Pw(x + fw(x)) and back
        qx = (gx - np.float32(x0) + fw[..., 0]).astype(np.float32)
        qy = (gy - np.float32(y0) + fw[..., 1]).astype(np.float32)
        bx = cv2.remap(np.ascontiguousarray(bw[..., 0]), qx, qy, cv2.INTER_LINEAR)
        by = cv2.remap(np.ascontiguousarray(bw[..., 1]), qx, qy, cv2.INTER_LINEAR)
        fb = np.hypot(fw[..., 0] + bx, fw[..., 1] + by)
        grad = cv2.GaussianBlur(np.abs(cv2.Laplacian(a_.astype(np.float32), cv2.CV_32F)), (0, 0), 2)
        conf = (cv2.erode(M, np.ones((9, 9), np.uint8)) > 0) & (fb < 1.0) & (np.hypot(fw[..., 0], fw[..., 1]) < 2 * PHOTO_ALIGN_MAX_PX)
        wgt = conf * np.clip(grad / 20.0, 0, 1)
        depth = float(np.median(np.linalg.norm(X[ok] - cam[i], axis=1)))
        sig = PHOTO_ALIGN_SIGMA_M * views[i].K[0, 0] / depth
        G = lambda im: cv2.GaussianBlur(im, (0, 0), sig)
        den = G(wgt.astype(np.float32))
        prior = PHOTO_ALIGN_PRIOR * float(den.max())               # fades the correction where there is no evidence
        rx = G((wgt * fw[..., 0]).astype(np.float32)) / (den + prior)
        ry = G((wgt * fw[..., 1]).astype(np.float32)) / (den + prior)
        mag = np.hypot(rx, ry)
        k = np.minimum(1.0, PHOTO_ALIGN_MAX_PX / np.maximum(mag, 1e-6))
        rx, ry = rx * k, ry * k
        fx = np.zeros((H, W), np.float32) if pi["fx"] is None else pi["fx"].copy()
        fy = np.zeros((H, W), np.float32) if pi["fy"] is None else pi["fy"].copy()
        # sampling moves to x - d + r  ->  d' = d - r
        fx[y0:y1, x0:x1] -= rx
        fy[y0:y1, x0:x1] -= ry
        pi["fx"], pi["fy"] = fx, fy
        inm = M > 0
        stats[views[i].name] = {"ref": views[r].name, "median_px": round(float(np.median(mag[inm] * k[inm])), 2),
                                "p95_px": round(float(np.percentile(mag[inm] * k[inm], 95)), 2),
                                "evidence": round(float(conf[inm].mean()), 2)}
    if log:
        log("photo alignment: " + "; ".join(f"{k} {v}" for k, v in stats.items()))
    return stats


EYE_TEX_RES = 512                           # per eye; 0 = eyes keep FLAME's (tiny) eyeball UV in the main texture
EYE_LID_MATCH = True                        # eyeball texels the photo shows under the lid take the lid's skin colour
EYE_LID_PX = (2.0, 8.0)                     # ... ramping in over this distance (photo px) from the parsed eye


def eye_texture(assets, views, images, pre, fpos, sub, vi, region_view, gains, res_eye=EYE_TEX_RES, log=None,
                main_tex=None):
    """Own texture for the eyeballs (KeenFace-style separate eye material).

    FLAME's eyeballs share one small UV island: the visible part of an eye got ~25 texels across while the
    photo shows it with ~80 px, so the eye was a blurred grey band. Here every eyeball gets its own disk
    (Lambert azimuthal equal-area map around the forward axis: the front of the eye gets most texels, the
    back is squeezed to the rim) in a (res_eye x 2 res_eye) image, sampled directly from the photo the eye
    region already comes from (front), through the same landmark alignment field and depth test.
    Nothing is drawn: only photographed eyeball pixels; the rest is a smooth extension of their colours.
    Returns (BGR uint8 image, uv per render vertex with the eye vertices replaced, eye vertex ids, stats)."""
    S = sub["S"]
    uv_new = sub["uv"].astype(np.float64).copy()
    out = np.zeros((res_eye, 2 * res_eye, 3), np.float32)
    known = np.zeros((res_eye, 2 * res_eye), np.uint8)
    wet = np.zeros((res_eye, 2 * res_eye), np.float32)        # 1 = the parser sees eye (sclera / iris) there
    names = [v.name for v in views]
    eye_ids, stats = [], {}
    gy, gx = np.mgrid[0:res_eye, 0:res_eye]
    lid_tree = None
    if main_tex is not None and EYE_LID_MATCH:
        from scipy.spatial import cKDTree
        allm = np.zeros(assets.flame.n_verts, bool)
        allm[np.concatenate([assets.masks["left_eyeball"], assets.masks["right_eyeball"]])] = True
        skin_v = np.flatnonzero((S @ allm[vi].astype(np.float64)) < 0.001)
        lid_tree, Rm = cKDTree(fpos[skin_v]), main_tex.shape[0]
    a = 2 * (gx + 0.5) / res_eye - 1                         # disk coordinates, +y up
    b = 1 - 2 * (gy + 0.5) / res_eye
    rr = np.hypot(a, b)
    ind = rr < 0.999
    th, ph = 2 * np.arcsin(np.clip(rr[ind], 0, 1)), np.arctan2(b[ind], a[ind])
    dd = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    for k, (key, reg) in enumerate((("left_eyeball", "left_eye_region"), ("right_eyeball", "right_eye_region"))):
        m = np.zeros(assets.flame.n_verts, bool)
        m[assets.masks[key]] = True
        fv = np.flatnonzero((S @ m[vi].astype(np.float64)) > 0.999)
        if len(fv) < 20:
            continue
        c = fpos[fv].mean(0)
        rad = float(np.linalg.norm(fpos[fv] - c, axis=1).mean())
        d = (fpos[fv] - c) / (np.linalg.norm(fpos[fv] - c, axis=1, keepdims=True) + 1e-12)
        r = np.sin(np.arccos(np.clip(d[:, 2], -1, 1)) / 2)
        phv = np.arctan2(d[:, 1], d[:, 0])
        uv_new[fv, 0] = (k + 0.5 + 0.5 * r * np.cos(phv)) / 2
        uv_new[fv, 1] = 0.5 + 0.5 * r * np.sin(phv)
        eye_ids.append(fv)
        i = names.index(region_view[reg]) if region_view.get(reg) in names else int(np.argmax([v.weight for v in views]))
        v, img, pr = views[i], images[i], pre[i]
        H, W = img.shape[:2]
        p = c + rad * dd
        uvz, _ = _project(p, pr["R"], v.tvec, v.K)
        cam = -pr["R"].T @ np.ravel(v.tvec)
        vdir = cam - p
        cosv = (vdir * dd).sum(1) / np.linalg.norm(vdir, axis=1)
        ok = (cosv > 0.2) & (uvz[:, 0] >= 1) & (uvz[:, 0] < W - 1) & (uvz[:, 1] >= 1) & (uvz[:, 1] < H - 1)
        xi = np.clip(uvz[:, 0].astype(int), 0, W - 1)
        yi = np.clip(uvz[:, 1].astype(int), 0, H - 1)
        # not behind the eyelid. The plain depth buffer, not the eroded one used for the skin: the eroded one
        # marks every eyeball texel within a pixel of the lid margin as hidden -> speckles of fill colour
        ok &= uvz[:, 2] <= pr["depth"][yi, xi] + VIS_TOL
        su, sv = uvz[:, 0], uvz[:, 1]
        if pr["fx"] is not None:
            du, dv = _sample(pr["fx"], su - 0.5, sv - 0.5), _sample(pr["fy"], su - 0.5, sv - 0.5)
            su, sv = su - du, sv - dv
        # (tested: keeping only pixels the face parser calls eye left 12k of 82k texels and the fill smeared
        # the iris colour over the lids in side views; lid-skin pixels on the eyeball are the smaller error)
        colr = _sample(img, su - 0.5, sv - 0.5) * gains[i]
        ty, tx = gy[ind][ok], gx[ind][ok] + k * res_eye
        out[ty, tx] = colr[ok]
        known[ty, tx] = 1
        if pr.get("lab") is not None:
            cl = pr["lab"][np.clip(sv.astype(int), 0, H - 1), np.clip(su.astype(int), 0, W - 1)]
            wet[ty, tx] = np.isin(cl, face_parse.EYES)[ok]
            if lid_tree is not None:
                # the 3D lid sits a little deeper than the real one, so the eyeball pokes through it in places
                # and both surfaces fight for the same pixels: speckles where the two colours differ. An eyeball
                # texel the photo shows covered by the lid (parser: not eye, margin of lashes kept as eye) is
                # given the colour the skin texture has right there, so a poke-through looks like the lid.
                # weight by the distance (photo px) to the nearest pixel the parser calls eye: 0 within
                # EYE_LID_PX[0] (lashes, the lid margin), 1 from EYE_LID_PX[1] on; a hard cut left steps
                dpx = cv2.distanceTransform((~np.isin(pr["lab"], face_parse.EYES)).astype(np.uint8), cv2.DIST_L2, 5)
                wl = np.clip((_sample(dpx, su - 0.5, sv - 0.5) - EYE_LID_PX[0]) / (EYE_LID_PX[1] - EYE_LID_PX[0]), 0, 1)
                lid = ok & (wl > 0)
                if lid.any():
                    dist, nn = lid_tree.query(p[lid], k=4)
                    wn = 1 / (dist + 2e-4)
                    wn /= wn.sum(1, keepdims=True)
                    uvs = sub["uv"].astype(np.float64)[skin_v[nn]]
                    cs = _sample(main_tex, (uvs[..., 0] * Rm - 0.5).ravel(), ((1 - uvs[..., 1]) * Rm - 0.5).ravel())
                    lc = (cs.reshape(len(nn), 4, 3) * wn[..., None]).sum(1)
                    li = lid[ok]
                    wv = wl[lid][:, None]
                    out[ty[li], tx[li]] = out[ty[li], tx[li]] * (1 - wv) + lc * wv
                    stats.setdefault("lid_texels", 0)
                    stats["lid_texels"] += int(lid.sum())
        else:
            wet[ty, tx] = 1.0
        stats[key] = {"photo": v.name, "texels_photographed": int(ok.sum()), "radius_mm": round(rad * 1000, 1)}
    tex = np.clip(push_pull_fill(out, known), 0, 255).astype(np.uint8)
    # material map: where the eyeball shows lid skin in the photo (the 3D lid sits higher than the real one,
    # the eyeball pokes through), a wet cornea material made glints on skin. Wet only where the parser saw eye.
    w = cv2.GaussianBlur(push_pull_fill(wet[..., None].repeat(3, 2), known)[..., 0], (0, 0), 1.5)
    w = np.clip((w - 0.3) / 0.4, 0, 1)
    mat = np.zeros((res_eye, 2 * res_eye, 3), np.uint8)         # BGR: B = metallic 0, G = roughness, R = wet
    mat[..., 1] = np.clip((0.55 - 0.47 * w) * 255, 0, 255).astype(np.uint8)
    mat[..., 2] = np.clip(w * 255, 0, 255).astype(np.uint8)
    stats["wet_fraction_photographed"] = round(float(wet[known > 0].mean()), 2) if known.any() else 0.0
    if log:
        log(f"eye texture {2 * res_eye}x{res_eye}: {stats}")
    ids = np.concatenate(eye_ids) if eye_ids else np.zeros(0, np.int64)
    return tex, uv_new.astype(np.float32), ids, stats, mat


def combined_atlas(tex, info, uv):
    """One image + uv for renders that take a single texture (tests, debug): the main texture with the eye
    texture (texture.eye_texture) below it, scaled to the same width. Without an eye texture: unchanged."""
    if info is None or info.get("eye_tex") is None:
        return tex, uv
    res = tex.shape[1]
    eye = cv2.resize(info["eye_tex"], (res, res // 2), interpolation=cv2.INTER_AREA)
    Ht = tex.shape[0] + eye.shape[0]
    uv2 = np.asarray(uv, np.float64).copy()
    uv2[:, 1] = 1 - (1 - uv2[:, 1]) * tex.shape[0] / Ht
    ev = info["eye_verts"]
    euv = np.asarray(info["eye_uv"], np.float64)[ev]
    uv2[ev, 0] = euv[:, 0]
    uv2[ev, 1] = 1 - ((1 - euv[:, 1]) * eye.shape[0] + tex.shape[0]) / Ht
    return np.vstack([tex, eye]), uv2


def build_texture(assets, verts, views, images, log=None, debug: Debug | None = None, res: int | None = None):
    """views: list of fit.View (with rvec/tvec), images: list of BGR arrays matching the views.
    Returns (texture BGR uint8 res x res, info dict: confidence map, roughness map, per-photo share...)."""
    dbg = debug or Debug(None)
    res = int(res or assets.tex_res)
    Fc = assets.flame.faces
    vi, ti, nf, first, sub = subdiv.fine_topology(assets)
    rs = fine_raster(assets, res)
    fF = sub["faces"].astype(np.int64)
    fpos = sub["S"] @ verts[vi].astype(np.float64)               # the rendered (fine) surface
    fnrm = subdiv.fine_normals(sub, fpos).astype(np.float64)
    tf = rs["face"].astype(np.int64)
    pf = rs["parent"].astype(np.int64)
    bc = rs["bary"].astype(np.float64)
    P = np.einsum("tk,tkc->tc", bc, fpos[fF[tf]])
    N = np.einsum("tk,tkc->tc", bc, fnrm[fF[tf]])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    T, nFf, nv = len(P), len(fF), len(views)
    tpf = np.maximum(np.bincount(tf, minlength=nFf), 1)
    # texel spacing on the surface (m), per fine face: for the texel-density report
    e1, e2 = fpos[fF[:, 1]] - fpos[fF[:, 0]], fpos[fF[:, 2]] - fpos[fF[:, 0]]
    a3 = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    uvp = sub["uv"].astype(np.float64)[fF] * res
    u1, u2 = uvp[:, 1] - uvp[:, 0], uvp[:, 2] - uvp[:, 0]
    auv = 0.5 * np.abs(u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0])
    texel_m = np.sqrt(a3 / np.maximum(auv, 1e-9))[tf]

    W_old = np.zeros((nv, T), np.float32)       # head-on-ness weight (old semantics, for the fill rules)
    VIS = np.zeros((nv, T), bool)
    Q = np.zeros((nFf, nv))                     # per face and photo: quality (GMI-like)
    Qpre = np.zeros((nFf, nv))                  # the same before the parsing rejection
    visf = np.zeros((nFf, nv))
    colf = np.zeros((nFf, nv, 3))               # mean colour of the face in each photo
    cosf = np.zeros((nFf, nv))
    pix_per_m = np.zeros((nv, T), np.float32)   # photo pixels per metre of surface at the texel
    proj = []
    warp_stats = {}
    parsing = USE_PARSING and face_parse.available()
    CLS = np.zeros((nv, T), np.uint8)           # parsed class of the photo pixel each texel lands on
    sem_drop = {}
    ear_t = _pinna_v(assets, verts, 0.005)[Fc[pf]].any(1)      # the pinna and the skin at its root
    ear_strict = _pinna_v(assets, verts)[Fc[pf]].all(1)        # the pinna itself
    from .flame import vertex_normals
    vn_c = vertex_normals(verts, Fc)
    pre = []                                    # per photo: camera, depth buffer, alignment field
    for v, img in zip(views, images):
        R, _ = cv2.Rodrigues(v.rvec)
        H, W = img.shape[:2]
        uvz_v, pcv = _project(fpos, R, v.tvec, v.K)
        fc = pcv[fF].mean(1)
        fn = np.cross(pcv[fF[:, 1]] - pcv[fF[:, 0]], pcv[fF[:, 2]] - pcv[fF[:, 0]])
        front = ((fn * fc).sum(1) < 0) & (pcv[fF, 2] > 0.05).all(1)
        order = np.flatnonzero(front)
        order = order[np.argsort(-fc[order, 2])]               # far -> near
        ids = face_id_buffer(uvz_v[:, :2], fF, W, H, order)
        ys, xs, f, b = pixel_bary(ids, uvz_v[:, :2], fF)
        depth = np.full((H, W), 10.0, np.float32)
        depth[ys, xs] = (b * pcv[fF[f], 2]).sum(1)
        dmin = cv2.erode(depth, np.ones((3, 3), np.uint8))
        fx, fy, wst = _landmark_warp(assets, verts, vn_c, v, R, dmin, W, H) if USE_WARP else (None, None, {})
        pre.append({"R": R, "depth": depth, "dmin": dmin, "ys": ys, "xs": xs, "f": f, "b": b, "fx": fx, "fy": fy, "wst": wst})
    photo_align = _photo_align(pre, views, images, fpos, fF, fnrm, log) if USE_PHOTO_ALIGN and len(views) > 1 else {}
    for i, (v, img) in enumerate(zip(views, images)):
        R, depth, dmin = pre[i]["R"], pre[i]["depth"], pre[i]["dmin"]
        H, W = img.shape[:2]
        # occluded side of an occlusion boundary: something much nearer within a few pixels (the nose tip
        # in front of the cheek / lip, the ear rim in front of the head). A pixel of misregistration would
        # paint the occluder's colour there. The occluding (near) side itself stays usable.
        k = 2 * EDGE_RADIUS + 1
        near_k = cv2.erode(depth, np.ones((k, k), np.uint8))
        uvz, pc = _project(P, R, v.tvec, v.K)
        fx, fy = pre[i]["fx"], pre[i]["fy"]
        warp_stats[v.name] = dict(pre[i]["wst"], photo_align=photo_align.get(v.name))
        if fx is not None:
            du, dv = _sample(fx, uvz[:, 0] - 0.5, uvz[:, 1] - 0.5), _sample(fy, uvz[:, 0] - 0.5, uvz[:, 1] - 0.5)
        else:
            du = dv = np.zeros(T)
        su, sv = uvz[:, 0] - du, uvz[:, 1] - dv             # where the photo actually shows the texel
        inside = (uvz[:, 0] >= 1) & (uvz[:, 0] < W - 1) & (uvz[:, 1] >= 1) & (uvz[:, 1] < H - 1)
        xi = np.clip(uvz[:, 0].astype(int), 0, W - 1)
        yi = np.clip(uvz[:, 1].astype(int), 0, H - 1)
        vis = inside & (uvz[:, 2] <= dmin[yi, xi] + VIS_TOL) & (uvz[:, 2] <= near_k[yi, xi] + EDGE_JUMP)
        # texels landing on the photo background (hair / ear silhouettes, wall behind the head)
        pm, ps = person_mask(img, verts, Fc, R, v.tvec, v.K, assets.masks["face"])
        px = np.clip((uvz[:, 0] * ps).astype(int), 0, pm.shape[1] - 1)
        py = np.clip((uvz[:, 1] * ps).astype(int), 0, pm.shape[0] - 1)
        vis &= pm[py, px] > 0
        d = -pc / np.linalg.norm(pc, axis=1, keepdims=True)
        cosv = ((N @ R.T) * d).sum(1)
        vis &= cosv > COS_MAX_ANGLE
        if parsing:
            lab_img, _ = face_parse.parse(img, np.asarray(v.pts, np.float64))
            pre[i]["lab"] = lab_img                           # eye texture: wet (eye) vs dry (lid skin) material
            cl = lab_img[np.clip(sv.astype(int), 0, H - 1), np.clip(su.astype(int), 0, W - 1)]
            CLS[i] = cl
            bad = np.isin(cl, face_parse.NEVER)
            bad |= np.isin(cl, face_parse.EARS) & ~ear_t                      # ear rim painted on the head
            bad |= ear_strict & np.isin(cl, face_parse.HAIR + face_parse.EYES + face_parse.LIPS)
            sem_drop[v.name] = int((vis & bad).sum())
            vis_pre = vis.copy()
            vis &= ~bad
            if dbg:
                dbg.img(f"tex_05_parsing_{v.name}", face_parse.overlay(img, lab_img))
        if not parsing:
            vis_pre = vis
        VIS[i] = vis
        W_old[i] = np.clip((cosv - 0.25) / 0.75, 0, 1) ** 2.5 * vis * v.weight
        ppm = v.K[0, 0] / np.maximum(uvz[:, 2], 1e-3)
        pix_per_m[i] = ppm * np.sqrt(np.clip(cosv, 0, 1))
        # quality: projected area (px^2 per m^2 of surface) x image gradient (sharpness) - GMI
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
        gm = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)) / 4
        g = _sample(gm, su - 0.5, sv - 0.5)
        # quality: head-on first (the fit is most accurate there and grazing views smear), then resolution,
        # sharpness (image gradient, as GMI) and how well this photo's landmarks agreed with the model here
        reg_mm = np.hypot(du, dv) * uvz[:, 2] / v.K[0, 0] * 1000
        cosn = np.clip((cosv - COS_MAX_ANGLE) / (1 - COS_MAX_ANGLE), 0, 1)
        q_all = cosn ** 2 * np.sqrt(ppm) * (g + 2.0) ** 0.25 / (1 + (reg_mm / 3.0) ** 2) * v.weight
        q = q_all * vis
        Q[:, i] = np.bincount(tf, q, nFf) / tpf
        Qpre[:, i] = np.bincount(tf, q_all * vis_pre, nFf) / tpf
        visf[:, i] = np.bincount(tf, vis, nFf) / tpf
        cosf[:, i] = np.bincount(tf, np.clip(cosv, 0, 1), nFf) / tpf
        c = _sample(img, su - 0.5, sv - 0.5)
        nvis = np.maximum(np.bincount(tf, vis, nFf), 1)
        for ch in range(3):
            colf[:, i, ch] = np.bincount(tf, c[:, ch] * vis, nFf) / nvis
        proj.append((None, c.astype(np.float32)))
        if dbg:
            dbg.uv(f"tex_10_visibility_{v.name}", rs, res, VIS[i].astype(np.float64) * (0.35 + 0.65 * W_old[i] / max(v.weight, 1e-6)))
            dbg.uv(f"tex_11_uvprojection_{v.name}", rs, res, np.where(vis[:, None], c, 30))
            ov = img.copy()
            ov[(depth - near_k > EDGE_JUMP) & (depth < 9)] = (0, 0, 255)
            dbg.img(f"tex_12_occlusion_edges_{v.name}", ov)
    # ---- exposure compensation (least squares over all overlapping photo pairs, front photo = 1)
    pairs = {}
    for i in range(nv):
        for j in range(i + 1, nv):
            both = (W_old[i] > 0.15) & (W_old[j] > 0.15)
            if both.sum() > 500:
                pairs[(i, j)] = (np.median(proj[i][1][both], 0), np.median(proj[j][1][both], 0), int(both.sum()))
    gains = _exposure_gains(pairs, ref=0)
    if len(gains) < nv:
        gains = np.vstack([gains, np.ones((nv - len(gains), 3))])
    colf *= gains[None]
    if log:
        log("exposure gains (B,G,R): " + ", ".join(f"{v.name} {np.round(gains[i], 3).tolist()}" for i, v in enumerate(views)))
    # ---- photometric outliers (a photo whose colour disagrees with the others on a face: occluded by
    # hair / a hand, a highlight, a misregistered edge): dropped when at least 3 photos see the face
    cand = (Q > 0) & (visf >= 0.75)
    ycc = np.stack([colf @ np.array([0.114, 0.587, 0.299]),
                    colf @ np.array([0.5, -0.331, -0.169]), colf @ np.array([-0.081, -0.419, 0.5])], -1)
    n_c = cand.sum(1)
    many = n_c >= 3
    med = np.zeros((nFf, 3))
    for k in range(3):
        x = np.where(cand, ycc[..., k], np.nan)
        med[many, k] = np.nanmedian(x[many], 1)
    dy = (ycc[..., 0] - med[:, None, 0]) / (0.2 * med[:, None, 0] + 8)
    dc = np.hypot(ycc[..., 1] - med[:, None, 1], ycc[..., 2] - med[:, None, 2]) / 14
    outlier = many[:, None] & cand & (np.hypot(dy, dc) > 1.6)
    if parsing:
        # hair vs skin per face and photo; a photo that disagrees with the quality-weighted vote of the others
        # sees this face shifted (hairline, sideburn, beard edge): not used there
        nvt = np.maximum(np.stack([np.bincount(tf, VIS[i], nFf) for i in range(nv)], 1), 1)
        hf = np.stack([np.bincount(tf, VIS[i] & np.isin(CLS[i], face_parse.HAIR), nFf) for i in range(nv)], 1) / nvt
        wq = np.where(cand, Q, 0)
        n_s = (wq > 0).sum(1)
        vote = (wq * hf).sum(1) / np.maximum(wq.sum(1), 1e-12)
        sem_out = (n_s[:, None] >= 2) & cand & (np.abs(vote - 0.5)[:, None] > 0.2) & ((hf > 0.5) != (vote > 0.5)[:, None])
        outlier |= sem_out
        # a face whose good photos were rejected by parsing is not handed to a much worse (grazing) photo:
        # that paints stretched streaks; it is left unseen and filled from its neighbours instead
        weak_sub = cand & (Q < SUBST_MIN_QUALITY * Qpre.max(1, keepdims=True))
        outlier |= weak_sub
        if log:
            log(f"parsing: texels on background / clothing / wrong ear side dropped per photo {sem_drop}; "
                f"hair/skin disagreements dropped: {int(sem_out.sum())} face/photo pairs")
    cand &= ~outlier
    if log:
        log(f"photometric outliers dropped: {int(outlier.sum())} face/photo pairs")
    # ---- view selection: data term (normalised quality) + Potts smoothness, ICM
    Qc = np.where(cand, Q, 0)
    qmax = Qc.max(1, keepdims=True)
    D = np.where(cand, 1 - Qc / np.maximum(qmax, 1e-12), np.inf)
    # partly visible faces only when no photo sees the face whole
    weak = (Q > 0) & ~outlier & ~cand & ~cand.any(1, keepdims=True)
    D = np.where(weak, 1.5 - Q / np.maximum(Q.max(1, keepdims=True), 1e-12), D)
    # eyes and mouth from one photo each (expression / gaze differ slightly between photos: a seam
    # through an eyelid or a lip would double its edge)
    m = assets.masks
    cen = fpos[fF].mean(1)
    from scipy.spatial import cKDTree
    regions = {}
    for key in ("left_eye_region", "right_eye_region"):
        dd, _ = cKDTree(verts[np.concatenate([m[key], m[key.replace("_region", "ball")]])]).query(cen, distance_upper_bound=0.010)
        regions[key] = np.isfinite(dd)
    dl, _ = cKDTree(verts[m["lips"]]).query(cen, distance_upper_bound=0.015)
    regions["mouth"] = np.isfinite(dl)
    # ears: small, deeply folded; a seam inside an ear (even feathered) mixes two photos -> soft / doubled rims
    for key in ("left_ear", "right_ear"):
        de, _ = cKDTree(verts[m.get(key.replace("ear", "pinna"), m[key])]).query(cen, distance_upper_bound=0.003)
        regions[key] = np.isfinite(de)
    region_view = {}
    for key, sel in regions.items():
        if not sel.any() or nv < 2:
            continue
        # the most frontal photo that sees the region well: the person looks into that camera, so the gaze
        # and the eyelids match a front view (an oblique photo's iris looks sideways on the 3D head)
        tot = Qc[sel].sum(0)
        if key.endswith("_ear"):
            vm = int(np.argmax(tot))                          # the photo that sees the ear best
        else:
            okv = [i for i in range(nv) if tot[i] >= 0.3 * tot.max()]
            vm = min(okv, key=lambda i: abs(views[i].yaw))
        force = sel & np.isfinite(D[:, vm]) & (Qc[:, vm] >= 0.15 * qmax[:, 0])
        D[force] = np.inf
        D[force, vm] = 0
        region_view[key] = views[vm].name
    if log and region_view:
        log("single-photo regions: " + ", ".join(f"{k}={n}" for k, n in region_view.items()))
    has = np.isfinite(D).any(1)
    lab = np.where(has, np.argmin(np.where(np.isfinite(D), D, 1e9), 1), -1)
    adj = _face_adjacency(sub)
    deg = np.bincount(adj[:, 0], minlength=nFf)
    rng = np.random.default_rng(0)
    lam = MRF_LAMBDA
    Dfin = np.where(np.isfinite(D), D, 1e9)
    for it in range(12):
        cnt = np.zeros((nFf, nv))
        lb = lab[adj[:, 1]]
        ok = lb >= 0
        np.add.at(cnt, (adj[ok, 0], lb[ok]), 1)
        cost = Dfin + lam * (deg[:, None] - cnt)
        new = np.where(has, np.argmin(cost, 1), -1)
        upd = rng.random(nFf) < 0.5
        changed = upd & (new != lab)
        lab = np.where(upd, new, lab)
        if changed.sum() == 0 and it > 2:
            break
    # ---- colours: each texel from its face's photo, exposure gain, seam levelling offset
    lt = lab[tf]
    good = lt >= 0
    li = np.where(good, lt, 0)
    good &= VIS[li, np.arange(T)]
    n_fallback = 0
    if TEXEL_FALLBACK:
        # view selection works per face: a face that is only partly seen (silhouette, hairline, ear root) or
        # whose photos disagree gets no photo at all, and the photographed area ends in a sawtooth of whole
        # triangles (the "triangular" forehead / ear artefacts). Texels of such faces that one photo still
        # sees well (visibility, depth, parsing and background checks per texel already passed) take that
        # photo; only texels no photo sees well are left to the fill.
        cos_min = ((TEXEL_FALLBACK_COS - 0.25) / 0.75) ** 2.5
        Wv = np.where(VIS, W_old / np.maximum(np.array([v.weight for v in views])[:, None], 1e-6), 0)
        bi = np.argmax(Wv, 0)
        bw = Wv[bi, np.arange(T)]
        add = ~good & (bw >= cos_min)
        lt = np.where(add, bi, lt)
        good |= add
        li = np.where(good, lt, 0)
        n_fallback = int(add.sum())
        if log:
            log(f"texel fallback: {n_fallback} texels of unselected faces taken from the photo that sees them")
    col = np.zeros((T, 3))
    for i in range(nv):
        s = lt == i
        col[s] = proj[i][1][s] * gains[i]
    if SEAM_MODE == "leveling":
        keys, g = _seam_leveling(sub, fpos, lab, views, images, gains, nv, log)
        fl = sub["flame"].astype(np.int64)
        wv = fl[fF[tf]]                                          # welded corners of each texel's face
        off = np.zeros((T, 3))
        lab_t = np.where(lt >= 0, lt, 0)
        for k in range(3):
            kk = wv[:, k] * nv + lab_t
            idx = np.clip(np.searchsorted(keys, kk), 0, len(keys) - 1)
            hit = (keys[idx] == kk) & (lt >= 0)
            off += np.where(hit[:, None], g[idx], 0) * bc[:, k:k + 1]
    else:
        # two-band seams: detail always from the face's own photo; only the low band (colour / light
        # over ~1 cm) changes from one photo's to the next's, over ~1.5 cm around a seam. Away from a seam
        # the texel is exactly its photo's colour (nothing averaged). The light falls differently in every
        # photo (the head turns relative to it), which one offset per vertex cannot fully cancel.
        lows, wl = _lowpass(P, [proj[i][1] * gains[i] for i in range(nv)], [W_old[i].astype(np.float64) for i in range(nv)])
        ind = [((lt == i) & good).astype(np.float64)[:, None] for i in range(nv)]
        M, _ = _lowpass(P, ind, [np.ones(T)] * nv, sigma=0.008)
        M = np.stack([m[:, 0] for m in M]) * (np.stack(wl) > 1e-6)
        M /= np.maximum(M.sum(0), 1e-9)
        # the fine detail crosses a seam over ~3 mm only (both photos must see the texel): a hard switch
        # between two photos that are a pixel or two apart tears eyelid / nose-bridge lines into steps
        M3, _ = _lowpass(P, ind, [np.ones(T)] * nv, cell=min(0.0015, SEAM_FINE_SIGMA_M * 0.6), sigma=SEAM_FINE_SIGMA_M)
        M3 = np.stack([m[:, 0] for m in M3]) * VIS
        M3 = np.where(M3 > 0.02, M3, 0)
        M3 /= np.maximum(M3.sum(0), 1e-9)
        new = np.zeros((T, 3))
        for i in range(nv):
            new += M3[i][:, None] * (proj[i][1] * gains[i] - lows[i]) + M[i][:, None] * lows[i]
        off = np.where(good[:, None], new - col, 0)
        del lows, M, M3, new
    if dbg:
        dbg.uv("tex_20_labels", rs, res, np.where(good[:, None], np.array(VIEW_COLOURS[:nv] + [(0, 0, 0)])[np.where(good, lt, nv)], 25))
        dbg.uv("tex_21_merged_no_leveling", rs, res, np.where(good[:, None], col, 30))
        acc, ws = np.zeros((T, 3)), np.zeros(T)
        for i in range(nv):
            acc += proj[i][1] * gains[i] * W_old[i][:, None]
            ws += W_old[i]
        dbg.uv("tex_22_uncontrolled_average_for_comparison", rs, res, np.where((ws > 0)[:, None], acc / np.maximum(ws, 1e-9)[:, None], 30))
    col = col + off
    if dbg:
        dbg.uv("tex_23_merged_seams_corrected", rs, res, np.where(good[:, None], col, 30))
    best = np.where(good, W_old[li, np.arange(T)], 0.0)
    share = {views[i].name: round(float((lt[good] == i).mean() * 100), 1) for i in range(nv)}
    if log:
        log("texels per photo (%): " + ", ".join(f"{k} {s}" for k, s in share.items()))
    # photo pixels per texel (linear): <1 means the photo, not the texture size, limits detail
    ppt = np.where(good, pix_per_m[li, np.arange(T)] * texel_m, 0)
    # confidence: 0 = not photographed (filled), up to 1 = seen head-on, sharply, without correction
    ang = np.clip((np.where(good, cosf[tf, li], 0) - COS_MAX_ANGLE) / (1 - COS_MAX_ANGLE), 0, 1)
    conf = good * (0.5 * np.sqrt(ang) + 0.5 * np.clip(ppt, 0, 1)) * (1 - 0.5 * np.clip(np.abs(off).max(1) / 60, 0, 1))
    F = Fc
    scalp, face, eyeL, eyeR = _zones(assets, verts, P, pf)
    eyes = eyeL | eyeR
    # no relighting / delighting: skin tone stays exactly as photographed (only exposure is matched
    # between the photos above); the viewer's lights add the 3D shading
    # The person's own hair, beard and skin tone are kept exactly as photographed; only texels that do
    # not belong to the head are dropped: clothing (collar / turtleneck) on the lower neck.
    if parsing:
        # the label of the pixel each texel took (its own photo): the person's real hair outline
        hair_cls = good & np.isin(CLS[np.where(lt >= 0, lt, 0), np.arange(T)], face_parse.HAIR)
    else:
        hair_cls = _hair_mask(col, good, P, scalp, face)
    # the crown is only seen edge-on (the real hair volume sits above the FLAME scalp): those texels
    # mix hairline skin and background -> treat as unseen, the hair fill continues there
    if parsing and HAIR_GRAZING_MIN < 0.06:
        # with parsing the background is already excluded: a parsed hair pixel is hair even seen steeply,
        # only the most edge-on ones (stretched strands) are left to the fill
        # FLAME's scalp zone starts below many people's real hairline: there the photo shows forehead skin,
        # seen steeply. Dropping it painted a flat hair patch over the forehead -> kept like hair.
        keep_cls = hair_cls | (good & SCALP_KEEP_SKIN)
        good &= ~(scalp & (best < 0.06) & ~(keep_cls & (best >= HAIR_GRAZING_MIN)))
    else:
        good &= ~(scalp & (best < 0.06))          # classification only (hair colour for the back)
    ear = np.flatnonzero(_pinna_v(assets, verts))
    chin_y = verts[assets.masks["face"], 1].min()
    lower_neck = ~face & ~eyes & (P[:, 1] < chin_y - 0.03)      # well below the jaw / beard line
    Y = col @ _LUM
    sk = good & face
    drop = np.zeros(len(col), bool)
    if sk.sum() > 1000:
        drop = good & lower_neck & (Y < 0.45 * np.median(Y[sk]))   # black collar, not beard
    # underside of the lips / mouth corners: barely seen, smeared texels -> fill from the lip front
    lv = np.zeros(len(verts), bool)
    lv[assets.masks["lips"]] = True
    good = good & ~drop              # eyes: the person's real eyes from the photos
    # unseen scalp (top / back of the head) continues the photographed hair, other areas the skin:
    # two fills from separate sources, blended by height (no hard line between hair and skin)
    lum = col @ _LUM
    skin_c = np.median(col[good & face & (lum > np.percentile(lum[good & face], 50))], 0) if (good & face).sum() > 1000 else np.median(col[good], 0)
    # wall behind the hair / ear edges (white, colourless, brighter than the skin) -> unseen
    sat = col.max(1) - col.min(1)
    wall = good & ~face & ~eyes & (lum > 1.1 * (skin_c @ _LUM)) & (sat < 30)
    good &= ~wall
    if log:
        log(f"background (wall) texels dropped: {wall.sum()}")
    # unseen scalp is filled only from clearly dark hair texels (the hair class also holds mixed skin /
    # background texels at the hairline; those are kept as photographed but not spread)
    hs = good & hair_cls & (lum < 0.55 * (skin_c @ _LUM))
    # behind the ears the hair ends at the nape hairline, taken at earlobe height (below it, hair and a dark
    # collar look the same in the photos); dark texels well below it are the collar standing up behind the
    # neck (jacket, turtleneck) -> not hair: dropped and never used as a hair source
    eye_y = verts[np.concatenate([assets.masks["left_eyeball"], assets.masks["right_eyeball"]]), 1].mean()
    ear_v = verts[ear]
    ez = ear_v[:, 2].mean()
    hy = None
    if hs.sum() > 1000:
        hy = np.percentile(ear_v[:, 1], 2) + 0.005
        collar = good & ~face & (P[:, 2] < ez) & (P[:, 1] < hy - 0.02) & (lum < 0.55 * (skin_c @ _LUM))
        good &= ~collar
        hs &= ~collar
        if log:
            log(f"hairline at the back: {(hy - eye_y) * 1000:.0f} mm from eye level; collar texels dropped: {collar.sum()}")
    if GOOD_OPEN_PX > 0:
        # small photographed specks and sawtooth tips outside the face (hair fragments under the ear, single
        # triangles of a grazing photo) read as dirt on the fill: a morphological opening of the photographed
        # area in UV removes what is narrower than ~2 x GOOD_OPEN_PX. Texels outside the UV islands count as
        # photographed, so island borders (seams) are not eroded.
        r = max(1, int(round(GOOD_OPEN_PX * res / 2048)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        M = np.ones((res, res), np.uint8)
        M[rs["ys"], rs["xs"]] = good
        Mo = cv2.dilate(cv2.erode(M, k), k)
        cut = good & ~face & ~eyes & ~ear_strict & (Mo[rs["ys"], rs["xs"]] == 0)
        good &= ~cut
        hs &= ~cut
        if log:
            log(f"photographed specks outside the face turned into fill: {cut.sum()}")
    col_h = None
    if log:
        log(f"dark hair texels used for the scalp fill: {hs.sum()}")
    if hs.sum() > 1000:
        hair_c = np.median(col[hs], 0)
        eye_y0 = verts[np.concatenate([assets.masks["left_eyeball"], assets.masks["right_eyeball"]]), 1].mean()
        # the back of the head is in no photo: filled from the left side's hair on the left, the right
        # side's on the right, cross-faded over 6 cm (one source switching sides leaves a seam)
        reg = (P[:, 1] > eye_y0 - 0.06) & ~face
        cxm = verts[:, 0].mean()
        # fill sources: dense hair only - seen well and at least 1 cm from photographed skin. The hairline
        # texels (thin hair over skin, brownish) copied into the unseen front scalp made a flat brown patch.
        dense = hs & (best >= 0.15)
        sk_i = np.flatnonzero(good & ~hair_cls)
        if len(sk_i) > 1000:
            dsk, _ = cKDTree(P[sk_i[::4]]).query(P[dense], distance_upper_bound=0.01, workers=-1)
            dense[np.flatnonzero(dense)[np.isfinite(dsk)]] = False
        if dense.sum() < 0.2 * hs.sum():
            dense = hs
        if log:
            log(f"dense hair texels used as fill source: {dense.sum()} of {hs.sum()}")
        hair_c = np.median(col[dense], 0)
        # hair seen edge-on (stretched strands) fades into the fill instead of ending in a hard edge
        steep = good & scalp & hair_cls & reg & (best < HAIR_BLEND_BEST)
        fills = []
        for side in (P[:, 0] < cxm, P[:, 0] >= cxm):
            src = dense & side
            fills.append(_fill_3d(assets, verts, P, pf, col, good & ~steep, src=src if src.sum() > 1000 else dense,
                                  prior_map=np.tile(hair_c, (len(col), 1)), grain=True, only=reg))
        u = np.clip((P[:, 0] - cxm + 0.03) / 0.06, 0, 1)
        u = (u * u * (3 - 2 * u))[:, None]
        col_h = fills[0] * (1 - u) + fills[1] * u
        wb = np.clip((best[steep] - HAIR_GRAZING_MIN) / (HAIR_BLEND_BEST - HAIR_GRAZING_MIN), 0, 1)
        wb = (wb * wb * (3 - 2 * wb))[:, None]
        col[steep] = col[steep] * wb + col_h[steep] * (1 - wb)
        # tone match at the rim: near photographed hair the fill takes that hair's local (2.5 cm) mean
        # colour, fading out over 2.5 cm, so the fill does not stand out as a flat patch of another tone
        U = np.flatnonzero(~good & reg)
        B = np.flatnonzero(good & hair_cls & ~face)
        if len(U) > 100 and len(B) > 1000:
            Bs, Us = B[::3], U[::3]
            dB, nB = cKDTree(P[Bs]).query(P[U], k=24, distance_upper_bound=0.025, workers=-1)
            okB = np.isfinite(dB)
            nb = okB.sum(1)
            lp_photo = (col[Bs[np.minimum(nB, len(Bs) - 1)]] * okB[..., None]).sum(1) / np.maximum(nb, 1)[:, None]
            _, nU = cKDTree(P[Us]).query(P[U], k=24, workers=-1)
            lp_fill = col_h[Us[nU]].mean(1)
            f = np.clip(1 - np.where(okB[:, 0], dB[:, 0], 1.0) / 0.025, 0, 1)
            f = (f * f * (3 - 2 * f) * np.minimum(nb / 8, 1))[:, None]
            col_h[U] = np.clip(col_h[U] + f * (lp_photo - lp_fill), 0, 255)
        if log:
            log(f"steep hair texels blended into the fill: {steep.sum()}")
    t = np.clip((P[:, 1] - (eye_y - 0.035)) / 0.045, 0, 1)
    if col_h is not None and hy is not None:
        # behind the ears the hair ends at that hairline (not a 4.5 cm fade), edge 1.5 cm soft
        tb = np.clip((P[:, 1] - (hy - 0.0075)) / 0.015, 0, 1)
        k = np.clip((ez - 0.01 - P[:, 2]) / 0.03, 0, 1)        # 0 at the ears -> 1 at the back
        t = t * (1 - k) + tb * k
    hw = (t * t * (3 - 2 * t)) * ~face if col_h is not None else np.zeros(len(col))
    # each fill only where it contributes (the hair fill above the ears, the skin fill below)
    col_s = _fill_3d(assets, verts, P, pf, col, good, src=~hair_cls, prior_map=np.tile(skin_c, (len(col), 1)), only=hw < 1)
    if dbg:
        dbg.uv("tex_24_fill_hair_weight", rs, res, np.where(good, -1.0, hw).clip(0, 1) * 0.8 + 0.2 * good)
        dbg.uv("tex_25_hair_class_and_sources", rs, res, np.where(hs[:, None], (60, 220, 60), np.where(hair_cls[:, None], (0, 120, 255), np.where(good[:, None], col * 0.5, 20))))
    fill = col_h * hw[:, None] + col_s * (1 - hw[:, None]) if col_h is not None else col_s
    col = np.where(good[:, None], col, fill)
    if FEATHER_M > 0 and (~good).any():
        # photo -> fill: a soft edge over FEATHER_M instead of a hard texel switch (outside the face; inside
        # it the unseen holes are tiny and filled from their own rim already)
        un = np.flatnonzero(~good)
        tu = cKDTree(P[un[::2]])
        gi = np.flatnonzero(good & ~face & ~eyes & ~ear_t)      # ears keep their rims (feathering softened them)
        dg, ng = tu.query(P[gi], k=6, distance_upper_bound=FEATHER_M, workers=-1)
        near = np.isfinite(dg[:, 0])
        if near.any():
            gi, dg, ng = gi[near], dg[near], ng[near]
            okn = np.isfinite(dg)
            fc = (fill[un[::2][np.minimum(ng, len(un[::2]) - 1)]] * okn[..., None]).sum(1) / okn.sum(1, keepdims=True)
            tt = np.clip(dg[:, 0] / FEATHER_M, 0, 1)
            keep = 0.5 + 0.5 * (tt * tt * (3 - 2 * tt))           # 50 % at the edge -> 100 % at FEATHER_M
            col[gi] = col[gi] * keep[:, None] + fc * (1 - keep[:, None])
    # hidden parts of the ears (back of the rim, the crease behind it): coloured from the ear's own
    # photographed skin, not from the face (a flat tan line otherwise)
    from scipy.spatial import cKDTree
    ev = np.zeros(len(verts), bool)
    ev[ear] = True
    ear_tex = ev[F[pf]].any(1)
    src_e = np.flatnonzero(good & ear_tex & (best >= 0.15))
    hid_e = np.flatnonzero(~good & ear_tex)
    if len(src_e) > 500 and len(hid_e):
        d, nn = cKDTree(P[src_e]).query(P[hid_e], k=8, distance_upper_bound=0.015)
        ok = np.isfinite(d)
        w = np.where(ok, 1.0 / (np.where(ok, d, 1.0) + 1e-3), 0.0)
        has = w.sum(1) > 0
        ce = (col[src_e[np.minimum(nn, len(src_e) - 1)]] * w[..., None]).sum(1) / np.maximum(w.sum(1), 1e-9)[:, None]
        if EAR_HIDDEN_BLEND_M > 0:
            # the nearest photographed texels are the rim seen edge-on (dark, red, translucent): they were
            # copied over the whole back of the ear as a flat red patch. Only right at the rim they are used;
            # further in, the ear's own typical skin tone (median of its well-seen texels, per side)
            side = P[:, 0] < verts[:, 0].mean()
            med = np.zeros((len(hid_e), 3))
            for sd in (side, ~side):
                well = good & ear_tex & sd & (best >= 0.4)
                if well.sum() < 300:
                    well = good & ear_tex & sd & (best >= 0.15)
                if well.sum() >= 50:
                    lw = col[well] @ _LUM
                    sel = (lw > np.percentile(lw, 20)) & (lw < np.percentile(lw, 90))
                    med[sd[hid_e]] = np.median(col[well][sel], 0)
                else:
                    med[sd[hid_e]] = ce[sd[hid_e]]
            tt = np.clip(np.where(ok[:, 0], d[:, 0], 1.0) / EAR_HIDDEN_BLEND_M, 0, 1)
            wn = (1 - tt * tt * (3 - 2 * tt))[:, None]
            ce = ce * wn + med * (1 - wn)
        col[hid_e[has]] = ce[has]
        if log:
            log(f"hidden ear texels coloured from the photographed ear: {has.sum()}")
    hair = drop
    conf = conf * good
    tex = np.zeros((res, res, 3), np.float32)
    known = np.zeros((res, res), np.uint8)
    tex[rs["ys"], rs["xs"]] = col
    known[rs["ys"], rs["xs"]] = 1
    if GUTTER_PX > 0:
        tex, known = edge_dilate(tex, known, GUTTER_PX * res // 2048)
    tex = push_pull_fill(tex, known)                       # gutter outside the UV islands (mip bleeding)
    tex = np.clip(tex, 0, 255).astype(np.uint8)
    cmap = np.zeros((res, res), np.uint8)
    cmap[rs["ys"], rs["xs"]] = np.clip(conf * 255, 0, 255).astype(np.uint8)
    # roughness (glTF: green channel) per region, smooth; no invented micro-detail
    rough = np.full(T, 0.55)
    rough[_mask_t(assets, pf, "forehead") | _mask_t(assets, pf, "nose")] = 0.45     # T-zone: oilier
    rough[_mask_t(assets, pf, "lips")] = 0.40
    rough[_mask_t(assets, pf, "left_eyeball") | _mask_t(assets, pf, "right_eyeball")] = 0.08   # wet
    rough[hair_cls | ((scalp & ~good) if col_h is not None else np.zeros(T, bool))] = 0.75
    # smoothed only within the islands (normalised blur) and extended by edge texels: a plain blur mixed the
    # small eyeball islands with the surrounding gutter (wet eyes became as rough as skin)
    rmap = np.zeros((res, res), np.float32)
    kn = np.zeros((res, res), np.float32)
    rmap[rs["ys"], rs["xs"]] = rough
    kn[rs["ys"], rs["xs"]] = 1
    rmap = cv2.resize(rmap, (1024, 1024), interpolation=cv2.INTER_AREA)
    kn = cv2.resize(kn, (1024, 1024), interpolation=cv2.INTER_AREA)
    rmap = cv2.GaussianBlur(rmap, (0, 0), 2) / np.maximum(cv2.GaussianBlur(kn, (0, 0), 2), 1e-6)
    rmap, _ = edge_dilate(np.where(kn > 0.5, rmap, 0).astype(np.float32), (kn > 0.5).astype(np.uint8), 12)
    rmap = np.where(rmap > 0, rmap, 0.55).astype(np.float32)
    regions_ppt = {}
    for key in ("face", "nose", "lips", "left_eye_region", "forehead", "left_pinna", "scalp"):
        s = _mask_t(assets, pf, key) & good
        if s.sum() > 100:
            regions_ppt[key] = round(float(np.median(ppt[s])), 2)
    info_boundary = _boundary_stats(assets, verts, P, pf, col, good, face, scalp)
    if log:
        log(f"photo/fill boundary: {info_boundary}")
    info = {"boundary": info_boundary, "texel_fallback": n_fallback,
            "confidence": cmap, "roughness": rmap, "share": share, "gains": gains.round(3).tolist(),
            "photo_px_per_texel": regions_ppt, "coverage": round(float(good.mean() * 100), 1),
            "single_photo_regions": region_view, "res": res, "alignment_px": warp_stats}
    if log:
        log(f"texture {res}px: coverage {good.mean() * 100:.1f}% of texels photographed, clothing dropped "
            f"{hair.mean() * 100:.1f}%; photo pixels per texel (median) " + str(regions_ppt))
    if EYE_TEX_RES > 0:
        info["eye_tex"], info["eye_uv"], info["eye_verts"], info["eye_stats"], info["eye_mat"] = eye_texture(
            assets, views, images, pre, fpos, sub, vi, region_view, gains, log=log, main_tex=tex)
        if dbg:
            dbg.img("tex_31_eyes", info["eye_tex"], None)
    if dbg:
        dbg.uv("tex_30_confidence", rs, res, conf)
        dbg.put("texture", {k: v for k, v in info.items() if k not in ("confidence", "roughness", "eye_tex", "eye_uv", "eye_verts", "eye_mat")})
    return tex, info  # BGR


def _boundary_stats(assets, verts, P, pf, col, good, face, scalp, r=0.003):
    """How visible the photographed/filled boundary is, per zone: its length (texels on it, fewer = smoother
    outline, no triangle teeth) and the colour step across it (mean colour within 3 mm on the photo side vs
    the fill side, BGR units)."""
    from scipy.spatial import cKDTree
    un, gd = np.flatnonzero(~good), np.flatnonzero(good)
    if len(un) < 100 or len(gd) < 100:
        return {}
    tu, tg = cKDTree(P[un]), cKDTree(P[gd])
    dgu, _ = tu.query(P[gd], k=1, distance_upper_bound=0.0015, workers=-1)
    edge = gd[np.isfinite(dgu)]                                   # photo texels on the boundary
    chin_y = verts[assets.masks["face"], 1].min()
    ear = _pinna_v(assets, verts, 0.01)[assets.flame.faces[pf]].any(1)
    zones = {"hair": scalp & ~ear, "ears": ear, "neck": ~face & ~scalp & ~ear & (P[:, 1] < chin_y), "face": face}
    out = {}
    for k, z in zones.items():
        e = edge[z[edge]]
        if len(e) < 50:
            out[k] = {"edge_texels": int(len(e))}
            continue
        e = e[:: max(1, len(e) // 3000)]
        ig = tg.query_ball_point(P[e], r, workers=-1)
        iu = tu.query_ball_point(P[e], r, workers=-1)
        step = [np.linalg.norm(col[gd[a]].mean(0) - col[un[b]].mean(0)) for a, b in zip(ig, iu) if len(a) and len(b)]
        out[k] = {"edge_texels": int(z[edge].sum()), "step": round(float(np.median(step)), 1) if step else None}
    return out


def _mask_t(assets, pf, key):
    """Texels whose coarse face lies fully inside a FLAME region mask."""
    v = np.zeros(assets.flame.n_verts, bool)
    v[assets.masks[key]] = True
    return v[assets.flame.faces[pf]].all(1)
