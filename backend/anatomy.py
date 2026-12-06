"""Anatomical nose points on the fitted head (canonical frame: x = subject's left, y = up, z = forward).

Each point is returned as a FLAME vertex index so it follows any later deformation.
"""
from __future__ import annotations

import numpy as np


def mp_point(assets, verts, lmk: int) -> np.ndarray:
    tri = assets.flame.faces[assets.mp_face_idx[lmk]]
    return assets.mp_bary[lmk] @ verts[tri]


def nearest(cands, verts, p):
    return int(cands[np.argmin(np.linalg.norm(verts[cands] - p, axis=1))])


def find_points(assets, verts) -> dict:
    nose = assets.masks["nose"]
    face = assets.masks.get("face", np.arange(len(verts)))
    eyes = np.concatenate([assets.masks.get("left_eyeball", []), assets.masks.get("right_eyeball", [])]).astype(int)
    surf = np.setdiff1d(np.unique(np.r_[face, nose]), eyes)
    v = verts
    mid = surf[np.abs(v[surf, 0]) < 0.0025]
    mid_nose = np.intersect1d(mid, nose)
    if len(mid_nose) < 5:
        mid_nose = mid[np.argsort(-v[mid, 2])[:40]]
    prn = int(mid_nose[np.argmax(v[mid_nose, 2])])            # pronasale (tip)
    p168 = mp_point(assets, v, 168)
    band = mid[(v[mid, 1] > p168[1] - 0.012) & (v[mid, 1] < p168[1] + 0.012) & (v[mid, 1] > v[prn, 1] + 0.015)]
    n_ = int(band[np.argmin(v[band, 2])]) if len(band) else nearest(mid, v, p168)       # nasion
    gb = mid[(v[mid, 1] > v[n_, 1] + 0.006) & (v[mid, 1] < v[n_, 1] + 0.028)]
    gl = int(gb[np.argmax(v[gb, 2])]) if len(gb) else nearest(mid, v, mp_point(assets, v, 9))  # glabella
    sn = nearest(mid[v[mid, 1] < v[prn, 1]], v, mp_point(assets, v, 2))                        # subnasale
    ls = nearest(mid[v[mid, 1] < v[sn, 1]], v, mp_point(assets, v, 0))                          # labrale sup.
    # dorsal profile between nasion and tip
    dors = mid[(v[mid, 1] < v[n_, 1]) & (v[mid, 1] > v[prn, 1]) & (v[mid, 2] > v[n_, 2] - 0.002)]
    A, B = v[n_, 1:], v[prn, 1:]
    dvec = (B - A) / np.linalg.norm(B - A)
    nrm = np.array([-dvec[1], dvec[0]])
    if nrm[1] < 0:
        nrm = -nrm                                            # points forward (+z)
    if len(dors):
        rel = v[dors][:, 1:] - A
        s = rel @ dvec / np.linalg.norm(B - A)
        h = rel @ nrm
        ok = (s > 0.38) & (s < 0.62)
        rh = int(dors[ok][np.argmax(h[ok])]) if ok.any() else nearest(dors, v, v[n_] * 0.55 + v[prn] * 0.45)
    else:
        rh = nearest(mid, v, v[n_] * 0.55 + v[prn] * 0.45)
    # supratip: dorsal point ~7 mm from the tip towards the nasion
    st_target = v[prn] + (v[n_] - v[prn]) / np.linalg.norm(v[n_] - v[prn]) * 0.008
    st = nearest(dors if len(dors) else mid, v, st_target)
    # columella: midline point under the tip, halfway to subnasale
    colc = mid[(v[mid, 1] < v[prn, 1]) & (v[mid, 1] > v[sn, 1]) & (v[mid, 2] > v[sn, 2])]
    cm = nearest(colc if len(colc) else mid, v, 0.5 * (v[prn] + v[sn]) + np.array([0, 0, 0.002]))
    # alar base (alar-facial junction): most lateral nose-region vertices near subnasale height
    yb = v[sn, 1]
    nb = nose[(v[nose, 1] > yb - 0.002) & (v[nose, 1] < yb + 0.010)]
    alL = int(nb[np.argmax(v[nb, 0])])
    alR = int(nb[np.argmin(v[nb, 0])])
    # tip-defining points (domes)
    tl = nose[(np.abs(v[nose, 1] - v[prn, 1]) < 0.004) & (v[nose, 2] > v[prn, 2] - 0.006)]
    tdL = int(tl[np.argmax(v[tl, 0])]) if len(tl) else prn
    tdR = int(tl[np.argmin(v[tl, 0])]) if len(tl) else prn
    # dorsal width at the hump level
    dl = nose[(np.abs(v[nose, 1] - v[rh, 1]) < 0.003) & (v[nose, 2] > v[rh, 2] - 0.005)]
    dwL = int(dl[np.argmax(v[dl, 0])]) if len(dl) else rh
    dwR = int(dl[np.argmin(v[dl, 0])]) if len(dl) else rh
    # alar lobule most lateral (alare) - for flare
    ab = nose[(v[nose, 1] > yb) & (v[nose, 1] < v[prn, 1]) & (v[nose, 2] > v[sn, 2] - 0.012)]
    aL = int(ab[np.argmax(v[ab, 0])]) if len(ab) else alL
    aR = int(ab[np.argmin(v[ab, 0])]) if len(ab) else alR
    return {"glabella": gl, "nasion": n_, "rhinion": rh, "supratip": st, "pronasale": prn,
            "columella": cm, "subnasale": sn, "labraleSup": ls, "alarBaseL": alL, "alarBaseR": alR,
            "tipL": tdL, "tipR": tdR, "dorsumL": dwL, "dorsumR": dwR, "alareL": aL, "alareR": aR}
