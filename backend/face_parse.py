"""Face parsing (BiSeNet, CelebAMask-HQ classes) on CPU: which photo pixel is skin, hair, ear, eye, lip,
neck, cloth or background. Used by the texture builder so that a texel only takes photo pixels of the class
it should show (no hair or background on the forehead, no cheek colour on the ear).

Weights: models/face_parsing_bisenet_79999.pth from github.com/zllrunning/face-parsing.PyTorch (code MIT;
the network was trained on CelebAMask-HQ, whose images are for non-commercial research)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "face_parsing_bisenet_79999.pth"
CLASSES = ["background", "skin", "l_brow", "r_brow", "l_eye", "r_eye", "eye_g", "l_ear", "r_ear", "ear_r",
           "nose", "mouth", "u_lip", "l_lip", "neck", "neck_l", "cloth", "hair", "hat"]
C = {n: i for i, n in enumerate(CLASSES)}
# groups the texture builder asks for
SKIN = [C["skin"], C["nose"], C["l_brow"], C["r_brow"]]
EYES = [C["l_eye"], C["r_eye"], C["eye_g"]]
LIPS = [C["u_lip"], C["l_lip"], C["mouth"]]
EARS = [C["l_ear"], C["r_ear"], C["ear_r"]]
NECK = [C["neck"], C["neck_l"]]
HAIR = [C["hair"], C["hat"]]
NEVER = [C["background"], C["cloth"]]
GROUPS = {"skin": SKIN, "eyes": EYES, "lips": LIPS, "ears": EARS, "neck": NECK, "hair": HAIR, "never": NEVER}
PALETTE = np.array([[0, 0, 0], [180, 200, 255], [40, 90, 160], [40, 90, 160], [255, 255, 0], [255, 255, 0],
                    [255, 255, 255], [0, 200, 0], [0, 140, 0], [0, 255, 120], [120, 160, 255], [60, 60, 220],
                    [0, 0, 255], [0, 0, 160], [200, 120, 200], [200, 60, 200], [90, 90, 90], [30, 60, 140],
                    [0, 200, 200]], np.uint8)                                                            # BGR


@lru_cache(maxsize=1)
def _net():
    import torch
    from .parsing.bisenet import BiSeNet
    n = BiSeNet(n_classes=19)
    n.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return n.eval()


def available() -> bool:
    return WEIGHTS.exists()


def parse(bgr: np.ndarray, pts: np.ndarray, size: int = 512, scale: float = 2.1):
    """Label map (H, W) uint8 of the photo and the per-pixel confidence (max softmax, float16).
    The network sees a square crop around the face landmarks (`scale` x the landmark box, so hair, ears and
    neck are inside), like the CelebAMask-HQ training images."""
    import torch
    H, W = bgr.shape[:2]
    lo, hi = pts.min(0), pts.max(0)
    cx, cy = (lo + hi) / 2
    side = int(scale * max(hi - lo))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2 - 0.08 * side))      # a bit more hair than chin
    pad = cv2.copyMakeBorder(bgr, side, side, side, side, cv2.BORDER_REFLECT)
    crop = pad[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side]
    x = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    t = torch.from_numpy(x.transpose(2, 0, 1).copy()).float()[None]
    with torch.no_grad():
        logits = _net()(t)[0]
        logits = torch.nn.functional.interpolate(logits, size=(side, side), mode="bilinear", align_corners=False)
        p = logits.softmax(1)[0]
        conf, lab = p.max(0)
    lab_full = np.zeros((H, W), np.uint8)
    conf_full = np.zeros((H, W), np.float16)
    ys0, xs0 = max(y0, 0), max(x0, 0)
    ys1, xs1 = min(y0 + side, H), min(x0 + side, W)
    if ys1 > ys0 and xs1 > xs0:
        lab_full[ys0:ys1, xs0:xs1] = lab.numpy()[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]
        conf_full[ys0:ys1, xs0:xs1] = conf.numpy()[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]
    return lab_full, conf_full


def overlay(bgr, lab, alpha=0.5):
    return (bgr * (1 - alpha) + PALETTE[lab] * alpha).astype(np.uint8)
