"""Photo checks with plain-language (Turkish) messages."""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 1600          # landmarks and the shape fit (fixed: the same photos always give the same head)
TEX_MAX_SIDE = 2048      # texture sampling: the photo's own full resolution, up to this


def load_image(data: bytes, max_side: int = MAX_SIDE):
    """Decode, apply EXIF orientation, downscale. Returns (bgr, focal_px or None)."""
    im = Image.open(io.BytesIO(data))
    f35 = None
    try:
        ex = im.getexif()
        sub = ex.get_ifd(0x8769) if hasattr(ex, "get_ifd") else {}
        f35 = sub.get(0xA405) or ex.get(0xA405)
    except Exception:
        pass
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    s = min(1.0, max_side / max(w, h))
    if s < 1:
        im = im.resize((int(w * s), int(h * s)), Image.LANCZOS)
    bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    focal = None
    if f35:
        try:
            f35 = float(f35)
            if 10 < f35 < 200:
                H, W = bgr.shape[:2]
                focal = f35 / 43.27 * np.hypot(W, H)
        except Exception:
            focal = None
    return bgr, focal


def intrinsics(bgr, focal=None):
    H, W = bgr.shape[:2]
    f = focal if focal else 0.72 * max(W, H)     # typical phone main/selfie camera (~26 mm eq.)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float64)


def check_photo(bgr, det, slot: str, yaw: float | None):
    """Returns (errors, warnings) lists of human-readable messages."""
    errors, warns = [], []
    if not det.ok:
        if slot in ("right45", "left45"):
            errors.append("Yüz bulunamadı. Baş fazla dönmüş olabilir (tam profil): çapraz fotoğrafta başınızı yalnızca "
                          "yaklaşık 45° çevirin; iki göz de görünmeli. Yüz kadrajın büyük bölümünü kaplasın.")
        elif slot in ("right90", "left90"):
            warns.append("Profil fotoğrafında yüz bulunamadı; bu fotoğraf kullanılmayacak. Başınızı biraz daha az çevirip "
                         "(yaklaşık 75°, karşı gözün kirpikleri burnun arkasından hafifçe görünsün) tekrar çekin.")
        else:
            errors.append("Yüz bulunamadı. Yüzünüz kadrajın ortasında, net ve tam görünecek şekilde tekrar çekin.")
        return errors, warns
    H, W = bgr.shape[:2]
    pts = det.pts
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    fw = (x1 - x0) / W
    if fw < 0.22:
        warns.append("Yüz kadrajda küçük kalmış. Kameraya biraz yaklaşın; yüz kadrajın büyük bölümünü kaplasın.")
    xi0, yi0 = max(int(x0), 0), max(int(y0), 0)
    xi1, yi1 = min(int(x1), W), min(int(y1), H)
    crop = bgr[yi0:yi1, xi0:xi1]
    if crop.size == 0:
        errors.append("Yüz kadrajın dışında kalıyor. Yüzün tamamı görünecek şekilde tekrar çekin.")
        return errors, warns
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (256, int(256 * g.shape[0] / max(g.shape[1], 1))))
    sharp = cv2.Laplacian(g, cv2.CV_64F).var()
    if sharp < 25:
        errors.append("Fotoğraf çok bulanık. Telefonu sabit tutup netleştikten sonra tekrar çekin.")
    elif sharp < 60:
        warns.append("Fotoğraf biraz bulanık; daha net bir fotoğraf sonucu iyileştirir.")
    m = g.mean()
    if m < 55:
        warns.append("Fotoğraf karanlık. Daha aydınlık bir ortamda çekin.")
    elif m > 215:
        warns.append("Fotoğraf çok parlak (aşırı ışık). Doğrudan ışıktan uzak durun.")
    if slot == "front":
        lh, rh = g[:, : g.shape[1] // 2].mean(), g[:, g.shape[1] // 2:].mean()
        if max(lh, rh) / max(min(lh, rh), 1) > 1.6:
            warns.append("Yüzün bir tarafı diğerinden çok daha karanlık. Işığın yüze eşit gelmesine dikkat edin.")
    b = det.blend
    if b.get("jawOpen", 0) > 0.35 or max(b.get("mouthSmileLeft", 0), b.get("mouthSmileRight", 0)) > 0.5:
        warns.append("Yüz ifadesi nötr değil (gülümseme ya da açık ağız). Ağız kapalı, nötr ifade önerilir.")
    if yaw is not None:
        ay = abs(yaw)
        if slot == "front" and ay > 15:
            warns.append(f"Ön fotoğrafta baş yaklaşık {ay:.0f}° yana dönük. Doğrudan kameraya bakın.")
        if slot in ("right45", "left45"):
            if ay < 20:
                errors.append("Bu fotoğrafta baş yeterince yana dönük değil. Başınızı yaklaşık 45° çevirin.")
            elif ay > 70:
                warns.append("Baş 45°'den fazla dönmüş görünüyor; yaklaşık 45° idealdir.")
        if slot in ("right90", "left90") and ay < 55:
            warns.append("Profil fotoğrafında baş tam yana dönük değil (yaklaşık 90° olmalı).")
    return errors, warns
