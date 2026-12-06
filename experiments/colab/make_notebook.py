"""Builds alt_models_colab.ipynb (VGGTFace + UVFaceFusion on the same photos, Colab GPU).

The notebook contains NO photos. The person running it uploads them at run time, it uploads nothing
else anywhere, deletes the photos at the end and downloads only meshes / masks / numbers.
python experiments/colab/make_notebook.py  ->  experiments/colab/alt_models_colab.ipynb
"""
import json
from pathlib import Path

CELLS = []
COMPAT = Path(__file__).with_name("colab_compat.py").read_text(encoding="utf-8")


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# nosesim — VGGTFace & UVFaceFusion denemesi (Colab GPU)

Aynı 5 fotoğrafı iki alternatif sistemle işler ve sonuçları `nosesim` ile **yerelde** karşılaştırmak için indirir:

| Sistem | Kod lisansı | Kullandığı ağırlıklar (lisans) | Çıktı |
|---|---|---|---|
| [VGGTFace](https://github.com/grignarder/vggtface) (AAAI'26) | MIT | VGGT-1B (CC-BY-NC-4.0 + Meta VGGT License), Pixel3DMM UV (CC-BY-NC-4.0), facer/FaRL | FLAME UV'li yüz mesh'i (yalnızca yüz bölgesi) |
| [UVFaceFusion](https://github.com/grignarder/UVFaceFusion) (SIGGRAPH Asia'26) | GPL-3.0 | aynıları + fusion_net.pth | FLAME UV'li yüz mesh'i |

**Gizlilik:** Bu notebook fotoğraf içermez. Fotoğrafları çalıştırırken sen yüklersin, yani fotoğraflar
Google Colab sunucularına gider. Notebook başka hiçbir yere bir şey göndermez. Son hücre fotoğrafları ve
kırpımları siler. İş bitince *Çalışma zamanı → Çalışma zamanını sil* ile oturumu da kapat.

**Lisans:** Ağırlıklar ticari olmayan lisanslı. Bu çalıştırma yalnızca araştırma/karşılaştırma içindir;
ağırlıkları ya da bunlarla üretilen modeli ürüne koymadan önce lisansları yeniden değerlendir.

**Çalışma zamanı:** *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU*. Kurulum ~10 dk, indirmeler ~6 GB.

İndirilen `nosesim_alt_results.zip` dosyasını yerelde şöyle karşılaştır:
```
.venv\Scripts\python experiments\compare_external.py <foto klasörü> nosesim_alt_results.zip
```
""")

code(r"""
#@title 1. GPU kontrolü
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
import torch, sys
print(sys.version, torch.__version__, torch.cuda.is_available())
assert torch.cuda.is_available(), "GPU yok: Çalışma zamanı türünü T4 GPU yap."
""")

code(r"""
#@title 2. Kod ve bağımlılıklar
import os, subprocess, time, json
COMPAT_SRC = @@COMPAT@@  # experiments/colab/colab_compat.py
T = {}
t0 = time.time()
os.chdir('/content')
for url in ['https://github.com/grignarder/vggtface.git',
            'https://github.com/grignarder/UVFaceFusion.git',
            'https://github.com/SimonGiebenhain/pixel3dmm.git']:
    name = url.rstrip('.git').split('/')[-1]
    if not os.path.isdir(name):
        subprocess.run(['git', 'clone', '--depth', '1', url, name], check=True)
# Colab today is Python 3.13: pycolmap 3.10 and open3d have no wheel for it. Current pycolmap is installed and the
# repos are patched for its API (colab_compat.py below); open3d is replaced by a small trimesh-based stand-in if
# pip cannot install it. Nothing in the algorithms changes.
!pip -q install pycolmap pytorch_lightning timm einops environs omegaconf pyfacer largesteps libigl trimesh scikit-learn pandas ninja gdown plyfile
!pip -q install open3d || echo "open3d: no wheel for this Python, the shim is used"
!pip -q install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
!cd /content/pixel3dmm && pip -q install -e . --no-deps
# torch >= 2.6 loads checkpoints with weights_only=True; the Pixel3DMM (Lightning) and fusion_net checkpoints hold
# non-tensor objects. Only applies where the caller did not choose weights_only itself.
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
open('/content/colab_compat.py', 'w').write(COMPAT_SRC)
r = subprocess.run(['python', '/content/colab_compat.py', '/content'], capture_output=True, text=True)
print(r.stdout, r.stderr[-2000:])

# Pixel3DMM reads its paths from ~/.config/pixel3dmm/.env (only the UV predictor is used, no FLAME files needed)
os.makedirs(os.path.expanduser('~/.config/pixel3dmm'), exist_ok=True)
with open(os.path.expanduser('~/.config/pixel3dmm/.env'), 'w') as f:
    f.write('PIXEL3DMM_CODE_BASE=/content/pixel3dmm\nPIXEL3DMM_PREPROCESSED_DATA=/content/p3dmm_pre\n'
            'PIXEL3DMM_TRACKING_OUTPUT=/content/p3dmm_track\n')
# VGGTFace imports pytorch3d.ops.knn_points but never calls it: a stub avoids a 15-minute pytorch3d build
os.makedirs('/content/shims/pytorch3d', exist_ok=True)
open('/content/shims/pytorch3d/__init__.py', 'w').write('')
open('/content/shims/pytorch3d/ops.py', 'w').write(
    'def knn_points(*a, **k):\n    raise NotImplementedError("pytorch3d stub: not used by VGGTFace inference")\n')
os.environ['PYTHONPATH'] = '/content/shims:/content/pixel3dmm/src:' + os.environ.get('PYTHONPATH', '')
import sys; sys.path.insert(0, '/content/shims')          # this kernel too (cell 9 reads meshes)
T['install_s'] = round(time.time() - t0, 1)
print('kurulum', T['install_s'], 's')
""".replace("@@COMPAT@@", repr(COMPAT)))

code(r"""
#@title 3. Ağırlıklar (~6 GB)
t0 = time.time()
for d in ['vggtface/pretrained_weights', 'UVFaceFusion/pretrained_weights', 'pixel3dmm/pretrained_weights']:
    os.makedirs('/content/' + d, exist_ok=True)
if not os.path.exists('/content/vggt_model.pt'):
    # official VGGT-1B checkpoint (5.0 GB, CC-BY-NC-4.0)
    !wget -q --show-progress -O /content/vggt_model.pt https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt
for d in ['vggtface', 'UVFaceFusion']:
    dst = f'/content/{d}/pretrained_weights/vggt_weights.pt'
    if not os.path.exists(dst):
        os.symlink('/content/vggt_model.pt', dst)
if not os.path.exists('/content/pixel3dmm/pretrained_weights/uv.ckpt'):
    # Pixel3DMM UV predictor, the id used by pixel3dmm/install_preprocessing_pipeline.sh
    !gdown -q "https://drive.google.com/uc?id=1SDV_8_qWTe__rX_8e4Fi-BE3aES0YzJY" -O /content/pixel3dmm/pretrained_weights/uv.ckpt
if not os.path.exists('/content/UVFaceFusion/pretrained_weights/fusion_net.pth'):
    # link from the UVFaceFusion README
    !wget -q --show-progress -O /content/UVFaceFusion/pretrained_weights/fusion_net.pth "https://cloud.tsinghua.edu.cn/f/a76f042852bb4191bf2f/?dl=1"
!ls -la /content/vggt_model.pt /content/pixel3dmm/pretrained_weights /content/UVFaceFusion/pretrained_weights
T['weights_s'] = round(time.time() - t0, 1)
""")

code(r"""
#@title 4. Fotoğrafları yükle (5 fotoğraf: ön, sağ çapraz, sol çapraz, sağ profil, sol profil)
import unicodedata, shutil
from google.colab import files
RAW = '/content/photos_raw'
shutil.rmtree(RAW, ignore_errors=True); os.makedirs(RAW)
up = files.upload()
# file name -> slot (the names used for the nosesim test set; anything else keeps its order)
SLOT_KEYS = [('sağ çapraaz', 'right45'), ('sağ çapraz', 'right45'), ('sol çapraz', 'left45'),
             ('ön', 'front'), ('sağ', 'right90'), ('sol', 'left90')]
slots = {}
for i, (name, data) in enumerate(sorted(up.items())):
    n = unicodedata.normalize('NFC', name).lower()
    slot = next((s for k, s in SLOT_KEYS if n.startswith(k)), f'img{i}')
    ext = os.path.splitext(name)[1].lower()
    open(f'{RAW}/{slot}{ext}', 'wb').write(data)
    slots[name] = slot
    os.remove(name) if os.path.exists(name) else None
print(slots)
""")

code(r"""
#@title 5. Yüz merkezli kare kırpım (sistemler kare, yüz merkezli girdi bekliyor)
import cv2, numpy as np, facer
dev = 'cuda'
detector = facer.face_detector('retinaface/mobilenet', device=dev)
CROP = '/content/crops'
SCALE = 2.5        # square side / detector box side (VGGTFace examples: face ~40 % of the crop)
crops = {}
for d in ['all5', 'no_profiles']:
    shutil.rmtree(f'{CROP}/{d}', ignore_errors=True); os.makedirs(f'{CROP}/{d}')
boxes = {}
for fn in sorted(os.listdir(RAW)):
    img = cv2.imread(f'{RAW}/{fn}')
    rgb = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)[None].to(dev)
    with torch.inference_mode():
        f = detector(rgb)
    if len(f.get('scores', [])):
        k = int(f['scores'].argmax())
        boxes[fn] = f['rects'][k].cpu().numpy()
ref = next(iter(boxes.values()))
for fn in sorted(os.listdir(RAW)):
    img = cv2.imread(f'{RAW}/{fn}'); H, W = img.shape[:2]
    if fn in boxes:
        x1, y1, x2, y2 = boxes[fn]
    else:                                   # detector failed (e.g. a 90 deg profile): reuse another box's size, centred
        bw, bh = ref[2] - ref[0], ref[3] - ref[1]
        x1, y1 = W / 2 - bw / 2, ref[1]; x2, y2 = x1 + bw, y1 + bh
        print('yüz bulunamadı, tahmini kutu:', fn)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = int(SCALE * max(x2 - x1, y2 - y1))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    pad = cv2.copyMakeBorder(img, side, side, side, side, cv2.BORDER_REPLICATE)
    sq = pad[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side]
    stem = os.path.splitext(fn)[0]
    crops[stem] = {'x0': x0, 'y0': y0, 'side': side, 'image_size': [W, H], 'detected': fn in boxes}
    out = cv2.resize(sq, (1024, 1024), interpolation=cv2.INTER_AREA)
    cv2.imwrite(f'{CROP}/all5/{stem}.png', out)
    if not stem.endswith('90'):
        cv2.imwrite(f'{CROP}/no_profiles/{stem}.png', out)
json.dump(crops, open('/content/crops.json', 'w'), indent=1)
prev = [cv2.resize(cv2.imread(f'{CROP}/all5/{s}.png'), (256, 256)) for s in sorted(crops)]
from google.colab.patches import cv2_imshow
cv2_imshow(np.hstack(prev))
""")

code(r"""
#@title 6. Ön işleme (Pixel3DMM UV haritası + facer maskesi), her sistem kendi betiğiyle
import inspect
def fix_bbox_arg(repo):
    # README note: older/newer pyfacer versions have no bbox_scale_factor argument
    p = facer.face_parser('farl/celebm/448', device=dev)
    if 'bbox_scale_factor' not in inspect.signature(p.forward).parameters:
        s = open(f'/content/{repo}/preprocess.py').read().replace(', bbox_scale_factor=1.25', '')
        s = s.replace(',\n            bbox_scale_factor=1.25', '')
        open(f'/content/{repo}/preprocess.py', 'w').write(s)
        print(repo, ': bbox_scale_factor kaldırıldı')
    del p
for repo in ['vggtface', 'UVFaceFusion']:
    fix_bbox_arg(repo)
# Lightning may pass weights_only itself (then the environment switch does not apply)
import pytorch_lightning as pl
if 'weights_only' in inspect.signature(pl.LightningModule.load_from_checkpoint).parameters:
    for repo in ['vggtface', 'UVFaceFusion']:
        f = f'/content/{repo}/preprocess.py'; s = open(f).read()
        if 'weights_only=False' not in s:
            s = s.replace('load_from_checkpoint(', 'load_from_checkpoint(weights_only=False, ', 1)
            open(f, 'w').write(s); print(repo, ': load_from_checkpoint(weights_only=False)')
# FACER check before the long runs: detector + parser on a blank image must load and run
_p = facer.face_parser('farl/celebm/448', device=dev)
_d = facer.face_detector('retinaface/mobilenet', device=dev)
with torch.inference_mode():
    _d(torch.zeros(1, 3, 256, 256, dtype=torch.uint8, device=dev))
print('facer OK'); del _p, _d
WORK = '/content/work'
def run(cmd, cwd):
    t = time.time()
    r = subprocess.run(cmd, cwd=cwd, env=os.environ.copy(), capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    if r.returncode:
        raise RuntimeError(f'{cmd} -> {r.returncode}')
    return round(time.time() - t, 1)
for repo in ['vggtface', 'UVFaceFusion']:
    for d in ['all5', 'no_profiles']:
        out = f'{WORK}/{repo}/{d}'
        shutil.rmtree(out, ignore_errors=True)
        T[f'pre_{repo}_{d}_s'] = run(['python', 'preprocess.py', '--image_folder', f'{CROP}/{d}', '--output_folder', out],
                                     f'/content/{repo}')
        # an all-zero mask means facer failed silently (preprocess.py catches the exception)
        for m in sorted(os.listdir(f'{out}/mask')):
            print(repo, d, m, 'mask mean %.3f' % np.load(f'{out}/mask/{m}').mean())
""")

code(r"""
#@title 7. VGGTFace
# keep the template's vertex order in result.ply (the script would delete the mouth vertices) so the mesh
# can be matched to FLAME through the template UVs
s = open('/content/vggtface/vggtface_infer.py').read()
s = s.replace('remove_mouth_inner_vertices = True', 'remove_mouth_inner_vertices = False')
open('/content/vggtface/vggtface_infer.py', 'w').write(s)
paths = ','.join(f'{WORK}/vggtface/{d}' for d in ['all5', 'no_profiles'])
T['vggtface_infer_s'] = run(['python', 'vggtface_infer.py', '--BASE_PATHS', paths], '/content/vggtface')
for d in ['all5', 'no_profiles']:
    print(d, os.path.exists(f'{WORK}/vggtface/{d}/result.ply'))
""")

code(r"""
#@title 8. UVFaceFusion
paths = ','.join(f'{WORK}/UVFaceFusion/{d}' for d in ['all5', 'no_profiles'])
T['uvfacefusion_infer_s'] = run(['python', 'infer.py', '--BASE_PATHS', paths], '/content/UVFaceFusion')
for d in ['all5', 'no_profiles']:
    print(d, os.path.exists(f'{WORK}/UVFaceFusion/{d}/result.ply'))
""")

code(r"""
#@title 9. Sonuçları topla ve indir (fotoğraf/kırpım YOK: yalnızca mesh, UV, maske, süre)
import zipfile
# template UVs, in the order of result.ply
r = subprocess.run(['python', '-c', '''
import sys, numpy as np
sys.path.insert(0, "third_party")
from vggtface_infer import load_template
uv, f, v = load_template("./assets/flame_template.ply", refine_mesh=True)
np.savez("/content/vggtface_template.npz", uvs=uv, faces=f, vertices=v)
'''], cwd='/content/vggtface', env=os.environ.copy(), capture_output=True, text=True)
print(r.stderr[-1500:])
ZIP = '/content/nosesim_alt_results.zip'
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    z.write('/content/crops.json', 'crops.json')
    z.write('/content/vggtface_template.npz', 'vggtface/template.npz')
    z.write('/content/UVFaceFusion/assets/canonical_mesh_flame_uvs.npy', 'UVFaceFusion/template_uvs.npy')
    z.write('/content/UVFaceFusion/assets/canonical_mesh_flame.ply', 'UVFaceFusion/template.ply')
    for repo in ['vggtface', 'UVFaceFusion']:
        for d in ['all5', 'no_profiles']:
            base = f'{WORK}/{repo}/{d}'
            if os.path.exists(f'{base}/result.ply'):
                z.write(f'{base}/result.ply', f'{repo}/{d}/result.ply')
            for m in sorted(os.listdir(f'{base}/mask')):
                a = (np.load(f'{base}/mask/{m}') * 255).clip(0, 255).astype(np.uint8)
                ok, buf = cv2.imencode('.png', a)
                z.writestr(f'{repo}/{d}/mask/{m[:-4]}.png', buf.tobytes())
            for u in sorted(os.listdir(f'{base}/uv')):
                z.write(f'{base}/uv/{u}', f'{repo}/{d}/uv/{u}')
    T['versions'] = {'torch': torch.__version__, 'python': sys.version.split()[0],
                     'gpu': torch.cuda.get_device_name(0)}
    z.writestr('timings.json', json.dumps(T, indent=1))
print(T)
files.download(ZIP)
""")

code(r"""
#@title 10. Fotoğrafları ve kırpımları sil
for p in [RAW, CROP, '/content/crops.json']:
    shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else (os.remove(p) if os.path.exists(p) else None)
for repo in ['vggtface', 'UVFaceFusion']:
    for d in ['all5', 'no_profiles']:
        shutil.rmtree(f'{WORK}/{repo}/{d}/mv_image', ignore_errors=True)
print('silindi. Şimdi: Çalışma zamanı -> Çalışma zamanını sil')
""")

nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                    "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_name("alt_models_colab.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out)
