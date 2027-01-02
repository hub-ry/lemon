"""Offline SigLIP + MODA visual encoder and fashn-human-parser garment cutout for Lemon Lens."""
from io import BytesIO
from pathlib import Path
import threading

import numpy as np
from PIL import Image, ImageChops, ImageOps
from sklearn.preprocessing import normalize

from lemon_app.config import OUT

INSPO_VEC_CACHE = OUT / 'inspo_vecs.npz'
LENS_CROP_DIR = OUT / 'lens_crops'
LENS_CROP_DIR.mkdir(parents=True, exist_ok=True)

GARMENT_CLASSES = {
    'top': (3,),
    'dress': (4,),
    'pants': (6,),
    'skirt': (5,),
    'scarf': (10,),
    'hat': (9,),
    'bag': (8,),
}
PRIMARY_GARMENT_SLOTS = ('top', 'pants', 'dress', 'skirt', 'scarf', 'bag', 'hat')

_LOCK = threading.Lock()
_MODELS = None
_PARSER = None
_REMBG_SESSION = None


def strip_background_pil(pil_img, bg_rgba=(235, 233, 228, 255)):
    """Remove seller/Photoroom background in memory for vectorization; never modifies display photos."""
    global _REMBG_SESSION
    from rembg import new_session, remove

    with _LOCK:
        if _REMBG_SESSION is None:
            _REMBG_SESSION = new_session('u2netp')
        session = _REMBG_SESSION
    im = ImageOps.exif_transpose(pil_img).convert('RGB')
    small = im.resize((320, 320), Image.Resampling.BILINEAR)
    return remove(small, session=session, bgcolor=bg_rgba).convert('RGB')


def _load_models():
    global _MODELS
    if _MODELS is not None:
        return _MODELS
    with _LOCK:
        if _MODELS is not None:
            return _MODELS
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import SiglipVisionConfig, SiglipVisionModel

        from discovery_lab.benchmark_moda import REPO_ID as MODA_REPO
        from discovery_lab.siglip import convert

        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        siglip_path = next(
            Path.home().glob('.cache/huggingface/hub/models--timm--ViT-B-16-SigLIP/snapshots/*/open_clip_model.safetensors')
        )
        moda_path = hf_hub_download(repo_id=MODA_REPO, filename='open_clip_model.safetensors', local_files_only=True)

        def build(weights_path):
            m = SiglipVisionModel(SiglipVisionConfig()).vision_model.eval()
            m.load_state_dict(convert(load_file(weights_path)), strict=True)
            return m.to(device)

        _MODELS = (device, build(siglip_path), build(moda_path))
        return _MODELS


def _load_parser():
    global _PARSER
    if _PARSER is not None:
        return _PARSER
    with _LOCK:
        if _PARSER is not None:
            return _PARSER
        import torch
        from transformers import SegformerForSemanticSegmentation

        snap = next(Path.home().glob('.cache/huggingface/hub/models--fashn-ai--fashn-human-parser/snapshots/*'))
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        model = SegformerForSemanticSegmentation.from_pretrained(str(snap), local_files_only=True).eval().to(device)
        _PARSER = (device, model)
        return _PARSER


def segment_garment(pil_img, slot='auto', bg_rgb=(235, 233, 228)):
    """Isolate the primary garment pixels on a clean studio backdrop, stripping faces and street clutter."""
    import torch
    import torch.nn.functional as F

    im = ImageOps.exif_transpose(pil_img).convert('RGB')
    w, h = im.size
    device, parser = _load_parser()

    # Standard ImageNet normalization at 576x384 matches fashn-human-parser training geometry.
    resized = im.resize((384, 576), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = torch.tensor((arr - mean) / std).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = parser(pixel_values=x).logits
        up = F.interpolate(logits, size=(h, w), mode='bilinear', align_corners=False)
        seg = up.argmax(dim=1)[0].cpu().numpy()

    total_px = float(w * h)
    areas = {
        name: int(np.isin(seg, cids).sum())
        for name, cids in GARMENT_CLASSES.items()
    }
    available = [name for name in PRIMARY_GARMENT_SLOTS if areas[name] / total_px >= 0.03]

    if slot != 'auto' and slot in GARMENT_CLASSES and areas.get(slot, 0) / total_px >= 0.02:
        chosen_slot = slot
    elif available:
        chosen_slot = max(available, key=lambda n: areas[n])
    else:
        return im, {'segmented': False, 'slot': None, 'available_slots': [], 'coverage': 0.0}

    mask = np.isin(seg, GARMENT_CLASSES[chosen_slot])
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return im, {'segmented': False, 'slot': None, 'available_slots': available, 'coverage': 0.0}

    src = np.asarray(im, dtype=np.uint8)
    bg = np.full_like(src, bg_rgb, dtype=np.uint8)
    cutout = np.where(mask[:, :, None], src, bg)

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    pad_y = max(12, int((y1 - y0) * 0.08))
    pad_x = max(12, int((x1 - x0) * 0.08))
    crop = cutout[max(0, y0 - pad_y):min(h, y1 + pad_y), max(0, x0 - pad_x):min(w, x1 + pad_x)]
    crop_im = Image.fromarray(crop)

    return crop_im, {
        'segmented': True,
        'slot': chosen_slot,
        'available_slots': available,
        'coverage': round(float(mask.sum()) / total_px, 3),
    }


def _encode_pil_batch(pil_images):
    import torch

    device, siglip_model, moda_model = _load_models()
    arr = np.stack([
        ImageOps.exif_transpose(im).convert('RGB').resize((224, 224), Image.Resampling.BICUBIC)
        for im in pil_images
    ])
    x = torch.tensor(arr, dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1
    with torch.inference_mode():
        xt = x.to(device)
        s = siglip_model(xt).pooler_output.cpu().numpy()
        m = moda_model(xt).pooler_output.cpu().numpy()
    return normalize(np.hstack([normalize(s), normalize(m)]))


def encode_lens_views(raw_bytes, slot='auto'):
    """Keep the full frame when the parser guesses the wrong garment."""
    with Image.open(BytesIO(raw_bytes)) as source:
        if source.width * source.height > 24_000_000:
            raise ValueError('Use a photo under 24 megapixels.')
        image = ImageOps.exif_transpose(source).convert('RGB')
    views = [image]
    # Screenshots often include wide, uniform margins around the product.
    corner = Image.new('RGB', image.size, image.getpixel((0, 0)))
    box = ImageChops.difference(image, corner).convert('L').point(lambda x: 255 if x > 6 else 0).getbbox()
    if box and 40 <= box[2] - box[0] and 40 <= box[3] - box[1] and box != (0, 0, *image.size):
        views.append(image.crop(box))
    try:
        crop, meta = segment_garment(image, slot=slot)
    except Exception:
        crop, meta = None, {'segmented': False, 'slot': None, 'available_slots': []}
    if meta['segmented']:
        views.append(crop)
    return _encode_pil_batch(views), crop if meta['segmented'] else None, meta


def encode_image_bytes(raw_bytes, segment=True, slot='auto'):
    """Encode raw image bytes (optionally cutting out the garment first) into SigLIP+MODA space."""
    im = Image.open(BytesIO(raw_bytes))
    if not segment:
        return _encode_pil_batch([im])[0], None, {'segmented': False, 'slot': None, 'available_slots': []}
    try:
        cutout_im, seg_meta = segment_garment(im, slot=slot)
    except Exception:
        return _encode_pil_batch([im])[0], None, {'segmented': False, 'slot': None, 'available_slots': []}
    vec = _encode_pil_batch([cutout_im])[0]
    return vec, cutout_im if seg_meta['segmented'] else None, seg_meta


def load_or_encode_inspo(inspo_items, strip_bg=False, *, cache_path=None):
    """Return dict[inspo_id -> combo_vec], disk-cached per embedding mode."""
    if not inspo_items:
        return {}
    ids = [it['id'] for it in inspo_items]
    if cache_path is None:
        cache_path = (OUT / 'inspo_vecs_nobg.npz') if strip_bg else INSPO_VEC_CACHE
    if cache_path.exists():
        cached = np.load(cache_path)
        cached_ids = [str(x) for x in cached['ids']]
        if cached_ids == ids:
            vecs = cached['vecs']
            return {cid: vecs[i] for i, cid in enumerate(cached_ids)}

    chunks = []
    for i in range(0, len(inspo_items), 16):
        batch = [Image.open(it['path']) for it in inspo_items[i:i + 16]]
        if strip_bg:
            batch = [strip_background_pil(im) for im in batch]
        chunks.append(_encode_pil_batch(batch))
    vecs = np.vstack(chunks)
    np.savez_compressed(cache_path, ids=np.array(ids), vecs=vecs)
    return {cid: vecs[i] for i, cid in enumerate(ids)}
