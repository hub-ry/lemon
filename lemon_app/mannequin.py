"""Studio mannequin rendering via BFL FLUX.2 and Gemini image generation."""
import base64
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from PIL import Image

from lemon_app.config import (
    BASES_DIR,
    BFL_ENDPOINTS,
    DEFAULT_STYLE_CONFIG,
    IMAGE_MODEL_FAST,
    IMAGE_MODEL_PRO,
    PREBAKED_BASES,
    SSL_CTX,
)
from lemon_app.measurements import render_fit


def _fabric_palette(path):
    # Sample the torso to limit background and hanger colors.
    with Image.open(path) as photo:
        w, h = photo.size
        fabric = photo.crop((w // 3, h // 3, w - w // 3, h - h // 3)).convert('RGB')
    fabric.thumbnail((256, 256))
    samples = fabric.quantize(colors=4).convert('RGB')
    colors = sorted(samples.getcolors(), reverse=True)
    return ', '.join('#' + bytes(rgb).hex() for count, rgb in colors if count >= samples.width * samples.height * 0.05)


def suggest_closet_pairings(catalog, item):
    cat = item['category']
    title_l = (item['title'] or '').lower()
    is_olive = any(w in title_l for w in ('olive', 'green', 'moss', 'sage', 'khaki'))
    if cat == 'pants':
        return ['charcoal_snap'] if 'charcoal_snap' in catalog.closet_by_id else ['duluth_henley']
    if cat in ('outerwear', 'knits', 'tops'):
        return ['tech_black_pants' if is_olive else 'tech_olive_pants']
    return ['tech_black_pants']


def render_identity(item, style):
    key = item['listing_key'] if item else 'studio_closet'
    if not item or not (item.get('measurements') or item.get('conflicts') or item.get('fit_status') == 'conflict'):
        return key
    fit = render_fit([item], style)
    return f"{key}|{style.get('mannequin_figure')}|{fit}"


def mannequin_cache_key(listing_key, closet_ids, backend='gemini', shoe_style='black leather lug-sole derbies'):
    raw = f"v7|{backend}|{listing_key or 'closet_only'}|{'+'.join(sorted(closet_ids))}|{shoe_style}"
    return hashlib.sha256(raw.encode()).hexdigest()[:18]


def call_bfl(bfl_key, prompt, img_b64_list, width=768, height=1152, endpoint='https://api.bfl.ai/v1/flux-2-klein-4b'):
    payload = {'prompt': prompt, 'width': width, 'height': height, 'output_format': 'png'}
    for i, b64 in enumerate(img_b64_list[:4]):
        payload['input_image' if i == 0 else f'input_image_{i + 1}'] = b64
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'x-key': bfl_key},
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=30, context=SSL_CTX) as resp:
        job = json.loads(resp.read().decode('utf-8'))
    poll_url = job.get('polling_url') or f"https://api.bfl.ai/v1/get_result?id={job['id']}"
    for _ in range(80):
        time.sleep(0.25)
        preq = urllib.request.Request(poll_url, headers={'x-key': bfl_key})
        with urllib.request.urlopen(preq, timeout=30, context=SSL_CTX) as presp:
            st = json.loads(presp.read().decode('utf-8'))
        if st.get('status') == 'Ready':
            with urllib.request.urlopen(st['result']['sample'], timeout=30, context=SSL_CTX) as sresp:
                return sresp.read()
        if st.get('status') in ('Error', 'Failed', 'Request Moderated', 'Content Moderated'):
            raise RuntimeError(f'BFL error: {st}')
    raise TimeoutError('BFL polling timed out')


def call_gemini_image(api_key, parts, prompt, model, timeout=90):
    payload = {
        'contents': [{'role': 'user', 'parts': [*parts, {'text': prompt}]}],
        'generationConfig': {'responseModalities': ['IMAGE'], 'imageConfig': {'aspectRatio': '2:3'}},
    }
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}'
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST',
    )
    with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
        body = json.loads(resp.read().decode('utf-8'))
    img_part = next((p for p in body['candidates'][0]['content']['parts'] if 'inlineData' in p), None)
    if not img_part:
        return None
    return base64.b64decode(img_part['inlineData']['data'])


def generate_mannequin(providers, item_id=None, closet_ids=None, shoe_style='black leather lug-sole derbies', backend=''):
    t0 = time.perf_counter()
    closet_ids = [cid for cid in (closet_ids or []) if cid in providers.catalog.closet_by_id]
    it = providers.catalog.by_id.get(item_id) if item_id is not None else None
    if not closet_ids and it is not None:
        closet_ids = suggest_closet_pairings(providers.catalog, it)

    if not backend:
        if it is None:
            backend = 'nb_pro'
        elif providers.bfl_key:
            backend = 'bfl_4b'
        else:
            backend = 'gemini_31_lite'

    use_bfl = backend in BFL_ENDPOINTS and bool(providers.bfl_key)
    active_backend = f'flux_2_{backend}' if use_bfl else ('nb_pro' if backend == 'nb_pro' else 'gemini_31_lite')

    base_path = None
    if it is not None and len(closet_ids) == 1 and backend != 'bfl_2x2':
        base_name = PREBAKED_BASES.get((it.get('category'), closet_ids[0]))
        if base_name and (BASES_DIR / base_name).is_file():
            base_path = BASES_DIR / base_name

    fit = render_fit([it] if it else [], providers.style_cfg, start=2 if base_path else 1)
    lk = render_identity(it, providers.style_cfg)
    m_key = mannequin_cache_key(lk, closet_ids, backend=active_backend, shoe_style=shoe_style)
    out_path = providers.mannequin_cache / f'{m_key}.png'
    if out_path.is_file():
        return {'ok': True, 'mannequin_url': f'/photo/mannequin/{m_key}.png', 'cached': True, 'closet_ids': closet_ids, 'backend': active_backend, 'seconds': 0.0}
    if use_bfl:
        # A past BFL failure may have left a Gemini render; reuse it instead of paying twice.
        fb_key = mannequin_cache_key(lk, closet_ids, backend='gemini_31_lite', shoe_style=shoe_style)
        if (providers.mannequin_cache / f'{fb_key}.png').is_file():
            return {'ok': True, 'mannequin_url': f'/photo/mannequin/{fb_key}.png', 'cached': True, 'closet_ids': closet_ids, 'backend': 'gemini_31_lite', 'seconds': 0.0}
    if not providers.api_key and not use_bfl:
        return {'ok': False, 'error': 'Offline demo mode: set GEMINI_API_KEY or BFL_API_KEY in .env to render try-on.'}

    parts, bfl_imgs = [], []
    if base_path is not None and it is not None:
        is_bottoms = it.get('category') == 'pants'
        slot_phrase = 'ONLY the pants/trousers' if is_bottoms else 'ONLY the upper-body top/jacket/sweater'
        keep_phrase = (
            'top pullover, white tee hem, shoes, pose, full head-to-toe framing, and studio background'
            if is_bottoms else
            'pants, shoes, pose, full head-to-toe framing, and studio background'
        )
        base_b64 = base64.b64encode(base_path.read_bytes()).decode('ascii')
        item_b64 = base64.b64encode(Path(it['path']).read_bytes()).decode('ascii')
        parts.extend([
            {'inlineData': {'mimeType': 'image/png', 'data': base_b64}},
            {'inlineData': {'mimeType': 'image/jpeg', 'data': item_b64}},
        ])
        bfl_imgs = [base_b64, item_b64]
        prompt = (
            f"Edit Image 1 by replacing {slot_phrase} on the mannequin with the EXACT garment photographed in Image 2. "
            f"Keep Image 1's {keep_phrase} completely identical from head to shoes (do not crop the head or shoes). "
            "Reproduce Image 2's exact color, solid/faded wash, fabric weave, pocket layout, buttons/zippers, and seam structure literally - "
            "preserve smooth plain panels if Image 2 has smooth plain panels; do not invent extra seams, knee patches, or distressing."
        )
    else:
        descriptions, idx = [], 1
        if it is not None:
            slot_lbl = {'pants': 'BOTTOMS ONLY', 'outerwear': 'OUTERWEAR ONLY', 'knits': 'TOP ONLY', 'tops': 'TOP ONLY', 'accessories': 'ACCESSORY ONLY'}.get(it.get('category'), 'FEATURED GARMENT')
            item_b64 = base64.b64encode(Path(it['path']).read_bytes()).decode('ascii')
            parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': item_b64}})
            bfl_imgs.append(item_b64)
            descriptions.append(f"Image {idx} ({slot_lbl}): reproduce the exact garment photographed in Image {idx} - exact color, wash, pockets, and seam lines.")
            idx += 1
        for cid in closet_ids:
            c = providers.catalog.closet_by_id[cid]
            c_slot = {'bottom': 'BOTTOMS ONLY', 'top': 'BASE TOP ONLY', 'mid': 'TOP ONLY', 'outer': 'OUTERWEAR ONLY'}.get(c.get('slot'), 'CLOSET PIECE')
            c_b64 = base64.b64encode(Path(c['path']).read_bytes()).decode('ascii')
            parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': c_b64}})
            bfl_imgs.append(c_b64)
            descriptions.append(f"Image {idx} ({c_slot}): reproduce the exact garment photographed in Image {idx} ({c['desc']}).")
            idx += 1

        figure_desc = providers.style_cfg.get('mannequin_figure') or DEFAULT_STYLE_CONFIG['mannequin_figure']
        if backend == 'bfl_2x2':
            prompt = (
                f"Generate ONE clean 2x2 four-angle studio turnaround sheet (top-left front view, top-right three-quarter view, bottom-left side profile, bottom-right back view) of a {figure_desc} "
                "standing head-to-toe against a minimal warm light-stone studio backdrop (#ebe9e4). Dress the figure consistently across all 4 angles in:\n"
                + '\n'.join(f'- {d}' for d in descriptions)
                + f'\n- Footwear: clean {shoe_style}.'
                + '\nKeep garments faithful and consistent across all 4 panels, clean catalog lighting, zero text or watermarks.'
            )
        else:
            prompt = (
                f"Generate ONE vertical 2:3 portrait full-body editorial studio fashion lookbook photograph of a {figure_desc} "
                "standing naturally head-to-toe against a minimal warm light-stone studio backdrop (#ebe9e4). "
                "Dress the figure accurately in ALL of the following real garments (no cutouts, realistic fabric drape and shadows):\n"
                + '\n'.join(f'- {d}' for d in descriptions)
                + f'\n- Footwear: clean {shoe_style}.'
                + '\nEach reference image controls ONLY its own garment slot - keep each piece\'s exact color, pattern, and seam construction independent. '
                + 'If an outer jacket or zip hoodie is open with no base tee specified, layer a plain heavyweight white tee underneath. '
                + 'Full body head-to-shoes, zero text or watermarks.'
            )

    prompt += fit
    try:
        if use_bfl:
            w, h = (1408, 1408) if backend == 'bfl_2x2' else (768, 1152)
            try:
                raw_img = call_bfl(providers.bfl_key, prompt, bfl_imgs, width=w, height=h, endpoint=BFL_ENDPOINTS[backend])
            except Exception:
                active_backend = 'gemini_31_lite'
                m_key = mannequin_cache_key(lk, closet_ids, backend=active_backend, shoe_style=shoe_style)
                out_path = providers.mannequin_cache / f'{m_key}.png'
                use_bfl = False
        if not use_bfl:
            gemini_model = IMAGE_MODEL_PRO if active_backend == 'nb_pro' else IMAGE_MODEL_FAST
            raw_img = call_gemini_image(providers.api_key, parts, prompt, gemini_model, timeout=90)
            if raw_img is None:
                return {'ok': False, 'error': 'Model returned no image'}
        out_path.write_bytes(raw_img)
        return {
            'ok': True, 'mannequin_url': f'/photo/mannequin/{m_key}.png', 'cached': False,
            'closet_ids': closet_ids, 'backend': active_backend,
            'prebaked': base_path is not None, 'seconds': round(time.perf_counter() - t0, 2),
        }
    except Exception as exc:
        return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}


def generate_multi_item_mannequin(
    providers, item_ids, closet_ids=None, shoe_style='black leather lug-sole derbies', backend='nb_pro',
):
    """Render a multi-garment Peak Outfit (1-3 catalog listings + 0-2 closet pieces) on the mannequin."""
    t0 = time.perf_counter()
    items = [providers.catalog.by_id[i] for i in (item_ids or []) if i in providers.catalog.by_id][:3]
    cids = [cid for cid in (closet_ids or []) if cid in providers.catalog.closet_by_id][:2]
    if not items and not cids:
        return {'ok': False, 'error': 'No valid garments selected'}

    use_bfl = backend in BFL_ENDPOINTS and bool(providers.bfl_key)
    active_backend = f'flux_2_{backend}' if use_bfl else ('nb_pro' if backend == 'nb_pro' else 'gemini_31_lite')
    fit = render_fit(items, providers.style_cfg)
    key_src = '+'.join(it['listing_key'] for it in items) + str(providers.style_cfg.get('mannequin_figure')) + fit
    m_key = mannequin_cache_key(f'peak:v2:{key_src}', cids, backend=active_backend, shoe_style=shoe_style)
    out_path = providers.mannequin_cache / f'{m_key}.png'
    if out_path.is_file():
        return {'ok': True, 'mannequin_url': f'/photo/mannequin/{m_key}.png', 'cached': True, 'backend': active_backend, 'seconds': 0.0}
    if not providers.api_key and not use_bfl:
        return {'ok': False, 'error': 'Offline demo mode: set GEMINI_API_KEY in .env to render mannequin.'}

    parts, bfl_imgs, descs = [], [], []
    idx = 1
    slot_map = {
        'pants': 'BOTTOMS ONLY', 'outerwear': 'OUTERWEAR ONLY',
        'knits': 'TOP / KNIT ONLY', 'tops': 'SHIRT / TOP ONLY', 'accessories': 'ACCESSORY ONLY',
    }
    for it in items:
        b64 = base64.b64encode(Path(it['path']).read_bytes()).decode('ascii')
        parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': b64}})
        bfl_imgs.append(b64)
        lbl = slot_map.get(it.get('category'), 'FEATURED GARMENT')
        description = f"Image {idx} ({lbl}): reproduce the exact garment in Image {idx}."
        if it.get('category') in ('tops', 'knits'):
            description += (
                f" Approximate fabric colors from Image {idx}: {_fabric_palette(it['path'])}. "
                "Match the reference hue, brightness, check scale and stripe contrast even under layers. "
                "Ignore background colors and keep the fabric free of color casts from the jacket or backdrop."
            )
        descs.append(description)
        idx += 1
    for cid in cids:
        c = providers.catalog.closet_by_id[cid]
        b64 = base64.b64encode(Path(c['path']).read_bytes()).decode('ascii')
        parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': b64}})
        bfl_imgs.append(b64)
        c_slot = {'bottom': 'BOTTOMS ONLY', 'top': 'BASE TOP ONLY', 'mid': 'TOP ONLY', 'outer': 'OUTERWEAR ONLY'}.get(c.get('slot'), 'CLOSET PIECE')
        descs.append(f"Image {idx} ({c_slot}): reproduce exact garment in Image {idx} ({c['desc']}).")
        idx += 1

    figure_desc = providers.style_cfg.get('mannequin_figure') or DEFAULT_STYLE_CONFIG['mannequin_figure']
    prompt = (
        f"Generate ONE vertical 2:3 portrait full-body editorial studio fashion lookbook photograph of a {figure_desc} "
        "standing naturally head-to-toe in neutral daylight against a minimal light-stone studio backdrop (#ebe9e4). "
        "Dress the figure accurately in ALL of the following real garments (no cutouts, realistic fabric drape and shadows):\n"
        + '\n'.join(f'- {d}' for d in descs)
        + f'\n- Footwear: clean {shoe_style}.'
        + '\nKeep each garment\'s exact color, pattern, and construction independent. '
        + 'Full body head-to-shoes visible, zero text or watermarks.'
    )
    prompt += fit
    try:
        if use_bfl:
            raw_img = call_bfl(providers.bfl_key, prompt, bfl_imgs, width=768, height=1152, endpoint=BFL_ENDPOINTS[backend])
        else:
            gemini_model = IMAGE_MODEL_PRO if active_backend == 'nb_pro' else IMAGE_MODEL_FAST
            raw_img = call_gemini_image(providers.api_key, parts, prompt, gemini_model, timeout=120)
            if raw_img is None:
                return {'ok': False, 'error': 'Model returned no image'}
        out_path.write_bytes(raw_img)
        return {
            'ok': True, 'mannequin_url': f'/photo/mannequin/{m_key}.png',
            'cached': False, 'backend': active_backend, 'seconds': round(time.perf_counter() - t0, 2),
        }
    except Exception as exc:
        return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
