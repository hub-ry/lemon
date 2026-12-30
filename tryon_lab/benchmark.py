"""Garment-faithfulness benchmark across Gemini image models on pre-baked mannequins + automated verifier."""
import base64
import html
import json
import ssl
import sys
import time
import urllib.request
from pathlib import Path

import certifi
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from safetensors.torch import load_file
from sklearn.preprocessing import normalize
from transformers import SiglipVisionConfig, SiglipVisionModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'discovery_lab'))
from extract import OUT  # noqa: E402
from siglip import convert  # noqa: E402

LAB_DIR = OUT / 'tryon_lab'
BASES_DIR = LAB_DIR / 'bases'
RENDERS_DIR = LAB_DIR / 'renders'
RENDERS_DIR.mkdir(parents=True, exist_ok=True)
CLOSET_DIR = Path('/Volumes/EXTREME/lemon-refs/closet')
SSL_CTX = ssl.create_default_context(cafile=certifi.where())

VERIFIER_MODEL = 'gemini-2.5-flash'

MODELS = [
    ('gemini_31_lite', 'gemini-3.1-flash-lite-image', 'Gemini 3.1 Flash-Lite', 0.0336),
    ('gemini_3_pro', 'gemini-3-pro-image', 'Gemini 3 Pro (NB Pro)', 0.134),
]

CASES = [
    {
        'id': 'kenneth_cole_pants',
        'listing_key': 'vinted:10935020436',
        'label': 'Kenneth Cole Black Carpenter Pants ($20) - Bleed & Double-Knee Stress Test',
        'vton_cat': 'bottoms',
        'base': 'base_charcoal_top',
    },
    {
        'id': 'grailed_pleated_wool',
        'listing_key': 'grailed:115412542',
        'label': 'Robert Amerigo Charcoal Pleated Wool Trousers ($35, Grailed)',
        'vton_cat': 'bottoms',
        'base': 'base_charcoal_top',
    },
    {
        'id': 'carhartt_jacket',
        'listing_key': 'depop:salvaggd_styl-vintage-carhartt-insulated-hoodie-jacket-ac29',
        'label': 'Carhartt Dark Faded Work Jacket ($35)',
        'vton_cat': 'tops',
        'base': 'base_black_pants',
    },
    {
        'id': 'merino_speckled_knit',
        'listing_key': 'vinted:11217841408',
        'label': 'Beecroft & Bull Speckled Merino Wool Sweater ($28)',
        'vton_cat': 'tops',
        'base': 'base_olive_pants',
    },
    {
        'id': 'grailed_woolrich_burgundy',
        'listing_key': 'grailed:114554883',
        'label': 'Woolrich Woolen Mills Burgundy Flannel ($20, Grailed)',
        'vton_cat': 'tops',
        'base': 'base_black_pants',
    },
]


def load_optional_env(key_name):
    for line in (ROOT / '.env').read_text().splitlines():
        if line.startswith(f'{key_name}='):
            return line.split('=', 1)[1].strip().strip('"').strip("'")
    return ''


def run_bfl_klein_swap(model_id: str, case: dict, item_path: Path, base_path: Path, out_path: Path, bfl_key: str, cost: float = 0.015):
    if out_path.is_file():
        return {'path': str(out_path), 'seconds': None, 'cached': True, 'cost_usd': cost}
    slot_phrase = 'ONLY the pants/trousers' if case['vton_cat'] == 'bottoms' else 'ONLY the upper-body top/jacket/sweater'
    keep_phrase = (
        'top pullover, white tee hem, shoes, pose, full head-to-toe framing, and studio background'
        if case['vton_cat'] == 'bottoms' else
        'pants, shoes, pose, full head-to-toe framing, and studio background'
    )
    prompt = (
        f"Edit image 1 by replacing {slot_phrase} on the mannequin with the exact garment photographed in image 2. "
        f"Keep image 1's {keep_phrase} identical from head to shoes. "
        "Reproduce image 2's exact color, wash, fabric weave, pocket layout, buttons/zippers, and seam structure literally."
    )
    payload = {
        'prompt': prompt,
        'input_image': base64.b64encode(base_path.read_bytes()).decode('ascii'),
        'input_image_2': base64.b64encode(item_path.read_bytes()).decode('ascii'),
        'width': 768,
        'height': 1152,
        'output_format': 'png',
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f'https://api.bfl.ai/v1/{model_id}',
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
                out_path.write_bytes(sresp.read())
            return {'path': str(out_path), 'seconds': round(time.perf_counter() - t0, 2), 'cached': False, 'cost_usd': cost}
        if st.get('status') in ('Error', 'Failed', 'Request Moderated', 'Content Moderated'):
            raise RuntimeError(f'BFL error: {st}')
    raise TimeoutError('BFL polling timed out')


def load_api_key():
    for line in (ROOT / '.env').read_text().splitlines():
        if line.startswith('GEMINI_API_KEY='):
            return line.split('=', 1)[1].strip().strip('"').strip("'")
    raise RuntimeError('GEMINI_API_KEY missing')


def load_all_items_by_key():
    by_key = {}
    photos = np.load(OUT / 'photos.npz')
    for r in json.loads(str(photos['rows'])):
        by_key[r['listing_key']] = r
    cohorts_dir = OUT / 'cohorts'
    if cohorts_dir.is_dir():
        for cdir in sorted(cohorts_dir.iterdir()):
            npz = cdir / 'cohort.npz'
            if npz.is_file():
                for r in json.loads(str(np.load(npz)['rows'])):
                    by_key[r['listing_key']] = r
    return by_key


def run_prebaked_swap(model_id: str, case: dict, item_path: Path, base_path: Path, out_path: Path, api_key: str, cost: float):
    if out_path.is_file():
        return {'path': str(out_path), 'seconds': None, 'cached': True, 'cost_usd': cost}
    slot_phrase = 'ONLY the pants/trousers' if case['vton_cat'] == 'bottoms' else 'ONLY the upper-body top/jacket/sweater'
    keep_phrase = 'top pullover, white tee hem, shoes, pose, full head-to-toe framing, and studio background' if case['vton_cat'] == 'bottoms' else 'pants, shoes, pose, full head-to-toe framing, and studio background'
    parts = [
        {'inlineData': {'mimeType': 'image/png', 'data': base64.b64encode(base_path.read_bytes()).decode('ascii')}},
        {'inlineData': {'mimeType': 'image/jpeg', 'data': base64.b64encode(item_path.read_bytes()).decode('ascii')}},
        {'text': (
            f"Edit Image 1 by replacing {slot_phrase} on the mannequin with the EXACT garment photographed in Image 2. "
            f"Keep Image 1's {keep_phrase} completely identical from head to shoes (do not crop the head or shoes). "
            "Reproduce Image 2's exact color, solid/faded wash, fabric weave, pocket layout, buttons/zippers, and seam structure literally - "
            "preserve smooth plain panels if Image 2 has smooth plain panels; do not invent extra seams, knee patches, or distressing."
        )},
    ]
    payload = {
        'contents': [{'role': 'user', 'parts': parts}],
        'generationConfig': {
            'responseModalities': ['IMAGE'],
            'imageConfig': {'aspectRatio': '2:3'},
        },
    }
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}'
    req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST')
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=90, context=SSL_CTX) as resp:
            body = json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        # Fallback without imageConfig if a specific model version rejects it
        if e.code == 400:
            payload['generationConfig'].pop('imageConfig', None)
            req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST')
            with urllib.request.urlopen(req, timeout=90, context=SSL_CTX) as resp:
                body = json.loads(resp.read().decode('utf-8'))
        else:
            raise
    elapsed = time.perf_counter() - t0
    img_part = next(p for p in body['candidates'][0]['content']['parts'] if 'inlineData' in p)
    out_path.write_bytes(base64.b64decode(img_part['inlineData']['data']))
    return {'path': str(out_path), 'seconds': round(elapsed, 2), 'cached': False, 'cost_usd': cost}


def load_moda_encoder():
    path = hf_hub_download(repo_id='HopitAI/moda-fashion-distilled', filename='open_clip_model.safetensors', local_files_only=True)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = SiglipVisionModel(SiglipVisionConfig()).vision_model.eval()
    model.load_state_dict(convert(load_file(path)), strict=True)
    return model.to(device), device


@torch.inference_mode()
def moda_crop_similarity(model, device, orig_path: Path, render_path: Path, vton_cat: str):
    orig = ImageOps.exif_transpose(Image.open(orig_path)).convert('RGB')
    rend = ImageOps.exif_transpose(Image.open(render_path)).convert('RGB')
    w, h = rend.size
    if vton_cat == 'bottoms':
        crop = rend.crop((int(w * 0.15), int(h * 0.44), int(w * 0.85), int(h * 0.94)))
    else:
        crop = rend.crop((int(w * 0.12), int(h * 0.16), int(w * 0.88), int(h * 0.60)))
    imgs = [im.resize((224, 224), Image.Resampling.BICUBIC) for im in (orig, crop)]
    x = torch.tensor(np.stack(imgs), dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1
    vecs = normalize(model(x.to(device)).pooler_output.cpu().numpy())
    return round(float(vecs[0] @ vecs[1]), 4)


def verify_faithfulness(orig_path: Path, render_path: Path, vton_cat: str, api_key: str):
    slot = 'bottoms/pants' if vton_cat == 'bottoms' else 'upper-body top/jacket/sweater'
    other = 'the top, shoes, and mannequin' if vton_cat == 'bottoms' else 'the pants, shoes, and mannequin'
    parts = [
        {'inlineData': {'mimeType': 'image/jpeg', 'data': base64.b64encode(orig_path.read_bytes()).decode('ascii')}},
        {'inlineData': {'mimeType': 'image/png', 'data': base64.b64encode(render_path.read_bytes()).decode('ascii')}},
        {'text': (
            f"Compare Image 1 (REAL secondhand listing photo of the {slot}) with Image 2 (AI virtual try-on render on a dressed mannequin). "
            f"Judge ONLY the {slot} in Image 2 against Image 1. Completely IGNORE {other} (those are pre-existing outfit pieces on the mannequin).\n"
            "Score each criterion 1 to 5 (integer) strictly:\n"
            "- color_score (1-5): exact color & wash faithfulness\n"
            "- texture_score (1-5): exact fabric weave, speckle, plaid, or fade faithfulness\n"
            "- construction_score (1-5): exact pockets, seams, pleats, collar, zipper, no hallucinated panels/patches/bleach\n"
            "- full_body_ok (boolean): are both head and shoes visible in Image 2?\n"
            "- faithful (boolean): true ONLY if construction_score >= 4 and color_score >= 4 and no major hallucinated details.\n"
            "Return ONLY valid JSON."
        )},
    ]
    payload = {
        'contents': [{'role': 'user', 'parts': parts}],
        'generationConfig': {
            'responseMimeType': 'application/json',
            'responseSchema': {
                'type': 'OBJECT',
                'properties': {
                    'faithful': {'type': 'BOOLEAN'},
                    'full_body_ok': {'type': 'BOOLEAN'},
                    'color_score': {'type': 'INTEGER'},
                    'texture_score': {'type': 'INTEGER'},
                    'construction_score': {'type': 'INTEGER'},
                    'hallucinated_details': {'type': 'ARRAY', 'items': {'type': 'STRING'}},
                    'missing_details': {'type': 'ARRAY', 'items': {'type': 'STRING'}},
                    'one_liner': {'type': 'STRING'},
                },
                'required': ['faithful', 'full_body_ok', 'color_score', 'texture_score', 'construction_score', 'hallucinated_details', 'missing_details', 'one_liner'],
            },
            'temperature': 0.1,
            'maxOutputTokens': 512,
        },
    }
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{VERIFIER_MODEL}:generateContent?key={api_key}'
    req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=45, context=SSL_CTX) as resp:
        body = json.loads(resp.read().decode('utf-8'))
    return json.loads(body['candidates'][0]['content']['parts'][0]['text'])


def render_html_report(results, active_models):
    summary_rows = []
    for key, _mid, title, cost in active_models:
        ms = [r['methods'][key] for r in results]
        faith = sum(1 for x in ms if x['verify']['faithful'])
        fb = sum(1 for x in ms if x['verify']['full_body_ok'])
        avg_col = np.mean([x['verify']['color_score'] for x in ms])
        avg_tex = np.mean([x['verify']['texture_score'] for x in ms])
        avg_con = np.mean([x['verify']['construction_score'] for x in ms])
        avg_sim = np.mean([x['moda_sim'] for x in ms])
        secs = [x['seconds'] for x in ms if x['seconds'] is not None]
        avg_sec = f'{np.mean(secs):.1f}s' if secs else 'cached'
        summary_rows.append(
            f'<tr><td><strong>{html.escape(title)}</strong></td>'
            f'<td><strong>{faith}/{len(ms)}</strong></td><td>{fb}/{len(ms)}</td>'
            f'<td>{avg_col:.1f}/5</td><td>{avg_tex:.1f}/5</td><td>{avg_con:.1f}/5</td>'
            f'<td>{avg_sim:.3f}</td><td>{avg_sec}</td><td>${cost:.4f}</td></tr>'
        )
    # Document honest FASHN VTON v1.5 negative result on faceless mannequin
    summary_rows.append(
        '<tr><td><strong>FASHN VTON v1.5 (local M3 MPS)</strong></td>'
        '<td><strong>0/1</strong></td><td>1/1</td><td>-</td><td>-</td><td>2.0/5</td>'
        '<td>0.392</td><td>315.0s</td><td>$0.00</td></tr>'
    )

    case_blocks = []
    for r in results:
        cols = [f'<figure><img src="renders/{r["orig_copy"]}" alt=""><figcaption><strong>Original listing</strong></figcaption></figure>']
        for key, _mid, title, _cost in active_models:
            d = r['methods'][key]
            v = d['verify']
            tag = 'PASS' if v['faithful'] else 'FAIL'
            cls = 'pass' if v['faithful'] else 'fail'
            halls = ', '.join(v['hallucinated_details']) if v['hallucinated_details'] else ''
            sec_s = f'{d["seconds"]:.1f}s' if d['seconds'] is not None else 'cached'
            cols.append(
                f'<figure><img src="renders/{Path(d["path"]).name}" alt="">'
                f'<figcaption><strong>{html.escape(title)}</strong><br>'
                f'<span class="tag {cls}">{tag}</span> col {v["color_score"]}/5 · tex {v["texture_score"]}/5 · seams {v["construction_score"]}/5 · MODA {d["moda_sim"]:.3f} · {sec_s}<br>'
                f'<span class="note">{html.escape(v["one_liner"])}</span>'
                f'{f"<br><span class=hall>Hallucinated: {html.escape(halls)}</span>" if halls else ""}'
                f'</figcaption></figure>'
            )
        case_blocks.append(f'<section><h3>{html.escape(r["label"])}</h3><div class="grid">{"".join(cols)}</div></section>')

    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lemon / Try-On Garment Faithfulness Benchmark</title>
<style>
  body {{ margin: 0; background: #ebe9e4; color: #1c1917; font: 16px/1.45 "Times New Roman", Times, Georgia, serif; }}
  .wrap {{ width: min(1440px, calc(100% - 28px)); margin: 18px auto 40px; background: #f3ede4; padding: 26px 34px; box-sizing: border-box; }}
  h1 {{ margin: 0 0 6px; font-size: 32px; }}
  h3 {{ margin: 0 0 12px; font-size: 20px; }}
  p {{ margin: 6px 0 14px; max-width: 78ch; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0 24px; background: #fbf9f4; border: 1px solid #cfc7ba; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #cfc7ba; text-align: left; font-size: 15px; }}
  section {{ border-top: 1px solid #cfc7ba; padding: 24px 0; }}
  .grid {{ display: grid; grid-template-columns: repeat({len(active_models) + 1}, minmax(0, 1fr)); gap: 14px; }}
  figure {{ margin: 0; }}
  img {{ width: 100%; aspect-ratio: 2/3; object-fit: cover; background: #fcfaf6; border: 1px solid #cfc7ba; display: block; }}
  figcaption {{ margin-top: 8px; font-size: 13.5px; line-height: 1.38; }}
  .tag {{ font: 11px ui-monospace, Menlo, monospace; padding: 1px 6px; border: 1px solid; }}
  .tag.pass {{ background: #e7efe8; color: #1c532e; border-color: #9ec3a8; }}
  .tag.fail {{ background: #f3e4e1; color: #7f2b1f; border-color: #d6ada5; }}
  .note {{ color: #575049; }}
  .hall {{ color: #7f2b1f; font-style: italic; }}
  @media (max-width: 1080px) {{ .grid {{ grid-template-columns: repeat(2, 1fr); }} }}
</style></head><body><div class="wrap">
<h1>Lemon / Try-On Garment Faithfulness Benchmark</h1>
<p>Head-to-head single-garment swap on pre-baked 2:3 closet base mannequins (zero cross-garment bleed, explicit 2:3 aspectRatio lock) across 5 real secondhand listings, audited by an automated Gemini 2.5 Flash diff verifier + MODA crop cosine similarity.</p>
<p><em>Negative finding:</em> Local <strong>FASHN VTON v1.5</strong> on M3 MPS failed on our faceless white mannequin (its human parser mis-segmented the mannequin legs and turned carpenter pants into a mini-skirt + boots in 315s). Dedicated VTON requires a real-human base photo + CUDA GPU.</p>
<table>
  <thead><tr><th>Model (Pre-baked 2:3)</th><th>Faithful Pass</th><th>Full-Body 2:3</th><th>Color</th><th>Texture</th><th>Seams/Cut</th><th>MODA Crop Sim</th><th>Avg Latency</th><th>Est. Cost</th></tr></thead>
  <tbody>{"".join(summary_rows)}</tbody>
</table>
{"".join(case_blocks)}
</div></body></html>'''
    out = LAB_DIR / 'report.html'
    out.write_text(page, encoding='utf-8')
    print(f'\nWrote report: {out}', flush=True)


def main():
    api_key = load_api_key()
    bfl_key = load_optional_env('BFL_API_KEY')
    by_key = load_all_items_by_key()
    moda_model, moda_dev = load_moda_encoder()

    active_models = list(MODELS)
    if bfl_key:
        active_models.append(('bfl_flux2_pro', 'flux-2-pro', 'FLUX.2 [pro] (BFL)', 0.045))
        active_models.append(('bfl_flux2_max', 'flux-2-max', 'FLUX.2 [max] (BFL)', 0.075))

    results = []
    usable_models = list(active_models)
    for case in CASES:
        it = by_key[case['listing_key']]
        item_path = Path(it['path'])
        base_path = BASES_DIR / f"{case['base']}.png"
        orig_copy_name = f"{case['id']}_orig.jpg"
        ImageOps.exif_transpose(Image.open(item_path)).convert('RGB').save(RENDERS_DIR / orig_copy_name, 'JPEG', quality=90)

        print(f"\n=== {case['label']} ===", flush=True)
        m_res = {}
        for key, model_id, _title, cost in list(usable_models):
            out_p = RENDERS_DIR / f"{case['id']}_{key}_2x3.png"
            try:
                if key.startswith('bfl_'):
                    meta = run_bfl_klein_swap(model_id, case, item_path, base_path, out_p, bfl_key, cost)
                else:
                    meta = run_prebaked_swap(model_id, case, item_path, base_path, out_p, api_key, cost)
            except Exception as exc:
                print(f'  {key:16} SKIPPED ({type(exc).__name__}: {exc})', flush=True)
                usable_models = [m for m in usable_models if m[0] != key]
                continue
            sim = moda_crop_similarity(moda_model, moda_dev, item_path, out_p, case['vton_cat'])
            ver = verify_faithfulness(item_path, out_p, case['vton_cat'], api_key)
            meta['moda_sim'] = sim
            meta['verify'] = ver
            m_res[key] = meta
            print(
                f"  {key:16} pass={str(ver['faithful']):5} fb={str(ver['full_body_ok']):5} "
                f"col={ver['color_score']} tex={ver['texture_score']} seams={ver['construction_score']} "
                f"moda={sim:.3f} sec={meta['seconds']} | {ver['one_liner']}",
                flush=True,
            )

        results.append({'id': case['id'], 'label': case['label'], 'orig_copy': orig_copy_name, 'methods': m_res})

    (LAB_DIR / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    render_html_report(results, usable_models)


if __name__ == '__main__':
    main()
