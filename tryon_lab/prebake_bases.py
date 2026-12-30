"""Pre-bake fixed closet base mannequins once so candidate try-on is a clean 1-garment swap."""
import base64
import json
import ssl
import urllib.request
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / '.cache/discovery/tryon_lab/bases'
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLOSET_DIR = Path('/Volumes/EXTREME/lemon-refs/closet')
STYLE_CFG = ROOT / 'personal_style.json'
SSL_CTX = ssl.create_default_context(cafile=certifi.where())
IMAGE_MODEL = 'gemini-3-pro-image'


def load_api_key():
    for line in (ROOT / '.env').read_text().splitlines():
        if line.startswith('GEMINI_API_KEY='):
            return line.split('=', 1)[1].strip().strip('"').strip("'")
    raise RuntimeError('GEMINI_API_KEY missing')


def render_base(name, closet_files, outfit_spec, api_key, force=False):
    out_path = OUT_DIR / f'{name}.png'
    if out_path.is_file() and not force:
        print(f'Cached {out_path}')
        return out_path
    cfg = json.loads(STYLE_CFG.read_text()) if STYLE_CFG.exists() else {}
    figure = cfg.get('mannequin_figure', 'faceless matte off-white mannequin-style male figure')

    parts = []
    for i, (fname, desc) in enumerate(closet_files, 1):
        p = CLOSET_DIR / fname
        parts.append({'inlineData': {'mimeType': 'image/jpeg', 'data': base64.b64encode(p.read_bytes()).decode('ascii')}})
        outfit_spec = outfit_spec.replace(f'{{IMG{i}}}', f'Image {i} ({desc})')

    prompt = (
        f"Generate ONE vertical 2:3 portrait full-body editorial studio fashion catalog photograph of a {figure} "
        "standing straight facing forward with arms relaxed slightly away from the body (clear silhouette for virtual try-on) "
        "head-to-toe against a clean warm light-stone studio backdrop (#ebe9e4).\n"
        f"Outfit:\n{outfit_spec}\n"
        "Crisp even studio lighting, full body from top of head to bottom of shoes with comfortable margin, zero text or watermarks."
    )
    parts.append({'text': prompt})
    payload = {
        'contents': [{'role': 'user', 'parts': parts}],
        'generationConfig': {
            'responseModalities': ['IMAGE'],
            'imageConfig': {'aspectRatio': '2:3'},
        },
    }
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{IMAGE_MODEL}:generateContent?key={api_key}'
    req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=75, context=SSL_CTX) as resp:
        body = json.loads(resp.read().decode('utf-8'))
    img_part = next(p for p in body['candidates'][0]['content']['parts'] if 'inlineData' in p)
    out_path.write_bytes(base64.b64decode(img_part['inlineData']['data']))
    print(f'Rendered {out_path} ({out_path.stat().st_size}B)')
    return out_path


def main():
    api_key = load_api_key()
    # Base 1: Black Nike Tech loose pants + plain white tee + black lug derbies (for trying on ANY top/jacket)
    render_base(
        'base_black_pants',
        [('02_nike_tech_black_pants.jpg', 'baggy black crinkled technical nylon woven pants with elastic gathered waistband, long black taped vertical thigh zip pockets, and articulated wide knees')],
        '- Top: plain heavyweight relaxed white crewneck t-shirt\n'
        '- Bottoms: {IMG1} - MUST be genuine loose baggy lightweight crinkled technical nylon track/woven pants (elastic waist, long matte taped vertical side zips, articulated knee panels, wide swishy drape pooling lightly over shoes - NOT chinos or dress slacks)\n'
        '- Shoes: clean matte black leather lug-sole derbies',
        api_key,
    )
    # Base 2: Olive Nike Tech loose pants + plain white tee + brown suede clogs (for trying on ANY top/jacket)
    render_base(
        'base_olive_pants',
        [('03_nike_tech_olive_pants.jpg', 'baggy dark olive-green crinkled technical nylon woven pants with elastic gathered waistband, long dark taped vertical thigh zip pockets, and articulated wide knees')],
        '- Top: plain heavyweight relaxed white crewneck t-shirt\n'
        '- Bottoms: {IMG1} - MUST be genuine loose baggy lightweight crinkled technical nylon track/woven pants (elastic waist, long matte dark taped vertical side zips, articulated knee panels, wide swishy drape pooling lightly over shoes - NOT chinos or dress slacks)\n'
        '- Shoes: dark brown suede Birkenstock Boston style clogs',
        api_key,
    )
    # Base 3: Charcoal fleece snap pullover + neutral black straight trousers + black derbies (for trying on ANY pants!)
    render_base(
        'base_charcoal_top',
        [('06_charcoal_snap_pullover_XL.jpg', 'dark charcoal heathered mock-neck snap fleece pullover')],
        '- Top: {IMG1} over a peeking white tee hem\n'
        '- Bottoms: plain smooth matte black relaxed straight trousers\n'
        '- Shoes: clean matte black leather lug-sole derbies',
        api_key,
    )


if __name__ == '__main__':
    main()
