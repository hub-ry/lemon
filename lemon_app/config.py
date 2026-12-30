"""Paths, model constants, and local style/env configuration for Lemon."""
import json
import os
import ssl
import sys
from datetime import datetime, timezone
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'discovery_lab') not in sys.path:
    sys.path.insert(0, str(ROOT / 'discovery_lab'))

from extract import OUT  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / 'static'
DB_PATH = Path(os.environ.get('LEMON_DB_PATH', str(ROOT / 'lemon_prospects.sqlite')))
BIBLE_PATH = Path(os.environ.get('LEMON_BIBLE_PATH', str(ROOT / 'taste_bible.md')))
STYLE_CONFIG_PATH = Path(os.environ.get('LEMON_STYLE_PATH', str(ROOT / 'personal_style.json')))
CLOSET_DIR = Path(os.environ.get('LEMON_CLOSET_DIR', '/Volumes/EXTREME/lemon-refs/closet'))
INSPO_DIR = Path(os.environ.get('LEMON_INSPO_DIR', '/Volumes/EXTREME/lemon-refs/inspo'))

SNAPSHOT_CACHE = OUT / 'snapshots'
MANNEQUIN_CACHE = OUT / 'mannequins'
BASES_DIR = OUT / 'tryon_lab/bases'
COHORTS_DIR = OUT / 'cohorts'
LENS_CROP_DIR = OUT / 'lens_crops'
LENS_CROP_DIR.mkdir(parents=True, exist_ok=True)

SSL_CTX = ssl.create_default_context(cafile=certifi.where())
TEXT_MODEL = 'gemini-2.5-flash'
IMAGE_MODEL_FAST = 'gemini-3.1-flash-lite-image'
IMAGE_MODEL_PRO = 'gemini-3-pro-image'
BFL_ENDPOINTS = {
    'bfl_pro': 'https://api.bfl.ai/v1/flux-2-pro',
    'bfl_4b': 'https://api.bfl.ai/v1/flux-2-klein-4b',
    'bfl_9b': 'https://api.bfl.ai/v1/flux-2-klein-9b',
    'bfl_2x2': 'https://api.bfl.ai/v1/flux-2-pro',
}

PREBAKED_BASES = {
    ('tops', 'tech_black_pants'): 'base_black_pants.png',
    ('knits', 'tech_black_pants'): 'base_black_pants.png',
    ('outerwear', 'tech_black_pants'): 'base_black_pants.png',
    ('tops', 'tech_olive_pants'): 'base_olive_pants.png',
    ('knits', 'tech_olive_pants'): 'base_olive_pants.png',
    ('outerwear', 'tech_olive_pants'): 'base_olive_pants.png',
    ('pants', 'charcoal_snap'): 'base_charcoal_top.png',
}

DEFAULT_THREADS = [
    {
        'slug': 'dark',
        'emoji': '🖤',
        'name': 'Dark',
        'keywords': 'black charcoal wool coat overcoat trench pleated trousers pinstripe herringbone turtleneck scarf derby loafer knit',
        'vibe_note': 'Dark monochrome tailoring and drape - black wool coats, wide pleated dark trousers, moody scarves, black leather derbies.',
    },
    {
        'slug': 'dark-gorp',
        'emoji': '🌲',
        'name': 'Dark Gorp',
        'keywords': 'nylon tech technical anorak shell parka fleece sherpa oakley acg salomon barbour olive moss sage cargo windbreaker',
        'vibe_note': 'Stealth dark outdoor and technical layers - loose nylon pants, sage/olive anoraks, high-pile sherpa fleeces, matte shells.',
    },
    {
        'slug': 'indie',
        'emoji': '📼',
        'name': 'Indie',
        'keywords': 'canvas tan camel brown work jacket carhartt plaid flannel button-down crewneck ringer tee vintage faded parka',
        'vibe_note': 'Relaxed vintage everyday wear - faded canvas jackets over plaid collars, boxy washed crewnecks, layered tees.',
    },
    {
        'slug': 'wholesome',
        'emoji': '🧶',
        'name': 'Wholesome',
        'keywords': 'woolrich pendleton llbean eddie bauer merino knit cardigan henley corduroy flannel shearling earth scarf warm',
        'vibe_note': 'Warm, approachable heritage textures - heavy wool knits, tactile sherpa, earth tones, and clean classic layers.',
    },
]

DEFAULT_STYLE_CONFIG = {
    'mannequin_figure': 'faceless matte off-white mannequin-style male figure',
    'archetype': 'Dark · Dark Gorp · Indie · Wholesome',
    'what_it_says': 'Personal style notes are stored locally in personal_style.json (gitignored).',
    'body_rules': 'Configured locally in personal_style.json and taste_bible.md.',
    'gaps': [],
    'closet': [],
}


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')


def load_optional_env(key_name, root=ROOT):
    if key_name in os.environ and os.environ[key_name].strip():
        return os.environ[key_name].strip()
    env_p = Path(root) / '.env'
    if not env_p.is_file():
        return ''
    for line in env_p.read_text().splitlines():
        if line.startswith(f'{key_name}='):
            return line.split('=', 1)[1].strip().strip('"').strip("'")
    return ''


def load_style_config(path=STYLE_CONFIG_PATH):
    cfg = dict(DEFAULT_STYLE_CONFIG)
    p = Path(path)
    if p.is_file():
        cfg.update(json.loads(p.read_text()))
    return cfg
