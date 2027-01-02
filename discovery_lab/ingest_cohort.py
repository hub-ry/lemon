"""Ingest fresh scraped listings JSONL/JSON into a frozen, leak-free evaluation cohort."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sqlite3
import ssl
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import certifi
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from discovery_lab.benchmark_moda import REPO_ID as MODA_REPO, bootstrap_delta  # noqa: E402
from lemon_app.config import OUT  # noqa: E402
from lemon_app.discovery_ops import effective_max_price, infer_category, normalize_size, presentation_audit  # noqa: E402
from lemon_app.filters import deterministic_reject_reason, fit  # noqa: E402

COHORTS_DIR = OUT / 'cohorts'
EXTREME_COHORT_IMGS = Path('/Volumes/EXTREME/depop-finder-image-cache/cohorts')
SSL_CTX = ssl.create_default_context(cafile=certifi.where())
USER_AGENT = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'

_PRICE_RE = re.compile(r'([0-9]+(?:\.[0-9]+)?)')


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')


def parse_price(val):
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val) if val >= 0 else None
    m = _PRICE_RE.search(str(val).replace(',', ''))
    return float(m.group(1)) if m else None


def normalize_url(url):
    return (url or '').strip().split('?')[0].rstrip('/').lower()


def load_raw_records(input_path: Path):
    """Accept JSONL, JSON list, or {'listings': [...]} payload."""
    text = input_path.read_text(encoding='utf-8').strip()
    if not text:
        return []
    if text[0] in ('[', '{'):
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
            if isinstance(obj, dict):
                for key in ('listings', 'items', 'results', 'data'):
                    if isinstance(obj.get(key), list):
                        return [x for x in obj[key] if isinstance(x, dict)]
                return [obj]
        except json.JSONDecodeError:
            pass
    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
        except json.JSONDecodeError:
            continue
    return records


def normalize_record(raw: dict):
    if raw.get('is_sold') or raw.get('is_reserved') or raw.get('is_hidden') or raw.get('sold'):
        return None
    url = str(raw.get('url') or '').strip()
    image_url = str(raw.get('image_url') or '').strip()
    image_urls = [str(u).strip() for u in (raw.get('image_urls') or []) if str(u).strip()]
    if not image_url and image_urls:
        image_url = image_urls[0]
    if not url or not image_url:
        return None

    source = str(raw.get('source') or '').strip().lower()
    if not source:
        low = url.lower()
        for s in ('vinted', 'depop', 'ebay', 'grailed', 'poshmark'):
            if s in low:
                source = s
                break
        else:
            source = 'web'

    ext_id = str(raw.get('external_id') or raw.get('id') or '').strip()
    if not ext_id:
        ext_id = hashlib.sha256(normalize_url(url).encode()).hexdigest()[:16]
    listing_key = f'{source}:{ext_id}'

    price = parse_price(raw.get('price'))
    if price is None:
        price = parse_price(raw.get('price_display') or raw.get('price_text'))

    title = str(raw.get('title') or '').strip()
    raw_size = str(raw.get('size') or '').strip()
    norm_sz = normalize_size(raw_size)
    category = str(raw.get('category') or '').strip().lower() or infer_category(title)

    return {
        'listing_key': listing_key,
        'source': source,
        'external_id': ext_id,
        'url': url,
        'title': title,
        'brand': str(raw.get('brand') or '').strip(),
        'price': price,
        'currency': str(raw.get('currency') or 'USD').strip() or 'USD',
        'size': norm_sz['canonical'] or raw_size,
        'size_raw': raw_size,
        'category': category,
        'color': str(raw.get('color') or '').strip(),
        'condition': str(raw.get('condition') or '').strip(),
        'image_url': image_url,
        'image_urls': image_urls[:6] if image_urls else [image_url],
        'source_query': str(raw.get('source_query') or '').strip(),
        'scraped_at': str(raw.get('scraped_at') or utc_now()),
    }


def _download_one(rec, img_dir: Path, timeout_s=15.0):
    img_hash = hashlib.sha256(rec['image_url'].encode()).hexdigest()[:24]
    out_path = img_dir / f'{img_hash}.jpg'
    if out_path.exists() and out_path.stat().st_size > 2048:
        raw_bytes = out_path.read_bytes()
        return rec, str(out_path), hashlib.sha256(raw_bytes).hexdigest(), None

    req = urllib.request.Request(rec['image_url'], headers={'User-Agent': USER_AGENT})
    try:
        with urllib.request.urlopen(req, context=SSL_CTX, timeout=timeout_s) as resp:
            data = resp.read()
        if len(data) < 2048:
            return rec, None, None, 'image_too_small'
        # Validate decodable image and save normalized RGB JPEG
        from io import BytesIO
        im = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert('RGB')
        if min(im.size) < 120:
            return rec, None, None, 'image_too_low_res'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path, format='JPEG', quality=90)
        digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
        return rec, str(out_path), digest, None
    except Exception as exc:
        return rec, None, None, f'{type(exc).__name__}: {exc}'


def _encode_vit_model(rows, state_dict, batch_size=32, label='model', strip_bg=False):
    """Keep preprocessing identical to discovery_lab/siglip.py and benchmark_moda.py."""
    import torch
    from transformers import SiglipVisionConfig, SiglipVisionModel

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = SiglipVisionModel(SiglipVisionConfig()).vision_model.eval()
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    strip_fn = None
    if strip_bg:
        from discovery_lab.lens import strip_background_pil

        strip_fn = strip_background_pil
    outputs = []
    with torch.inference_mode():
        for i in range(0, len(rows), batch_size):
            imgs = []
            for r in rows[i:i + batch_size]:
                im = ImageOps.exif_transpose(Image.open(r['path'])).convert('RGB')
                if strip_fn is not None:
                    im = strip_fn(im)
                imgs.append(im.resize((224, 224), Image.Resampling.BICUBIC))
            x = torch.tensor(np.stack(imgs), dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1
            outputs.append(model(x.to(device)).pooler_output.cpu().numpy())
            if i % 256 == 0:
                print(f'[{label}] encoded {i}/{len(rows)} on {device}', file=sys.stderr, flush=True)
    return np.vstack(outputs)


def encode_both_encoders(rows, strip_bg=False):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from discovery_lab.siglip import convert

    siglip_path = next(Path.home().glob('.cache/huggingface/hub/models--timm--ViT-B-16-SigLIP/snapshots/*/open_clip_model.safetensors'))
    siglip_x = _encode_vit_model(rows, convert(load_file(siglip_path)), label='siglip', strip_bg=strip_bg)

    moda_path = hf_hub_download(repo_id=MODA_REPO, filename='open_clip_model.safetensors', local_files_only=True)
    moda_x = _encode_vit_model(rows, convert(load_file(moda_path)), label='moda', strip_bg=strip_bg)
    return siglip_x, moda_x


def resolve_embedding_mode(strip_bg=True, cache_dir=OUT, has_rembg=None):
    """Resolve one consistent embedding mode ('nobg' or 'raw') for both historical training and fresh ingest."""
    if not strip_bg:
        return 'raw'
    cache_path = Path(cache_dir)
    if not ((cache_path / 'siglip_nobg.npz').is_file() and (cache_path / 'moda_nobg.npz').is_file()):
        return 'raw'
    if has_rembg is None:
        try:
            import rembg  # noqa: F401
            has_rembg = True
        except ImportError:
            has_rembg = False
    return 'nobg' if has_rembg else 'raw'


def load_historical_train(strip_bg=True, cache_dir=OUT):
    """Return historical rated vectors + labels + seen keys/digests (aligned with resolved mode)."""
    cache_path = Path(cache_dir)
    photos = np.load(cache_path / 'photos.npz')
    hist_rows = json.loads(str(photos['rows']))
    use_nobg = strip_bg and (cache_path / 'siglip_nobg.npz').is_file() and (cache_path / 'moda_nobg.npz').is_file()
    sig_file = 'siglip_nobg.npz' if use_nobg else 'siglip.npz'
    mod_file = 'moda_nobg.npz' if use_nobg else 'moda.npz'
    siglip_hist = normalize(np.load(cache_path / sig_file)['x'])
    moda_hist = normalize(np.load(cache_path / mod_file)['x'])
    combo_hist = normalize(np.hstack([siglip_hist, moda_hist]))
    y_hist = np.array([int(r['label'] == 1) for r in hist_rows])
    seen_keys = {r['listing_key'] for r in hist_rows}
    seen_digests = {r['digest'] for r in hist_rows}

    pf_db = ROOT / 'personal_finder.sqlite'
    if pf_db.exists():
        with sqlite3.connect(f'file:{pf_db}?mode=ro', uri=True) as db:
            for (lk,) in db.execute('SELECT listing_key FROM personal_votes'):
                seen_keys.add(lk)
    return siglip_hist, moda_hist, combo_hist, y_hist, seen_keys, seen_digests


def atomic_write_cohort(out_dir: Path, rows, siglip_raw, moda_raw, manifest: dict):
    """Write cohort.npz then manifest.json via temp-file + fsync + os.replace so crashes leave no half-written cohort."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_tmp = out_dir / '.cohort.npz.tmp'
    man_tmp = out_dir / '.manifest.json.tmp'
    try:
        with open(npz_tmp, 'wb') as f:
            np.savez_compressed(
                f,
                rows=json.dumps(rows),
                siglip=np.asarray(siglip_raw, dtype=np.float32),
                moda=np.asarray(moda_raw, dtype=np.float32),
                strip_bg=np.array(bool(manifest.get('strip_bg', False))),
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(npz_tmp, out_dir / 'cohort.npz')

        with open(man_tmp, 'w', encoding='utf-8') as f:
            f.write(json.dumps(manifest, indent=2))
            f.flush()
            os.fsync(f.fileno())
        os.replace(man_tmp, out_dir / 'manifest.json')
    except BaseException:
        for p in (npz_tmp, man_tmp):
            if p.exists():
                p.unlink(missing_ok=True)
        raise


def ingest_cohort(input_path: Path, cohort_id: str, max_workers=12, strip_bg=True):
    raw_records = load_raw_records(input_path)
    evidence = {}
    sidecar = input_path.with_name('evidence.jsonl')
    if input_path.name == 'listings.jsonl' and sidecar.is_file():
        for entry in load_raw_records(sidecar):
            key = (str(entry.get('source') or '').strip().lower(), str(entry.get('external_id') or '').strip())
            if key in evidence:
                raise ValueError(f'Duplicate evidence for {key}')
            evidence[key] = entry
    if not raw_records:
        raise SystemExit(f'No JSON records found in {input_path}')

    # Resolve one mode up front so historical training and fresh ingest never mix raw and nobg spaces.
    use_nobg = resolve_embedding_mode(strip_bg=strip_bg, cache_dir=OUT) == 'nobg'
    strip_bg = use_nobg
    siglip_hist, moda_hist, combo_hist, y_hist, seen_keys, seen_digests = load_historical_train(strip_bg=use_nobg)

    # Deduplicate by listing_key and normalized URL, excluding any historically voted item
    unique = []
    seen_urls = set()
    skipped = Counter()
    for raw in raw_records:
        rec = normalize_record(raw)
        if rec is None:
            skipped['invalid_or_sold'] += 1
            continue
        nu = normalize_url(rec['url'])
        if rec['listing_key'] in seen_keys or nu in seen_urls:
            skipped['duplicate_or_already_rated'] += 1
            continue
        seen_keys.add(rec['listing_key'])
        seen_urls.add(nu)
        details = evidence.get((rec['source'], rec['external_id']), raw)
        for field in ('measurements', 'fit_status', 'conflicts', 'tag_size', 'shipping', 'description'):
            if field in details:
                rec[field] = details[field]
        unique.append(rec)

    img_base = EXTREME_COHORT_IMGS if EXTREME_COHORT_IMGS.parent.exists() else (COHORTS_DIR / '_images')
    img_dir = img_base / cohort_id
    img_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_download_one, rec, img_dir) for rec in unique]
        for fut in concurrent.futures.as_completed(futs):
            rec, path, digest, err = fut.result()
            if err or not path:
                skipped['image_download_failed'] += 1
                continue
            if digest in seen_digests:
                skipped['byte_duplicate_image'] += 1
                continue
            seen_digests.add(digest)
            rec['path'] = path
            rec['digest'] = digest
            rec['cohort'] = cohort_id
            reject_no_price = deterministic_reject_reason(
                {'price': 10.0, 'brand': rec['brand'], 'title': rec['title'], 'size': rec['size']},
                max_price=9999.0,
            )
            rec['in_size_ok'] = reject_no_price is None
            rec['reject_reason'] = reject_no_price
            rows.append(rec)

    if not rows:
        raise SystemExit(f'0 usable listings after image validation. Skipped: {dict(skipped)}')

    # Deterministic order for reproducible caches
    rows.sort(key=lambda r: r['listing_key'])

    siglip_raw, moda_raw = encode_both_encoders(rows, strip_bg=strip_bg)
    siglip_new = normalize(siglip_raw)
    moda_new = normalize(moda_raw)
    combo_new = normalize(np.hstack([siglip_new, moda_new]))

    # Freeze point-in-time scores trained ONLY on historical Dec 19-23 votes
    with threadpool_limits(limits=1):
        s_siglip = fit(siglip_hist, y_hist).decision_function(siglip_new)
        s_moda = fit(moda_hist, y_hist).decision_function(moda_new)
        s_combo = fit(combo_hist, y_hist).decision_function(combo_new)

    frozen_at = utc_now()
    for i, r in enumerate(rows):
        r['frozen_at'] = frozen_at
        r['frozen_siglip'] = round(float(s_siglip[i]), 5)
        r['frozen_moda'] = round(float(s_moda[i]), 5)
        r['frozen_combo'] = round(float(s_combo[i]), 5)

    out_dir = COHORTS_DIR / cohort_id
    prices = [r['price'] for r in rows if r['price'] is not None]
    manifest = {
        'cohort_id': cohort_id,
        'input_path': str(input_path),
        'frozen_at': frozen_at,
        'strip_bg': bool(strip_bg),
        'train_n': int(len(y_hist)),
        'train_likes': int(y_hist.sum()),
        'total_raw': len(raw_records),
        'ingested': len(rows),
        'in_size_ok': sum(1 for r in rows if r['in_size_ok']),
        'in_band_in_size': sum(
            1 for r in rows
            if r['in_size_ok'] and r['price'] is not None and r['price'] <= effective_max_price(r.get('category'))
        ),
        'price_bands': {
            'under_50': sum(1 for p in prices if p <= 50.0),
            'mid_50_120': sum(1 for p in prices if 50.0 < p <= 120.0),
            'high_120_plus': sum(1 for p in prices if p > 120.0),
        },
        'median_price': round(float(np.median(prices)), 2) if prices else None,
        'by_source': dict(Counter(r['source'] for r in rows)),
        'by_category': dict(Counter(r['category'] or 'unspecified' for r in rows)),
        'skipped': dict(skipped),
    }
    atomic_write_cohort(out_dir, rows, siglip_raw, moda_raw, manifest)
    print(json.dumps(manifest, indent=2))
    return manifest


def evaluate_cohort(cohort_id: str, db_path: Path = ROOT / 'lemon_prospects.sqlite'):
    """Evaluate frozen predictions against fresh blind votes stored in cohort_votes."""
    npz_path = COHORTS_DIR / cohort_id / 'cohort.npz'
    if not npz_path.exists():
        raise SystemExit(f'Cohort not found: {npz_path}')
    rows = json.loads(str(np.load(npz_path)['rows']))
    by_key = {r['listing_key']: r for r in rows}

    votes = {}
    arms = {}
    positions = {}
    if db_path.exists():
        with sqlite3.connect(f'file:{db_path}?mode=ro', uri=True) as db:
            columns = {r[1] for r in db.execute('PRAGMA table_info(cohort_votes)')}
            if columns:
                position = 'presented_idx' if 'presented_idx' in columns else 'NULL'
                elapsed = 'elapsed_ms' if 'elapsed_ms' in columns else 'NULL'
                for lk, label, arm, p_idx, ms in db.execute(
                    f'SELECT listing_key, label, arm, {position}, {elapsed} FROM cohort_votes WHERE cohort_id = ?',
                    (cohort_id,),
                ):
                    if lk in by_key:
                        votes[lk] = int(label)
                        arms[lk] = arm or ''
                        positions[lk] = (p_idx, ms)

    rated = [by_key[k] for k in votes]
    if len(rated) < 10:
        return {'cohort_id': cohort_id, 'rated': len(rated), 'status': 'need_at_least_10_votes'}

    y = np.array([1 if votes[r['listing_key']] == 1 else 0 for r in rated])
    s_sig = np.array([r['frozen_siglip'] for r in rated])
    s_mod = np.array([r['frozen_moda'] for r in rated])
    s_cmb = np.array([r['frozen_combo'] for r in rated])

    out = {
        'cohort_id': cohort_id,
        'rated': int(len(y)),
        'likes': int(y.sum()),
        'base_rate': round(float(y.mean()), 4),
        'models': {},
        'arm_precision': {},
    }
    if len(np.unique(y)) == 2:
        for name, sc in [('siglip', s_sig), ('moda', s_mod), ('siglip+moda', s_cmb)]:
            order = np.argsort(-sc)
            k20 = min(20, len(y))
            k50 = min(50, len(y))
            out['models'][name] = {
                'auc': round(float(roc_auc_score(y, sc)), 4),
                'ap': round(float(average_precision_score(y, sc)), 4),
                'ndcg20': round(float(ndcg_score([y], [sc], k=k20)), 4),
                f'likes_at_{k20}': int(y[order[:k20]].sum()),
                f'likes_at_{k50}': int(y[order[:k50]].sum()),
            }
        d_auc, lo_auc, hi_auc = bootstrap_delta(y, s_sig, s_mod, roc_auc_score, n_boot=1000)
        d_ndcg, lo_ndcg, hi_ndcg = bootstrap_delta(
            y, s_sig, s_mod, lambda yt, sp: ndcg_score([yt], [sp], k=min(20, len(yt))), n_boot=1000
        )
        out['moda_vs_siglip_ci'] = {
            'auc_delta': [round(d_auc, 4), round(lo_auc, 4), round(hi_auc, 4)],
            'ndcg20_delta': [round(d_ndcg, 4), round(lo_ndcg, 4), round(hi_ndcg, 4)],
        }

    # Per-arm hit rate from blind interleaved queue
    arm_totals = Counter()
    arm_likes = Counter()
    for lk, lbl in votes.items():
        a = arms.get(lk) or 'unassigned'
        arm_totals[a] += 1
        if lbl == 1:
            arm_likes[a] += 1
    for a, tot in sorted(arm_totals.items()):
        out['arm_precision'][a] = {'likes': arm_likes[a], 'n': tot, 'rate': round(arm_likes[a] / tot, 4)}

    # None for cohorts rated before presented_idx was logged.
    out['presentation_audit'] = presentation_audit([
        (*positions[lk], lbl, by_key[lk]['frozen_combo']) for lk, lbl in votes.items()
    ])

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input', nargs='?', help='Path to Grokbot JSONL/JSON dump')
    ap.add_argument('--cohort', default='dec29', help='Cohort name (default: dec29)')
    ap.add_argument('--eval', action='store_true', help='Print evaluation metrics for an existing cohort')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--no-strip-bg', action='store_true', help='Use raw listing photos instead of background-stripped embeddings')
    args = ap.parse_args()
    if args.eval:
        print(json.dumps(evaluate_cohort(args.cohort), indent=2))
    elif args.input:
        ingest_cohort(Path(args.input), args.cohort, max_workers=args.workers, strip_bg=not args.no_strip_bg)
    else:
        ap.error('Provide input JSONL path or --eval')


if __name__ == '__main__':
    main()
