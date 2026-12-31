"""Benchmark HopitAI/moda-fashion-distilled against SigLIP on Dec 19 -> Dec 23."""
import json
import sys

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from lemon_app.config import OUT
from lemon_app.filters import fit

REPO_ID = 'HopitAI/moda-fashion-distilled'
CACHE = OUT / 'moda.npz'


def encode_moda(rows):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import SiglipVisionConfig, SiglipVisionModel
    from discovery_lab.siglip import convert

    weights_path = hf_hub_download(repo_id=REPO_ID, filename='open_clip_model.safetensors')
    raw = load_file(weights_path)
    state = convert(raw)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = SiglipVisionModel(SiglipVisionConfig()).vision_model.eval()
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    print(f'Loaded {REPO_ID} strictly on {device}', file=sys.stderr, flush=True)

    outputs = []
    with torch.inference_mode():
        for i in range(0, len(rows), 32):
            imgs = [
                ImageOps.exif_transpose(Image.open(r['path']))
                .convert('RGB')
                .resize((224, 224), Image.Resampling.BICUBIC)
                for r in rows[i:i + 32]
            ]
            x = torch.tensor(np.stack(imgs), dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1
            out = model(x.to(device)).pooler_output.cpu().numpy()
            outputs.append(out)
            if i % 256 == 0:
                print(f'Encoded {i}/{len(rows)}', file=sys.stderr, flush=True)
    return np.vstack(outputs)


def load_or_encode(rows):
    ids = [r['digest'] for r in rows]
    if CACHE.exists():
        cached = np.load(CACHE)
        if np.array_equal(cached['ids'], ids):
            return normalize(cached['x'])
    x = encode_moda(rows)
    np.savez_compressed(CACHE, x=x, ids=ids)
    return normalize(x)


def bootstrap_delta(y_true, s_a, s_b, metric_fn, n_boot=1000, seed=7):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        deltas.append(metric_fn(yt, s_b[idx]) - metric_fn(yt, s_a[idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(np.mean(deltas)), float(lo), float(hi)


def eval_scores(name, truth, s, prices):
    order = np.argsort(-s)
    auc = roc_auc_score(truth, s)
    ap = average_precision_score(truth, s)
    ndcg20 = ndcg_score([truth], [s], k=20)
    l20 = int(truth[order[:20]].sum())
    l50 = int(truth[order[:50]].sum())
    p20 = np.nanmedian(prices[order[:20]])
    p50 = np.nanmedian(prices[order[:50]])
    print(f'{name:16} AUC={auc:.3f}  AP={ap:.3f}  NDCG@20={ndcg20:.3f}  L@20={l20:2d}  L@50={l50:2d}  med$20=${p20:5.1f}  med$50=${p50:5.1f}')
    return {'auc': auc, 'ap': ap, 'ndcg20': ndcg20, 'l20': l20, 'l50': l50}


def main():
    data = np.load(OUT / 'photos.npz')
    rows = json.loads(str(data['rows']))
    siglip = normalize(np.load(OUT / 'siglip.npz')['x'])
    text = normalize(np.load(OUT / 'text.npz')['x'])
    moda = load_or_encode(rows)

    times = np.array([r['voted_at'] for r in rows])
    n = next(i for i, t in enumerate(times) if t[:10] == times[-1][:10])
    y = np.array([int(r['label'] == 1) for r in rows])
    truth = y[n:]
    test_rows = rows[n:]
    prices = np.array([float(r['price']) if r.get('price') is not None else np.nan for r in test_rows])

    vectors = {
        'siglip': siglip,
        'moda': moda,
        'siglip+moda': normalize(np.hstack([siglip, moda])),
        'moda+text': normalize(np.hstack([moda, text])),
    }

    print(f'Split: train={n} (Dec 19), test={len(truth)} (Dec 23), test_likes={truth.sum()}')
    print('\n=== Overall (All 527 Dec 23 items) ===')
    scores = {}
    for name, x in vectors.items():
        scores[name] = fit(x[:n], y[:n]).decision_function(x[n:])
        eval_scores(name, truth, scores[name], prices)

    # Paired bootstrap CI: MODA vs SigLIP
    print('\n=== Paired Bootstrap 95% CI (MODA - SigLIP) ===')
    d_auc, lo_auc, hi_auc = bootstrap_delta(truth, scores['siglip'], scores['moda'], roc_auc_score)
    d_ap, lo_ap, hi_ap = bootstrap_delta(truth, scores['siglip'], scores['moda'], average_precision_score)
    d_ndcg, lo_ndcg, hi_ndcg = bootstrap_delta(
        truth, scores['siglip'], scores['moda'], lambda yt, sc: ndcg_score([yt], [sc], k=20)
    )
    print(f'Delta ROC-AUC: {d_auc:+.3f}  95% CI [{lo_auc:+.3f}, {hi_auc:+.3f}]')
    print(f'Delta AP:      {d_ap:+.3f}  95% CI [{lo_ap:+.3f}, {hi_ap:+.3f}]')
    print(f'Delta NDCG@20: {d_ndcg:+.3f}  95% CI [{lo_ndcg:+.3f}, {hi_ndcg:+.3f}]')

    # Cross-split near-duplicate audit (cosine > 0.95)
    sim_siglip = siglip[n:] @ siglip[:n].T
    sim_moda = moda[n:] @ moda[:n].T
    dup_siglip = sim_siglip.max(axis=1) > 0.95
    dup_moda = sim_moda.max(axis=1) > 0.95
    dup_any = dup_siglip | dup_moda
    print('\n=== Near-Duplicate Audit (train-test cosine > 0.95) ===')
    print(f'Flagged test items: siglip={dup_siglip.sum()}, moda={dup_moda.sum()}, union={dup_any.sum()} (likes among flagged={truth[dup_any].sum()})')
    clean = ~dup_any
    for name in ('siglip', 'moda', 'siglip+moda'):
        eval_scores(name + ' (clean)', truth[clean], scores[name][clean], prices[clean])

    # Per-source AUC
    print('\n=== Per-Source ROC-AUC ===')
    for source in ('vinted', 'depop'):
        mask = np.array([r['listing_key'].startswith(source + ':') for r in test_rows])
        if len(np.unique(truth[mask])) == 2:
            print(f'{source:8} (n={mask.sum()}, likes={truth[mask].sum()}):', {
                k: round(float(roc_auc_score(truth[mask], v[mask])), 3) for k, v in scores.items()
            })

    # Hard budget ceiling gates
    print('\n=== Hard Price Ceiling Gates (Must-Pass Budget Filter) ===')
    for cap in (25, 40, 60):
        mask = np.isfinite(prices) & (prices <= cap)
        yt = truth[mask]
        print(f'\nBudget <= ${cap} (pool={mask.sum()}, likes={yt.sum()}, base_rate={yt.mean():.1%}):')
        for name in ('siglip', 'moda', 'siglip+moda'):
            s = scores[name][mask]
            o = np.argsort(-s)
            k20 = min(20, len(yt))
            k50 = min(50, len(yt))
            print(f'  {name:14} AUC={roc_auc_score(yt, s):.3f}  L@{k20}={yt[o[:k20]].sum():2d}/{k20}  L@{k50}={yt[o[:k50]].sum():2d}/{k50}')

    # Rank comparison & Top 5 False Positives
    rank_s = np.argsort(np.argsort(-scores['siglip'])) + 1
    rank_m = np.argsort(np.argsort(-scores['moda'])) + 1
    print('\n=== Top 10 Picks: SigLIP vs MODA ===')
    for label, s in (('SigLIP', scores['siglip']), ('MODA', scores['moda'])):
        print(f'-- {label} Top 10 --')
        for pos, i in enumerate(np.argsort(-s)[:10], 1):
            r = test_rows[i]
            tag = 'LIKE' if truth[i] else 'PASS'
            p = f"${r['price']:.0f}" if r.get('price') is not None else '$?'
            print(f'  #{pos:2d} [{tag}] {p:>5} | {r["brand"][:18]:18} | {r["title"][:45]} (sig#{rank_s[i]} -> moda#{rank_m[i]})')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
