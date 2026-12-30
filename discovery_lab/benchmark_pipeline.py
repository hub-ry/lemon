"""Ablation study of the complete production ranking pipeline, learned weights, and scaling benchmark."""
import json
import sqlite3
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from discovery_ops import (
    compute_deal_signal,
    diversify_feed,
    effective_max_price,
    infer_category,
    multi_interest_scores,
)
from expert import deterministic_reject_reason
from extract import OUT, ROOT
from policy import fit


def load_brand_medians_strict(train_rows):
    """Compute brand medians strictly from training-time items (zero future leakage)."""
    by_b = {}
    for r in train_rows:
        b = (r.get('brand') or '').strip().lower()
        p = r.get('price')
        if b and p is not None and float(p) > 0:
            by_b.setdefault(b, []).append(float(p))
    return {b: (round(statistics.median(ps), 1), len(ps)) for b, ps in by_b.items() if len(ps) >= 3}


def load_sizes():
    sizes = {}
    pf = ROOT / 'personal_finder.sqlite'
    if pf.is_file():
        with sqlite3.connect(f'file:{pf}?mode=ro', uri=True) as db:
            for lk, sz in db.execute('SELECT listing_key, size FROM personal_votes'):
                sizes[lk] = sz or ''
    return sizes


def eval_ranker(name, truth, scores, items, diversify=False, vectors=None):
    order = np.argsort(-scores)
    auc = roc_auc_score(truth, scores)
    ap = average_precision_score(truth, scores)
    ndcg20 = ndcg_score([truth], [scores], k=min(20, len(truth)))
    l20 = int(truth[order[:20]].sum())
    l30 = int(truth[order[:30]].sum())
    l50 = int(truth[order[:50]].sum())

    if diversify:
        scored = [(float(scores[i]), {**items[i], 'local_i': i}) for i in range(len(items))]
        top30 = diversify_feed(scored, limit=30, max_cat_run=1, max_brand_run=1, vectors=vectors)
        top50 = diversify_feed(scored, limit=50, max_cat_run=1, max_brand_run=1, vectors=vectors)
        d_l30 = int(sum(truth[it['local_i']] for it in top30))
        d_l50 = int(sum(truth[it['local_i']] for it in top50))
        cats30 = Counter(it['category'] for it in top30)
        top_cat, top_cnt = cats30.most_common(1)[0]
        print(
            f'{name:28} L@30={d_l30:2d}/30 ({d_l30/30*100:4.1f}%)  L@50={d_l50:2d}/50 ({d_l50/50*100:4.1f}%)  '
            f'max_cat={top_cat}({top_cnt}/30)  cats={len(cats30)}'
        )
        return
    cats30 = Counter(items[i]['category'] for i in order[:30])
    top_cat, top_cnt = cats30.most_common(1)[0]
    print(
        f'{name:28} AUC={auc:.3f}  AP={ap:.3f}  NDCG@20={ndcg20:.3f}  '
        f'L@20={l20:2d}  L@30={l30:2d}  L@50={l50:2d}  max_cat={top_cat}({top_cnt}/30)'
    )


def run_ablation():
    data = np.load(OUT / 'photos.npz')
    rows = json.loads(str(data['rows']))
    sig_raw = normalize(np.load(OUT / 'siglip.npz')['x'])
    mod_raw = normalize(np.load(OUT / 'moda.npz')['x'])
    cmb_raw = normalize(np.hstack([sig_raw, mod_raw]))

    sig_nb = normalize(np.load(OUT / 'siglip_nobg.npz')['x'])
    mod_nb = normalize(np.load(OUT / 'moda_nobg.npz')['x'])
    cmb_nb = normalize(np.hstack([sig_nb, mod_nb]))

    inspo_p = OUT / 'inspo_vecs.npz'
    inspo_mat = np.load(inspo_p)['vecs'] if inspo_p.is_file() else np.zeros((0, cmb_raw.shape[1]), dtype=np.float32)
    inspo_aff = multi_interest_scores(cmb_raw, inspo_mat, top_m=3) if len(inspo_mat) else np.zeros(len(rows))

    times = np.array([r['voted_at'] for r in rows])
    n = next(i for i, t in enumerate(times) if t[:10] == times[-1][:10])
    y = np.array([int(r['label'] == 1) for r in rows])
    sizes = load_sizes()
    train_med = load_brand_medians_strict(rows[:n])

    items_all = []
    deal_boosts = np.zeros(len(rows), dtype=np.float64)
    in_prod_pool = np.zeros(len(rows), dtype=bool)
    for i, r in enumerate(rows):
        cat = infer_category(r.get('title', ''))
        sz = sizes.get(r['listing_key'], '')
        deal = compute_deal_signal(r.get('price'), r.get('brand'), train_med)
        deal_boosts[i] = deal['boost'] if deal else 0.0
        rej = deterministic_reject_reason(
            {'price': r.get('price'), 'brand': r.get('brand'), 'title': r.get('title'), 'size': sz, 'category': cat},
            max_price=None,
        )
        in_prod_pool[i] = rej is None
        items_all.append({
            'id': i, 'category': cat, 'brand': r.get('brand') or '', 'price': r.get('price'),
        })

    # Fit base classifiers on Dec 19, plus 5-fold out-of-fold taste scores to learn stacking weights cleanly.
    with threadpool_limits(limits=1):
        s_raw_test = fit(cmb_raw[:n], y[:n]).decision_function(cmb_raw[n:])
        s_nb_test = fit(cmb_nb[:n], y[:n]).decision_function(cmb_nb[n:])

        oof_nb = np.zeros(n, dtype=np.float64)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
        for tr, va in skf.split(cmb_nb[:n], y[:n]):
            oof_nb[va] = fit(cmb_nb[tr], y[tr]).decision_function(cmb_nb[va])

        X_tr = np.column_stack([oof_nb, inspo_aff[:n], deal_boosts[:n]])
        X_te = np.column_stack([s_nb_test, inspo_aff[n:], deal_boosts[n:]])
        scaler = StandardScaler().fit(X_tr)
        meta = LogisticRegression(C=0.5, max_iter=1000).fit(scaler.transform(X_tr), y[:n])
        s_learned = meta.decision_function(scaler.transform(X_te))
        raw_coef = meta.coef_[0] / scaler.scale_

    truth = y[n:]
    test_items = items_all[n:]
    inspo_te = inspo_aff[n:]
    deal_te = deal_boosts[n:]

    print('=== Learned meta-stacker coefficients (5-fold OOF on Dec 19, zero leakage) ===')
    print(f'  w_taste_nobg={raw_coef[0]:+.3f}  w_inspo_maxpool={raw_coef[1]:+.3f}  w_deal_boost={raw_coef[2]:+.3f}')
    print(f'  standardized coefs: taste={meta.coef_[0][0]:+.3f}  inspo={meta.coef_[0][1]:+.3f}  deal={meta.coef_[0][2]:+.3f}\n')

    for title, mask in [
        (f'Full Dec 23 test set (n={len(truth)}, likes={truth.sum()}, base={truth.mean()*100:.1f}%)', np.ones(len(truth), dtype=bool)),
        (f'Stage-0 in-size + Smart-bands pool (n={in_prod_pool[n:].sum()}, likes={truth[in_prod_pool[n:]].sum()}, base={truth[in_prod_pool[n:]].mean()*100:.1f}%)', in_prod_pool[n:]),
    ]:
        print(f'=== {title} ===')
        yt = truth[mask]
        it_sub = [test_items[i] for i in range(len(test_items)) if mask[i]]
        eval_ranker('1. combo_raw (baseline)', yt, s_raw_test[mask], it_sub)
        eval_ranker('2. combo_nobg', yt, s_nb_test[mask], it_sub)
        eval_ranker('3. inspo_maxpool only', yt, inspo_te[mask], it_sub)
        eval_ranker('4. nobg + deal_boost', yt, (s_nb_test + deal_te)[mask], it_sub)
        eval_ranker('5. hand_tuned_prod', yt, (0.65 * s_nb_test + 3.2 * inspo_te + deal_te)[mask], it_sub)
        eval_ranker('6. learned_meta_stacker', yt, s_learned[mask], it_sub)
        eval_ranker('7. hand_tuned + diversify', yt, (0.65 * s_nb_test + 3.2 * inspo_te + deal_te)[mask], it_sub, diversify=True, vectors=cmb_raw)
        eval_ranker('8. learned + diversify', yt, s_learned[mask], it_sub, diversify=True, vectors=cmb_raw)
        print()


def run_scaling_benchmark():
    print('=== Diversification & Multi-Interest Scaling Benchmark ===')
    rng = np.random.default_rng(42)
    cats = ['outerwear', 'pants', 'knits', 'tops', 'accessories']
    brands = [f'Brand{i}' for i in range(60)]
    anchors = normalize(rng.standard_normal((52, 1536)).astype(np.float32))

    for n in (1_000, 10_000, 100_000):
        vecs = normalize(rng.standard_normal((n, 1536)).astype(np.float32))
        scores = rng.standard_normal(n).astype(np.float32)
        scored = [
            (float(scores[i]), {'id': i, 'category': cats[i % len(cats)], 'brand': brands[i % len(brands)]})
            for i in range(n)
        ]

        t0 = time.perf_counter()
        _ = multi_interest_scores(vecs, anchors, top_m=3)
        t_mi = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        _ = diversify_feed(scored, limit=80, vectors=vecs)
        t_div = (time.perf_counter() - t1) * 1000

        mem_mb = vecs.nbytes / (1024 * 1024)
        print(f'  N={n:7,d} | vec_mem={mem_mb:6.1f} MB | multi_interest={t_mi:7.1f} ms | diversify_feed(limit=80)={t_div:7.1f} ms')


if __name__ == '__main__':
    run_ablation()
    run_scaling_benchmark()
