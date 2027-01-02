"""Shared-code pipeline ablation, p50/p95/p99 scaling, and live HTTP concurrency benchmark."""
import concurrent.futures
import json
import sqlite3
import statistics
import sys
import threading
import time
import tracemalloc
import urllib.request
from collections import Counter

import numpy as np
from extract import OUT, ROOT
from policy import fit
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from lemon_app.discovery_ops import (
    combine_rank_score,
    compute_deal_signal,
    diversify_feed,
    fit_meta_ranker,
    infer_category,
    multi_interest_scores,
)
from lemon_app.filters import deterministic_reject_reason

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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

    # Shared production meta-ranker (zero clipping, zero train/serve skew).
    weights = fit_meta_ranker(cmb_nb[:n], inspo_aff[:n], deal_boosts[:n], y[:n], fit)
    with threadpool_limits(limits=1):
        s_raw_test = fit(cmb_raw[:n], y[:n]).decision_function(cmb_raw[n:])
        s_nb_test = fit(cmb_nb[:n], y[:n]).decision_function(cmb_nb[n:])

    truth = y[n:]
    test_items = items_all[n:]
    inspo_te = inspo_aff[n:]
    deal_te = deal_boosts[n:]
    s_learned = np.array([
        combine_rank_score(float(s_nb_test[i]), float(inspo_te[i]), float(deal_te[i]), weights)
        for i in range(len(truth))
    ])

    print('=== Shared unclipped OOF meta-ranker (Dec 19 train, used identically in prod) ===')
    print(f"  weights={weights}\n")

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
        eval_ranker('5. learned_prod (shared)', yt, s_learned[mask], it_sub)
        eval_ranker('6. learned_prod + diversify', yt, s_learned[mask], it_sub, diversify=True, vectors=cmb_raw)
        print()

    return cmb_raw, inspo_mat


def _pct_summary(times_ms):
    arr = np.array(times_ms, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95)), float(np.percentile(arr, 99))


def run_scaling_benchmark(real_vecs, real_anchors):
    """Benchmark warm-up + p50/p95/p99 latency & peak memory on realistic perturbed catalog embeddings."""
    print('=== Realistic-Distribution Scaling Benchmark (5 warmups, 100 runs <=10K / 15 runs 100K) ===')
    rng = np.random.default_rng(42)
    cats = ['outerwear', 'pants', 'knits', 'tops', 'accessories']
    brands = [f'Brand{i}' for i in range(60)]
    anchors = real_anchors if len(real_anchors) else normalize(rng.standard_normal((52, real_vecs.shape[1])).astype(np.float32))

    for n in (1_000, 10_000, 100_000):
        # Bootstrap real catalog embeddings with small unit-sphere noise so MMR density matches production.
        idx = rng.integers(0, len(real_vecs), size=n)
        noise = rng.normal(0.0, 0.03, size=(n, real_vecs.shape[1])).astype(np.float32)
        vecs = normalize(real_vecs[idx] + noise)
        scores = rng.standard_normal(n).astype(np.float32)
        scored = [
            (float(scores[i]), {'id': i, 'category': cats[i % len(cats)], 'brand': brands[i % len(brands)]})
            for i in range(n)
        ]

        for _ in range(5):
            diversify_feed(scored, limit=80, vectors=vecs)

        mi_times, div_times = [], []
        runs = 100 if n <= 10_000 else 15
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = multi_interest_scores(vecs, anchors, top_m=3)
            mi_times.append((time.perf_counter() - t0) * 1000)

            t1 = time.perf_counter()
            _ = diversify_feed(scored, limit=80, vectors=vecs)
            div_times.append((time.perf_counter() - t1) * 1000)

        # Measure peak Python allocation separately so tracemalloc hooks do not skew latency.
        tracemalloc.start()
        _ = multi_interest_scores(vecs, anchors, top_m=3)
        _ = diversify_feed(scored, limit=80, vectors=vecs)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        mi50, mi95, _ = _pct_summary(mi_times)
        d50, d95, d99 = _pct_summary(div_times)
        vec_mb = vecs.nbytes / (1024 * 1024)
        peak_mb = peak_bytes / (1024 * 1024)
        print(
            f'  N={n:7,d} ({runs:3d} runs) | vecs={vec_mb:5.1f} MB | peak_alloc={peak_mb:5.1f} MB | '
            f'multi_interest p50={mi50:5.1f}ms p95={mi95:5.1f}ms | '
            f'diversify p50={d50:5.1f}ms p95={d95:5.1f}ms p99={d99:5.1f}ms'
        )
    print()


def run_dec29_full_eval():
    """Evaluate frozen base models vs. full production OOF ranker and post-diversity feed on untouched dec29."""
    from lemon_app.server import LemonApp

    app = LemonApp(demo=False)
    cat = app.catalog
    votes = app.store.get_cohort_votes_map('dec29')
    if not votes:
        return
    y, items_sub, s_sig, s_mod, s_cmb, s_inspo, s_prod = [], [], [], [], [], [], []
    for idx, it in enumerate(cat.items):
        if it.get('cohort') != 'dec29':
            continue
        v = votes.get(it['listing_key'])
        if isinstance(v, dict):
            v = v.get('label')
        if v not in (-1, 1):
            continue
        y.append(1 if v == 1 else 0)
        items_sub.append(it)
        s_sig.append(float(it.get('frozen_siglip', 0.0)))
        s_mod.append(float(it.get('frozen_moda', 0.0)))
        cmb = float(it.get('taste_score', 0.0))
        ins = float(cat.inspo_affinity[idx]) if idx < len(cat.inspo_affinity) else 0.0
        deal = float((it.get('deal') or {}).get('boost', 0.0))
        s_cmb.append(cmb)
        s_inspo.append(ins)
        s_prod.append(combine_rank_score(cmb, ins, deal, cat.rank_weights))

    y = np.array(y)
    print(f'=== Full Production Pipeline on Untouched dec29 Blind Cohort (n={len(y)}, likes={y.sum()}, base={y.mean()*100:.2f}%) ===')
    eval_ranker('1. inspo_maxpool only', y, np.array(s_inspo), items_sub)
    eval_ranker('2. frozen_siglip', y, np.array(s_sig), items_sub)
    eval_ranker('3. frozen_moda', y, np.array(s_mod), items_sub)
    eval_ranker('4. frozen_combo (taste)', y, np.array(s_cmb), items_sub)
    eval_ranker('5. full_prod (OOF weights)', y, np.array(s_prod), items_sub)
    eval_ranker('6. full_prod + diversify', y, np.array(s_prod), items_sub, diversify=True, vectors=cat.vectors)
    print()


def run_http_benchmark(seq_n=1000, conc_n=1000):
    """Benchmark actual end-to-end HTTP GET /api/feed sequential and 8-way concurrent tail latency."""
    from lemon_app.server import create_server

    server, _ = create_server(port=0, demo=False)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    url = f'http://127.0.0.1:{port}/api/feed?max_price=bands'
    try:
        for _ in range(10):
            with urllib.request.urlopen(url, timeout=10) as resp:
                resp.read()

        seq_ms = []
        for _ in range(seq_n):
            t0 = time.perf_counter()
            with urllib.request.urlopen(url, timeout=10) as resp:
                resp.read()
            seq_ms.append((time.perf_counter() - t0) * 1000)
        s50, s95, s99 = _pct_summary(seq_ms)

        def fetch_one(_):
            t0 = time.perf_counter()
            with urllib.request.urlopen(url, timeout=10) as resp:
                resp.read()
            return (time.perf_counter() - t0) * 1000

        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            conc_ms = list(pool.map(fetch_one, range(conc_n)))
        wall_s = time.perf_counter() - t_start
        c50, c95, c99 = _pct_summary(conc_ms)
        rps = len(conc_ms) / wall_s
        print('=== End-to-End HTTP GET /api/feed Benchmark (live catalog) ===')
        print(f'  Sequential ({seq_n} reqs):    p50={s50:5.1f}ms  p95={s95:5.1f}ms  p99={s99:5.1f}ms')
        print(f'  8-Concurrent ({conc_n} reqs):  p50={c50:5.1f}ms  p95={c95:5.1f}ms  p99={c99:5.1f}ms  throughput={rps:5.1f} req/s')
    finally:
        server.shutdown()
        server.server_close()


if __name__ == '__main__':
    cmb_raw, inspo_mat = run_ablation()
    run_dec29_full_eval()
    run_scaling_benchmark(cmb_raw, inspo_mat)
    run_http_benchmark()
