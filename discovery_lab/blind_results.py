"""Paired, stratified bootstrap of the historical Dec 29 rankers."""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

MODELS = ('full', 'moda', 'siglip')


def private_cohort():
    from lemon_app.catalog import CatalogIndex
    from lemon_app.config import DB_PATH, load_style_config
    from lemon_app.discovery_ops import combine_rank_score, diversify_feed

    catalog = CatalogIndex(load_style_config())
    with sqlite3.connect(f'file:{DB_PATH}?mode=ro', uri=True) as db:
        votes = dict(db.execute("SELECT listing_key, label FROM cohort_votes WHERE cohort_id='dec29'"))
    items = [it for it in catalog.items if it['cohort'] == 'dec29' and votes.get(it['listing_key']) in (-1, 1)]
    labels = np.array([votes[it['listing_key']] == 1 for it in items])
    if (len(items), labels.sum()) != (1894, 171):
        raise ValueError('Expected the original 1,894 rated listings with 171 likes.')
    # Preserve the historical deal term, which differs from live Big Brother ranking.
    full = np.array([combine_rank_score(
        it['taste_score'], catalog.inspo_affinity[it['id']],
        (it.get('deal') or {}).get('boost', 0), catalog.rank_weights,
    ) for it in items])
    ranks = {'full': rankdata(-full)}
    for model in ('moda', 'siglip'):
        ranks[model] = rankdata([-it['frozen_' + model] for it in items])
    order = diversify_feed([(float(full[i]), dict(it, row=i)) for i, it in enumerate(items)],
                           limit=50, vectors=catalog.vectors, max_cat_run=1, max_brand_run=1)
    diverse = np.full(len(items), len(items))
    for pos, it in enumerate(order, 1):
        diverse[it['row']] = pos
    return dict(like=labels, **ranks, diverse=diverse,
                outerwear=np.array([it['category'] == 'outerwear' for it in items]))


def interval(samples):
    return np.round([samples[0], *np.percentile(samples[1:], [2.5, 97.5])], 6).tolist()


def evaluate(data, draws=5000, seed=7):
    y = np.asarray(data['like'])
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if not len(pos) or not len(neg) or len(pos) + len(neg) != len(y) or len(y) < 50:
        raise ValueError('Need at least 50 binary labels with both classes represented.')
    rng = np.random.default_rng(seed)
    # Row zero holds the observed sample. All models use the same resampled listings.
    auc = {name: np.empty(draws + 1) for name in MODELS}
    for start in range(0, draws + 1, 64):
        count = min(64, draws + 1 - start)
        indices = np.hstack([rng.choice(group, (count, len(group))) for group in (pos, neg)])
        if start == 0:
            indices[0] = np.r_[pos, neg]
        for name in MODELS:
            # Mann-Whitney AUC, giving tied scores half credit.
            ranks = rankdata(-data[name][indices], axis=1, method='average')
            wins = ranks[:, :len(pos)].sum(axis=1) - len(pos) * (len(pos) + 1) / 2
            auc[name][start:start + count] = wins / (len(pos) * len(neg))
    result = {'n': len(y), 'likes': len(pos), 'draws': draws, 'seed': seed}
    for name in (*MODELS, 'diverse'):
        order = np.argsort(data[name], kind='stable')
        result[name] = {'likes20': int(y[order[:20]].sum()), 'likes50': int(y[order[:50]].sum()),
                        'outerwear30': int(data['outerwear'][order[:30]].sum())}
        if name in auc:
            result[name]['auc'] = interval(auc[name])
    for base in ('moda', 'siglip'):
        result['full_minus_' + base] = interval(auc['full'] - auc[base])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='CSV with like, full, moda, siglip, outerwear, diverse. Rank 1 is best.')
    args = parser.parse_args()
    sample = np.genfromtxt(args.input, names=True, delimiter=',') if args.input else private_cohort()
    print(json.dumps(evaluate(sample), indent=2))
