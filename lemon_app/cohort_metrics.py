"""Evaluate blind votes against frozen scores without running ingestion."""
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score

from lemon_app.config import COHORTS_DIR, DB_PATH
from lemon_app.discovery_ops import presentation_audit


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


def evaluate_cohort(cohort_id: str, db_path: Path = DB_PATH, cohorts_dir=COHORTS_DIR):
    """Evaluate frozen predictions against fresh blind votes stored in cohort_votes."""
    npz_path = cohorts_dir / cohort_id / 'cohort.npz'
    if not npz_path.exists():
        return {'status': 'cohort_not_found', 'cohort_id': cohort_id, 'rated': 0}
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

    out: dict[str, Any] = {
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
    arm_totals: Counter[str] = Counter()
    arm_likes: Counter[str] = Counter()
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
