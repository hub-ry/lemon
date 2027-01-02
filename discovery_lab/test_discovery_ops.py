"""Unit tests for pricing bands, size normalization, nudges, brand discovery, and closet recipes."""
from lemon_app import discovery_ops as ops
from lemon_app.filters import deterministic_reject_reason


def test_category_price_bands_allow_outerwear_above_40():
    jacket = {'price': 120.0, 'brand': 'Carhartt', 'title': 'Vintage Canvas Work Jacket', 'size': 'XL'}
    assert deterministic_reject_reason(jacket) is None
    assert deterministic_reject_reason(jacket, max_price=40.0) == 'over_budget'
    tee = {'price': 70.0, 'brand': 'Carhartt', 'title': 'Heavyweight Pocket Tee', 'size': 'XL'}
    assert deterministic_reject_reason(tee) == 'over_budget'


def test_phia_deal_signal_badges():
    med = {'carhartt': (100.0, 12)}
    steal = ops.compute_deal_signal(55.0, 'Carhartt', med)
    assert steal['badge'] == 'STEAL' and steal['pct_diff'] == -45 and steal['boost'] > 0
    high = ops.compute_deal_signal(145.0, 'Carhartt', med)
    assert high['badge'] == 'HIGH' and high['boost'] < 0
    assert ops.compute_deal_signal(50.0, 'UnknownBrand', med) is None


def test_beni_size_normalization():
    assert ops.normalize_size('W34 L34')['canonical'] == '34x34'
    assert ops.normalize_size("Men's Large / 42")['canonical'] == 'L'
    assert ops.normalize_size('EU 52')['canonical'] == 'XL'
    assert ops.normalize_size('LT')['canonical'] == 'L Tall'
    assert deterministic_reject_reason({'price': 30.0, 'brand': 'Pendleton', 'title': 'Wool Shirt', 'size': 'EU 46'}) == 'wrong_size'


def test_daydream_parse_nudge():
    n = ops.parse_nudge('wide dark wool pants under $120 no denim')
    assert n['max_price'] == 120.0
    assert n['category'] == 'pants'
    assert 'denim' in n['exclude']
    assert 'wool' in n['include']
    assert 'charcoal' in n['expanded']


def test_lens_brand_discovery_highlights_new_brands():
    items = [
        {'id': 0, 'brand': 'Woolrich'},
        {'id': 1, 'brand': 'Woolrich'},
        {'id': 2, 'brand': 'Carhartt'},
        {'id': 3, 'brand': 'Unbranded'},
    ]
    scores = [0.91, 0.88, 0.90, 0.95]
    med = {'woolrich': (42.0, 8), 'carhartt': (68.0, 20)}
    found = ops.discover_brands_for_scores(items, scores, med, seen_brands={'carhartt'})
    assert found[0]['brand'] == 'Woolrich'
    assert found[0]['is_new'] is True
    assert found[0]['median_price'] == 42.0
    car = next(b for b in found if b['brand'] == 'Carhartt')
    assert car['is_new'] is False


def test_alta_outfit_recipes():
    closet = {
        'tech_black_pants': {'id': 'tech_black_pants'},
        'tech_olive_pants': {'id': 'tech_olive_pants'},
        'duluth_henley': {'id': 'duluth_henley'},
        'charcoal_snap': {'id': 'charcoal_snap'},
        'yzy_zipup': {'id': 'yzy_zipup'},
        'oakley_fleece': {'id': 'oakley_fleece'},
    }
    recipes = ops.suggest_outfit_recipes({'category': 'outerwear', 'title': 'Olive Sherpa Parka'}, closet)
    assert len(recipes) == 3
    assert recipes[0]['closet_ids'] == ['tech_black_pants']
    assert recipes[0]['prebaked'] is True


def test_diversify_feed_prevents_jacket_wall():
    import numpy as np

    scored = []
    # Simulate strong outerwear logit bias: 25 jackets with high raw scores + 15 pants/knits/tops with lower raw scores.
    for i in range(25):
        scored.append((3.0 - i * 0.05, {'id': i, 'category': 'outerwear', 'brand': f'J{i % 5}'}))
    for i in range(10):
        scored.append((0.8 - i * 0.05, {'id': 100 + i, 'category': 'pants', 'brand': f'P{i % 5}'}))
    for i in range(8):
        scored.append((0.7 - i * 0.05, {'id': 200 + i, 'category': 'knits', 'brand': f'K{i % 4}'}))
    for i in range(8):
        scored.append((0.6 - i * 0.05, {'id': 300 + i, 'category': 'tops', 'brand': f'T{i % 4}'}))

    top = ops.diversify_feed(scored, limit=20)
    cats = [it['category'] for it in top]
    assert cats.count('outerwear') <= 9
    assert cats.count('pants') >= 2
    assert cats.count('knits') >= 3
    assert cats.count('tops') >= 3
    # No two consecutive cards share a category when other categories are available.
    assert all(cats[i] != cats[i + 1] for i in range(12))

    # Multi-interest max-pool rewards matching ANY distinct anchor strongly.
    items_v = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    items_v = items_v / np.linalg.norm(items_v, axis=1, keepdims=True)
    anchors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    scores = ops.multi_interest_scores(items_v, anchors, top_m=1)
    assert scores[0] > 0.99 and scores[1] > 0.99


def test_visual_mmr_splits_near_duplicate_backdrops():
    import numpy as np

    # Items 0 and 1 have nearly identical vectors (e.g. same Photoroom seller template), item 2 is distinct.
    vecs = np.array([
        [1.0, 0.0],
        [0.99, 0.14],
        [0.0, 1.0],
    ], dtype=np.float32)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    scored = [
        (2.0, {'id': 0, 'category': 'outerwear', 'brand': 'A'}),
        (1.95, {'id': 1, 'category': 'pants', 'brand': 'B'}),
        (1.85, {'id': 2, 'category': 'knits', 'brand': 'C'}),
    ]
    top = ops.diversify_feed(scored, limit=3, vectors=vecs, mmr_threshold=0.84)
    # Visual MMR pushes near-duplicate item 1 behind distinct item 2.
    assert [it['id'] for it in top] == [0, 2, 1]


def test_big_brother_quip_prioritizes_fit_then_price():
    fit_bad = ops.build_big_brother_quip({
        'reject_reason': 'short_inseam', 'size': '34x30',
        'deal': {'badge': 'STEAL', 'pct_diff': -50, 'median': 80.0},
    })
    assert fit_bad['tone'] == 'warn' and 'inseam' in fit_bad['text'].lower()

    over = ops.build_big_brother_quip({
        'brand': 'Barbour', 'deal': {'badge': 'HIGH', 'pct_diff': 40, 'median': 100.0},
    })
    assert over['tone'] == 'warn' and 'overpriced' in over['text'].lower()

    steal = ops.build_big_brother_quip({
        'brand': 'Pendleton', 'deal': {'badge': 'STEAL', 'pct_diff': -45, 'median': 60.0},
    })
    assert steal['tone'] == 'buy' and 'steal' in steal['text'].lower()


def test_presentation_audit_flags_rank_ordered_queue():
    import numpy as np

    n = 80
    # Top-first queue: score falls with position, likes and dwell time fall off late.
    ordered = [(i, 1500 - 10 * i, int(i < 20), float(n - i)) for i in range(n)]
    audit = ops.presentation_audit(ordered)
    assert audit['score_position_spearman'] < -0.9
    assert audit['quarters'][0]['like_rate'] > audit['quarters'][-1]['like_rate']
    assert audit['quarters'][0]['median_ms'] > audit['quarters'][-1]['median_ms']

    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    shuffled = [(int(pos), 1000, lbl, score) for pos, (_, _, lbl, score) in zip(perm, ordered, strict=True)]
    assert abs(ops.presentation_audit(shuffled)['score_position_spearman']) < 0.3


def test_presentation_audit_skips_votes_without_position():
    votes = [(None, None, 1, 0.5)] * 20 + [(i, 900, 0, 0.1 * i) for i in range(4)]
    assert ops.presentation_audit(votes) is None


def test_presentation_audit_handles_ties():
    votes = [(i, None, 1, i // 4) for i in range(8)]
    assert ops.presentation_audit(votes)['score_position_spearman'] == 0.8729
    assert ops.presentation_audit([(0, None, 1, i) for i in range(8)])['score_position_spearman'] is None
