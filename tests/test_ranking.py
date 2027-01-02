"""Ranking invariants checked through the HTTP API on the demo catalog."""


def keys(res):
    return [it['listing_key'] for it in res['items']]


def test_dismissed_listing_stays_out_of_feed_and_similar(demo_client):
    assert 'demo:3' in keys(demo_client.get('/api/feed?max_price=bands'))
    assert 'demo:3' in keys(demo_client.get('/api/similar/0?max_price=bands'))

    demo_client.post('/api/dismiss', {'listing_key': 'demo:3'})

    assert 'demo:3' not in keys(demo_client.get('/api/feed?max_price=bands'))
    assert 'demo:3' not in keys(demo_client.get('/api/similar/0?max_price=bands'))
    assert 'demo:3' not in keys(demo_client.get('/api/feed?max_price=bands&q=charcoal+sweater'))


def test_flagged_listing_hidden_everywhere_until_unflagged(demo_client):
    demo_client.app.catalog.by_key['demo:1']['auth'] = {'label': 'AI_GENERATED', 'confidence': 90}

    assert 'demo:1' not in keys(demo_client.get('/api/feed?max_price=bands'))
    assert 'demo:1' not in keys(demo_client.get('/api/similar/2?max_price=bands'))
    assert 'demo:1' not in keys(demo_client.get('/api/blind_queue?cohort=demo'))

    demo_client.post('/api/unflag', {'listing_key': 'demo:1'})

    assert 'demo:1' in keys(demo_client.get('/api/feed?max_price=bands'))


def test_flat_price_cap_and_strict_fit(demo_client):
    capped = demo_client.get('/api/feed?max_price=50&category=pants')
    assert keys(capped) and all(it['price'] <= 50 for it in capped['items'])
    assert 'demo:6' not in keys(capped)

    demo_client.app.catalog.by_key['demo:2']['in_size_ok'] = False
    assert 'demo:2' not in keys(demo_client.get('/api/feed?category=pants&max_price=bands'))
    assert 'demo:2' in keys(demo_client.get('/api/feed?category=pants&max_price=bands&strict_fit=0'))


def test_click_pulls_clicked_look_up_the_feed(demo_client):
    before = keys(demo_client.get('/api/feed?category=pants&max_price=bands'))
    assert before[-1] == 'demo:6'

    for _ in range(3):
        demo_client.post('/api/click', {'listing_key': 'demo:6'})

    after = keys(demo_client.get('/api/feed?category=pants&max_price=bands'))
    assert after.index('demo:6') < before.index('demo:6')


def test_most_recent_click_gets_full_weight(demo_client):
    demo_client.post('/api/click', {'listing_key': 'demo:1'})
    demo_client.post('/api/click', {'listing_key': 'demo:8'})

    engine = demo_client.app.feed
    clicks = engine.store.get_recent_clicks(limit=10)
    signals = engine._build_session_signals({}, clicks)
    mat, weights = signals.clicks, signals.weights
    vectors = demo_client.app.catalog.vectors

    assert weights[0] == 1.0 and weights[1] < 1.0
    assert (mat[0] == vectors[7]).all()


def test_saved_jacket_does_not_reorder_pants(demo_client):
    before = keys(demo_client.get('/api/feed?category=pants&max_price=bands'))
    demo_client.post('/api/prospect', {'listing_key': 'demo:1', 'board': 'Dark'})
    after = keys(demo_client.get('/api/feed?category=pants&max_price=bands'))
    assert after == before


def test_blind_queue_skips_voted_and_continues_presented_idx(demo_client):
    first = demo_client.get('/api/blind_queue?cohort=demo')
    voted = [it['listing_key'] for it in first['items'][:2]]
    for idx, lk in enumerate(voted):
        demo_client.post('/api/cohort_vote', {
            'cohort_id': 'demo', 'listing_key': lk, 'label': 0,
            'arm': 'uniform', 'presented_idx': idx, 'elapsed_ms': 800,
        })

    second = demo_client.get('/api/blind_queue?cohort=demo')
    assert second['rated'] == 2
    assert not set(voted) & set(keys(second))
    assert second['items'][0]['presented_idx'] == 2
    assert all(not lk.startswith('demo:train') for lk in keys(second))


def test_exhausted_blind_queue_keeps_budget_and_auth_filters(demo_client):
    assert demo_client.get('/api/blind_queue?max_price=1')['items'] == []
    demo_client.app.catalog.by_key['demo:5']['auth'] = {'label': 'STOCK_DROPSHIP'}
    assert demo_client.get('/api/blind_queue?max_price=30')['remaining'] == 0


def test_measured_misfit_beats_taste_in_every_recommendation(demo_client):
    item = demo_client.app.catalog.by_key['demo:2']
    item.update(taste_score=99, measurements=[dict(dimension='inseam', value=76.2, unit='cm',
                                                   source='description')])
    for path in ('/api/feed?category=pants', '/api/feed?seed_id=0', '/api/similar/0'):
        assert 'demo:2' not in keys(demo_client.get(path))
    unrestricted = demo_client.get('/api/feed?category=pants&strict_fit=0')
    assert 'inseam' in next(i for i in unrestricted['items'] if i['listing_key'] == 'demo:2')['quip']['text']
    assert 'demo:2' in keys(demo_client.get('/api/blind_queue'))


def test_unknown_and_conflicting_inseams_drop_with_an_explanation(demo_client):
    item = demo_client.app.catalog.by_key['demo:2']
    url = '/api/feed?category=pants'
    assert keys(demo_client.get(url))[0] == 'demo:2'
    for title, warning in [('Wool pants', 'inseam'), ('Wool pants 35x34', 'conflict'),
                           ('Wool pants 34x32', '32')]:
        item.update(size='W34', title=title)
        feed = demo_client.get(url)
        assert keys(feed)[0] != 'demo:2'
        match = next(i for i in feed['items'] if i['listing_key'] == 'demo:2')
        assert warning in match['quip']['text'].lower()
    item.update(title='Wool pants', measurements=[dict(dimension='inseam', value=34, unit='in',
                                                        source='description')])
    assert keys(demo_client.get(url))[0] == 'demo:2'


def test_budget_includes_known_shipping_and_tighter_search_limit(demo_client):
    item = demo_client.app.catalog.by_key['demo:2']
    item.update(shipping=10, taste_score=99)
    for path in ('/api/feed?category=pants&max_price=50&q=under+100',
                 '/api/feed?seed_id=0&max_price=50', '/api/similar/0?max_price=50'):
        assert 'demo:2' not in keys(demo_client.get(path))
    assert 'demo:2' in keys(demo_client.get('/api/feed?category=pants&max_price=52'))


def test_condition_price_and_critic_change_the_same_feed(demo_client):
    item = demo_client.app.catalog.by_key['demo:2']
    url = '/api/feed?category=pants'
    for field, value in [
        ('condition', 'Poor'),
        ('deal', dict(badge='HIGH', boost=-0.2, pct_diff=52, median=28.0, count=9)),
        ('expert', dict(verdict='PASS', score=10, one_liner='Damaged cuff')),
        ('expert', dict(verdict='MAYBE', score=55, price_verdict='OVERPRICED')),
    ]:
        prev = item.get(field)
        item[field] = value
        feed = demo_client.get(url)
        assert keys(feed)[0] != 'demo:2', field
        match = next(i for i in feed['items'] if i['listing_key'] == 'demo:2')
        assert match['quip']['tone'] == 'warn'
        assert match['taste_score'] == item['taste_score']
        assert match['purchase_adjustment'] < 0
        item[field] = prev
    demo_client.app.catalog.by_key['demo:8']['expert'] = dict(verdict='BUY', score=90, one_liner='Great cut')
    assert keys(demo_client.get(url))[0] == 'demo:8'


def test_measurement_request_follows_uncertain_piece(demo_client):
    item = demo_client.app.catalog.by_key['demo:2']
    item.update(size='W34', title='Wool pants', taste_score=99)
    for path in ('/api/feed?category=pants', '/api/similar/0'):
        card = next(i for i in demo_client.get(path)['items'] if i['listing_key'] == 'demo:2')
        assert 'inseam' in card['fit_check']['message']
        assert 'waist' not in card['fit_check']['message']
    snap = demo_client.post('/api/snapshot/1', {'check_live': False})
    assert snap['item']['fit_check'] == card['fit_check']
    item['measurements'] = [dict(dimension='inseam', value=34, unit='in', source='seller')]
    assert not demo_client.post('/api/snapshot/1', {'check_live': False})['item']['fit_check']
    item['measurements'].append(dict(dimension='flat_waist', value=15, unit='in', source='seller'))
    assert 'demo:2' not in keys(demo_client.get('/api/feed?category=pants'))


def test_jacket_asks_for_missing_dimensions_and_hides_known_misfit(demo_client):
    item = demo_client.app.catalog.by_key['demo:1']
    item['measurements'] = [dict(dimension='pit_to_pit', value=24, unit='in', source='seller')]
    check = demo_client.post('/api/snapshot/0', {'check_live': False})['item']['fit_check']
    assert 'body length' in check['message'] and 'sleeve' in check['message']
    assert 'pit-to-pit' not in check['message']
    item.update(size='XS')
    assert 'demo:1' not in keys(demo_client.get('/api/feed'))
    item.update(size='L', tag_size='XS')
    assert 'conflict' in demo_client.post('/api/snapshot/0', {'check_live': False})['item']['fit_check']['reason']


def test_unsaved_view_demotes_only_after_review_and_save_clears_it(demo_client):
    url = '/api/feed?category=pants'
    key = 'demo:2'
    demo_client.app.catalog.by_key['demo:8']['taste_score'] = 1.09
    assert keys(demo_client.get(url))[0] == key
    demo_client.post('/api/click', {'listing_key': key, 'outcome': 'unsaved'})
    after = keys(demo_client.get(url))
    assert key in after and after[0] != key
    demo_client.post('/api/prospect', {'listing_key': key})
    demo_client.post('/api/click', {'listing_key': key, 'outcome': 'unsaved'})
    assert keys(demo_client.get(url))[0] == key
    demo_client.post('/api/unprospect', {'listing_key': key})
    assert keys(demo_client.get(url))[0] == key


def test_search_requires_color_and_garment_over_stale_category(demo_client):
    app = demo_client.app
    app.catalog.by_key['demo:5']['title'] = 'Black flannel shirt'
    app.catalog.by_key['demo:7']['title'] = 'Black scarf'
    path = '/api/feed?category=accessories&q=black+shirt'
    assert keys(demo_client.get(path)) == ['demo:5']
    app.catalog.by_key['demo:5']['title'] = 'Blue flannel shirt'
    assert not keys(demo_client.get(path))


def test_lens_keeps_original_even_when_crop_says_pants(demo_client, monkeypatch, tmp_path):
    import base64
    from pathlib import Path

    from lemon_app import lens, ranking

    app = demo_client.app
    item = app.catalog.by_id[0]
    monkeypatch.setattr(ranking, 'LENS_CROP_DIR', tmp_path)
    monkeypatch.setattr(lens, 'segment_garment', lambda image, slot: (
        image.crop((0, 0, 50, 50)), {'segmented': True, 'slot': 'pants'}))
    monkeypatch.setattr(lens, '_encode_pil_batch', lambda images: app.catalog.vectors[
        [1 if image.width == 50 else 0 for image in images]])
    source = base64.b64encode(Path(item['path']).read_bytes()).decode()
    response = demo_client.post('/api/lens', {'image': 'data:image/jpeg;base64,' + source})
    path = '/api/feed?lens_id=' + response['lens_id']
    assert keys(demo_client.get(path))[0] == 'demo:1'
    assert 'demo:1' not in keys(demo_client.get(path + '&max_price=40'))
    item['in_size_ok'] = False
    assert 'demo:1' not in keys(demo_client.get(path))
    assert 'demo:1' in keys(demo_client.get(path + '&strict_fit=0'))
    assert not demo_client.get(path + '&max_price=1')['items']


def test_gems_badge_matches_eligible_positive_taste_photos(demo_client):
    item = demo_client.app.catalog.by_key['demo:4']
    assert demo_client.get('/api/feed?max_price=40')['gems_count'] == 0
    item['taste_score'] = -1
    assert demo_client.get('/api/feed?gems=1')['total'] == 0
    item['taste_score'] = 1
    assert demo_client.get('/api/feed?gems=1')['total'] == 1
    demo_client.post('/api/dismiss', {'listing_key': 'demo:4'})
    assert demo_client.get('/api/feed')['gems_count'] == 0


def test_closet_counts_historical_likes_and_passes_only(demo_client):
    # Demo has one historical like, one pass and eight unvoted listings.
    signals = demo_client.get('/api/closet')['taste_profile']['signals']
    assert signals['past_votes'] == 2
