"""Integration and unit tests for the modular Lemon Explore application."""
import json
import threading
import urllib.request

from lemon_app.providers import VisionProviders
from lemon_app.server import LemonApp, create_server
from lemon_app.storage import ProspectStore


def test_prospect_store_crud_and_threads(tmp_path):
    store = ProspectStore(db_path=tmp_path / 'lemon.sqlite')
    threads = store.get_threads()
    assert len(threads) == 4
    assert {t['slug'] for t in threads} == {'dark', 'dark-gorp', 'indie', 'wholesome'}

    created = store.create_thread('🥾', 'Archive Utility', 'canvas cargo boot', 'Tough layers')
    assert created['slug'] == 'archive-utility'
    assert any(t['slug'] == 'archive-utility' for t in store.get_threads())

    store.save_prospect('demo:1', board='Dark', note='great silhouette')
    assert store.get_prospects_map()['demo:1']['board'] == 'Dark'

    store.dismiss_item('demo:1')
    assert 'demo:1' not in store.get_prospects_map()
    assert 'demo:1' in store.get_dismissed_set()

    store.save_cohort_vote('c1', 'demo:2', 1, arm='moda', prospect_board='Indie')
    assert store.get_cohort_votes_map('c1')['demo:2']['label'] == 1
    assert store.get_prospects_map()['demo:2']['board'] == 'Indie'

    store.delete_thread('archive-utility')
    assert all(t['slug'] != 'archive-utility' for t in store.get_threads())


def test_mannequin_cache_key_includes_shoe_style(tmp_path):
    app = LemonApp(demo=True, db_path=tmp_path / 'lemon.sqlite', demo_dir=tmp_path / 'imgs')
    k1 = app.providers.mannequin_cache_key('demo:1', ['tech_black_pants'], backend='nb_pro', shoe_style='black leather lug-sole derbies')
    k2 = app.providers.mannequin_cache_key('demo:1', ['tech_black_pants'], backend='nb_pro', shoe_style='dark brown suede clogs')
    k3 = app.providers.mannequin_cache_key('demo:1', ['tech_black_pants'], backend='nb_pro', shoe_style='black leather lug-sole derbies')
    assert k1 != k2
    assert k1 == k3


def test_demo_feed_bands_nudges_diversity_and_inspo_lens(tmp_path):
    app = LemonApp(demo=True, db_path=tmp_path / 'lemon.sqlite', demo_dir=tmp_path / 'imgs')

    # All feed applies smart category bands and category diversity.
    res = app.feed.query_feed(price_mode='bands')
    assert res['total'] == 8
    cats = [it['category'] for it in res['items']]
    assert 'outerwear' in cats and 'pants' in cats and 'knits' in cats

    # Conversational nudge parses price, category, and negative exclusions cleanly.
    nudge_res = app.feed.query_feed(q='wide dark wool pants under $50 no denim', price_mode='bands')
    assert nudge_res['parsed_nudge']['max_price'] == 50.0
    assert nudge_res['parsed_nudge']['category'] == 'pants'
    assert 'denim' in nudge_res['parsed_nudge']['exclude']
    assert all(it['category'] == 'pants' and it['price'] <= 50.0 for it in nudge_res['items'])
    assert all('denim' not in it['title'].lower() for it in nudge_res['items'])

    # Inspo Lens surfaces matching listings and discovers brands not yet liked.
    lens_res = app.feed.query_feed(inspo_id='demo_dark', price_mode='bands')
    assert lens_res['lens_mode'] is True
    assert lens_res['discovered_brands']
    new_brands = [b['brand'] for b in lens_res['discovered_brands'] if b['is_new']]
    assert 'Engineered Garments' in new_brands or 'L.L. Bean' in new_brands

    # Offline snapshot returns 3 closet recipes and graceful demo verdict without API keys.
    snap = app.providers.get_or_build_snapshot(0)
    assert snap['verdict']['verdict'] == 'MAYBE'
    assert len(snap['outfit_recipes']) >= 1


def test_http_server_endpoints_end_to_end(tmp_path):
    server, _ = create_server(port=0, demo=True, db_path=tmp_path / 'http.sqlite', demo_dir=tmp_path / 'imgs')
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f'http://127.0.0.1:{port}'
    try:
        with urllib.request.urlopen(f'{base}/', timeout=5) as r:
            body = r.read().decode('utf-8')
            assert '/static/styles.css' in body and '/static/app.js' in body

        for static_path in ('/static/styles.css', '/static/app.js'):
            with urllib.request.urlopen(f'{base}{static_path}', timeout=5) as r:
                assert r.status == 200 and len(r.read()) > 100

        feed = json.loads(urllib.request.urlopen(f'{base}/api/feed?max_price=bands', timeout=5).read())
        assert feed['total'] == 8 and len(feed['items']) == 8

        req = urllib.request.Request(
            f'{base}/api/prospect',
            data=json.dumps({'listing_key': 'demo:1', 'board': 'Dark'}).encode(),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        assert json.loads(urllib.request.urlopen(req, timeout=5).read())['ok'] is True

        closet = json.loads(urllib.request.urlopen(f'{base}/api/closet', timeout=5).read())
        assert len(closet['prospects']) == 1
        assert closet['prospects'][0]['board'] == 'Dark'

        snap = json.loads(urllib.request.urlopen(f'{base}/api/snapshot/0', timeout=5).read())
        assert snap['item']['prospected'] is True
    finally:
        server.shutdown()
        server.server_close()
