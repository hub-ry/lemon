"""Thin HTTP router and facade for the Lemon local Explore application."""
import argparse
import json
import mimetypes
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lemon_app.catalog import CatalogIndex  # noqa: E402
from lemon_app.config import (  # noqa: E402
    BIBLE_PATH,
    CLOSET_DIR,
    DB_PATH,
    LENS_CROP_DIR,
    STATIC_DIR,
    load_optional_env,
    load_style_config,
)
from lemon_app.critic import restore_reviews  # noqa: E402
from lemon_app.providers import VisionProviders  # noqa: E402
from lemon_app.ranking import FeedEngine  # noqa: E402
from lemon_app.requests_queue import RequestQueue  # noqa: E402
from lemon_app.storage import ProspectStore  # noqa: E402


class LemonApp:
    """Thin facade wiring storage, catalog, feed ranking, and inference providers."""

    def __init__(self, demo=False, db_path=DB_PATH, demo_dir=None):
        self.lock = threading.Lock()
        self.demo = demo
        self.style_cfg = load_style_config()
        self.store = ProspectStore(db_path=db_path)
        self.catalog = CatalogIndex(self.style_cfg, demo=demo, demo_dir=demo_dir)
        self.feed = FeedEngine(self.catalog, self.store, self.style_cfg)
        # Demo verdicts and renders must never land in the real caches.
        demo_cache = Path(demo_dir or ROOT / '.cache/demo_images')
        self.requests = RequestQueue((demo_cache if demo else ROOT / '.cache') / 'grokbot/requests')
        cache_dirs = {'snapshot_cache': demo_cache / 'snapshots', 'mannequin_cache': demo_cache / 'mannequins'} if demo else {}
        self.providers = VisionProviders(
            self.catalog,
            self.store,
            self.style_cfg,
            api_key='' if demo else load_optional_env('GEMINI_API_KEY'),
            bfl_key='' if demo else load_optional_env('BFL_API_KEY'),
            bible=BIBLE_PATH.read_text() if BIBLE_PATH.is_file() else '',
            **cache_dirs,
        )

        restore_reviews(self.providers)

    def reload_catalog(self):
        with self.lock:
            self.catalog.reload()
            self.feed = FeedEngine(self.catalog, self.store, self.style_cfg)
            restore_reviews(self.providers)
        return {'ok': True, 'total_items': len(self.catalog.items), 'cohorts': self.catalog.cohorts}


def make_handler(app: LemonApp):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, obj, status=HTTPStatus.OK):
            raw = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self):
            n = int(self.headers.get('Content-Length', '0') or '0')
            return json.loads(self.rfile.read(n).decode('utf-8')) if n > 0 else {}

        def _send_file(self, path, cache='public, max-age=3600'):
            p = Path(path)
            if not p.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            raw = p.read_bytes()
            ctype = mimetypes.guess_type(str(p))[0] or 'application/octet-stream'
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', cache)
            self.end_headers()
            self.wfile.write(raw)

        def _check_host(self):
            """Block DNS rebinding on both GET and POST requests."""
            port = self.server.server_port
            allowed_hosts = {f'127.0.0.1:{port}', f'localhost:{port}', '127.0.0.1', 'localhost'}
            host = (self.headers.get('Host') or '').strip().lower()
            if host not in allowed_hosts:
                self._json({'ok': False, 'error': 'Forbidden host'}, HTTPStatus.FORBIDDEN)
                return False
            return True

        def do_GET(self):
            if not self._check_host():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ('/', '/index.html'):
                return self._send_file(STATIC_DIR / 'index.html', cache='no-store')
            if path in ('/architecture', '/architecture.html'):
                return self._send_file(STATIC_DIR / 'architecture.html', cache='no-store')
            if path.startswith('/static/'):
                return self._send_file(STATIC_DIR / Path(path).name, cache='no-store')
            if path == '/api/flagged':
                return self._json({'items': app.catalog.get_flagged_items()})
            if path == '/api/threads':
                return self._json({'threads': app.store.get_threads()})
            if path == '/api/boards':
                return self._json(app.feed.boards.describe())
            if path == '/api/requests':
                return self._json({'requests': app.requests.recent()})
            if path == '/api/feed':
                key = qs.get('request_id', [''])[0]
                try:
                    request = app.requests.get(key) if key else None
                except ValueError as exc:
                    return self._json({'error': str(exc)}, HTTPStatus.BAD_REQUEST)
                q = qs.get('q', [''])[0]
                cat = qs.get('category', [''])[0]
                mp_raw = qs.get('max_price', [''])[0]
                price_mode = qs.get('price_mode', ['bands'])[0]
                if mp_raw == 'bands':
                    max_price, price_mode = None, 'bands'
                elif mp_raw == '':
                    max_price, price_mode = None, 'any'
                else:
                    max_price, price_mode = float(mp_raw), 'flat'
                strict_fit = qs.get('strict_fit', ['1'])[0] != '0'
                seed_raw = qs.get('seed_id', [''])[0]
                seed_id = int(seed_raw) if seed_raw.isdigit() else None
                return self._json(app.feed.query_feed(
                    q=q, request=request, category=cat, max_price=max_price, price_mode=price_mode,
                    strict_fit=strict_fit, seed_id=seed_id,
                    inspo_id=qs.get('inspo_id', [''])[0], lens_id=qs.get('lens_id', [''])[0],
                    board=qs.get('board', [''])[0],
                    cohort=qs.get('cohort', ['all'])[0],
                    gems_only=qs.get('gems', ['0'])[0] == '1',
                ))
            if path == '/api/blind_queue':
                mp_raw = qs.get('max_price', [''])[0]
                max_price = float(mp_raw) if mp_raw else None
                return self._json(app.feed.get_blind_queue(cohort_id=qs.get('cohort', [''])[0], max_price=max_price))
            if path == '/api/cohort_metrics':
                return self._json(app.feed.get_cohort_metrics(cohort_id=qs.get('cohort', [''])[0]))
            if path == '/api/peak_outfits':
                return self._json(app.providers.peak_gallery())
            if path == '/api/closet':
                return self._json(app.feed.get_closet_and_profile())
            if path.startswith('/api/snapshot/'):
                self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
                self.send_header('Allow', 'POST')
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                raw = json.dumps({'ok': False, 'error': 'Use POST /api/snapshot/<id>'}).encode('utf-8')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path.startswith('/api/similar/'):
                sid = path.split('/')[-1]
                if not sid.isdigit() or int(sid) not in app.catalog.by_id:
                    return self._json({'error': 'not_found'}, HTTPStatus.NOT_FOUND)
                mp_raw = qs.get('max_price', ['bands'])[0]
                if mp_raw == 'bands':
                    max_price, price_mode = None, 'bands'
                elif mp_raw == '':
                    max_price, price_mode = None, 'any'
                else:
                    max_price, price_mode = float(mp_raw), 'flat'
                strict_fit = qs.get('strict_fit', ['1'])[0] != '0'
                return self._json(app.feed.get_similar_board(
                    int(sid), max_price=max_price, price_mode=price_mode, strict_fit=strict_fit,
                ))
            if path.startswith('/photo/item/'):
                sid = path.split('/')[-1]
                if sid.isdigit() and int(sid) in app.catalog.by_id:
                    return self._send_file(app.catalog.by_id[int(sid)]['path'])
                return self.send_error(HTTPStatus.NOT_FOUND)
            if path.startswith('/photo/closet/'):
                return self._send_file(CLOSET_DIR / Path(path).name)
            if path.startswith('/photo/inspo/'):
                for item in [*app.catalog.inspo, *app.feed.boards.photos.values()]:
                    if item['photo'] == path:
                        return self._send_file(item['path'])
                return self.send_error(HTTPStatus.NOT_FOUND)
            if path.startswith('/photo/mannequin/'):
                return self._send_file(app.providers.mannequin_cache / Path(path).name, cache='no-store')
            if path.startswith('/photo/lens/'):
                return self._send_file(LENS_CROP_DIR / Path(path).name)
            self.send_error(HTTPStatus.NOT_FOUND)

        def _check_post_security(self):
            """Block cross-origin browser POSTs, no-cors text/plain triggers, and DNS rebinding."""
            if not self._check_host():
                return False
            host = self.headers['Host'].strip().lower()
            origin = (self.headers.get('Origin') or '').strip().lower()
            if origin != f'http://{host}' or not host.endswith(f':{self.server.server_port}'):
                self._json({'ok': False, 'error': 'Forbidden origin'}, HTTPStatus.FORBIDDEN)
                return False
            ctype = (self.headers.get('Content-Type') or '').split(';', 1)[0].strip().lower()
            if ctype != 'application/json':
                self._json({'ok': False, 'error': 'Content-Type must be application/json'}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                return False
            return True

        def do_POST(self):
            if not self._check_post_security():
                return
            path = urlparse(self.path).path
            body = self._read_body()
            if path in ('/api/boards', '/api/boards/select'):
                try:
                    with app.lock:
                        if path == '/api/boards':
                            app.feed.boards.add(body.get('url'))
                        else:
                            app.feed.boards.select(body.get('urls'))
                        return self._json(app.feed.boards.describe())
                except ValueError as exc:
                    return self._json({'error': str(exc)}, HTTPStatus.BAD_REQUEST)
                except Exception:
                    return self._json({'error': 'Could not import this board. Check Pinterest access and try again.'},
                                      HTTPStatus.BAD_GATEWAY)
            if path.startswith('/api/snapshot/'):
                sid = path.split('/')[-1]
                if not sid.isdigit() or int(sid) not in app.catalog.by_id:
                    return self._json({'error': 'not_found'}, HTTPStatus.NOT_FOUND)
                check_live = bool(body.get('check_live', True))
                return self._json(app.providers.get_or_build_snapshot(int(sid), check_live=check_live))
            if path == '/api/prospect':
                lk = body.get('listing_key', '')
                board = body.get('board', 'Dark')
                app.store.save_prospect(lk, board=board, note=body.get('note', ''))
                return self._json({'ok': True, 'listing_key': lk, 'board': board})
            if path == '/api/unprospect':
                lk = body.get('listing_key', '')
                app.store.remove_prospect(lk)
                return self._json({'ok': True, 'listing_key': lk})
            if path == '/api/dismiss':
                lk = body.get('listing_key', '')
                app.store.dismiss_item(lk)
                return self._json({'ok': True, 'listing_key': lk})
            if path == '/api/unflag':
                lk = body.get('listing_key', '')
                app.catalog.unflag_item(lk)
                return self._json({'ok': True, 'listing_key': lk})
            if path == '/api/threads':
                try:
                    t = app.store.create_thread(
                        body.get('emoji', '✨'), body.get('name', ''),
                        body.get('keywords', ''), body.get('vibe_note', ''),
                    )
                    return self._json({'ok': True, 'thread': t})
                except ValueError as exc:
                    return self._json({'ok': False, 'error': str(exc)}, HTTPStatus.BAD_REQUEST)
            if path == '/api/threads/delete':
                app.store.delete_thread(body.get('slug', ''))
                return self._json({'ok': True})
            if path == '/api/requests':
                try:
                    record = app.requests.submit(body.get('text'))
                except ValueError as exc:
                    return self._json({'error': str(exc)}, HTTPStatus.BAD_REQUEST)
                app.store.log_session(record['text'], '', None)
                return self._json(record)
            if path == '/api/session':
                app.store.log_session(body.get('preface', ''), body.get('category', ''), body.get('max_price'))
                return self._json({'ok': True})
            if path == '/api/mannequin':
                keys = body.get('prospect_keys') or []
                if keys:
                    owned = body.get('closet_ids') or []
                    saved = app.store.get_prospects_map()
                    if (len(keys) > 3 or len(owned) > 2 or
                            any(key not in saved or key not in app.catalog.by_key for key in keys)):
                        return self._json({'ok': False, 'error': 'Check your selection. Choose up to 3 prospects and 2 owned pieces.'})
                    return self._json(app.providers.generate_multi_item_mannequin(
                        [app.catalog.by_key[key]['id'] for key in keys], closet_ids=owned,
                        shoe_style=body.get('shoes') or 'black leather lug-sole derbies', backend=body.get('backend') or 'bfl_4b',
                    ))
                return self._json(app.providers.generate_mannequin(
                    item_id=body.get('item_id'),
                    closet_ids=body.get('closet_ids') or [],
                    shoe_style=body.get('shoes') or 'black leather lug-sole derbies',
                    backend=body.get('backend') or '',
                ))
            if path == '/api/peak_outfits/delete':
                deleted = app.store.delete_peak(body.get('peak_id'), app.providers.mannequin_cache, encode=not app.demo)
                return self._json({'ok': deleted})
            if path == '/api/peak_outfits':
                item_ids = body.get('item_ids') or []
                if item_ids:
                    pool = [app.catalog.by_id[int(i)] for i in item_ids if int(i) in app.catalog.by_id]
                else:
                    pool = app.feed.query_feed(price_mode='bands', limit=24)['items']
                return self._json(app.providers.generate_peak_outfits(
                    pool,
                    max_outfits=min(4, max(1, int(body.get('max_outfits', 3)))),
                    render=bool(body.get('render', True)),
                    backend=body.get('backend') or 'nb_pro',
                ))
            if path == '/api/cohort_vote':
                app.store.save_cohort_vote(
                    body.get('cohort_id', ''), body.get('listing_key', ''),
                    body.get('label', -1), arm=body.get('arm', ''),
                    prospect_board=body.get('prospect_board', ''),
                    presented_idx=body.get('presented_idx'),
                    elapsed_ms=body.get('elapsed_ms'),
                )
                return self._json({'ok': True})
            if path == '/api/lens':
                img_data = body.get('image', '')
                if not img_data:
                    return self._json({'ok': False, 'error': 'image is required'}, HTTPStatus.BAD_REQUEST)
                try:
                    return self._json(app.feed.register_lens_upload(
                        img_data, label=body.get('label', 'Uploaded photo'), slot=body.get('slot', 'auto'),
                    ))
                except Exception as exc:
                    return self._json({'ok': False, 'error': f'{type(exc).__name__}: {exc}'}, HTTPStatus.BAD_REQUEST)
            if path == '/api/click':
                lk = body.get('listing_key', '')
                app.store.record_click(lk, unsaved=body.get('outcome') == 'unsaved')
                return self._json({'ok': True, 'session_clicks': len(app.store.get_recent_clicks(10))})
            if path == '/api/liveness/sweep':
                prospects = list(app.store.get_prospects_map().keys())
                return self._json(app.providers.sweep_liveness(prospects))
            if path == '/api/cohort/reload':
                return self._json(app.reload_catalog())
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


class _LemonHTTPServer(ThreadingHTTPServer):
    # Default ThreadingHTTPServer backlog is 5, which drops connections under concurrent bursts.
    request_queue_size = 128
    daemon_threads = True


def create_server(port=8767, demo=False, db_path=DB_PATH, demo_dir=None):
    app = LemonApp(demo=demo, db_path=db_path, demo_dir=demo_dir)
    return _LemonHTTPServer(('127.0.0.1', port), make_handler(app)), app


def serve(port, demo=False):
    server, _ = create_server(port=port, demo=demo)
    mode = ' (demo)' if demo else ''
    print(f'Lemon Pinterest Explorer{mode} live at http://127.0.0.1:{port}/', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--demo', action='store_true', help='Run with self-contained synthetic demo data')
    args = parser.parse_args()
    serve(args.port, demo=args.demo)
