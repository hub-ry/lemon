"""Thin HTTP router and facade for the Lemon local Explore application."""
import argparse
import json
import mimetypes
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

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
from lemon_app.http_inputs import price_filter, query_params, read_json  # noqa: E402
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
        def log_message(self, _fmt, *args):
            pass

        def _json(self, obj, status=HTTPStatus.OK):
            raw = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)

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

            if path in ('/', '/index.html'):
                return self._send_file(STATIC_DIR / 'index.html', cache='no-store')
            if path in ('/architecture', '/architecture.html'):
                return self._send_file(STATIC_DIR / 'architecture.html', cache='no-store')
            if path.startswith('/static/'):
                return self._send_file(STATIC_DIR / Path(path).name, cache='no-store')
            if path.startswith('/api/'):
                return self._get_api(path, parsed.query)
            if path.startswith('/photo/item/'):
                sid = self._item_id(path)
                if sid is not None:
                    return self._send_file(app.catalog.by_id[sid]['path'])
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

        def _get_api(self, path, query):
            if path.startswith('/api/snapshot/'):
                self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
                self.send_header('Allow', 'POST')
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"ok":false,"error":"Use POST /api/snapshot/<id>"}')
                return
            try:
                params = query_params(query)
                cohort = params.get('cohort', '')
                if path.startswith('/api/similar/'):
                    item_id = self._item_id(path)
                    if item_id is None:
                        return self._json({'error': 'not_found'}, HTTPStatus.NOT_FOUND)
                    maximum, mode = price_filter(params, 'bands')
                    return self._json(app.feed.get_similar_board(
                        item_id, max_price=maximum, price_mode=mode, strict_fit=params.get('strict_fit') != '0',
                    ))
                routes = {
                    '/api/flagged': lambda: {'items': app.catalog.get_flagged_items()},
                    '/api/threads': lambda: {'threads': app.store.get_threads()},
                    '/api/boards': app.feed.boards.describe,
                    '/api/requests': lambda: {'requests': app.requests.recent()},
                    '/api/feed': lambda: self._feed(params),
                    '/api/blind_queue': lambda: app.feed.get_blind_queue(cohort_id=cohort, max_price=price_filter(params)[0]),
                    '/api/cohort_metrics': lambda: app.feed.get_cohort_metrics(cohort),
                    '/api/peak_outfits': app.providers.peak_gallery,
                    '/api/closet': app.feed.get_closet_and_profile,
                }
                if path not in routes:
                    return self._json({'error': 'not_found'}, HTTPStatus.NOT_FOUND)
                return self._json(routes[path]())
            except ValueError as exc:
                return self._bad_request(exc)

        def _bad_request(self, exc):
            self._json({'ok': False, 'error': str(exc)}, HTTPStatus.BAD_REQUEST)

        def _item_id(self, path):
            value = path.rsplit('/', 1)[-1]
            if len(value) <= 18 and value.isdecimal() and int(value) in app.catalog.by_id:
                return int(value)
            return None

        def _feed(self, params):
            key = params.get('request_id')
            maximum, mode = price_filter(params)
            return app.feed.query_feed(
                q=params.get('q', ''), request=app.requests.get(key) if key else None,
                category=params.get('category', ''), max_price=maximum, price_mode=mode,
                strict_fit=params.get('strict_fit') != '0',
                seed_id=int(params['seed_id']) if 'seed_id' in params else None,
                inspo_id=params.get('inspo_id', ''), lens_id=params.get('lens_id', ''),
                board=params.get('board', ''), cohort=params.get('cohort', 'all'),
                gems_only=params.get('gems') == '1',
            )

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
            route = path.removeprefix('/api/')
            if not path.startswith('/api/'):
                return self.send_error(HTTPStatus.NOT_FOUND)
            if route.startswith('snapshot/'):
                route = 'snapshot'
            routes = {
                'boards': self._post_boards,
                'boards/select': self._post_boards_select,
                'snapshot': self._post_snapshot,
                'prospect': self._post_prospect,
                'unprospect': self._post_unprospect,
                'dismiss': self._post_dismiss,
                'unflag': self._post_unflag,
                'threads': self._post_threads,
                'threads/delete': self._post_threads_delete,
                'requests': self._post_requests,
                'session': self._post_session,
                'mannequin': self._post_mannequin,
                'peak_outfits/delete': self._post_peak_outfits_delete,
                'peak_outfits': self._post_peak_outfits,
                'cohort_vote': self._post_cohort_vote,
                'lens': self._post_lens,
                'click': self._post_click,
                'liveness/sweep': self._post_liveness_sweep,
                'cohort/reload': self._post_cohort_reload,
            }
            if route not in routes:
                return self._json({'error': 'not_found'}, HTTPStatus.NOT_FOUND)
            try:
                body = read_json(self.rfile, self.headers, route)
                return routes[route](body)
            except ValueError as exc:
                return self._bad_request(exc)

        def _post_boards(self, body):
            with app.lock:
                try:
                    app.feed.boards.add(body['url'])
                except ValueError:
                    raise
                except Exception:
                    return self._json({'error': 'Could not import this board. Check Pinterest access and try again.'},
                                      HTTPStatus.BAD_GATEWAY)
                return self._json(app.feed.boards.describe())

        def _post_boards_select(self, body):
            with app.lock:
                app.feed.boards.select(body['urls'])
                return self._json(app.feed.boards.describe())

        def _post_snapshot(self, body):
            sid = self._item_id(urlparse(self.path).path)
            if sid is None:
                return self._json({'error': 'not_found'}, HTTPStatus.NOT_FOUND)
            return self._json(app.providers.get_or_build_snapshot(sid, check_live=body.get('check_live', True)))

        def _post_prospect(self, body):
            lk = body.get('listing_key', '')
            board = body.get('board', 'Dark')
            app.store.save_prospect(lk, board=board, note=body.get('note', ''))
            return self._json({'ok': True, 'listing_key': lk, 'board': board})

        def _post_unprospect(self, body):
            lk = body.get('listing_key', '')
            app.store.remove_prospect(lk)
            return self._json({'ok': True, 'listing_key': lk})

        def _post_dismiss(self, body):
            lk = body.get('listing_key', '')
            app.store.dismiss_item(lk)
            return self._json({'ok': True, 'listing_key': lk})

        def _post_unflag(self, body):
            lk = body.get('listing_key', '')
            app.catalog.unflag_item(lk)
            return self._json({'ok': True, 'listing_key': lk})

        def _post_threads(self, body):
            thread = app.store.create_thread(body.get('emoji', '✨'), body['name'],
                                             body.get('keywords', ''), body.get('vibe_note', ''))
            return self._json({'ok': True, 'thread': thread})

        def _post_threads_delete(self, body):
            app.store.delete_thread(body.get('slug', ''))
            return self._json({'ok': True})

        def _post_requests(self, body):
            record = app.requests.submit(body['text'])
            app.store.log_session(record['text'], '', None)
            return self._json(record)

        def _post_session(self, body):
            app.store.log_session(body.get('preface', ''), body.get('category', ''), body.get('max_price'))
            return self._json({'ok': True})

        def _post_mannequin(self, body):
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

        def _post_peak_outfits_delete(self, body):
            deleted = app.store.delete_peak(body.get('peak_id'), app.providers.mannequin_cache, encode=not app.demo)
            return self._json({'ok': deleted})

        def _post_peak_outfits(self, body):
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

        def _post_cohort_vote(self, body):
            app.store.save_cohort_vote(
                body.get('cohort_id', ''), body.get('listing_key', ''),
                body.get('label', -1), arm=body.get('arm', ''),
                prospect_board=body.get('prospect_board', ''),
                presented_idx=body.get('presented_idx'),
                elapsed_ms=body.get('elapsed_ms'),
            )
            return self._json({'ok': True})

        def _post_lens(self, body):
            img_data = body.get('image', '')
            if not img_data:
                return self._json({'ok': False, 'error': 'image is required'}, HTTPStatus.BAD_REQUEST)
            try:
                return self._json(app.feed.register_lens_upload(
                    img_data, label=body.get('label', 'Uploaded photo'), slot=body.get('slot', 'auto'),
                ))
            except Exception as exc:
                return self._json({'ok': False, 'error': f'{type(exc).__name__}: {exc}'}, HTTPStatus.BAD_REQUEST)

        def _post_click(self, body):
            lk = body.get('listing_key', '')
            app.store.record_click(lk, unsaved=body.get('outcome') == 'unsaved')
            return self._json({'ok': True, 'session_clicks': len(app.store.get_recent_clicks(10))})

        def _post_liveness_sweep(self, body):
            prospects = list(app.store.get_prospects_map().keys())
            return self._json(app.providers.sweep_liveness(prospects))

        def _post_cohort_reload(self, body):
            return self._json(app.reload_catalog())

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
