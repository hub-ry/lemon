"""Thin HTTP router and facade for the Lemon local Explore application."""

from __future__ import annotations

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

from lemon_app.api import Api, RouteError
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
from lemon_app.http_inputs import Payload, query_params, read_json  # noqa: E402
from lemon_app.providers import VisionProviders  # noqa: E402
from lemon_app.ranking import FeedEngine  # noqa: E402
from lemon_app.requests_queue import RequestQueue  # noqa: E402
from lemon_app.storage import ProspectStore  # noqa: E402


class LemonApp:
    """Thin facade wiring storage, catalog, feed ranking, and inference providers."""

    def __init__(self, demo: bool = False, db_path: Path = DB_PATH, demo_dir: Path | None = None) -> None:
        self.lock = threading.Lock()
        self.demo = demo
        self.style_cfg = load_style_config()
        self.store = ProspectStore(db_path=db_path)
        self.catalog = CatalogIndex(self.style_cfg, demo=demo, demo_dir=demo_dir)
        self.feed = FeedEngine(self.catalog, self.store, self.style_cfg)
        # Demo verdicts and renders must never land in the real caches.
        demo_cache = Path(demo_dir or ROOT / '.cache/demo_images')
        self.requests = RequestQueue((demo_cache if demo else ROOT / '.cache') / 'grokbot/requests')
        cache_dirs = (
            {'snapshot_cache': demo_cache / 'snapshots', 'mannequin_cache': demo_cache / 'mannequins'}
            if demo
            else {}
        )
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

    def reload_catalog(self) -> Payload:
        with self.lock:
            self.catalog.reload()
            self.feed = FeedEngine(self.catalog, self.store, self.style_cfg)
            restore_reviews(self.providers)
        return {'ok': True, 'total_items': len(self.catalog.items), 'cohorts': self.catalog.cohorts}


class LemonServer(ThreadingHTTPServer):
    # The default backlog of five drops connections during image bursts.
    request_queue_size = 128
    daemon_threads = True


class LemonHandler(BaseHTTPRequestHandler):
    server: ThreadingHTTPServer
    api: Api

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _json(self, obj: Payload, status: HTTPStatus = HTTPStatus.OK) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: str | Path, cache: str = 'public, max-age=3600') -> None:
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

    def _check_host(self) -> bool:
        """Block DNS rebinding on both GET and POST requests."""
        port = self.server.server_port
        allowed_hosts = {f'127.0.0.1:{port}', f'localhost:{port}', '127.0.0.1', 'localhost'}
        host = (self.headers.get('Host') or '').strip().lower()
        if host not in allowed_hosts:
            self._json({'ok': False, 'error': 'Forbidden host'}, HTTPStatus.FORBIDDEN)
            return False
        return True

    def _check_post_security(self) -> bool:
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
            self._json(
                {'ok': False, 'error': 'Content-Type must be application/json'},
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            )
            return False
        return True

    def _api_error(self, exc: ValueError | RouteError) -> None:
        if isinstance(exc, RouteError):
            self._json({'error': str(exc)}, exc.status)
        else:
            self._json({'ok': False, 'error': str(exc)}, HTTPStatus.BAD_REQUEST)

    def do_GET(self) -> None:
        if not self._check_host():
            return
        parsed = urlparse(self.path)
        if not parsed.path.startswith('/api/'):
            self._asset(parsed.path)
            return
        route = parsed.path.removeprefix('/api/')
        if route.startswith('snapshot/'):
            self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
            self.send_header('Allow', 'POST')
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(b'{"ok":false,"error":"Use POST /api/snapshot/<id>"}')
            return
        try:
            self._json(self.api.get(route, query_params(parsed.query)))
        except (ValueError, RouteError) as exc:
            self._api_error(exc)

    def do_POST(self) -> None:
        if not self._check_post_security():
            return
        path = urlparse(self.path).path
        if not path.startswith('/api/'):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        route = path.removeprefix('/api/')
        api = self.api
        try:
            if route == 'snapshot' or route.startswith('snapshot/'):
                body = read_json(self.rfile, self.headers, 'snapshot')
                sid = api.item_id(route)
                result = api.app.providers.get_or_build_snapshot(sid, check_live=body.get('check_live', True))
            else:
                action = api.actions.get(route)
                if action is None:
                    raise RouteError(HTTPStatus.NOT_FOUND, 'not_found')
                result = action(read_json(self.rfile, self.headers, route))
            self._json(result)
        except (ValueError, RouteError) as exc:
            self._api_error(exc)

    def _asset(self, path: str) -> None:
        app = self.api.app
        if path in ('/', '/index.html'):
            return self._send_file(STATIC_DIR / 'index.html', cache='no-store')
        if path in ('/architecture', '/architecture.html'):
            return self._send_file(STATIC_DIR / 'architecture.html', cache='no-store')
        if path.startswith('/static/'):
            return self._send_file(STATIC_DIR / Path(path).name, cache='no-store')
        if path.startswith('/photo/item/'):
            try:
                sid = self.api.item_id(path)
            except RouteError:
                return self.send_error(HTTPStatus.NOT_FOUND)
            return self._send_file(app.catalog.by_id[sid]['path'])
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


def make_handler(app: LemonApp) -> type[LemonHandler]:
    class Handler(LemonHandler):
        api = Api(app)

    return Handler


def create_server(
    port: int = 8767,
    demo: bool = False,
    db_path: Path = DB_PATH,
    demo_dir: Path | None = None,
) -> tuple[LemonServer, LemonApp]:
    app = LemonApp(demo=demo, db_path=db_path, demo_dir=demo_dir)
    return LemonServer(('127.0.0.1', port), make_handler(app)), app


def serve(port: int, demo: bool = False) -> None:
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
