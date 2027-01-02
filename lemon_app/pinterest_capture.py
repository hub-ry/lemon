"""Logged-in Pinterest board capture using Playwright with a local persistent profile.

Credentials never touch this script: run `login` to sign in directly in the browser window.
Profile state and captured images stay under `.cache/pinterest/` (gitignored).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qs, urljoin, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PINTEREST_CACHE = ROOT / '.cache' / 'pinterest'
DEFAULT_PROFILE_DIR = PINTEREST_CACHE / 'profile'
DEFAULT_BOARDS_DIR = PINTEREST_CACHE / 'boards'

ALLOWED_HOSTS = {'pinterest.com', 'www.pinterest.com'}
RESERVED_FIRST_SEGMENTS = {
    'login', 'signup', 'logout', 'password', 'pin', 'ideas', 'search',
    'settings', 'today', 'explore', 'business', 'about', '_',
}
SEGMENT_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,120}$')
PINIMG_KEY_RE = re.compile(
    r'^/(?:236x|474x|736x|1200x|1200x-webp|originals)/([0-9a-fA-F]{2}/[0-9a-fA-F]{2}/[0-9a-fA-F]{2}/[0-9a-fA-F]+)\.[a-zA-Z0-9]+$'
)
RES_RANK = {
    'originals': 5,
    '1200x': 4,
    '1200x-webp': 4,
    '736x': 3,
    '474x': 2,
    '236x': 1,
}
CHALLENGE_PHRASES = (
    'verify you are human',
    'are you a robot',
    'recaptcha',
    'hcaptcha',
    'turnstile',
)
LOGIN_WALL_PHRASES = (
    'log in to see more',
    'sign up to see more',
)


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace('+00:00', 'Z')


def normalize_board_url(raw: str) -> str:
    """Validate and canonicalize a Pinterest board URL to `https://www.pinterest.com/<user>/<board>/`."""
    parsed = urlparse((raw or '').strip())
    if parsed.scheme != 'https' or parsed.netloc.lower() not in ALLOWED_HOSTS:
        raise ValueError(f'Expected an https://pinterest.com/<user>/<board>/ URL, got: {raw!r}')
    parts = [p for p in parsed.path.split('/') if p]
    if len(parts) != 2:
        raise ValueError(f'Expected exactly /<user>/<board>/ in URL path, got: {parsed.path!r}')
    user, board = parts
    if user.lower() in RESERVED_FIRST_SEGMENTS:
        raise ValueError(f'Not a user board URL: {parsed.path!r}')
    for seg in (user, board):
        if '..' in seg or not SEGMENT_RE.match(seg):
            raise ValueError(f'Invalid board URL segment: {seg!r}')
    return f'https://www.pinterest.com/{user}/{board}/'


def board_slug(url: str) -> str:
    parts = [p for p in urlparse(normalize_board_url(url)).path.split('/') if p]
    return f'{parts[0]}--{parts[1]}'.lower()


def is_allowed_image_url(url: str) -> bool:
    parsed = urlparse((url or '').strip())
    return parsed.scheme == 'https' and parsed.netloc.lower() == 'i.pinimg.com'


def canonical_pinimg_key(url: str) -> str | None:
    """Return content hash path so 236x/474x/736x/originals collapse to one pin; skips avatars."""
    if not is_allowed_image_url(url):
        return None
    m = PINIMG_KEY_RE.match(urlparse(url).path)
    return m.group(1).lower() if m else None


def _image_rank(url: str) -> int:
    if not is_allowed_image_url(url):
        return 0
    first = urlparse(url).path.lstrip('/').split('/', 1)[0]
    return RES_RANK.get(first, 0)


def _pick_best_image(images: dict) -> str:
    if not isinstance(images, dict):
        return ''
    for key in ('orig', 'originals', '1200x', '736x', '474x', '236x'):
        entry = images.get(key)
        url = entry.get('url', '') if isinstance(entry, dict) else ''
        if url and canonical_pinimg_key(url):
            return url
    for entry in images.values():
        url = entry.get('url', '') if isinstance(entry, dict) else ''
        if url and canonical_pinimg_key(url):
            return url
    return ''


def _pin_from_obj(obj: dict) -> dict | None:
    if not isinstance(obj, dict):
        return None
    if obj.get('type') not in (None, 'pin'):
        return None
    img_url = _pick_best_image(obj.get('images') or {})
    if not img_url:
        return None
    pin_id = str(obj.get('id') or '').strip()
    title = str(obj.get('grid_title') or obj.get('title') or '').strip()
    return {
        'pin_id': pin_id,
        'image_key': canonical_pinimg_key(img_url) or '',
        'image_url': img_url,
        'title': title,
    }


def _same_board(candidate: str, board_url: str) -> bool:
    try:
        return normalize_board_url(urljoin(board_url, candidate)).lower() == board_url.lower()
    except (ValueError, TypeError):
        return False


def _board_metadata(state: dict, url: str) -> dict:
    for key, board in (state.get('boards') or {}).items():
        if isinstance(board, dict) and board.get('url') and _same_board(board['url'], url):
            return {**board, 'id': str(board.get('id') or key)}
    return {}


def _board_pins(items, url: str, board_id: str, options=None) -> list[dict]:
    """A feed ID can identify pins lacking board metadata. Explicit conflicts always lose."""
    options = options or {}
    feed_id = str(options.get('board_id') or '')
    feed_url = options.get('board_url')
    if url and feed_url:
        if not _same_board(feed_url, url):
            return []
        board_id = board_id or feed_id
    if feed_id and board_id and feed_id != board_id:
        return []
    result = []
    for obj in items:
        if not isinstance(obj, dict):
            continue
        if url:
            board = obj.get('board') or {}
            if not isinstance(board, dict):
                continue
            owner_id = str(board.get('id') or obj.get('board_id') or '')
            link = board.get('url') or obj.get('board_url')
            if link and not _same_board(link, url):
                continue
            if owner_id and board_id and owner_id != board_id:
                continue
            if not (link or feed_url or (board_id and board_id in (owner_id, feed_id))):
                continue
        pin = _pin_from_obj(obj)
        if pin:
            result.append(pin)
    return result


def extract_pins_from_feed_json(payload: dict, url='', board_id='', request_options=None) -> list[dict]:
    if not isinstance(payload, dict):
        return []
    resource = payload.get('resource') or {}
    options = resource.get('options') or {}
    request_options = request_options or {}
    if (
        options.get('board_id') and request_options.get('board_id')
        and str(options['board_id']) != str(request_options['board_id'])
    ):
        return []
    if url and request_options.get('board_url') and not _same_board(request_options['board_url'], url):
        return []
    data = (payload.get('resource_response') or {}).get('data')
    return _board_pins(data, url, board_id, {**request_options, **options}) if isinstance(data, list) else []


def extract_pins_from_initial_props(props: dict, url='') -> list[dict]:
    if not isinstance(props, dict):
        return []
    state = props.get('initialReduxState') or {}
    board_id = _board_metadata(state, url).get('id', '') if url else ''
    pins_map = state.get('pins') or {}
    pins = _board_pins(pins_map.values(), url, board_id) if isinstance(pins_map, dict) else []
    feeds = (state.get('resources') or {}).get('BoardFeedResource') or {}
    if isinstance(feeds, dict):
        for entry in feeds.values():
            if isinstance(entry, dict) and isinstance(entry.get('data'), list):
                pins.extend(_board_pins(entry['data'], url, board_id, entry.get('options')))
    return merge_pins(pins)


def merge_pins(*groups: list[dict]) -> list[dict]:
    """Dedupe pins by image_key (preferred) or pin_id, upgrading to higher-res image URLs."""
    merged: list[dict] = []
    by_key: dict[str, int] = {}
    by_id: dict[str, int] = {}

    for group in groups:
        for pin in group:
            img_url = pin.get('image_url') or ''
            if not is_allowed_image_url(img_url):
                continue
            key = pin.get('image_key') or canonical_pinimg_key(img_url) or ''
            pid = str(pin.get('pin_id') or '').strip()
            idx = by_key.get(key) if key else None
            if idx is None and pid:
                idx = by_id.get(pid)
            if idx is None:
                entry = {
                    'pin_id': pid,
                    'image_key': key,
                    'image_url': img_url,
                    'title': str(pin.get('title') or '').strip(),
                }
                idx = len(merged)
                merged.append(entry)
            else:
                cur = merged[idx]
                if not cur['pin_id'] and pid:
                    cur['pin_id'] = pid
                if not cur['image_key'] and key:
                    cur['image_key'] = key
                if not cur['title'] and pin.get('title'):
                    cur['title'] = str(pin['title']).strip()
                if _image_rank(img_url) > _image_rank(cur['image_url']):
                    cur['image_url'] = img_url
                    cur['image_key'] = key
            if key:
                by_key[key] = idx
            if pid:
                by_id[pid] = idx
    return merged


def detect_login_or_challenge(url: str, visible_text: str) -> str | None:
    path = urlparse(url or '').path.lower()
    if path.startswith(('/login', '/signup', '/password')):
        return 'login_redirect'
    lower = (visible_text or '').lower()
    if any(p in lower for p in CHALLENGE_PHRASES):
        return 'challenge'
    if any(p in lower for p in LOGIN_WALL_PHRASES):
        return 'login_wall'
    return None


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _atomic_write(path: Path, data: bytes):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


MAX_IMAGE_BYTES = 16 * 1024 * 1024


def _validate_image(data: bytes):
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError('image too large')
    with Image.open(BytesIO(data), formats=('JPEG', 'PNG', 'WEBP')) as image:
        if image.width * image.height > 32_000_000:
            raise ValueError('too many pixels')
        image.load()


def _download_image(url: str, dest_dir: Path, timeout: int = 15) -> str:
    if not canonical_pinimg_key(url):
        raise ValueError('unexpected Pinterest image URL')
    # Cache variants separately so a preview cannot shadow an original.
    path = urlparse(url).path
    fname = hashlib.sha256(path.encode()).hexdigest()[:24] + Path(path).suffix.lower()
    out_path = dest_dir / fname
    if out_path.is_file() and out_path.stat().st_size <= MAX_IMAGE_BYTES:
        try:
            _validate_image(out_path.read_bytes())
            return f'images/{fname}'
        except (OSError, ValueError, Image.DecompressionBombError):
            pass
    req = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with build_opener(_NoRedirect).open(req, timeout=timeout) as resp:
        data = resp.read(MAX_IMAGE_BYTES + 1)
    _validate_image(data)
    _atomic_write(out_path, data)
    return f'images/{fname}'


@contextmanager
def _browser():
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as exc:
        raise ValueError('Install Playwright and its Chromium browser to capture a board.') from exc
    try:
        with sync_playwright() as playwright:
            yield playwright
    except Error as exc:
        raise ValueError(str(exc).splitlines()[0]) from exc


def cmd_login(args: argparse.Namespace) -> int:
    profile_dir = Path(args.profile_dir).expanduser().resolve()
    profile_dir.mkdir(parents=True, exist_ok=True)
    print(f'Opening visible browser using profile: {profile_dir}')
    print('Sign in to Pinterest directly in the window (complete any 2FA/challenge manually).')
    print('When your home feed loads, close the browser window or press Enter here.')

    with _browser() as p:
        ctx = p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=False,
            viewport={'width': 1280, 'height': 900},
        )
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto('https://www.pinterest.com/login/', wait_until='domcontentloaded')
        try:
            input('Press Enter after signing in to save and close... ')
        except (EOFError, KeyboardInterrupt):
            pass
        finally:
            ctx.close()
    print(f'Session saved under {profile_dir} (gitignored).')
    return 0


def _collect(page, args, url):
    pending = []
    feed_error = None

    def on_response(resp):
        nonlocal feed_error
        parsed = urlparse(resp.url)
        if (parsed.scheme != 'https' or parsed.netloc not in ALLOWED_HOSTS
                or parsed.path.rstrip('/') != '/resource/BoardFeedResource/get'):
            return
        try:
            if resp.status != 200:
                feed_error = f'board feed returned HTTP {resp.status}'
                return
            query = parse_qs(parsed.query)
            params = json.loads(query.get('data', ['{}'])[0])
            pending.append((params.get('options'), resp.json()))
        except Exception:
            feed_error = 'could not read board feed'

    page.on('response', on_response)
    response = page.goto(url, wait_until='domcontentloaded', timeout=30000)
    if response and response.status >= 400:
        raise ValueError(f'board returned HTTP {response.status}')
    page.wait_for_timeout(1500)
    pins = []
    idle = 0
    for step in range(args.max_scrolls + 1):
        body = page.evaluate("() => (document.body && document.body.innerText) || ''")
        gate = detect_login_or_challenge(page.url, body)
        if gate:
            raise ValueError(f'{gate}. Run login to sign in manually.')
        if not _same_board(page.url, url):
            raise ValueError('redirected away from requested board')
        if feed_error:
            raise ValueError(feed_error)
        previous = len(pins)
        if step == 0:
            raw = page.evaluate("() => document.getElementById('__PWS_INITIAL_PROPS__')?.textContent")
            props = json.loads(raw or '{}')
            board = _board_metadata(props.get('initialReduxState') or {}, url)
            pins.extend(extract_pins_from_initial_props(props, url))
        for options, payload in pending:
            pins.extend(extract_pins_from_feed_json(payload, url, board.get('id', ''), options))
        pending.clear()
        pins = merge_pins(pins)
        print(f'step {step + 1}: {len(pins)} unique pins', flush=True)
        if len(pins) >= args.limit:
            return board, pins[:args.limit], 'limit'
        if step:
            idle = idle + 1 if len(pins) == previous else 0
            if idle >= args.max_idle:
                return board, pins, 'end_of_board'
        if step < args.max_scrolls:
            page.evaluate('() => window.scrollTo(0, document.body.scrollHeight)')
            # Keep Playwright's event loop running to receive the last scroll's feed.
            page.wait_for_timeout(args.scroll_pause * 1000)
    return board, pins, 'max_scrolls'


def cmd_capture(args: argparse.Namespace) -> int:
    url = normalize_board_url(args.board_url)
    slug = board_slug(url)
    profile_dir = Path(args.profile_dir).expanduser().resolve()
    out_dir = Path(args.boards_dir).expanduser().resolve() / slug
    with _browser() as p:
        ctx = p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=not args.headed,
            viewport={'width': 1280, 'height': 900},
        )
        try:
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            board, pins, stop_reason = _collect(page, args, url)
        finally:
            ctx.close()

    if not pins:
        raise ValueError('no verifiable pins on this board')
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    if not args.no_download:
        img_dir = out_dir / 'images'
        img_dir.mkdir(exist_ok=True)
        for pin in pins:
            try:
                pin['local_path'] = _download_image(pin['image_url'], img_dir)
                downloaded += 1
            except Exception as exc:
                pin['download_error'] = type(exc).__name__

    manifest = {
        'board_url': url,
        'board_slug': slug,
        'captured_at': utc_now(),
        'stop_reason': stop_reason,
        'reported_pin_count': board.get('pin_count'),
        'board_name': board.get('name', ''),
        'pin_count': len(pins),
        'downloaded_count': downloaded,
        'pins': pins,
    }
    manifest_path = out_dir / 'manifest.json'
    if not args.no_download and downloaded != len(pins):
        partial = out_dir / 'partial.json'
        _atomic_write(partial, (json.dumps(manifest, indent=2) + '\n').encode())
        raise ValueError(f'{downloaded}/{len(pins)} downloads succeeded. See {partial}')
    if args.no_download and manifest_path.exists():
        manifest_path = out_dir / 'preview.json'
    _atomic_write(manifest_path, (json.dumps(manifest, indent=2) + '\n').encode())
    print(f'Saved {len(pins)} pins ({downloaded} images) -> {manifest_path}')
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    profile_dir = Path(args.profile_dir).expanduser().resolve()
    boards_dir = Path(args.boards_dir).expanduser().resolve()
    print(f'Profile exists: {profile_dir.is_dir()} ({profile_dir})')
    if not boards_dir.is_dir():
        print('Captured boards: none')
        return 0
    manifests = sorted(boards_dir.glob('*/manifest.json'))
    print(f'Captured boards: {len(manifests)}')
    for mp in manifests:
        data = json.loads(mp.read_text())
        print(f"  - {data.get('board_slug')}: {data.get('pin_count')} pins ({data.get('downloaded_count')} images), stop={data.get('stop_reason')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Capture Pinterest boards using a local logged-in Chromium profile.')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_login = sub.add_parser('login', help='Open a visible browser so you can sign in to Pinterest manually.')
    p_login.add_argument('--profile-dir', default=str(DEFAULT_PROFILE_DIR))
    p_login.set_defaults(func=cmd_login)

    p_cap = sub.add_parser('capture', help='Capture unique pins and images from a Pinterest board URL.')
    p_cap.add_argument('board_url')
    p_cap.add_argument('--profile-dir', default=str(DEFAULT_PROFILE_DIR))
    p_cap.add_argument('--boards-dir', default=str(DEFAULT_BOARDS_DIR))
    p_cap.add_argument('--limit', type=int, default=200)
    p_cap.add_argument('--max-scrolls', type=int, default=40)
    p_cap.add_argument('--max-idle', type=int, default=4)
    p_cap.add_argument('--scroll-pause', type=float, default=1.5)
    p_cap.add_argument('--headed', action='store_true', help='Show the browser window while capturing.')
    p_cap.add_argument('--no-download', action='store_true', help='Only save manifest URLs, skip image downloads.')
    p_cap.set_defaults(func=cmd_capture)

    p_st = sub.add_parser('status', help='Check saved profile and captured boards.')
    p_st.add_argument('--profile-dir', default=str(DEFAULT_PROFILE_DIR))
    p_st.add_argument('--boards-dir', default=str(DEFAULT_BOARDS_DIR))
    p_st.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == 'capture' and (
        args.limit < 1 or args.max_idle < 1 or args.max_scrolls < 0 or args.scroll_pause < 0
    ):
        parser.error('limit and max-idle must be positive, scroll counts and delays nonnegative')
    try:
        return int(args.func(args))
    except (ValueError, OSError) as exc:
        print(f'Pinterest {args.cmd} failed: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
