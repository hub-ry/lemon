import io
import json
import sys
import urllib.request
from contextlib import nullcontext
from types import SimpleNamespace
from urllib.parse import urlencode

import pytest
from PIL import Image

from lemon_app.pinterest_capture import (
    board_slug,
    canonical_pinimg_key,
    detect_login_or_challenge,
    extract_pins_from_feed_json,
    extract_pins_from_initial_props,
    is_allowed_image_url,
    main,
    merge_pins,
    normalize_board_url,
)


def test_normalize_board_url_accepts_public_boards():
    url = normalize_board_url('https://www.pinterest.com/pinterestpredicts/hard-copy-is-for-analog-lovers')
    assert url == 'https://www.pinterest.com/pinterestpredicts/hard-copy-is-for-analog-lovers/'
    assert board_slug(url) == 'pinterestpredicts--hard-copy-is-for-analog-lovers'

    url2 = normalize_board_url('https://pinterest.com/ryhub/dark-gorp/?invite_code=abc')
    assert url2 == 'https://www.pinterest.com/ryhub/dark-gorp/'
    assert board_slug(url2) == 'ryhub--dark-gorp'


@pytest.mark.parametrize(
    'bad',
    [
        'http://www.pinterest.com/user/board/',
        'https://evil.example.com/user/board/',
        'https://www.pinterest.com/login/',
        'https://www.pinterest.com/pin/123456/',
        'https://www.pinterest.com/user/',
        'https://www.pinterest.com/../etc/passwd',
        'not-a-url',
    ],
)
def test_normalize_board_url_rejects_invalid_targets(bad):
    with pytest.raises(ValueError):
        normalize_board_url(bad)


def test_canonical_pinimg_key_dedupes_sizes_and_skips_avatars():
    k1 = canonical_pinimg_key('https://i.pinimg.com/236x/89/c2/46/89c246b8489a1310bfa8733e3961228a.jpg')
    k2 = canonical_pinimg_key('https://i.pinimg.com/originals/89/c2/46/89c246b8489a1310bfa8733e3961228a.jpg')
    k3 = canonical_pinimg_key('https://i.pinimg.com/736x/89/c2/46/89c246b8489a1310bfa8733e3961228a.webp')
    assert k1 == k2 == k3 == '89/c2/46/89c246b8489a1310bfa8733e3961228a'
    assert canonical_pinimg_key('https://i.pinimg.com/75x75_RS/1c/b5/61/1cb561c8e7b9c709f78d110a4b5f0863.jpg') is None
    assert canonical_pinimg_key('https://example.com/photo.jpg') is None


def test_is_allowed_image_url_restricts_host_and_scheme():
    assert is_allowed_image_url('https://i.pinimg.com/originals/89/c2/46/89c246b8489a1310bfa8733e3961228a.jpg')
    assert not is_allowed_image_url('http://i.pinimg.com/originals/89/c2/46/89c246b8489a1310bfa8733e3961228a.jpg')
    assert not is_allowed_image_url('https://evil.example.com/89c246.jpg')


def test_extract_pins_from_feed_json_and_initial_props():
    feed = {
        'resource_response': {
            'data': [
                {'type': 'story'},
                {
                    'type': 'pin',
                    'id': '111',
                    'grid_title': 'Olive shell jacket',
                    'images': {
                        '236x': {'url': 'https://i.pinimg.com/236x/aa/bb/cc/aabbcc.jpg'},
                        'orig': {'url': 'https://i.pinimg.com/originals/aa/bb/cc/aabbcc.jpg'},
                    },
                },
                {
                    'type': 'pin',
                    'id': '222',
                    'images': {
                        '736x': {'url': 'https://i.pinimg.com/736x/dd/ee/ff/ddeeff.jpg'},
                    },
                },
            ]
        }
    }
    pins = extract_pins_from_feed_json(feed)
    assert len(pins) == 2
    assert pins[0]['pin_id'] == '111'
    assert '/originals/' in pins[0]['image_url']
    assert pins[1]['pin_id'] == '222'
    assert '/736x/' in pins[1]['image_url']

    props = {
        'initialReduxState': {
            'pins': {
                '111': {
                    'id': '111',
                    'images': {'orig': {'url': 'https://i.pinimg.com/originals/aa/bb/cc/aabbcc.jpg'}},
                },
                '333': {
                    'id': '333',
                    'images': {'474x': {'url': 'https://i.pinimg.com/474x/11/22/33/112233.jpg'}},
                },
            }
        }
    }
    merged = merge_pins(pins, extract_pins_from_initial_props(props))
    assert [p['pin_id'] for p in merged] == ['111', '222', '333']


def test_merge_pins_upgrades_low_res_for_same_image_key():
    low = [{'pin_id': '', 'image_key': 'aa/bb/cc/aabbcc', 'image_url': 'https://i.pinimg.com/236x/aa/bb/cc/aabbcc.jpg', 'title': ''}]
    high = [{'pin_id': '111', 'image_key': 'aa/bb/cc/aabbcc', 'image_url': 'https://i.pinimg.com/originals/aa/bb/cc/aabbcc.jpg', 'title': 'Jacket'}]
    merged = merge_pins(low, high)
    assert len(merged) == 1
    assert merged[0]['pin_id'] == '111'
    assert merged[0]['image_url'].endswith('/originals/aa/bb/cc/aabbcc.jpg')
    assert merged[0]['title'] == 'Jacket'


def test_detect_login_or_challenge():
    assert detect_login_or_challenge('https://www.pinterest.com/login/?next=/a/b/', '') == 'login_redirect'
    assert detect_login_or_challenge('https://www.pinterest.com/u/b/', 'Log in to see more pins') == 'login_wall'
    assert detect_login_or_challenge('https://www.pinterest.com/u/b/', 'Please verify you are human') == 'challenge'
    assert detect_login_or_challenge('https://www.pinterest.com/u/b/', 'Normal board page with 50 pins') is None


BOARD_URL = 'https://www.pinterest.com/ryhub/dark-gorp/'


def _pin(pid, board=None, resolution='736x'):
    url = f'https://i.pinimg.com/{resolution}/aa/bb/cc/{pid}.jpg'
    pin = {'id': pid, 'type': 'pin', 'images': {resolution: {'url': url}}}
    if board:
        pin['board'] = {'id': board}
    return pin


@pytest.fixture
def capture(monkeypatch, tmp_path):
    state = {
        'boards': {
            '9': {'name': 'Other', 'url': '/ryhub/another/', 'pin_count': 100},
            '7': {'name': 'Dark Gorp', 'url': '/ryhub/dark-gorp/', 'pin_count': 12},
        },
        'pins': {'111': _pin('111', '7'), '222': _pin('222', '9')},
    }
    events = []

    class Page:
        url = BOARD_URL
        text = ''
        scrolls = 0

        def on(self, event, handler):
            assert event == 'response'
            self.handler = handler

        def goto(self, url, **kwargs):
            assert url == BOARD_URL
            return SimpleNamespace(status=200)

        def wait_for_timeout(self, ms):
            if self.scrolls and events:
                for board_id, pins in events.pop(0):
                    options = board_id if isinstance(board_id, dict) else {'board_id': board_id}
                    query = urlencode({'data': json.dumps({'options': options})})
                    self.handler(SimpleNamespace(
                        url='https://www.pinterest.com/resource/BoardFeedResource/get/?' + query,
                        headers={'content-type': 'application/json'}, status=200,
                        json=lambda pins=pins: {'resource_response': {'data': pins}},
                    ))

        def evaluate(self, js):
            if '__PWS_INITIAL_PROPS__' in js:
                return json.dumps({'initialReduxState': state})
            if 'innerText' in js:
                return self.text
            if 'scrollTo' in js:
                self.scrolls += 1
                return
            if 'querySelectorAll' in js:
                return [{'src': _pin('999')['images']['736x']['url'], 'alt': 'Recommended'}]
            raise AssertionError(js)

    page = Page()
    ctx = SimpleNamespace(pages=[page], close=lambda: None)
    browser = SimpleNamespace(launch_persistent_context=lambda **kwargs: ctx)
    sync_api = SimpleNamespace(Error=RuntimeError, sync_playwright=lambda: nullcontext(SimpleNamespace(chromium=browser)))
    monkeypatch.setitem(sys.modules, 'playwright.sync_api', sync_api)

    image = io.BytesIO()
    Image.new('RGB', (4, 4), 'olive').save(image, format='JPEG')
    downloads = {'111': image.getvalue()}

    def open_image(self, request, *args, **kwargs):
        pid = request.full_url.split('/')[-1].split('.')[0]
        return io.BytesIO(downloads[pid])

    monkeypatch.setattr(urllib.request.OpenerDirector, 'open', open_image)
    manifest = tmp_path / 'ryhub--dark-gorp/manifest.json'
    args = ['capture', BOARD_URL, '--boards-dir', str(tmp_path), '--profile-dir', str(tmp_path / 'profile'),
            '--scroll-pause', '0', '--max-scrolls', '2', '--max-idle', '2']
    return SimpleNamespace(page=page, events=events, state=state, manifest=manifest,
                           downloads=downloads, run=lambda *extra: main([*args, *extra]))


def test_cli_scopes_board_and_captures_final_scroll(capture):
    capture.events.extend([
        [('9', [_pin('333')]), ('7', [_pin('111', resolution='orig'), _pin('444', '9')])],
        [('7', [_pin('555')])],
    ])
    assert capture.run('--no-download') == 0
    data = json.loads(capture.manifest.read_text())
    assert data['board_name'] == 'Dark Gorp'
    assert data['reported_pin_count'] == 12
    assert [p['pin_id'] for p in data['pins']] == ['111', '555']
    assert data['stop_reason'] == 'max_scrolls'
    assert capture.page.scrolls == 2


@pytest.mark.parametrize('failure', ['login', 'challenge', 'redirect', 'empty', 'invalid_image', 'partial'])
def test_cli_preserves_last_good_capture(capture, failure):
    assert capture.run('--limit', '1') == 0
    original = capture.manifest.read_bytes()
    data = json.loads(original)
    image = capture.manifest.parent / data['pins'][0]['local_path']
    assert image.read_bytes() == capture.downloads['111']
    if failure == 'login':
        capture.page.text = 'Log in to see more pins'
    elif failure == 'challenge':
        capture.page.text = 'Please verify you are human'
    elif failure == 'redirect':
        capture.page.url = 'https://www.pinterest.com/ryhub/another/'
    elif failure == 'empty':
        capture.state['pins'] = {}
    else:
        capture.state['pins'] = {'333': _pin('333', '7')}
        capture.downloads['333'] = b'<html>not a photo</html>'
        if failure == 'partial':
            capture.state['pins']['111'] = _pin('111', '7')
    assert capture.run() != 0
    assert capture.manifest.read_bytes() == original
    assert image.read_bytes() == capture.downloads['111']


def test_cli_idle_and_explicit_membership_without_board_map(capture):
    capture.state.pop('boards')
    capture.state['pins']['111']['board'] = {'url': '/ryhub/dark-gorp/'}
    assert capture.run('--no-download', '--max-scrolls', '10') == 0
    assert capture.page.scrolls == 2
    data = json.loads(capture.manifest.read_text())
    assert data['stop_reason'] == 'end_of_board'
    assert [p['pin_id'] for p in data['pins']] == ['111']


def test_cli_feed_url_confirms_membership_without_initial_board_map(capture):
    capture.state.clear()
    capture.events.append([
        ({'board_id': '7', 'board_url': '/ryhub/dark-gorp/'}, [_pin('111'), _pin('222', '9')]),
        ({'board_id': '9', 'board_url': '/ryhub/other/'}, [_pin('333')]),
    ])
    assert capture.run('--no-download') == 0
    data = json.loads(capture.manifest.read_text())
    assert [p['pin_id'] for p in data['pins']] == ['111']


def test_cli_missing_browser_dependency(capture, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, 'playwright.sync_api', None)
    assert capture.run() != 0
    assert 'playwright' in capsys.readouterr().err.lower()


def test_cli_preview_preserves_downloaded_manifest(capture):
    assert capture.run('--limit', '1') == 0
    original = capture.manifest.read_bytes()
    capture.state['pins']['333'] = _pin('333', '7')
    assert capture.run('--no-download') == 0
    assert capture.manifest.read_bytes() == original
    assert json.loads(capture.manifest.with_name('preview.json').read_text())['pin_count'] == 2


def test_capture_cli_from_uninstalled_checkout():
    import os
    import subprocess
    from pathlib import Path

    import PIL

    result = subprocess.run(
        [sys.executable, '-S', 'pinterest_capture.py', '--help'],
        cwd=Path(__file__).resolve().parent,
        env={**os.environ, 'PYTHONPATH': str(Path(PIL.__file__).resolve().parents[1])},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert 'login,capture,status' in result.stdout
