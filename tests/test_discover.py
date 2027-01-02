import json
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from PIL import Image

from discovery_lab import lens, pinterest_capture


def test_discover_selects_boards_and_persists_choices(demo_client, monkeypatch, tmp_path):
    client = demo_client
    app = client.app
    root = tmp_path / 'boards'
    monkeypatch.setattr(pinterest_capture, 'DEFAULT_BOARDS_DIR', root)
    urls = ['https://www.pinterest.com/me/work/', 'https://www.pinterest.com/me/denim/']
    for n, url in enumerate(urls):
        folder = root / pinterest_capture.board_slug(url)
        (folder / 'images').mkdir(parents=True)
        Image.new('RGB', (64, 64), ('red', 'blue')[n]).save(folder / 'images/one.png')
        (folder / 'manifest.json').write_text(json.dumps({
            'board_url': url, 'stop_reason': 'end_of_board',
            'pins': [{'title': 'Sample', 'local_path': 'images/one.png'}],
        }))
    def encode(pins, **kwargs):
        return {p['id']: app.catalog.vectors[7 if 'denim' in p['path'] else 1] for p in pins}
    monkeypatch.setattr(lens, 'load_or_encode_inspo', encode)

    def first():
        return client.get('/api/feed?category=pants')['items'][0]['listing_key']

    baseline = first()
    for url in urls:
        data = client.post('/api/boards', {'url': url})
    assert len(data['boards']) == 2 and all(b['enabled'] for b in data['boards'])
    pin = data['boards'][1]['pins'][0]
    with urlopen(client.base + pin['photo']) as response:
        assert response.headers.get_content_type() == 'image/png'
    assert client.get('/api/feed?inspo_id=' + pin['id'])['lens_mode']
    for chosen, expected in [(urls[:1], 'demo:2'), (urls[1:], 'demo:8'), ([], baseline)]:
        client.post('/api/boards/select', {'urls': chosen})
        assert first() == expected
        client.post('/api/cohort/reload', {})
        data = client.get('/api/boards')
        assert [b['url'] for b in data['boards'] if b['enabled']] == chosen
        assert first() == expected
    for route, bad in [('', {'url': 'https://example.org/a/b'}), ('/select', {'urls': ['bogus']})]:
        with pytest.raises(HTTPError) as err:
            client.post('/api/boards' + route, bad)
        assert err.value.code == 400


def test_board_controls(demo_client, tmp_path, monkeypatch):
    playwright = pytest.importorskip('playwright.sync_api')
    from pathlib import Path
    monkeypatch.setattr(pinterest_capture, 'DEFAULT_BOARDS_DIR', tmp_path)
    monkeypatch.setattr(lens, 'load_or_encode_inspo', lambda pins, **kw: {
        p['id']: demo_client.app.catalog.vectors[0] for p in pins})
    with playwright.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip('Requires Chromium')
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={'width': 390, 'height': 810})
        page.set_default_timeout(3000)
        page.goto(demo_client.base)
        page.get_by_role('button', name='Discover', exact=True).click()
        for name in ['hiking', 'work']:
            url = f'https://www.pinterest.com/me/{name}/'
            folder = tmp_path / ('me--' + name)
            (folder / 'images').mkdir(parents=True)
            Image.new('RGB', (64, 64)).save(folder / 'images/one.png')
            (folder / 'manifest.json').write_text(json.dumps({
                'board_url': url, 'stop_reason': 'end_of_board',
                'pins': [{'local_path': 'images/one.png'}]}))
            page.get_by_label('Pinterest board URL').fill(url)
            page.get_by_role('button', name='Add board').click()
            page.get_by_text(name.title(), exact=True).wait_for()
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        all_boards = page.get_by_label('All boards')
        all_boards.uncheck()
        page.get_by_text('No boards selected', exact=False).wait_for()
        page.get_by_text('Work', exact=True).click()
        page.wait_for_function("document.querySelector('#allBoards').indeterminate")
        all_boards.check()
        page.wait_for_function("document.querySelectorAll('#boardChoices input:checked').length === 3")
        browser.close()
