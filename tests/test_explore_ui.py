"""Browser checks for the photo feed, using only the temporary demo catalog."""
from pathlib import Path

import pytest

playwright = pytest.importorskip('playwright.sync_api')


@pytest.mark.parametrize('width', [1469, 390])
def test_explore_layout_and_actions(demo_client, width):
    with playwright.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip('Install Playwright Chromium for UI checks')
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={'width': width, 'height': 840}, has_touch=width < 600)
        page.set_default_timeout(4000)
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(demo_client.base)
        pins = page.locator('#view-explore .pin')
        pins.first.wait_for()
        assert not page.locator('#cohortSel').is_visible()
        assert not page.locator('#navBlind').is_visible()
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert pins.first.bounding_box()['y'] == pins.nth(1).bounding_box()['y']

        if width > 600:
            pins.first.hover()
            button = pins.first.locator('.prospect-btn')
            assert button.evaluate("el => getComputedStyle(el).backgroundColor.startsWith('rgba(')")
            button.hover()
            assert button.evaluate("el => getComputedStyle(el).backgroundColor.startsWith('rgb(')")

        page.locator('#filtersBtn').click()
        page.locator('#maxPriceSel').select_option('80')
        page.keyboard.press('Escape')
        page.locator('[data-preset="pants"]').click()
        page.wait_for_function("""() => {
            const cards = document.querySelectorAll('#view-explore .pin');
            return cards.length === 2 && [...cards].every(c =>
              c.dataset.category === 'pants' && Number(c.dataset.price) <= 80);
        }""")
        pins.first.locator('.pin-more').click()
        page.locator('#itemMenu [data-action="toggle-prospect"]').click()
        page.locator('#view-explore .is-prospected').wait_for()
        page.locator('#navProspects').click()
        saved = page.locator('#view-prospects .pin')
        saved.locator('.pin-more').click()
        page.locator('#itemMenu [data-action="toggle-prospect"]').click()
        saved.wait_for(state='detached')
        page.locator('#toolsBtn').click()
        assert page.locator('#navBlind').is_visible()
        page.keyboard.press('Escape')
        page.locator('.nav-btn[data-view="explore"]').click()
        page.keyboard.press('/')
        assert page.locator('#prefaceInput').evaluate('e => e === document.activeElement')
        page.locator('[data-preset="accessories"]').click()
        page.locator('#prefaceInput').fill('plaid overshirt')
        page.locator('#prefaceInput').press('Enter')
        page.locator('#view-explore .pin[data-category="tops"]').wait_for()
        assert page.locator('[data-preset="tops"]').get_attribute('aria-pressed') == 'true'
        assert not errors
        browser.close()


def test_seller_draft_is_optional_and_editable(demo_client):
    demo_client.app.catalog.by_key['demo:2'].update(size='W34', title='Wool pants')
    with playwright.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip('Install Playwright Chromium for UI checks')
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={'width': 390, 'height': 844})
        page.set_default_timeout(3000)
        page.goto(demo_client.base)
        page.locator('[data-preset="pants"]').click()
        pin = page.locator('#view-explore [data-key="demo:2"].pin')
        pin.locator('.fit-link').click()
        draft = page.locator('#sellerDraft')
        assert 'inseam' in draft.input_value()
        assert page.locator('#sellerListing').get_attribute('href') == 'https://example.com/demo:2'
        draft.fill('Edited draft')
        page.keyboard.press('Escape')
        pin.locator('.pin-open').click()
        page.locator('#detailPane .fit-link').click()
        assert draft.is_visible()
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        browser.close()


def test_peak_navigation_and_closet_filters(demo_client):
    with playwright.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip('Install Playwright Chromium for UI checks')
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={'width': 390, 'height': 844})
        page.set_default_timeout(4000)
        page.goto(demo_client.base)
        assert page.get_by_role('button', name='Peak Outfits').is_visible()
        page.locator('.pin-more').first.click()
        page.locator("#itemMenu").get_by_role("button", name="Add to Prospects").click()
        page.locator('.is-prospected').first.wait_for()
        page.locator('.nav-btn[data-view="closet"]').click()
        grid = page.locator('#studioClosetGrid')
        grid.locator('[data-kind=prospect] [data-action=toggle-studio-piece]').click()
        grid.locator('[data-kind=owned] [data-action=toggle-studio-piece]').first.click()
        with page.expect_request('**/api/mannequin') as rendering:
            page.locator('#studioGoBtn').click()
        payload = rendering.value.post_data_json
        assert len(payload['prospect_keys']) == len(payload['closet_ids']) == 1
        assert grid.locator('[data-kind=owned]').count()
        page.get_by_role('button', name='Your clothes', exact=True).click()
        assert not grid.locator('[data-kind=prospect]').count()
        page.locator('#view-closet').get_by_role('button', name='Prospects', exact=True).click()
        assert not grid.locator('[data-kind=owned]').count()
        assert grid.locator('[data-kind=prospect]').count() == 1
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.locator('#view-closet').get_by_role('button', name='Both', exact=True).click()
        assert grid.locator('[aria-pressed=true]').count() == 2
        posts = []
        page.on('request', lambda req: posts.append(req.url) if req.method == 'POST' else None)
        peak = page.get_by_role('button', name='Peak Outfits')
        peak.click()
        page.locator('#peakStatus').wait_for()
        assert posts == []
        page.get_by_role('button', name='Add new', exact=True).click()
        page.locator('.peak-card').first.wait_for()
        count = page.locator('.peak-card').count()
        assert posts == [demo_client.base + '/api/peak_outfits']
        page.reload()
        peak.click()
        page.locator('.peak-card').first.wait_for()
        assert page.locator('.peak-card').count() == count
        assert len(posts) == 1
        for width, columns in [(1440, 5), (1024, 4), (768, 3), (390, 2)]:
            page.set_viewport_size({'width': width, 'height': 844})
            tracks = page.locator('#peakGallery').evaluate('el => getComputedStyle(el).gridTemplateColumns')
            assert len(tracks.split()) == columns
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        browser.close()


def test_landscape_render_uses_full_card_height(demo_client):
    with playwright.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip('Install Playwright Chromium for UI checks')
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={'width': 1440, 'height': 900})
        page.set_default_timeout(3000)
        page.route('**/api/peak_outfits', lambda route: route.fulfill(
            json={'outfits': [], 'earlier_renders': ['/wide.svg']}))
        page.route('**/wide.svg', lambda route: route.fulfill(
            content_type='image/svg+xml', body='<svg xmlns="http://www.w3.org/2000/svg" width="1344" height="768"/>'))
        page.goto(demo_client.base)
        page.locator('#navPeak').click()
        card = page.locator('#earlierRenders .peak-stage')
        image = card.locator('img')
        image.wait_for()
        image.evaluate('el => el.decode()')
        frame, photo = card.bounding_box(), image.bounding_box()
        assert photo['height'] == pytest.approx(frame['height'], abs=1)
        assert photo['width'] / photo['height'] == pytest.approx(1344 / 768, abs=0.01)
        assert photo['x'] + photo['width'] / 2 == pytest.approx(frame['x'] + frame['width'] / 2, abs=1)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        browser.close()


@pytest.mark.parametrize('earlier', [False, True])
def test_peak_detail_deletes_in_one_click(demo_client, earlier):
    from lemon_app.server import LemonApp

    app = demo_client.app
    if earlier:
        folder = app.providers.mannequin_cache
        image = folder / 'abcdef123456789000.png'
        image.write_bytes(Path(app.catalog.by_id[0]['path']).read_bytes())
        archive = LemonApp(demo=True, db_path=folder.parent / 'archive.sqlite', demo_dir=folder.parent)
        app.store, app.providers = archive.store, archive.providers
    else:
        demo_client.post('/api/peak_outfits', {'item_ids': [0], 'max_outfits': 1, 'render': False})
    with playwright.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip('Install Playwright Chromium for UI checks')
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={'width': 390 if earlier else 1440, 'height': 844})
        page.set_default_timeout(2500)
        posts = []
        page.on('request', lambda req: posts.append(req.url) if req.method == 'POST' else None)
        page.goto(demo_client.base)
        page.locator('#navPeak').click()
        card = page.locator('#view-peak .peak-stage')
        card.click()
        detail = page.locator('#peakDetail')
        detail.wait_for()
        assert detail.evaluate('el => el.scrollWidth <= el.clientWidth')
        page.keyboard.press('Escape')
        assert not posts
        card.click()
        detail.get_by_role('button', name='Delete', exact=True).click()
        detail.wait_for(state='hidden')
        card.wait_for(state='detached')
        page.reload()
        page.locator('#navPeak').click()
        page.locator('#peakStatus').wait_for()
        assert not card.count()
        assert posts == [demo_client.base + '/api/peak_outfits/delete']
        if earlier:
            assert not image.exists()
        browser.close()


def test_only_completed_unsaved_listing_sends_pass(demo_client):
    with playwright.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip('Install Playwright Chromium for UI checks')
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.set_default_timeout(3000)
        events = []
        page.on('request', lambda req: events.append(req.post_data_json) if req.url.endswith('/api/click') else None)
        page.goto(demo_client.base)
        pin = page.locator('#view-explore .pin').first
        pin.locator('.pin-open').click()
        page.locator('#detailPane .listing-title').wait_for()
        assert events == []
        with page.expect_response('**/api/click'):
            page.keyboard.press('Escape')
        assert events == [{'listing_key': pin.get_attribute('data-key'), 'outcome': 'unsaved'}]
        pin.locator('.pin-open').click()
        page.locator('#detailPane .prospect-btn').click()
        page.locator('#detailPane .saved').wait_for()
        page.keyboard.press('Escape')
        page.locator('#snapModal').wait_for(state='hidden')
        assert len(events) == 1
        browser.close()


def test_request_history_and_invalid_photo(demo_client):
    with playwright.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip('Install Playwright Chromium for UI checks')
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={'width': 390, 'height': 820})
        page.set_default_timeout(3000)
        page.goto(demo_client.base)
        field = page.get_by_label('Request a piece')
        assert field.evaluate("""el => {
            const ctx = document.createElement('canvas').getContext('2d');
            ctx.font = getComputedStyle(el).font;
            return ctx.measureText(el.placeholder).width <= el.clientWidth - 18;
        }""")
        field.fill('yellow Gucci sweatshirt')
        field.press('Enter')
        page.get_by_text('Queued for Grokbot', exact=False).first.wait_for()
        page.locator('#view-explore .pin[data-category="knits"]').first.wait_for()
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.reload()
        page.get_by_role('button', name='Request history').click()
        page.get_by_text('yellow Gucci sweatshirt', exact=False).first.click()
        page.locator('#view-explore .pin[data-category="knits"]').first.wait_for()
        assert len(demo_client.get('/api/requests')['requests']) == 1
        page.locator('#lensFileInput').set_input_files({'name': 'broken.jpg', 'mimeType': 'image/jpeg', 'buffer': b'bad'})
        page.get_by_text('Couldn’t match that photo', exact=False).wait_for()
        assert page.locator('#lensUploadBtn').is_enabled()
        browser.close()
