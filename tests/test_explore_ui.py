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
        assert not errors
        browser.close()
