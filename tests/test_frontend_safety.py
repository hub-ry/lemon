"""Frontend XSS and apostrophe-safety invariants for Lemon's static UI."""
import html
import re
from pathlib import Path

STATIC_DIR = Path(__file__).resolve().parents[1] / 'lemon_app' / 'static'
INLINE_ATTR_RE = re.compile(r'\bon[a-z]+\s*=\s*["\']', re.I)


def test_no_inline_event_handlers_in_static_ui():
    """Never interpolate listing/brand strings into inline onclick= handlers (breaks Levi's and allows XSS)."""
    for fname in ('index.html', 'app.js'):
        src = (STATIC_DIR / fname).read_text(encoding='utf-8')
        matches = INLINE_ATTR_RE.findall(src)
        assert not matches, f'{fname} still contains inline HTML event handlers: {matches[:5]}'


def test_brand_and_listing_keys_use_data_attributes_not_js_string_interpolation():
    src = (STATIC_DIR / 'app.js').read_text(encoding='utf-8')
    assert "filterBrand('" not in src
    assert 'openSnapshot(${' not in src
    assert 'data-brand="${esc(b.brand)}"' in src
    assert 'data-action="filter-brand"' in src
    # Verify apostrophe and injection payloads round-trip cleanly as inert HTML attribute values.
    for brand in ("Levi's", "Levi's');alert(1);//", 'A&B "Vintage"'):
        escaped = (
            brand.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            .replace('"', '&quot;').replace("'", '&#39;')
        )
        assert '"' not in escaped
        assert html.unescape(escaped) == brand
