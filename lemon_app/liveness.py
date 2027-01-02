"""Lightweight URL availability checker for 1-of-1 secondhand listings (active vs. sold)."""
import re
import ssl
import urllib.error
import urllib.request

import certifi

SSL_CTX = ssl.create_default_context(cafile=certifi.where())
USER_AGENT = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'

_SOLD_RE = re.compile(
    r'("is_sold"\s*:\s*true|"sold"\s*:\s*true|"availability"\s*:\s*"[^"]*OutOfStock"|'
    r'\bthis (?:item|listing) (?:has )?(?:sold|ended|is no longer available)\b|'
    r'>\s*sold\s*<)',
    re.I,
)


def check_listing_url(url, timeout_s=4.0):
    """Return ('active' | 'sold' | 'unknown', detail) without throwing on network errors."""
    u = (url or '').strip()
    if not u or 'example.com' in u:
        return 'unknown', 'no_live_url'
    req = urllib.request.Request(u, headers={'User-Agent': USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s, context=SSL_CTX) as resp:
            if resp.status in (404, 410):
                return ('unknown' if resp.status == 404 else 'sold'), f'http_{resp.status}'
            # Read only the first 64 KB to keep latency low.
            chunk = resp.read(65536).decode('utf-8', errors='ignore')
            if _SOLD_RE.search(chunk):
                return 'sold', 'sold_marker'
            return 'active', f'http_{resp.status}'
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code == 410:
            return 'sold', f'http_{exc.code}'
        return 'unknown', f'http_{exc.code}'
    except Exception as exc:
        return 'unknown', type(exc).__name__
