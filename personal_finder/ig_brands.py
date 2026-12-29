from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATALOG_PATH = HERE / "ig_brands_catalog.json"
CACHE_DIR = HERE / "ig_brands_cache"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
TIMEOUT = 20
FALLBACK_FX = {"USD": 1.0, "EUR": 0.935268, "GBP": 0.782579, "DKK": 6.985588, "KRW": 1343.957739, "CAD": 1.442586, "JPY": 161.702652}
NON_APPAREL = re.compile(r"gift|insurance|route|lookbook|shipping|protection|mystery|donation|deposit|\bfee\b", re.I)


def load_catalog(path: Path = CATALOG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_catalog(cat: dict, path: Path = CATALOG_PATH) -> None:
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f"{target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            json.dump(cat, f, indent=2, ensure_ascii=False)
            f.write("\n")
        tmp_path.replace(target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def http_get(url: str, timeout: int = TIMEOUT):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json, */*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.geturl(), r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, url, ""
    except Exception as e:
        return None, url, str(e)


def http_json(url: str):
    status, final, body = http_get(url)
    if status != 200:
        return status, None
    try:
        parsed = json.loads(body)
    except ValueError:
        return status, None
    return status, parsed if isinstance(parsed, dict) else None


_fx_cache: dict | None = None


def fx_rates() -> dict:
    global _fx_cache
    if _fx_cache is None:
        _, j = http_json("https://open.er-api.com/v6/latest/USD")
        if j and isinstance(j.get("rates"), dict):
            _fx_cache = {**FALLBACK_FX, **j["rates"], "_source": "open.er-api.com live"}
        else:
            _fx_cache = {**FALLBACK_FX, "_source": "fallback snapshot 2026-12-19"}
    return _fx_cache


def to_usd(amount: float, currency: str | None) -> float | None:
    cur = (currency or "USD").upper()
    if cur == "USD":
        return float(amount)
    rate = fx_rates().get(cur)
    if not isinstance(rate, (int, float)) or isinstance(rate, bool) or rate <= 0:
        return None
    return amount / rate


def detect_currency(base: str) -> str | None:
    _, j = http_json(base.rstrip("/") + "/cart.js")
    if j and j.get("currency"):
        return j["currency"]
    _, j = http_json(base.rstrip("/") + "/meta.json")
    if j and j.get("currency"):
        return j["currency"]
    return None


def fetch_products(json_base: str, max_products: int = 2000) -> tuple[bool, list[dict], str]:
    products: list[dict] = []
    page = 1
    while len(products) < max_products:
        status, j = http_json(f"{json_base.rstrip('/')}/products.json?limit=250&page={page}")
        if not isinstance(j, dict) or not isinstance(j.get("products"), list):
            detail = f"HTTP {status}" if status else "no response"
            if page == 1:
                return False, [], detail
            return False, products[:max_products], f"{detail} on page {page}"
        chunk = j["products"]
        products.extend(chunk)
        if len(chunk) < 250:
            break
        page += 1
    return True, products[:max_products], "ok"


def _variant_prices(p: dict) -> list[float]:
    out = []
    for v in p.get("variants") or []:
        try:
            pr = float(v.get("price"))
        except (TypeError, ValueError):
            continue
        if pr >= 3:
            out.append(pr)
    return out


def is_apparel(p: dict) -> bool:
    return not NON_APPAREL.search(f"{p.get('title', '')} {p.get('product_type', '')}")


def price_stats(products: list[dict], currency: str | None) -> dict | None:
    prices: list[float] = []
    for p in products:
        if is_apparel(p):
            prices.extend(_variant_prices(p))
    if not prices:
        return None
    med = statistics.median(prices)
    prices = sorted(x for x in prices if x <= 4 * med) or sorted(prices)
    lo = prices[int(len(prices) * 0.05)]
    hi = prices[min(len(prices) - 1, int(len(prices) * 0.95))]
    m = statistics.median(prices)
    return {
        "currency": currency or "USD",
        "native_p05": round(lo, 2),
        "native_median": round(m, 2),
        "native_p95": round(hi, 2),
        "usd_low": round(u, 0) if (u := to_usd(lo, currency)) is not None else None,
        "usd_median": round(u, 0) if (u := to_usd(m, currency)) is not None else None,
        "usd_high": round(u, 0) if (u := to_usd(hi, currency)) is not None else None,
        "n_variant_prices": len(prices),
    }


def normalize_product(p: dict, site: str, currency: str | None) -> dict:
    prices = _variant_prices(p)
    images = [img.get("src") for img in (p.get("images") or []) if img.get("src")]
    lo = min(prices) if prices else None
    hi = max(prices) if prices else None
    return {
        "title": p.get("title"),
        "handle": p.get("handle"),
        "url": f"{site.rstrip('/')}/products/{p.get('handle')}",
        "product_type": p.get("product_type") or None,
        "price": lo,
        "price_max": hi,
        "currency": currency or "USD",
        "price_usd": round(u, 2) if (lo is not None and (u := to_usd(lo, currency)) is not None) else None,
        "available": any(v.get("available") for v in p.get("variants") or []),
        "image": images[0] if images else None,
        "images": images[:6],
        "published_at": p.get("published_at"),
    }


def find_brand(cat: dict, slug: str) -> dict | None:
    s = slug.strip().lower()
    for b in cat["brands"]:
        if b["slug"] == s or b["name"].lower() == s:
            return b
    matches = [b for b in cat["brands"] if s in b["slug"] or s in b["name"].lower()]
    return matches[0] if len(matches) == 1 else None


def money(x) -> str:
    return "-" if x is None else "$" + format(x, ".0f")



def cmd_list(args) -> int:
    cat = load_catalog()
    rows = cat["brands"]
    if args.lane:
        rows = [b for b in rows if b["lane"] == args.lane]
    if args.scrape_ready:
        rows = [b for b in rows if b["scrape_ready"]]
    if args.source:
        rows = [b for b in rows if args.source in b["source"]]
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0
    print(f"{'slug':22} {'lane':24} {'role':16} {'ready':5} {'USD range':13} {'source':21} ig")
    for b in rows:
        r = b.get("live_price_range_usd")
        rng = f"{money(r['low'])}-{money(r['high'])}" if r else "-"
        ig = "@" + b["ig_handle"] if b.get("ig_handle") else "?"
        print(f"{b['slug']:22} {b['lane']:24} {b['north_star_role']:16} {str(b['scrape_ready']):5} {rng:13} {','.join(b['source']):21} {ig}")
    print(f"\n{len(rows)} brand(s)")
    pend = cat.get("needs_spelling_verification") or []
    if pend:
        print(f"{len(pend)} dictated name(s) awaiting spelling check (see needs_spelling_verification)")
    return 0


def cmd_pull(args) -> int:
    if args.limit is not None and args.limit <= 0:
        print("--limit must be a positive integer", file=sys.stderr)
        return 2
    cat = load_catalog()
    b = find_brand(cat, args.brand)
    if not b:
        print(f"Unknown or ambiguous brand '{args.brand}'. Try: list", file=sys.stderr)
        return 2
    if not b.get("shopify_json_url"):
        print(f"{b['name']}: no live Shopify /products.json feed. {b.get('notes', '')}", file=sys.stderr)
        return 1
    base = b["shopify_json_url"].split("/products.json")[0]
    currency = detect_currency(base) or b.get("store_currency")
    ok, products, detail = fetch_products(base, max_products=max(250, args.limit))
    if not ok:
        print(f"{b['name']}: feed unavailable right now ({detail})", file=sys.stderr)
        return 1
    site = b["website"]
    items = [normalize_product(p, site, currency) for p in products if is_apparel(p)][: args.limit]
    stats = price_stats(products, currency)
    result = {
        "brand": b["name"],
        "slug": b["slug"],
        "ig_handle": b["ig_handle"],
        "website": site,
        "feed": b["shopify_json_url"],
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "store_currency": currency,
        "products_in_feed": len(products),
        "lookbook_url": b.get("lookbook_url"),
        "live_price_stats_usd": stats,
        "products": items,
    }
    if args.cache:
        CACHE_DIR.mkdir(exist_ok=True)
        out = CACHE_DIR / f"{b['slug']}.json"
        payload = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(CACHE_DIR),
                prefix=f"{out.stem}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(payload)
            tmp_path.replace(out)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        result["cached_to"] = str(out)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    ig = "@" + b["ig_handle"] if b.get("ig_handle") else "IG unverified"
    print(f"{b['name']}  ({ig})  {site}")
    if stats:
        print(f"  feed: {len(products)} products | currency {currency} | live USD range {money(stats['usd_low'])}-{money(stats['usd_high'])} (median {money(stats['usd_median'])})")
    if b.get("lookbook_url"):
        print(f"  lookbook: {b['lookbook_url']}")
    print(f"  showing {len(items)} product(s):")
    for it in items:
        usd = money(it["price_usd"])
        native = "" if (currency or "USD") == "USD" or it["price"] is None else f" ({it['price']:.0f} {currency})"
        stock = "" if it["available"] else " [sold out]"
        print(f"   - {usd:>6}{native}  {it['title']}{stock}")
        print(f"           {it['url']}")
        if it["image"]:
            print(f"           img: {it['image']}")
    if result.get("cached_to"):
        print(f"  cached -> {result['cached_to']}")
    return 0


def cmd_summary(args) -> int:
    cat = load_catalog()
    brands = cat["brands"]
    ready = [b for b in brands if b["scrape_ready"]]
    print(f"Instagram-native brands catalog: {len(brands)} verified brands, {len(ready)} with live scrapeable Shopify JSON feeds")
    seeds = [b for b in brands if "ryan_seed" in b["source"]]
    print(f"  Ryan's seed picks resolved: {len(seeds)} | north-star picks: {sum(1 for b in brands if 'north_star' in b['source'])}")
    print("\nBy lane:")
    lanes: dict[str, list] = {}
    for b in brands:
        lanes.setdefault(b["lane"], []).append(b)
    for lane, rows in sorted(lanes.items(), key=lambda kv: -len(kv[1])):
        print(f"  {lane:24} {len(rows):3}  ({sum(1 for b in rows if b['scrape_ready'])} scrape-ready)")
    print("\nBy north-star role:")
    roles: dict[str, int] = {}
    for b in brands:
        roles[b["north_star_role"]] = roles.get(b["north_star_role"], 0) + 1
    for role, n in sorted(roles.items(), key=lambda kv: -kv[1]):
        print(f"  {role:24} {n:3}")
    print("\nPrice benchmarks (live, USD; median of brand medians):")
    for lane, rows in sorted(lanes.items()):
        rs = [
            b["live_price_range_usd"]
            for b in rows
            if isinstance(b.get("live_price_range_usd"), dict)
            and b["live_price_range_usd"].get("low") is not None
            and b["live_price_range_usd"].get("median") is not None
            and b["live_price_range_usd"].get("high") is not None
        ]
        if rs:
            meds = [r["median"] for r in rs]
            print(f"  {lane:24} median {money(statistics.median(meds)):>6}   span {money(min(r['low'] for r in rs))}-{money(max(r['high'] for r in rs))}")
    tiers: dict[str, int] = {}
    for b in brands:
        tiers[b["price_tier"]] = tiers.get(b["price_tier"], 0) + 1
    print("\nPrice tiers: " + ", ".join(f"{k} {v}" for k, v in sorted(tiers.items())))
    pend = cat.get("needs_spelling_verification", [])
    if pend:
        print(f"\nAwaiting spelling check from Ryan ({len(pend)}): " + ", ".join(p["dictated"] for p in pend))
    return 0


def cmd_refresh(args) -> int:
    cat = load_catalog()
    for b in cat["brands"]:
        if not b.get("shopify_json_url"):
            continue
        base = b["shopify_json_url"].split("/products.json")[0]
        ok, products, detail = fetch_products(base)
        b["scrape_ready"] = ok and bool(products)
        if ok and products:
            cur = detect_currency(base) or b.get("store_currency")
            st = price_stats(products, cur)
            b["store_currency"] = cur
            b["sample_product_count"] = len(products)
            if st and st["usd_low"] is not None and st["usd_median"] is not None and st["usd_high"] is not None:
                b["live_price_range_usd"] = {"low": st["usd_low"], "median": st["usd_median"], "high": st["usd_high"]}
            else:
                b.pop("live_price_range_usd", None)
        b["last_probed"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        print(f"{b['slug']:22} {'ready' if b['scrape_ready'] else 'NOT ready'} {detail}")
        time.sleep(0.3)
    cat["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    save_catalog(cat)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Instagram-native brand catalog and Shopify puller")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list", help="list catalog brands")
    p_list.add_argument("--lane")
    p_list.add_argument("--scrape-ready", action="store_true")
    p_list.add_argument("--source", choices=["ryan_seed", "north_star"])
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=cmd_list)
    p_pull = sub.add_parser("pull", help="pull live products, prices and image URLs for one brand")
    p_pull.add_argument("--brand", required=True)
    p_pull.add_argument("--limit", type=int, default=24)
    p_pull.add_argument("--cache", action="store_true", help="save result to personal_finder/ig_brands_cache/<slug>.json")
    p_pull.add_argument("--json", action="store_true")
    p_pull.set_defaults(func=cmd_pull)
    p_sum = sub.add_parser("summary", help="counts by lane, scrape-ready count, price benchmarks")
    p_sum.set_defaults(func=cmd_summary)
    p_ref = sub.add_parser("refresh", help="re-probe feeds and update snapshot fields in the catalog")
    p_ref.set_defaults(func=cmd_refresh)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
