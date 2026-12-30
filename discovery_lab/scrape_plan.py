"""Brand-seeded, newest-first multi-price-band scrape plan generator for high-signal cohorts."""
import argparse
import json

# Stratified by marketplace where each tier is actually mispriced or well-stocked.
CURATED_LANES = [
    {
        'lane': 'heritage_value',
        'markets': ['ebay', 'vinted'],
        'min_price': 20,
        'max_price': 90,
        'sort': 'newest',
        'brands': ['Pendleton', 'Woolrich', 'L.L. Bean', 'Eddie Bauer', 'Orvis', 'Filson', 'Brooks Brothers', 'Carhartt'],
        'silhouettes': ['wool coat', 'pleated wool trousers', 'canvas jacket', 'heavyweight knit', 'sherpa fleece'],
    },
    {
        'lane': 'archive_minimal',
        'markets': ['grailed', 'depop'],
        'min_price': 50,
        'max_price': 180,
        'sort': 'newest',
        'brands': ['Barbour', 'Engineered Garments', 'COS', 'Norse Projects', 'Universal Works', 'Margaret Howell', 'Nanamica', 'Beams Plus', 'Snow Peak'],
        'silhouettes': ['overcoat', 'wide pleated trousers', 'anorak', 'blouson jacket', 'boiled wool sweater'],
    },
    {
        'lane': 'dark_gorp',
        'markets': ['grailed', 'ebay', 'depop'],
        'min_price': 35,
        'max_price': 150,
        'sort': 'newest',
        'brands': ['Oakley', 'Nike ACG', 'Salomon', 'Gramicci', 'Arcteryx', 'CP Company', 'Patagonia'],
        'silhouettes': ['nylon pants', 'shell jacket', 'technical fleece', 'cargo trousers'],
    },
]


def build_scrape_plan(discovered_brands=None, sizes=('L', 'XL', '34x34', 'W34')):
    """Generate structured newest-first scrape queries across curated tiers + Lens discovered brands."""
    queries = []
    for lane in CURATED_LANES:
        for market in lane['markets']:
            for brand in lane['brands']:
                for sil in lane['silhouettes'][:2]:
                    queries.append({
                        'lane': lane['lane'],
                        'market': market,
                        'query': f'{brand} {sil}',
                        'brand': brand,
                        'min_price': lane['min_price'],
                        'max_price': lane['max_price'],
                        'sort': lane['sort'],
                        'sizes': list(sizes),
                    })

    for brand in (discovered_brands or []):
        b = (brand or '').strip()
        if not b:
            continue
        for market, lo, hi in (('ebay', 25, 110), ('grailed', 45, 180)):
            queries.append({
                'lane': 'lens_discovered',
                'market': market,
                'query': f'{b} jacket OR trousers OR coat',
                'brand': b,
                'min_price': lo,
                'max_price': hi,
                'sort': 'newest',
                'sizes': list(sizes),
            })
    return queries


def main():
    ap = argparse.ArgumentParser(description='Emit brand-seeded newest-first multi-price scrape plan JSON.')
    ap.add_argument('--discovered', nargs='*', default=[], help='Extra brand names surfaced by Lemon Lens')
    ap.add_argument('--out', default='', help='Optional output JSON path')
    args = ap.parse_args()
    plan = build_scrape_plan(discovered_brands=args.discovered)
    payload = json.dumps({'total_queries': len(plan), 'queries': plan}, indent=2)
    if args.out:
        from pathlib import Path

        Path(args.out).write_text(payload, encoding='utf-8')
        print(f'Wrote {len(plan)} queries to {args.out}')
    else:
        print(payload)


if __name__ == '__main__':
    main()
