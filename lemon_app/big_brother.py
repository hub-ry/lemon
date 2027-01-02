"""Purchase advice for live recommendations. Blind evaluation keeps its frozen scores."""
import math
from dataclasses import dataclass

from lemon_app.discovery_ops import build_big_brother_quip, normalize_size


@dataclass(frozen=True)
class Advice:
    adjustment: float = 0.0
    warning: str = ''
    misfit: bool = False

    def quip(self, item):
        if self.warning:
            return {'tone': 'warn', 'text': self.warning}
        return build_big_brother_quip(item)


def _inches(item, dimension):
    values = set()
    for row in item.get('measurements') or []:
        if not isinstance(row, dict) or not row.get('source'):
            continue
        if str(row.get('dimension')).strip().lower() != dimension:
            continue
        unit = str(row.get('unit')).strip().lower()
        try:
            value = float(row['value'])
        except (KeyError, TypeError, ValueError):
            continue
        if unit in ('cm', 'centimeters'):
            value /= 2.54
        elif unit not in ('in', 'inch', 'inches', '"'):
            continue
        if math.isfinite(value) and value > 0:
            values.add(round(value, 2))
    return values


def fit_advice(item):
    if not item.get('in_size_ok', True):
        return Advice(-1, misfit=True)
    if item.get('conflicts') or item.get('fit_status') == 'conflict':
        return Advice(-1, 'Size details conflict. Ask for measurements.')
    if item['category'] != 'pants':
        if item['category'] in ('tops', 'knits', 'outerwear'):
            lengths = _inches(item, 'body_length')
            if lengths and min(lengths) < 27:
                return Advice(-0.8, 'Body length under 27 inches. Check the cut.')
            if not item.get('size'):
                return Advice(-0.7, 'Size missing. Ask for length and pit-to-pit width.')
        return Advice()

    # Seller measurements take precedence over nominal labels. Never infer length from waist.
    sizes = [normalize_size(item.get('size')), normalize_size('', item.get('title'))]
    if item.get('tag_size'):
        sizes.append(normalize_size(str(item['tag_size'])))
    waist = _inches(item, 'waist_circumference') or {s['waist'] for s in sizes if s['waist']}
    inseam = _inches(item, 'inseam') or {s['inseam'] for s in sizes if s['inseam']}
    if len(waist) > 1 or len(inseam) > 1:
        return Advice(-1, 'Size details conflict. Confirm waist and inseam.')
    if waist and not 33 <= min(waist) <= 36:
        return Advice(-1.5, 'Pass - waist outside the 33-36 inch range.', True)
    if not inseam:
        return Advice(-0.8, 'Ask for the inseam. Target 33 inches or longer.')
    length = min(inseam)
    if length < 32:
        return Advice(-1.5, f'Pass - {length:g} inch inseam is too short.', True)
    if length < 33:
        return Advice(-0.9, f'{length:g} inch inseam is below the 33 inch target.')
    if not waist:
        return Advice(-0.6, 'Ask for the waist measurement.')
    return Advice()


def within_budget(item, cap):
    if cap is None:
        return True
    if item.get('price') is None or item.get('currency', 'USD').upper() != 'USD':
        return False
    shipping = item.get('shipping')
    if type(shipping) not in (float, int) or not math.isfinite(shipping) or shipping < 0:
        shipping = 0
    return item['price'] + shipping <= cap


def purchase_advice(item):
    """Apply purchase tradeoffs in rank-score units, independently of the taste model."""
    fit = fit_advice(item)
    if fit.misfit:
        return fit
    adjustment, warning = fit.adjustment, fit.warning
    expert = item.get('expert') or {}
    if expert.get('offline') or expert.get('score', 0) < 0:
        expert = {}
    verdict = expert.get('verdict')
    deal = item.get('deal') or {}
    if (item.get('condition') or '').strip().lower() in {'poor', 'damaged', 'worn', 'heavily worn', 'for parts'}:
        adjustment -= 0.8
        warning = warning or 'Seller reports wear. Check the flaws before buying.'
    if expert.get('price_verdict') in {'OVERPRICED', 'RED_FLAG'}:
        adjustment -= 0.9
        warning = warning or expert.get('price_note') or 'Price flagged by the listing review.'
    elif deal.get('badge') == 'HIGH':
        adjustment -= 0.7
        warning = warning or f"Ask is {deal['pct_diff']}% above the brand median. Check similar pieces."
    if verdict == 'PASS':
        adjustment -= 1.2
        warning = warning or expert.get('one_liner') or 'The listing review recommends passing.'
    elif not warning:
        if verdict == 'BUY':
            adjustment += 0.65
        if deal.get('badge') in {'STEAL', 'GOOD'}:
            adjustment += deal['boost']
    return Advice(round(adjustment, 3), warning)
