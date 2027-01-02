"""Purchase advice for live recommendations. Blind evaluation keeps its frozen scores."""
import math
from dataclasses import dataclass

from lemon_app.discovery_ops import build_big_brother_quip, normalize_size


@dataclass(frozen=True)
class Advice:
    adjustment: float = 0.0
    warning: str = ''
    misfit: bool = False
    fit_check: dict | None = None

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


def _ask(reason, dimensions, adjustment=0.0):
    request = ' and '.join([', '.join(dimensions[:-1]), dimensions[-1]]) if len(dimensions) > 1 else dimensions[0]
    message = f'Hi! Could you measure the {request} in inches with the garment laid flat? Thanks!'
    return Advice(adjustment, reason if adjustment else '', fit_check={'reason': reason, 'message': message})


def _top_fit(item, conflict):
    letters = {normalize_size(str(tag))['letter'] for tag in (item.get('size'), item.get('tag_size')) if tag}
    letters.discard(None)
    dimensions = {'body_length': 'body length (shoulder to hem)', 'pit_to_pit': 'pit-to-pit width'}
    if item['category'] in ('knits', 'outerwear'):
        dimensions['sleeve_length'] = 'sleeve length (shoulder seam to cuff)'
    values = {key: _inches(item, key) for key in dimensions}
    if conflict or len(letters) > 1 or any(len(v) > 1 for v in values.values()):
        return _ask('Size details conflict. Confirm the measurements.', list(dimensions.values()), -1)
    if letters & {'XXS', 'XS', 'S', 'M', '3XL', '4XL'}:
        return Advice(-1.5, 'Outside your usual size range.', True)
    missing = [name for key, name in dimensions.items() if not values[key]]
    if values['body_length'] and min(values['body_length']) < 27:
        return _ask('Body length is under 27 inches. Check the cut.', [dimensions['body_length'], *missing], -0.8)
    if missing:
        reason = 'The listing is missing ' + ', '.join(name.split(' (')[0] for name in missing) + '.'
        return _ask(reason, missing, -0.7 if not item.get('size') else 0)
    return Advice()


def fit_advice(item):
    if not item.get('in_size_ok', True):
        return Advice(-1, misfit=True)
    conflict = item.get('conflicts') or item.get('fit_status') == 'conflict'
    if item['category'] in ('tops', 'knits', 'outerwear'):
        return _top_fit(item, conflict)
    if item['category'] != 'pants':
        return Advice()

    # Seller measurements take precedence over nominal labels. Never infer length from waist.
    sizes = [normalize_size(item.get('size')), normalize_size('', item.get('title'))]
    if item.get('tag_size'):
        sizes.append(normalize_size(str(item['tag_size'])))
    measured = _inches(item, 'waist_circumference') | {2 * w for w in _inches(item, 'flat_waist')}
    waist = measured or {s['waist'] for s in sizes if s['waist']}
    inseam = _inches(item, 'inseam') or {s['inseam'] for s in sizes if s['inseam']}
    width = 'waistband width (straight across)'
    leg = 'inseam (crotch seam to hem)'
    if conflict or len(waist) > 1 or len(inseam) > 1:
        return _ask('Size details conflict. Confirm waist and inseam.', [width, leg], -1)
    if waist and not 33 <= min(waist) <= 36:
        return Advice(-1.5, 'Pass - waist outside the 33-36 inch range.', True)
    if not inseam:
        return _ask('Inseam missing. Target 33 inches or longer.', [leg] if waist else [width, leg], -0.8)
    length = min(inseam)
    if length < 32:
        return Advice(-1.5, f'Pass - {length:g} inch inseam is too short.', True)
    if length < 33:
        return _ask(f'{length:g} inch inseam is below the 33 inch target.', [leg] if waist else [width, leg], -0.9)
    if not waist:
        return _ask('Waist measurement missing.', [width], -0.6)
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
    return Advice(round(adjustment, 3), warning, fit_check=fit.fit_check)
