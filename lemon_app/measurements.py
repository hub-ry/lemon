"""Finished garment dimensions. Keep tags and body measurements separate."""
import math
from collections import defaultdict
from dataclasses import dataclass

from lemon_app.config import BODY_LENGTH_TARGET, INSEAM_TARGET

CM_PER_INCH = 2.54
PANTS = ('waist_circumference', 'inseam', 'front_rise', 'thigh_width', 'leg_opening')
TOP = ('pit_to_pit', 'body_length', 'shoulder_width', 'sleeve_length')


@dataclass(frozen=True)
class Measurement:
    dimension: str
    cm: float
    source: str
    method: str


def measured_dimensions(item):
    """Return comparable measurements only. A paired unit display is one observation."""
    groups = defaultdict(list)
    for row in item.get('measurements') or []:
        if not isinstance(row, dict) or not row.get('source') or type(row.get('value')) is bool:
            continue
        dim = str(row.get('dimension', '')).strip().lower()
        unit = str(row.get('unit', '')).strip().lower()
        try:
            value = float(row['value'])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if unit in ('in', 'inch', 'inches', '"'):
            value *= CM_PER_INCH
        elif unit not in ('cm', 'centimeters', 'centimetres'):
            continue
        if dim == 'flat_waist':
            dim, value = 'waist_circumference', 2 * value
        if dim not in PANTS + TOP or not math.isfinite(value) or value <= 0:
            continue
        groups[dim].append(Measurement(dim, value, str(row['source']), str(row.get('method') or '')))
    return groups


def comparable_cm(group):
    if not group:
        return None
    values = [m.cm for m in group]
    # Allow the rounding of a tenth of an inch, never combine different landmarks.
    if max(values) - min(values) > 0.127 or len({m.method for m in group if m.method}) > 1:
        return None
    return values[0]


def _cm(value):
    return f'{value:.2f}'.rstrip('0').rstrip('.') + ' cm'


def drape_notes(item, references):
    category = item.get('category')
    if category not in ('pants', 'outerwear', 'knits', 'tops'):
        return ''
    if item.get('conflicts') or item.get('fit_status') == 'conflict':
        return 'Measurements conflict. Use the visible cut only. Do not infer precise fit.'
    groups = measured_dimensions(item)
    notes = []
    for dimension in PANTS if category == 'pants' else TOP:
        label = dimension.replace('_', ' ')
        value = comparable_cm(groups.get(dimension))
        if value is None:
            if dimension in groups:
                notes.append(f'{label} measurements conflict')
            elif dimension in ('inseam', 'body_length'):
                notes.append(f'{label} unknown')
            continue
        detail = f'{label} {_cm(value)}'
        target = references.get(category, {}).get(dimension)
        comparison = 'reference garment'
        if target is None and dimension in ('inseam', 'body_length'):
            target = (INSEAM_TARGET if dimension == 'inseam' else BODY_LENGTH_TARGET) * CM_PER_INCH
            comparison = 'preferred minimum'
        if type(target) in (float, int) and math.isfinite(target) and target > 0:
            delta = value - target
            if abs(delta) >= 0.01:
                if dimension.endswith('length') or dimension in ('inseam', 'front_rise'):
                    direction = 'shorter' if delta < 0 else 'longer'
                else:
                    direction = 'narrower' if delta < 0 else 'wider'
                detail += f' ({_cm(abs(delta))} {direction} than {comparison})'
        notes.append(detail)
    return ', '.join(notes) + '.'


def render_fit(items, style, start=1):
    references = style.get('fit_reference_cm') or {}
    details = [f'Image {i} garment: {note}' for i, item in enumerate(items, start)
               if (note := drape_notes(item, references))]
    if not details:
        return ''
    return '\n' + '\n'.join(details) + (
        '\nKeep the figure fixed. Preserve the actual cut even if awkward. Reflect the measured length when known: '
        'a short inseam can expose the ankle, excess length may fold over footwear, a cropped layer may reveal the shirt. '
        'Allow fabric to pull or bunch where supported by the photos and dimensions. '
        'Use the visible fabric stiffness and layering. Do not resize pieces for an ideal fit or invent missing '
        'measurements, stretch or body dimensions. Keep the image text-free.'
    )
