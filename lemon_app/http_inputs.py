"""Decode and validate browser inputs before invoking any application action."""

import json
import math
import re
from email.message import Message
from io import BufferedIOBase
from typing import Any
from urllib.parse import parse_qs

Payload = dict[str, Any]


def query_params(raw: str) -> dict[str, str]:
    values = parse_qs(raw, max_num_fields=30, errors='strict')
    if any(len(v) != 1 for v in values.values()):
        raise ValueError('Supply each query parameter once.')
    params = {k: v[0] for k, v in values.items()}
    for name in ('strict_fit', 'gems'):
        if params.get(name, '0') not in ('0', '1'):
            raise ValueError(f'{name} must be 0 or 1.')
    if 'seed_id' in params and not re.fullmatch(r'[0-9]{1,18}', params['seed_id']):
        raise ValueError('Invalid seed ID.')
    if 'cohort' in params and not re.fullmatch(r'[\w-][\w.-]*', params['cohort']):
        raise ValueError('Invalid cohort.')
    return params


def price_filter(params: dict[str, str], default: str = '') -> tuple[float | None, str]:
    raw = params.get('max_price', default)
    if raw in ('', 'bands'):
        return None, raw or 'any'
    try:
        price = float(raw)
    except ValueError:
        raise ValueError('max_price must be a number or bands.') from None
    if not math.isfinite(price) or price < 0:
        raise ValueError('max_price must be finite and nonnegative.')
    return price, 'flat'


REQUIRED = {
    'prospect': ('listing_key',),
    'unprospect': ('listing_key',),
    'dismiss': ('listing_key',),
    'click': ('listing_key',),
    'unflag': ('listing_key',),
    'boards': ('url',),
    'boards/select': ('urls',),
    'requests': ('text',),
    'threads': ('name',),
    'threads/delete': ('slug',),
    'peak_outfits/delete': ('peak_id',),
    'lens': ('image',),
    'cohort_vote': ('cohort_id', 'listing_key', 'label'),
}


def _integer(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**63


def _valid_field(route: str, key: str, value: object) -> bool:
    if key in ('render', 'check_live'):
        return type(value) is bool
    if key in ('presented_idx', 'elapsed_ms'):
        return value is None or _integer(value)
    if key == 'max_price':
        return value is None or (
            isinstance(value, (float, int)) and not isinstance(value, bool) and 0 <= value <= 1e308
        )
    if key in ('max_outfits', 'item_id'):
        return _integer(value)
    if key == 'item_ids':
        return isinstance(value, list) and all(_integer(i) for i in value)
    if key in ('urls', 'closet_ids', 'prospect_keys'):
        return isinstance(value, list) and all(isinstance(x, str) and x.strip() for x in value)
    if route == 'cohort_vote' and key == 'label':
        return type(value) is int and value in (-1, 0, 1)
    return isinstance(value, str)


def read_json(stream: BufferedIOBase, headers: Message, route: str) -> Payload:
    if headers.get('Transfer-Encoding') or len(headers.get_all('Content-Length', [])) != 1:
        raise ValueError('A single Content-Length is required.')
    length = int(headers.get('Content-Length', ''))
    if not 0 < length <= (17 * 1024 * 1024 if route == 'lens' else 1024 * 1024):
        raise ValueError('Missing or oversized request body.')
    try:
        body = json.loads(stream.read(length).decode('utf-8'))
        json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
    except (ValueError, RecursionError):
        raise ValueError('Invalid JSON.') from None
    if not isinstance(body, dict):
        raise ValueError('Expected a JSON object.')
    for key, value in body.items():
        if not _valid_field(route, key, value):
            raise ValueError(f'Invalid {key}.')
    for key in REQUIRED.get(route, ()):
        if key not in body or (isinstance(body[key], str) and not body[key].strip()):
            raise ValueError(f'{key} is required.')
    return body
