import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest


def test_invalid_query_returns_json_without_breaking_server(demo_client):
    for route in ('feed', 'similar/0', 'blind_queue'):
        for price in ('abc', '-1', 'nan', 'inf', '1e999', '10&max_price=20'):
            with pytest.raises(HTTPError) as exc:
                demo_client.get(f'/api/{route}?max_price={price}')
            assert exc.value.code == 400 and json.load(exc.value)['error']
    assert demo_client.get('/api/feed?max_price=bands')['items']


def test_bad_bodies_do_not_write_or_trigger_generation(demo_client):
    for route, raw in [
        ('prospect', b'{'), ('prospect', b''), ('prospect', b'null'),
        ('prospect', b'{"listing_key": []}'), ('prospect', b'{}'),
        ('prospect', b'{"listing_key": "\\ud800"}'), ('prospect', b'\xff'),
        ('session', b'{"max_price": NaN}'), ('peak_outfits', b'[]'),
        ('peak_outfits', b'{"render": "false"}'), ('peak_outfits', b'{"item_ids":[{}]}'),
        ('peak_outfits', b'{"max_outfits":"lots"}'), ('cohort_vote', b'{"label": true}'),
    ]:
        req = Request(demo_client.base + '/api/' + route, data=raw,
                      headers={'Content-Type': 'application/json', 'Origin': demo_client.base})
        with pytest.raises(HTTPError) as exc:
            urlopen(req)
        assert exc.value.code == 400 and json.load(exc.value)['error']
    assert demo_client.get('/api/closet')['prospects'] == []
    assert demo_client.get('/api/peak_outfits')['outfits'] == []
