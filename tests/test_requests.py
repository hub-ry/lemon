import json
from urllib.error import HTTPError

import pytest


def test_request_queues_once_and_separates_local_and_remote(demo_client):
    client = demo_client
    app = client.app
    app.catalog.by_key['demo:3']['title'] = 'Yellow crewneck sweatshirt'
    query = {'text': 'Find me a yellow Gucci sweatshirt'}
    req = client.post('/api/requests', query)
    assert client.post('/api/requests', query)['id'] == req['id']
    assert len(client.get('/api/requests')['requests']) == 1
    queued = app.requests.directory / (req['id'] + '.json')
    assert json.loads(queued.read_text())['text'] == query['text']
    feed = '/api/feed?request_id=' + req['id']
    result = client.get(feed)
    assert result['request']['status'] == 'queued'
    assert not result['items']
    assert [i['listing_key'] for i in result['similar']] == ['demo:3']
    assert not client.get(feed + '&max_price=5')['similar']
    app.catalog.by_key['demo:3']['brand'] = 'Gucci'
    result = client.get(feed)
    assert result['items'][0]['listing_key'] == 'demo:3'
    assert not result['similar']
    receipt = queued.with_suffix('.result.json')
    receipt.write_text(json.dumps({'status': 'partial', 'matches': [
        {'title': 'Sweatshirt', 'url': 'https://www.grailed.com/listings/123', 'match': 'exact'},
        {'title': 'Fake', 'url': 'javascript:alert(1)', 'match': 'similar'},
    ]}))
    done = client.get(feed)['request']
    assert done['status'] == 'partial' and len(done['matches']) == 1
    assert client.post('/api/requests', query)['id'] != req['id']


def test_product_link_finds_existing_and_similar_without_fetching(demo_client):
    item = demo_client.app.catalog.by_key['demo:5']
    item.update(title='Black shirt', brand='Nike')
    def request(text):
        rec = demo_client.post('/api/requests', {'text': text})
        return demo_client.get('/api/feed?request_id=' + rec['id'])
    exact = request(item['url'] + '?utm_source=share')['items']
    assert [i['listing_key'] for i in exact] == ['demo:5']
    url = 'https://www.nike.com/t/black-shirt/BV2654-010?utm_source=abc'
    result = request(url)
    assert result['request']['text'] == url.split('?')[0]
    assert not result['items']
    assert [i['listing_key'] for i in result['similar']] == ['demo:5']
    assert not request('https://example.com/12345')['items']
    for invalid in ['', 'http://127.0.0.1/a', 'https://a:b@nike.com/a', 'file:///etc/config']:
        with pytest.raises(HTTPError) as exc:
            request(invalid)
        assert exc.value.code == 400
