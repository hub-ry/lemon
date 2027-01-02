"""Local shopping requests and Grokbot's file handoff."""
import json
import re
from threading import Lock
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit
from uuid import uuid4

from lemon_app.config import utc_now

MARKETS = {'grailed.com', 'depop.com', 'vinted.com', 'vinted.co.uk'}
REQUEST_ID = re.compile(r'[a-f0-9]{32}')


def product_url(text):
    parsed = urlsplit(text)
    host = parsed.hostname or ''
    if (parsed.scheme not in ('http', 'https') or parsed.username is not None or parsed.port is not None
            or not re.fullmatch(r'(?:[a-z0-9-]+\.)+[a-z]{2,}', host)
            or host.endswith(('.localhost', '.local', '.internal', '.home', '.lan'))):
        raise ValueError('Use a public product link or describe the piece.')
    params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
              if not k.lower().startswith(('utm_', 'gclid', 'fbclid'))]
    return parsed._replace(netloc=host, query=urlencode(params), fragment='').geturl()


def link_keywords(link):
    parsed = urlsplit(link)
    site = parsed.hostname.removeprefix('www.')
    words = [] if site in MARKETS else [site.split('.')[0]]
    for word in re.split(r'[^a-z0-9]+', unquote(parsed.path).lower()):
        if word.isalpha() and len(word) >= 3 and word not in {
            'product', 'products', 'shop', 'detail', 'listings', 'men', 'mens', 'women', 'womens', 'html',
        }:
            words.append(word)
    return ' '.join(dict.fromkeys(words))


def same_link(raw, link):
    try:
        return product_url(raw or '').rstrip('/') == link.rstrip('/')
    except ValueError:
        return False


def valid_match(match):
    if not isinstance(match, dict) or match.get('match') not in ('exact', 'similar'):
        return False
    if not isinstance(match.get('title'), str) or not isinstance(match.get('url'), str):
        return False
    try:
        parsed = urlsplit(product_url(match['url']))
        return parsed.scheme == 'https' and parsed.hostname.removeprefix('www.') in MARKETS
    except ValueError:
        return False


class RequestQueue:
    def __init__(self, directory):
        self.directory = directory
        self.lock = Lock()

    def get(self, key):
        if not REQUEST_ID.fullmatch(key):
            raise ValueError('Invalid request ID.')
        path = self.directory / f'{key}.json'
        if not path.exists():
            raise ValueError('Unknown request.')
        entry = json.loads(path.read_text())
        entry.update(status='queued', matches=[])
        try:
            result = json.loads(path.with_suffix('.result.json').read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return entry
        if isinstance(result, dict) and result.get('status') in ('partial', 'complete'):
            matches = result.get('matches', [])
            if isinstance(matches, list):
                entry.update(status=result['status'], matches=[m for m in matches if valid_match(m)][:20])
        return entry

    def recent(self):
        entries = [self.get(p.stem) for p in self.directory.glob('*.json') if REQUEST_ID.fullmatch(p.stem)]
        return sorted(entries, key=lambda e: e['created_at'], reverse=True)

    def submit(self, text):
        text = text.strip() if isinstance(text, str) else ''
        if not text or len(text) > 4096:
            raise ValueError('Enter a description or link of up to 4096 characters.')
        if re.match(r'^(?:www\.|[\w.-]+\.[a-z]{2,}/)\S*$', text, re.I):
            text = 'https://' + text
        is_link = bool(re.match(r'^[a-z][a-z0-9+.-]*://', text, re.I))
        if is_link:
            text = product_url(text)
        with self.lock:
            for entry in self.recent():
                if entry['status'] == 'queued' and entry['text'] == text:
                    return entry
            key = uuid4().hex
            record = {'id': key, 'text': text, 'created_at': utc_now(),
                      'kind': 'link' if is_link else 'description',
                      'query': link_keywords(text) if is_link else text}
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f'{key}.json'
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(record, ensure_ascii=False) + '\n')
            temp.replace(path)
            return self.get(key)
