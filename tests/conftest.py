import json
import threading
import urllib.request

import pytest

from lemon_app.server import create_server


class DemoClient:
    def __init__(self, base, app):
        self.base = base
        self.app = app

    def get(self, path):
        with urllib.request.urlopen(f'{self.base}{path}', timeout=5) as r:
            return json.loads(r.read())

    def post(self, path, body):
        req = urllib.request.Request(
            f'{self.base}{path}',
            data=json.dumps(body).encode(),
            headers={'Content-Type': 'application/json', 'Origin': self.base},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())


@pytest.fixture
def demo_client(tmp_path):
    server, app = create_server(port=0, demo=True, db_path=tmp_path / 'demo.sqlite', demo_dir=tmp_path / 'imgs')
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield DemoClient(f'http://127.0.0.1:{server.server_address[1]}', app)
    finally:
        server.shutdown()
        server.server_close()
