"""Unit tests for fresh-cohort ingestion and frozen blind evaluation."""
import json
import sqlite3
import sys

import numpy as np
import pytest

from discovery_lab import ingest_cohort as ic


def test_load_raw_records_formats(tmp_path):
    p_jsonl = tmp_path / 'a.jsonl'
    p_jsonl.write_text('{"url":"https://vinted.com/items/1","image_url":"https://i/1.jpg"}\n{"url":"https://vinted.com/items/2","image_url":"https://i/2.jpg"}\n')
    assert len(ic.load_raw_records(p_jsonl)) == 2

    p_arr = tmp_path / 'b.json'
    p_arr.write_text(json.dumps([{'url': 'https://depop.com/products/x', 'image_url': 'https://i/x.jpg'}]))
    assert len(ic.load_raw_records(p_arr)) == 1

    p_wrap = tmp_path / 'c.json'
    p_wrap.write_text(json.dumps({'listings': [{'url': 'https://ebay.com/itm/9', 'image_url': 'https://i/9.jpg'}]}))
    assert len(ic.load_raw_records(p_wrap)) == 1


def test_normalize_record_filters_sold_and_parses_price():
    assert ic.normalize_record({'is_sold': True, 'url': 'https://vinted.com/1', 'image_url': 'https://i/1.jpg'}) is None
    assert ic.normalize_record({'url': 'https://vinted.com/1'}) is None

    rec = ic.normalize_record({
        'url': 'https://www.vinted.com/items/12345-wool-pants',
        'title': 'Vintage Charcoal Pleated Wool Trousers 34x34',
        'brand': 'Pendleton',
        'price': '$28.50',
        'size': '34x34',
        'image_urls': ['https://img.example/1.jpg', 'https://img.example/2.jpg'],
    })
    assert rec is not None
    assert rec['source'] == 'vinted'
    assert rec['price'] == 28.5
    assert rec['image_url'] == 'https://img.example/1.jpg'
    assert rec['listing_key'].startswith('vinted:')


def test_evaluate_cohort_metrics(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ic, 'COHORTS_DIR', tmp_path)
    cdir = tmp_path / 'test_cohort'
    cdir.mkdir()
    rows = []
    for i in range(12):
        # First 6 items are true positives with high moda/siglip scores
        rows.append({
            'listing_key': f'vinted:{i}',
            'frozen_siglip': float(12 - i),
            'frozen_moda': float(12 - i) + (0.5 if i < 6 else -0.5),
            'frozen_combo': float(12 - i),
        })
    np.savez_compressed(cdir / 'cohort.npz', rows=json.dumps(rows), siglip=np.zeros((12, 4)), moda=np.zeros((12, 4)))

    db_path = tmp_path / 'votes.sqlite'
    with sqlite3.connect(str(db_path)) as db:
        db.execute('CREATE TABLE cohort_votes (cohort_id TEXT, listing_key TEXT, label INTEGER, arm TEXT, voted_at TEXT)')
        for i in range(12):
            lbl = 1 if i < 6 else -1
            arm = 'moda' if i % 2 == 0 else 'siglip'
            db.execute('INSERT INTO cohort_votes VALUES (?,?,?,?,?)', ('test_cohort', f'vinted:{i}', lbl, arm, '2026-12-29T00:00:00Z'))

    evaluate = ic.evaluate_cohort
    monkeypatch.setattr(ic, 'evaluate_cohort', lambda cohort: evaluate(cohort, db_path=db_path))
    monkeypatch.setattr(sys, 'argv', ['ingest_cohort.py', '--eval', '--cohort', 'test_cohort'])
    ic.main()
    res = json.loads(capsys.readouterr().out)
    assert res['presentation_audit'] is None
    assert res['rated'] == 12
    assert res['likes'] == 6
    assert res['base_rate'] == 0.5
    assert res['models']['siglip']['auc'] == 1.0
    assert res['models']['moda']['auc'] == 1.0
    assert res['arm_precision']['moda']['n'] == 6

    with sqlite3.connect(db_path) as db:
        db.execute('ALTER TABLE cohort_votes ADD COLUMN presented_idx INTEGER')
        db.execute('ALTER TABLE cohort_votes ADD COLUMN elapsed_ms INTEGER')
        db.execute('UPDATE cohort_votes SET presented_idx = rowid - 1, elapsed_ms = 900')
    ic.main()
    audit = json.loads(capsys.readouterr().out)['presentation_audit']
    assert audit['score_position_spearman'] == -1.0
    assert audit['quarters'][0] == {'n': 3, 'like_rate': 1.0, 'median_ms': 900}


def test_stage0_catches_title_inseam_when_size_is_bare_waist():
    from lemon_app.filters import deterministic_reject_reason
    # Bare W34 size must not hide a 30" inseam stated in the listing title
    assert deterministic_reject_reason({
        'price': 20.0,
        'brand': 'Kenneth Cole Reaction',
        'title': 'Kenneth Cole Y2K Baggy Jeans Mens 34 x 30',
        'size': 'W34',
    }) == 'short_inseam'
    assert deterministic_reject_reason({
        'price': 28.0,
        'brand': 'Pendleton',
        'title': 'Charcoal Pleated Wool Trousers Mens 34 x 34',
        'size': 'W34',
    }) is None


def test_resolve_embedding_mode_never_mixes_spaces(tmp_path):
    # Even when rembg is installed, missing historical nobg caches must resolve to 'raw' for both train and ingest.
    assert ic.resolve_embedding_mode(strip_bg=True, cache_dir=tmp_path, has_rembg=True) == 'raw'
    (tmp_path / 'siglip_nobg.npz').write_bytes(b'x')
    assert ic.resolve_embedding_mode(strip_bg=True, cache_dir=tmp_path, has_rembg=True) == 'raw'
    (tmp_path / 'moda_nobg.npz').write_bytes(b'x')
    assert ic.resolve_embedding_mode(strip_bg=True, cache_dir=tmp_path, has_rembg=True) == 'nobg'
    assert ic.resolve_embedding_mode(strip_bg=True, cache_dir=tmp_path, has_rembg=False) == 'raw'
    assert ic.resolve_embedding_mode(strip_bg=False, cache_dir=tmp_path, has_rembg=True) == 'raw'


def test_atomic_write_cohort_leaves_no_partial_files(tmp_path):
    out_dir = tmp_path / 'cohort_atomic'
    rows = [{'listing_key': 'grailed:1', 'title': 'Test Coat'}]
    ic.atomic_write_cohort(
        out_dir, rows, np.zeros((1, 4), dtype=np.float32), np.ones((1, 4), dtype=np.float32), {'cohort_id': 'c1'},
    )
    assert (out_dir / 'cohort.npz').is_file()
    assert (out_dir / 'manifest.json').is_file()
    assert not list(out_dir.glob('*.tmp'))
    loaded = np.load(out_dir / 'cohort.npz')
    assert json.loads(str(loaded['rows']))[0]['listing_key'] == 'grailed:1'



def test_cli_keeps_seller_evidence_separate_from_the_size_tag(tmp_path, monkeypatch):
    path = tmp_path / 'listings.jsonl'
    row = dict(source='grailed', external_id='10', size='W34', title='Cargo pants 35x32',
               price=50, url='https://example.com/10', image_url='https://example.com/p.jpg')
    path.write_text(json.dumps(row))
    evidence = dict(source='grailed', external_id='10', fit_status='conflict', conflicts=['waist'],
                    measurements=[dict(dimension='inseam', value=32, unit='in', source='description')])
    (tmp_path / 'evidence.jsonl').write_text('\n'.join(map(json.dumps, [
        evidence, {**evidence, 'source': 'depop', 'fit_status': 'review'}])))
    monkeypatch.setattr(ic, 'COHORTS_DIR', tmp_path)
    monkeypatch.setattr(ic, 'EXTREME_COHORT_IMGS', tmp_path / 'imgs')
    x = np.eye(2)
    monkeypatch.setattr(ic, 'load_historical_train', lambda **kw: (x, x, np.hstack([x, x]), np.array([0, 1]), set(), set()))
    monkeypatch.setattr(ic, '_download_one', lambda r, d: (r, 'test.jpg', 'digest', None))
    monkeypatch.setattr(ic, 'encode_both_encoders', lambda rows, **kw: (x[:1], x[:1]))
    monkeypatch.setattr(sys, 'argv', ['ingest_cohort.py', str(path), '--cohort', 'batch', '--no-strip-bg'])
    ic.main()
    with np.load(tmp_path / 'batch' / 'cohort.npz') as cohort:
        saved, = json.loads(str(cohort['rows']))
    assert saved['size'] == 'W34'
    assert saved['measurements'] == evidence['measurements']
    assert saved['fit_status'] == 'conflict'

    path.write_text(json.dumps({**row, 'title': 'Revised title'}))
    sys.argv.append('--force')
    ic.main()
    with np.load(tmp_path / 'batch' / 'cohort.npz') as cohort:
        assert json.loads(str(cohort['rows']))[0]['title'] == 'Revised title'


def test_cli_refuses_existing_cohort_before_loading_inputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ic, 'COHORTS_DIR', tmp_path)
    out = tmp_path / 'frozen'
    out.mkdir()
    (out / 'cohort.npz').write_bytes(b'original scores')
    (out / 'manifest.json').write_text('{"cohort_id":"frozen"}')
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    monkeypatch.setattr(sys, 'argv', ['ingest_cohort.py', 'missing.jsonl', '--cohort', 'frozen'])
    with pytest.raises(SystemExit) as error:
        ic.main()
    assert error.value.code == 2
    assert 'already exists' in capsys.readouterr().err
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def test_publication_cannot_replace_a_frozen_cohort(tmp_path):
    out = tmp_path / 'race'
    data = np.eye(1)
    ic.atomic_write_cohort(out, [{'frozen_combo': 1}], data, data, {'cohort_id': 'race'})
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    with pytest.raises(FileExistsError):
        ic.atomic_write_cohort(out, [{'frozen_combo': 2}], data, data, {'cohort_id': 'race'})
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def test_cli_rejects_unsafe_cohort_ids_before_ingestion(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ic, 'COHORTS_DIR', tmp_path)
    for name in ('../outside', '/tmp/other', '.', '_images', ''):
        monkeypatch.setattr(sys, 'argv', ['ingest_cohort.py', 'missing.jsonl', '--cohort', name])
        with pytest.raises(SystemExit) as error:
            ic.main()
        assert error.value.code == 2
        assert 'Invalid cohort' in capsys.readouterr().err


def test_manifest_failure_leaves_no_readable_cohort(tmp_path):
    out = tmp_path / 'incomplete'
    with pytest.raises(TypeError):
        ic.atomic_write_cohort(out, [], [], [], {'invalid': object()})
    assert not out.exists()


def test_simultaneous_publications_keep_one_consistent_pair(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from threading import Barrier

    out = tmp_path / 'same'
    barrier = Barrier(2, timeout=5)
    rename = Path.rename

    def publish(path, target):
        barrier.wait()
        return rename(path, target)

    def write(i):
        try:
            ic.atomic_write_cohort(out, [{'score': i}], [], [], {'run': i})
        except FileExistsError:
            return None
        return i

    monkeypatch.setattr(Path, 'rename', publish)
    with ThreadPoolExecutor(max_workers=2) as pool:
        winner, = [i for i in pool.map(write, (1, 2)) if i is not None]
    assert json.loads((out / 'manifest.json').read_text())['run'] == winner
    with np.load(out / 'cohort.npz') as data:
        assert json.loads(str(data['rows'])) == [{'score': winner}]
