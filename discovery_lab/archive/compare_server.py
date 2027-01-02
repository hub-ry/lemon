"""Localhost side-by-side visual comparator for SigLIP vs MODA-Fashion-Distilled."""
import argparse
import json
import sqlite3
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from lemon_app.config import OUT, ROOT
from lemon_app.filters import deterministic_reject_reason, fit


def build_payload():
    data = np.load(OUT / 'photos.npz')
    rows = json.loads(str(data['rows']))
    siglip = normalize(np.load(OUT / 'siglip.npz')['x'])
    moda = normalize(np.load(OUT / 'moda.npz')['x'])
    combo = normalize(np.hstack([siglip, moda]))

    # Load optional 4-pillar critic evaluations (prefer v2 filtered run)
    expert_path = OUT / 'expert_40_v2.json'
    if not expert_path.exists():
        expert_path = OUT / 'expert_40.json'
    expert_map = json.loads(expert_path.read_text()) if expert_path.exists() else {}

    # Pull original listing URLs and sizes from personal_finder.sqlite
    urls = {}
    sizes = {}
    with sqlite3.connect(f'file:{ROOT}/personal_finder.sqlite?mode=ro', uri=True) as db:
        for lk, url, size in db.execute('SELECT listing_key, url, size FROM personal_votes'):
            urls[lk] = url or ''
            sizes[lk] = size or ''

    times = np.array([r['voted_at'] for r in rows])
    n = next(i for i, t in enumerate(times) if t[:10] == times[-1][:10])
    y = np.array([int(r['label'] == 1) for r in rows])
    truth = y[n:]
    test_rows = rows[n:]

    models = {'siglip': siglip, 'moda': moda, 'combo': combo}
    scores = {k: fit(x[:n], y[:n]).decision_function(x[n:]) for k, x in models.items()}
    ranks = {k: (np.argsort(np.argsort(-s)) + 1).tolist() for k, s in scores.items()}

    # Cross-split near-duplicate flag (cosine > 0.95)
    dup_siglip = (siglip[n:] @ siglip[:n].T).max(axis=1) > 0.95
    dup_moda = (moda[n:] @ moda[:n].T).max(axis=1) > 0.95
    dup_any = dup_siglip | dup_moda

    # Bootstrap CI for MODA - SigLIP
    rng = np.random.default_rng(7)
    d_auc, d_ap, d_ndcg = [], [], []
    for _ in range(1000):
        idx = rng.integers(0, len(truth), size=len(truth))
        yt = truth[idx]
        if len(np.unique(yt)) < 2:
            continue
        d_auc.append(roc_auc_score(yt, scores['moda'][idx]) - roc_auc_score(yt, scores['siglip'][idx]))
        d_ap.append(average_precision_score(yt, scores['moda'][idx]) - average_precision_score(yt, scores['siglip'][idx]))
        d_ndcg.append(ndcg_score([yt], [scores['moda'][idx]], k=20) - ndcg_score([yt], [scores['siglip'][idx]], k=20))

    def summarize(mask):
        yt = truth[mask]
        out = {}
        for k, s in scores.items():
            sm = s[mask]
            o = np.argsort(-sm)
            out[k] = {
                'auc': round(float(roc_auc_score(yt, sm)), 3),
                'ap': round(float(average_precision_score(yt, sm)), 3),
                'ndcg20': round(float(ndcg_score([yt], [sm], k=min(20, len(yt)))), 3),
                'l20': int(yt[o[:min(20, len(yt))]].sum()),
                'l50': int(yt[o[:min(50, len(yt))]].sum()),
                'n': int(len(yt)),
                'likes': int(yt.sum()),
            }
        return out

    prices = np.array([float(r['price']) if r.get('price') is not None else np.nan for r in test_rows])
    items = []
    photo_map = {}
    for i, r in enumerate(test_rows):
        photo_map[str(i)] = r['path']
        source = 'depop' if r['listing_key'].startswith('depop:') else 'vinted'
        item_obj = {
            'id': i,
            'key': r['listing_key'],
            'source': source,
            'title': r.get('title') or '',
            'brand': r.get('brand') or '',
            'size': sizes.get(r['listing_key'], ''),
            'price': float(r['price']) if r.get('price') is not None else None,
            'vote': int(truth[i]),
            'url': urls.get(r['listing_key'], ''),
            'photo': f'/photo/{i}',
            'dup': bool(dup_any[i]),
            'siglip_rank': int(ranks['siglip'][i]),
            'moda_rank': int(ranks['moda'][i]),
            'combo_rank': int(ranks['combo'][i]),
            'siglip_score': round(float(scores['siglip'][i]), 4),
            'moda_score': round(float(scores['moda'][i]), 4),
            'combo_score': round(float(scores['combo'][i]), 4),
            'expert': None if deterministic_reject_reason({
                'price': r.get('price'), 'brand': r.get('brand'), 'title': r.get('title'), 'size': sizes.get(r['listing_key'], '')
            }, max_price=40.0) else expert_map.get(r['listing_key']),
        }
        items.append(item_obj)

    metrics = {
        'train_n': int(n),
        'test_n': int(len(truth)),
        'test_likes': int(truth.sum()),
        'dup_count': int(dup_any.sum()),
        'dup_likes': int(truth[dup_any].sum()),
        'overall': summarize(np.ones(len(truth), dtype=bool)),
        'clean': summarize(~dup_any),
        'budgets': {
            str(cap): summarize(np.isfinite(prices) & (prices <= cap))
            for cap in (25, 40, 60)
        },
        'bootstrap': {
            'auc': [round(float(np.mean(d_auc)), 3), round(float(np.percentile(d_auc, 2.5)), 3), round(float(np.percentile(d_auc, 97.5)), 3)],
            'ap': [round(float(np.mean(d_ap)), 3), round(float(np.percentile(d_ap, 2.5)), 3), round(float(np.percentile(d_ap, 97.5)), 3)],
            'ndcg20': [round(float(np.mean(d_ndcg)), 3), round(float(np.percentile(d_ndcg, 2.5)), 3), round(float(np.percentile(d_ndcg, 97.5)), 3)],
        },
    }
    return {'items': items, 'metrics': metrics}, photo_map


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Lemon Lab - SigLIP vs MODA-Fashion-Distilled</title>
<style>
  :root {
    --bg: #ebe9e4;
    --surface: #f7f5f0;
    --card: #fcfaf6;
    --ink: #191815;
    --muted: #5f5a52;
    --rule: #d2cdc2;
    --link: #1450a3;
    --like-bg: #e2f1e8;
    --like-ink: #175c35;
    --pass-bg: #f3e4e1;
    --pass-ink: #8a2f22;
    --up-bg: #e6eefc;
    --up-ink: #184ea8;
    --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    --serif: Georgia, "Times New Roman", serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.5 var(--sans); }
  a { color: var(--link); text-underline-offset: 2px; }
  .wrap { max-width: 1380px; margin: 0 auto; padding: 22px 20px 64px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 12px; padding-bottom: 14px; border-bottom: 1px solid var(--rule); }
  h1 { font: 700 24px/1.2 var(--serif); margin: 0; letter-spacing: -0.02em; }
  .sub { font: 12.5px/1.4 var(--mono); color: var(--muted); }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 14px; }
  .tab { font: 600 13.5px/1 var(--sans); background: var(--card); color: var(--muted); border: 1px solid var(--rule); border-radius: 999px; padding: 9px 15px; cursor: pointer; }
  .tab.active { background: var(--ink); color: #fff; border-color: var(--ink); }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; padding: 12px 14px; background: var(--card); border: 1px solid var(--rule); border-radius: 6px; margin-bottom: 18px; }
  .controls label { display: inline-flex; align-items: center; gap: 6px; font-size: 13.5px; color: var(--muted); }
  .controls select, .controls input[type=number] { font: 13.5px var(--sans); padding: 5px 8px; border: 1px solid #b5afa3; border-radius: 4px; background: #fff; color: var(--ink); }
  .controls .spacer { flex: 1; }
  .stat-strip { font: 12.5px/1.4 var(--mono); color: var(--muted); }

  /* Two-column comparison */
  .split { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; align-items: start; }
  .col { background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; padding: 14px; }
  .col-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; padding-bottom: 10px; margin-bottom: 12px; border-bottom: 1px solid var(--rule); }
  .col-head h2 { margin: 0; font: 700 17px/1.2 var(--sans); }
  .col-head .meta { font: 12px var(--mono); color: var(--muted); }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(175px, 1fr)); gap: 12px; }
  .card { background: var(--card); border: 1px solid var(--rule); border-radius: 6px; overflow: hidden; display: flex; flex-direction: column; }
  .img-box { aspect-ratio: 4/5; background: #e8e5de; position: relative; overflow: hidden; }
  .img-box img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .rank-pill { position: absolute; top: 7px; left: 7px; font: 700 11.5px var(--mono); background: rgba(25,24,21,0.85); color: #fff; padding: 2px 7px; border-radius: 4px; }
  .vote-pill { position: absolute; top: 7px; right: 7px; font: 700 11px var(--mono); padding: 2px 7px; border-radius: 4px; }
  .vote-pill.like { background: var(--like-bg); color: var(--like-ink); }
  .vote-pill.pass { background: var(--pass-bg); color: var(--pass-ink); }
  .delta-pill { position: absolute; bottom: 7px; left: 7px; font: 600 11px var(--mono); background: rgba(252,250,246,0.92); color: var(--ink); padding: 2px 6px; border-radius: 3px; border: 1px solid var(--rule); }
  .body { padding: 8px 10px 10px; display: flex; flex-direction: column; gap: 3px; flex: 1; }
  .price-row { display: flex; justify-content: space-between; align-items: baseline; font: 700 13.5px var(--mono); }
  .src { font-size: 11px; font-weight: 500; color: var(--muted); text-transform: uppercase; }
  .title { font-size: 12.5px; line-height: 1.32; color: var(--ink); display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
  .brand { font-size: 11.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  /* Blind A vs B Duel */
  .duel-wrap { max-width: 920px; margin: 0 auto; }
  .duel-score { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; background: var(--card); border: 1px solid var(--rule); border-radius: 6px; padding: 12px 16px; margin-bottom: 16px; font: 13px var(--mono); }
  .duel-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  .duel-card { background: var(--card); border: 2px solid var(--rule); border-radius: 8px; overflow: hidden; cursor: pointer; transition: border-color 0.12s, transform 0.1s; }
  .duel-card:hover { border-color: var(--ink); transform: translateY(-1px); }
  .duel-img { aspect-ratio: 4/5; max-height: 480px; width: 100%; background: #e8e5de; }
  .duel-img img { width: 100%; height: 100%; object-fit: contain; display: block; background: #f3f0e8; }
  .duel-info { padding: 12px 14px; }
  .duel-actions { display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; margin-top: 16px; }
  .btn { font: 600 14px var(--sans); padding: 10px 18px; border-radius: 6px; border: 1px solid var(--ink); background: var(--card); color: var(--ink); cursor: pointer; }
  .btn.primary { background: var(--ink); color: #fff; }
  .btn.muted { border-color: var(--rule); color: var(--muted); }
  .btn:hover { opacity: 0.9; }

  /* Metrics table */
  .metrics-grid { display: grid; gap: 16px; max-width: 960px; }
  .box { background: var(--card); border: 1px solid var(--rule); border-radius: 6px; padding: 16px 18px; }
  .box h3 { margin: 0 0 10px; font: 700 16px var(--sans); }
  table { width: 100%; border-collapse: collapse; font: 13.5px/1.45 var(--mono); }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--rule); }
  th { color: var(--muted); font-size: 11.5px; text-transform: uppercase; background: var(--surface); }
  tr:last-child td { border-bottom: none; }

  /* Style Critic cards */
  .expert-list { display: grid; gap: 14px; max-width: 1040px; }
  .expert-card { background: var(--card); border: 1px solid var(--rule); border-radius: 8px; overflow: hidden; display: grid; grid-template-columns: 210px 1fr; }
  .expert-card .img-box { aspect-ratio: 4/5; height: 100%; }
  .expert-body { padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; }
  .expert-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; }
  .expert-quote { font: 600 15.5px/1.4 var(--sans); background: var(--surface); border-left: 3px solid var(--ink); padding: 8px 12px; border-radius: 3px; }
  .pillars { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 14px; font-size: 13px; line-height: 1.42; }
  .pillars div strong { font: 700 11px var(--mono); text-transform: uppercase; color: var(--muted); display: block; margin-bottom: 2px; }
  .badge-buy { background: var(--like-bg); color: var(--like-ink); padding: 3px 8px; border-radius: 999px; font: 700 11.5px var(--mono); }
  .badge-maybe { background: #f6eed9; color: #7a5210; padding: 3px 8px; border-radius: 999px; font: 700 11.5px var(--mono); }
  .badge-pass { background: var(--pass-bg); color: var(--pass-ink); padding: 3px 8px; border-radius: 999px; font: 700 11.5px var(--mono); }

  .hidden { display: none !important; }
  @media (max-width: 900px) { .split, .duel-grid, .expert-card, .pillars { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>SigLIP B/16 vs. MODA-Fashion-Distilled</h1>
      <div class="sub" id="subtitle">Loading...</div>
    </div>
    <div class="sub">Dec 19 train (765) -> Dec 23 held-out test (527) · Same LogReg(C=4) head</div>
  </header>

  <div class="tabs" role="tablist">
    <button class="tab active" data-tab="expert">Style Critic (&le; $40)</button>
    <button class="tab" data-tab="side">Side-by-Side Top Picks</button>
    <button class="tab" data-tab="disagree">Biggest Disagreements</button>
    <button class="tab" data-tab="duel">Blind A-vs-B Duel</button>
    <button class="tab" data-tab="metrics">Metrics &amp; Audits</button>
  </div>

  <div class="controls" id="filterBar">
    <label>Max price
      <select id="maxPrice">
        <option value="">Any price</option>
        <option value="25">&le; $25</option>
        <option value="40">&le; $40</option>
        <option value="60">&le; $60</option>
        <option value="100">&le; $100</option>
      </select>
    </label>
    <label>Market
      <select id="market">
        <option value="">Both</option>
        <option value="depop">Depop</option>
        <option value="vinted">Vinted</option>
      </select>
    </label>
    <label>Right model
      <select id="rightModel">
        <option value="moda">MODA-Fashion-Distilled</option>
        <option value="combo">SigLIP + MODA Ensemble</option>
      </select>
    </label>
    <label>Show top
      <select id="topN">
        <option value="24">24</option>
        <option value="50">50</option>
        <option value="100">100</option>
      </select>
    </label>
    <label><input type="checkbox" id="hideLabels"> Blind mode (hide old Dec 23 votes)</label>
    <label><input type="checkbox" id="hideDups"> Hide train-test near-dups (&gt;0.95)</label>
    <div class="spacer"></div>
    <div class="stat-strip" id="poolStat"></div>
  </div>

  <div id="tab-expert" class="expert-list"></div>
  <div id="tab-side" class="split hidden"></div>
  <div id="tab-disagree" class="split hidden"></div>
  <div id="tab-duel" class="duel-wrap hidden"></div>
  <div id="tab-metrics" class="metrics-grid hidden"></div>
</div>

<script>
let DATA = null;
let ACTIVE_TAB = 'expert';
let DUEL = { pairs: [], idx: 0, moda: 0, siglip: 0, bothBad: 0, bothGood: 0, revealed: false };

function fmtPrice(p) { return p == null ? '$?' : '$' + (Math.abs(p - Math.round(p)) < 0.01 ? Math.round(p) : p.toFixed(2)); }

function filteredItems() {
  const maxP = Number(document.getElementById('maxPrice').value || 0);
  const market = document.getElementById('market').value;
  const hideDups = document.getElementById('hideDups').checked;
  return DATA.items.filter(it => {
    if (maxP && (it.price == null || it.price > maxP)) return false;
    if (market && it.source !== market) return false;
    if (hideDups && it.dup) return false;
    return true;
  });
}

function makeCard(it, rankNum, rightKey, blind, badgeText) {
  const voteHtml = blind ? '' : `<span class="vote-pill ${it.vote ? 'like' : 'pass'}">${it.vote ? 'LIKED' : 'PASS'}</span>`;
  const otherRank = rightKey === 'combo' ? it.combo_rank : it.moda_rank;
  const delta = badgeText || `sig#${it.siglip_rank} · ${rightKey === 'combo' ? 'ens' : 'moda'}#${otherRank}`;
  const linkOpen = it.url ? `<a href="${it.url}" target="_blank" rel="noopener noreferrer">` : '';
  const linkClose = it.url ? '</a>' : '';
  return `
    <div class="card">
      ${linkOpen}
      <div class="img-box">
        <img src="${it.photo}" loading="lazy" alt="">
        <span class="rank-pill">#${rankNum}</span>
        ${voteHtml}
        <span class="delta-pill">${delta}</span>
      </div>
      ${linkClose}
      <div class="body">
        <div class="price-row"><span>${fmtPrice(it.price)}</span><span class="src">${it.source}</span></div>
        <div class="title" title="${it.title.replace(/"/g, '&quot;')}">${it.title || '(untitled)'}</div>
        <div class="brand">${it.brand || 'Unbranded'}${it.dup ? ' · near-dup' : ''}</div>
      </div>
    </div>`;
}

function renderSide() {
  const items = filteredItems();
  const topN = Number(document.getElementById('topN').value);
  const rightKey = document.getElementById('rightModel').value;
  const blind = document.getElementById('hideLabels').checked;
  const leftSorted = [...items].sort((a, b) => b.siglip_score - a.siglip_score).slice(0, topN);
  const rightSorted = [...items].sort((a, b) => b[rightKey + '_score'] - a[rightKey + '_score']).slice(0, topN);
  const leftLikes = leftSorted.filter(x => x.vote === 1).length;
  const rightLikes = rightSorted.filter(x => x.vote === 1).length;
  const overlap = leftSorted.filter(x => rightSorted.some(y => y.id === x.id)).length;
  document.getElementById('poolStat').textContent = `Pool: ${items.length} items · Top-${leftSorted.length} overlap: ${overlap}/${leftSorted.length}`;
  const rightTitle = rightKey === 'combo' ? 'SigLIP + MODA Ensemble' : 'MODA-Fashion-Distilled';
  document.getElementById('tab-side').innerHTML = `
    <div class="col">
      <div class="col-head"><h2>SigLIP B/16 (Baseline)</h2><span class="meta">${blind ? 'Blind' : `${leftLikes}/${leftSorted.length} liked`}</span></div>
      <div class="grid">${leftSorted.map((it, idx) => makeCard(it, idx + 1, rightKey, blind)).join('')}</div>
    </div>
    <div class="col">
      <div class="col-head"><h2>${rightTitle}</h2><span class="meta">${blind ? 'Blind' : `${rightLikes}/${rightSorted.length} liked`}</span></div>
      <div class="grid">${rightSorted.map((it, idx) => makeCard(it, idx + 1, rightKey, blind)).join('')}</div>
    </div>`;
}

function renderDisagree() {
  const items = filteredItems();
  const topN = Number(document.getElementById('topN').value);
  const rightKey = document.getElementById('rightModel').value;
  const blind = document.getElementById('hideLabels').checked;
  const rankField = rightKey + '_rank';
  // MODA/Combo ranked much higher than SigLIP (siglip_rank - other_rank large AND in top half of right model)
  const modaFav = [...items].filter(x => x[rankField] <= 120).sort((a, b) => (b.siglip_rank - b[rankField]) - (a.siglip_rank - a[rankField])).slice(0, topN);
  const sigFav = [...items].filter(x => x.siglip_rank <= 120).sort((a, b) => (b[rankField] - b.siglip_rank) - (a[rankField] - a.siglip_rank)).slice(0, topN);
  const mLikes = modaFav.filter(x => x.vote === 1).length;
  const sLikes = sigFav.filter(x => x.vote === 1).length;
  const rightName = rightKey === 'combo' ? 'Ensemble' : 'MODA';
  document.getElementById('poolStat').textContent = `Showing biggest rank disagreements inside top-120`;
  document.getElementById('tab-disagree').innerHTML = `
    <div class="col">
      <div class="col-head"><h2>${rightName} loved, SigLIP buried</h2><span class="meta">${blind ? 'Blind' : `${mLikes}/${modaFav.length} liked`}</span></div>
      <div class="grid">${modaFav.map((it, idx) => makeCard(it, idx + 1, rightKey, blind, `+${it.siglip_rank - it[rankField]} spots (sig#${it.siglip_rank}->#${it[rankField]})`)).join('')}</div>
    </div>
    <div class="col">
      <div class="col-head"><h2>SigLIP loved, ${rightName} buried</h2><span class="meta">${blind ? 'Blind' : `${sLikes}/${sigFav.length} liked`}</span></div>
      <div class="grid">${sigFav.map((it, idx) => makeCard(it, idx + 1, rightKey, blind, `+${it[rankField] - it.siglip_rank} spots (#${it[rankField]}<-sig#${it.siglip_rank})`)).join('')}</div>
    </div>`;
}

function initDuel() {
  const items = filteredItems();
  const rightKey = document.getElementById('rightModel').value;
  const rankField = rightKey + '_rank';
  const modaOnly = [...items].filter(x => x[rankField] <= 100 && x.siglip_rank > 100).sort((a, b) => a[rankField] - b[rankField]);
  const sigOnly = [...items].filter(x => x.siglip_rank <= 100 && x[rankField] > 100).sort((a, b) => a.siglip_rank - b.siglip_rank);
  const pairs = [];
  const count = Math.min(modaOnly.length, sigOnly.length, 30);
  for (let i = 0; i < count; i++) {
    const flip = Math.random() < 0.5;
    pairs.push({
      left: flip ? modaOnly[i] : sigOnly[i],
      right: flip ? sigOnly[i] : modaOnly[i],
      leftOwner: flip ? 'moda' : 'siglip',
      rightOwner: flip ? 'siglip' : 'moda',
    });
  }
  DUEL = { pairs, idx: 0, moda: 0, siglip: 0, bothBad: 0, bothGood: 0, revealed: false };
}

function voteDuel(choice) {
  const pair = DUEL.pairs[DUEL.idx];
  if (!pair) return;
  if (choice === 'left') DUEL[pair.leftOwner]++;
  else if (choice === 'right') DUEL[pair.rightOwner]++;
  else if (choice === 'bad') DUEL.bothBad++;
  else if (choice === 'good') DUEL.bothGood++;
  DUEL.idx++;
  renderDuel();
}

function renderDuel() {
  const el = document.getElementById('tab-duel');
  const total = DUEL.moda + DUEL.siglip + DUEL.bothBad + DUEL.bothGood;
  const scoreHtml = DUEL.revealed
    ? `<strong>MODA wins: ${DUEL.moda}</strong> · <strong>SigLIP wins: ${DUEL.siglip}</strong> · Both good: ${DUEL.bothGood} · Both bad: ${DUEL.bothBad}`
    : `Completed: ${total}/${DUEL.pairs.length} pairs (blind - click Reveal anytime)`;
  const head = `
    <div class="duel-score">
      <span>${scoreHtml}</span>
      <div>
        <button class="btn muted" onclick="DUEL.revealed=!DUEL.revealed;renderDuel()">${DUEL.revealed ? 'Hide score' : 'Reveal score'}</button>
        <button class="btn muted" onclick="initDuel();renderDuel()">Reset duel</button>
      </div>
    </div>`;
  const pair = DUEL.pairs[DUEL.idx];
  if (!pair) {
    DUEL.revealed = true;
    el.innerHTML = head + `<div class="box"><h3>Duel complete!</h3><p>MODA picked winners <strong>${DUEL.moda}</strong> times vs. SigLIP <strong>${DUEL.siglip}</strong> times (Both good: ${DUEL.bothGood}, Both bad: ${DUEL.bothBad}).</p></div>`;
    return;
  }
  const sideCard = (it, side, key) => `
    <div class="duel-card" onclick="voteDuel('${side}')">
      <div class="duel-img"><img src="${it.photo}" alt=""></div>
      <div class="duel-info">
        <div class="price-row"><span>${fmtPrice(it.price)}</span><span class="src">${it.source} · [${key}]</span></div>
        <div class="title">${it.title || '(untitled)'}</div>
        <div class="brand">${it.brand || 'Unbranded'}</div>
      </div>
    </div>`;
  el.innerHTML = head + `
    <div class="duel-grid">
      ${sideCard(pair.left, 'left', 'A / ←')}
      ${sideCard(pair.right, 'right', 'D / →')}
    </div>
    <div class="duel-actions">
      <button class="btn primary" onclick="voteDuel('left')">← Prefer Left (A)</button>
      <button class="btn" onclick="voteDuel('good')">Both Good (W)</button>
      <button class="btn muted" onclick="voteDuel('bad')">Both Bad (S)</button>
      <button class="btn primary" onclick="voteDuel('right')">Prefer Right (D) →</button>
    </div>`;
}

function renderMetrics() {
  const m = DATA.metrics;
  const rowsHtml = (obj) => ['siglip', 'moda', 'combo'].map(k => {
    const r = obj[k];
    const label = k === 'siglip' ? 'SigLIP B/16' : k === 'moda' ? 'MODA-Fashion-Distilled' : 'SigLIP + MODA Ensemble';
    return `<tr><td>${label}</td><td>${r.auc.toFixed(3)}</td><td>${r.ap.toFixed(3)}</td><td>${r.ndcg20.toFixed(3)}</td><td>${r.l20}/20</td><td>${r.l50}/${Math.min(50, r.n)}</td></tr>`;
  }).join('');
  const b = m.bootstrap;
  const budgetsHtml = Object.entries(m.budgets).map(([cap, obj]) => `
    <div class="box">
      <h3>Hard Price Ceiling &le; $${cap} (pool=${obj.siglip.n}, likes=${obj.siglip.likes})</h3>
      <table><thead><tr><th>Model</th><th>AUC</th><th>AP</th><th>NDCG@20</th><th>Likes@20</th><th>Likes@50</th></tr></thead><tbody>${rowsHtml(obj)}</tbody></table>
    </div>`).join('');
  document.getElementById('tab-metrics').innerHTML = `
    <div class="box">
      <h3>Overall Dec 23 Held-Out Set (n=${m.test_n}, likes=${m.test_likes})</h3>
      <table><thead><tr><th>Model</th><th>AUC</th><th>AP</th><th>NDCG@20</th><th>Likes@20</th><th>Likes@50</th></tr></thead><tbody>${rowsHtml(m.overall)}</tbody></table>
      <p style="font:13px var(--mono);color:var(--muted);margin:12px 0 0">
        Paired Bootstrap 95% CI (MODA - SigLIP):
        AUC ${b.auc[0] >= 0 ? '+' : ''}${b.auc[0].toFixed(3)} [${b.auc[1]}, ${b.auc[2]}] ·
        AP ${b.ap[0] >= 0 ? '+' : ''}${b.ap[0].toFixed(3)} [${b.ap[1]}, ${b.ap[2]}] ·
        NDCG@20 ${b.ndcg20[0] >= 0 ? '+' : ''}${b.ndcg20[0].toFixed(3)} [${b.ndcg20[1]}, ${b.ndcg20[2]}]
      </p>
    </div>
    <div class="box">
      <h3>Near-Duplicate Clean Split (removed ${m.dup_count} train-test pairs with cosine &gt; 0.95; ${m.dup_likes} were likes)</h3>
      <table><thead><tr><th>Model</th><th>AUC</th><th>AP</th><th>NDCG@20</th><th>Likes@20</th><th>Likes@50</th></tr></thead><tbody>${rowsHtml(m.clean)}</tbody></table>
    </div>
    ${budgetsHtml}`;
}

function renderExpert() {
  const blind = document.getElementById('hideLabels').checked;
  const judged = DATA.items.filter(x => x.expert && x.expert.score >= 0).sort((a, b) => b.expert.score - a.expert.score);
  if (!judged.length) {
    document.getElementById('tab-expert').innerHTML = '<div class="box">No critic evaluations cached yet. Run <code>python3 -m discovery_lab.archive.expert</code>.</div>';
    return;
  }
  const buys = judged.filter(x => x.expert.verdict === 'BUY');
  const maybes = judged.filter(x => x.expert.verdict === 'MAYBE');
  const passes = judged.filter(x => x.expert.verdict === 'PASS');
  const top20Likes = judged.slice(0, 20).filter(x => x.vote === 1).length;
  document.getElementById('poolStat').textContent =
    `Judged ${judged.length} <= $40 picks: ${buys.length} BUY · ${maybes.length} MAYBE · ${passes.length} PASS` + (blind ? '' : ` · Top-20 Dec 23 likes: ${top20Likes}/20`);

  const badgeCls = v => v === 'BUY' ? 'badge-buy' : v === 'MAYBE' ? 'badge-maybe' : 'badge-pass';
  const pBadgeCls = v => v === 'STEAL' ? 'badge-buy' : v === 'FAIR' ? 'badge-maybe' : 'badge-pass';
  document.getElementById('tab-expert').innerHTML = judged.map((it, idx) => {
    const e = it.expert;
    const voteHtml = blind ? '' : `<span class="vote-pill ${it.vote ? 'like' : 'pass'}">${it.vote ? 'DEC23: LIKED' : 'DEC23: PASS'}</span>`;
    const linkOpen = it.url ? `<a href="${it.url}" target="_blank" rel="noopener noreferrer">` : '';
    const linkClose = it.url ? '</a>' : '';
    return `
      <div class="expert-card">
        ${linkOpen}<div class="img-box"><img src="${it.photo}" loading="lazy" alt=""><span class="rank-pill">#${idx + 1} · ${e.score}</span>${voteHtml}</div>${linkClose}
        <div class="expert-body">
          <div class="expert-top">
            <div>
              <strong>${fmtPrice(it.price)}</strong> · ${it.brand || 'Unbranded'} · ${it.size || 'size ?'} · <span class="src">${it.source}</span>
              <div style="font-size:13px;color:var(--muted)">${it.title}</div>
            </div>
            <div style="display:flex;gap:6px;align-items:center">
              <span class="${badgeCls(e.verdict)}">${e.verdict} (${e.score})</span>
              <span class="${pBadgeCls(e.price_verdict)}">${e.price_verdict}</span>
            </div>
          </div>
          <div class="expert-quote">“${e.one_liner}”</div>
          <div class="pillars">
            <div><strong>1. Brand &amp; Vibe</strong>${e.brand_read}</div>
            <div><strong>2. Price &amp; Quality</strong>${e.price_note}</div>
            <div><strong>3. Fit &amp; Fabric</strong>${e.fit_note}</div>
            <div><strong>4. Archetype &amp; Closet</strong>${e.archetype_note}</div>
          </div>
        </div>
      </div>`;
  }).join('');
}

function renderAll() {
  for (const name of ['expert', 'side', 'disagree', 'duel', 'metrics']) {
    document.getElementById('tab-' + name).classList.toggle('hidden', name !== ACTIVE_TAB);
  }
  document.getElementById('filterBar').classList.toggle('hidden', ACTIVE_TAB === 'metrics');
  if (ACTIVE_TAB === 'expert') renderExpert();
  else if (ACTIVE_TAB === 'side') renderSide();
  else if (ACTIVE_TAB === 'disagree') renderDisagree();
  else if (ACTIVE_TAB === 'duel') renderDuel();
  else renderMetrics();
}

document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => {
    ACTIVE_TAB = btn.dataset.tab;
    document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b === btn));
    if (ACTIVE_TAB === 'duel' && DUEL.pairs.length === 0) initDuel();
    renderAll();
  });
});

for (const id of ['maxPrice', 'market', 'rightModel', 'topN', 'hideLabels', 'hideDups']) {
  document.getElementById(id).addEventListener('change', () => {
    if (ACTIVE_TAB === 'duel') initDuel();
    renderAll();
  });
}

document.addEventListener('keydown', e => {
  if (ACTIVE_TAB !== 'duel') return;
  if (e.key === 'ArrowLeft' || e.key.toLowerCase() === 'a') voteDuel('left');
  else if (e.key === 'ArrowRight' || e.key.toLowerCase() === 'd') voteDuel('right');
  else if (e.key.toLowerCase() === 's') voteDuel('bad');
  else if (e.key.toLowerCase() === 'w') voteDuel('good');
});

fetch('/api/data').then(r => r.json()).then(d => {
  DATA = d;
  document.getElementById('subtitle').textContent =
    `SigLIP AUC ${d.metrics.overall.siglip.auc.toFixed(3)} vs MODA AUC ${d.metrics.overall.moda.auc.toFixed(3)} vs Ensemble ${d.metrics.overall.combo.auc.toFixed(3)}`;
  initDuel();
  renderAll();
});
</script>
</body>
</html>
"""


def serve(port):
    with threadpool_limits(limits=1):
        payload, photo_map = build_payload()
    payload_bytes = json.dumps(payload).encode('utf-8')
    html_bytes = HTML.encode('utf-8')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ('/', '/index.html'):
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if path == '/api/data':
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Length', str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)
                return
            if path.startswith('/photo/'):
                pid = path.split('/', 2)[2]
                fpath = photo_map.get(pid)
                if fpath and Path(fpath).is_file():
                    raw = Path(fpath).read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', str(len(raw)))
                    self.send_header('Cache-Control', 'public, max-age=3600')
                    self.end_headers()
                    self.wfile.write(raw)
                    return
            self.send_error(HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Comparator serving at http://127.0.0.1:{port}/', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8766)
    serve(parser.parse_args().port)
