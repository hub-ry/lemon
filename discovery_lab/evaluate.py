"""Train on earlier days, evaluate on the final day, export a visual audit."""
import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from extract import OUT, ROOT
from policy import chronological, collaborative, fit, groups, replay


def load():
    data = np.load(OUT/'photos.npz')
    rows = json.loads(str(data['rows']))
    vectors = {'clip': normalize(data['clip'])}
    for name in ['siglip','text']:
        other = np.load(OUT/f'{name}.npz')
        if not np.array_equal(other['ids'], [r['digest'] for r in rows]):
            raise ValueError(f'Rebuild {name} for this photo set')
        vectors[name] = normalize(other['x'])
    vectors['combined'] = normalize(np.hstack([vectors['siglip'], vectors['text']]))
    return rows, vectors


def collections(rows, path):
    if path:
        with Path(path).open() as file:
            return groups(rows, ((r['creator'],r['listing_key']) for r in csv.DictReader(file)))
    with sqlite3.connect(f'file:{ROOT}/sell_tracker.sqlite?mode=ro', uri=True) as db:
        pairs = db.execute("""SELECT json_extract(raw_json,'$.seller_id'),listing_key
                              FROM listings WHERE source='vinted' AND julianday(first_seen_at)<=julianday(?)""",
                           (rows[-1]['voted_at'],))
        return groups(rows, pairs)


def sheet(rows, y, queries, neighbors):
    canvas = Image.new('RGB',(6*162, len(queries)*212),'white')
    draw = ImageDraw.Draw(canvas)
    for j, q in enumerate(queries):
        for k, i in enumerate([q,*neighbors[q]]):
            x, top = k*162, j*212
            with Image.open(rows[i]['path']) as img:
                tile = ImageOps.contain(ImageOps.exif_transpose(img).convert('RGB'), (156,180))
            canvas.paste(tile,(x+(160-tile.width)//2,top))
            draw.text((x+8,top+182), ('Query ' if not k else '')+('liked' if y[i] else 'passed'),
                      fill='#116646' if y[i] else '#854630')
    canvas.save(OUT/'neighbors.jpg', quality=90)


def main(path=None):
    rows, vectors = load()
    times = np.array([r['voted_at'] for r in rows])
    n = next(i for i,t in enumerate(times) if t[:10]==times[-1][:10])
    y = np.array([int(r['label']==1) for r in rows])
    truth = y[n:]
    print('Train, test, test likes:',n,len(truth),truth.sum())
    scores = {}
    for name,x in vectors.items():
        scores[name] = fit(x[:n], y[:n]).decision_function(x[n:])
    x = vectors['siglip']
    neighbors = np.argsort(-(x[n:]@x[:n].T), axis=1)
    scores['nearest10'] = y[neighbors[:,:10]].mean(1)
    sheet(rows, y, n+np.flatnonzero(truth)[:5], {i+n:v[:5] for i,v in enumerate(neighbors)})
    scores['online'], scores['recent40'] = chronological(x, y, times, n)
    sets = collections(rows[:n], path)
    print('Creator' if path else 'Seller proxy',len(sets),'groups,',sum(map(len,sets)),'memberships')
    signal = collaborative(x,y[:n],sets)
    scores['cooccurrence'] = scores['siglip'] + 2*signal
    print('Method             AUC    AP    likes@50')
    for name,s in scores.items():
        print(f'{name:17} {roc_auc_score(truth,s):.3f}  {average_precision_score(truth,s):.3f}  {truth[np.argsort(-s)[:50]].sum()}')
    for source in ['vinted','depop']:
        mask = np.array([r['listing_key'].startswith(source+':') for r in rows[n:]])
        if len(np.unique(truth[mask]))==2:
            print(source, 'AUC', {k:round(float(roc_auc_score(truth[mask],v[mask])),3) for k,v in scores.items()})
    greedy, explore = [replay(x,y,n,flag) for flag in (False,True)]
    print('Greedy, UCB likes, picks, replacements:',y[greedy].sum(),y[explore].sum(),len(greedy),len(set(explore)-set(greedy)))
    with (OUT/'ranking.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['listing_key','vote',*scores])
        for i in np.argsort(-scores['siglip']):
            writer.writerow([rows[n+i]['listing_key'],truth[i],*[s[i] for s in scores.values()]])


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main(*sys.argv[1:])
