"""Benchmark raw vs. background-stripped embeddings (u2netp -> SigLIP + MODA) on Dec 19 -> Dec 23."""
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from rembg import new_session, remove
from safetensors.torch import load_file
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from transformers import SiglipVisionConfig, SiglipVisionModel

from benchmark_moda import eval_scores
from lemon_app.vision_weights import MODA_REPO
from lemon_app.cohort_metrics import bootstrap_delta
from extract import OUT
from policy import fit
from lemon_app.vision_weights import convert

SIGLIP_NOBG = OUT / 'siglip_nobg.npz'
MODA_NOBG = OUT / 'moda_nobg.npz'
BG_RGBA = (235, 233, 228, 255)


def strip_bg_for_embedding(path, session):
    """Strip seller/Photoroom background in memory onto neutral studio gray; display photos stay untouched."""
    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    im_small = im.resize((320, 320), Image.Resampling.BILINEAR)
    cut = remove(im_small, session=session, bgcolor=BG_RGBA).convert('RGB')
    return cut.resize((224, 224), Image.Resampling.BICUBIC)


def encode_stripped(rows):
    ids = [r['digest'] for r in rows]
    if SIGLIP_NOBG.exists() and MODA_NOBG.exists():
        cs, cm = np.load(SIGLIP_NOBG), np.load(MODA_NOBG)
        if np.array_equal(cs['ids'], ids) and np.array_equal(cm['ids'], ids):
            return normalize(cs['x']), normalize(cm['x'])

    t0 = time.perf_counter()
    session = new_session('u2netp')
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    siglip_path = next(
        Path.home().glob('.cache/huggingface/hub/models--timm--ViT-B-16-SigLIP/snapshots/*/open_clip_model.safetensors')
    )
    moda_path = hf_hub_download(repo_id=MODA_REPO, filename='open_clip_model.safetensors', local_files_only=True)

    def load_vit(wpath):
        m = SiglipVisionModel(SiglipVisionConfig()).vision_model.eval()
        m.load_state_dict(convert(load_file(wpath)), strict=True)
        return m.to(device)

    sig_m = load_vit(siglip_path)
    mod_m = load_vit(moda_path)

    sig_out, mod_out = [], []
    # Strip backgrounds in small thread batches, then batch-encode on MPS.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0, len(rows), 32):
            batch_rows = rows[i:i + 32]
            imgs = list(pool.map(lambda r: strip_bg_for_embedding(r['path'], session), batch_rows))
            x = torch.tensor(np.stack(imgs), dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1
            with torch.inference_mode():
                xt = x.to(device)
                sig_out.append(sig_m(xt).pooler_output.cpu().numpy())
                mod_out.append(mod_m(xt).pooler_output.cpu().numpy())
            if i % 256 == 0:
                print(f'[bg-strip] {i}/{len(rows)} ({time.perf_counter() - t0:.1f}s)', file=sys.stderr, flush=True)

    sx = np.vstack(sig_out).astype(np.float32)
    mx = np.vstack(mod_out).astype(np.float32)
    np.savez_compressed(SIGLIP_NOBG, x=sx, ids=ids)
    np.savez_compressed(MODA_NOBG, x=mx, ids=ids)
    print(f'[bg-strip] finished {len(rows)} images in {time.perf_counter() - t0:.1f}s', file=sys.stderr, flush=True)
    return normalize(sx), normalize(mx)


def main():
    data = np.load(OUT / 'photos.npz')
    rows = json.loads(str(data['rows']))
    sig_raw = normalize(np.load(OUT / 'siglip.npz')['x'])
    mod_raw = normalize(np.load(OUT / 'moda.npz')['x'])
    cmb_raw = normalize(np.hstack([sig_raw, mod_raw]))

    sig_nb, mod_nb = encode_stripped(rows)
    cmb_nb = normalize(np.hstack([sig_nb, mod_nb]))
    cmb_both = normalize(np.hstack([cmb_raw, cmb_nb]))

    times = np.array([r['voted_at'] for r in rows])
    n = next(i for i, t in enumerate(times) if t[:10] == times[-1][:10])
    y = np.array([int(r['label'] == 1) for r in rows])
    truth = y[n:]
    prices = np.array([np.nan if r['price'] is None else float(r['price']) for r in rows[n:]])

    with threadpool_limits(limits=1):
        scores = {
            'siglip_raw': fit(sig_raw[:n], y[:n]).decision_function(sig_raw[n:]),
            'siglip_nobg': fit(sig_nb[:n], y[:n]).decision_function(sig_nb[n:]),
            'moda_raw': fit(mod_raw[:n], y[:n]).decision_function(mod_raw[n:]),
            'moda_nobg': fit(mod_nb[:n], y[:n]).decision_function(mod_nb[n:]),
            'combo_raw': fit(cmb_raw[:n], y[:n]).decision_function(cmb_raw[n:]),
            'combo_nobg': fit(cmb_nb[:n], y[:n]).decision_function(cmb_nb[n:]),
            'combo_both': fit(cmb_both[:n], y[:n]).decision_function(cmb_both[n:]),
        }

    print(f'Split: train={n} (likes={y[:n].sum()}), test={len(truth)} (likes={truth.sum()})\n')
    for name, s in scores.items():
        eval_scores(name, truth, s, prices)

    print('\nPaired bootstrap 95% CI (nobg - raw):')
    for pair_name, a, b in [
        ('SigLIP nobg - raw', scores['siglip_raw'], scores['siglip_nobg']),
        ('MODA   nobg - raw', scores['moda_raw'], scores['moda_nobg']),
        ('Combo  nobg - raw', scores['combo_raw'], scores['combo_nobg']),
        ('Combo  both - raw', scores['combo_raw'], scores['combo_both']),
    ]:
        auc_d = bootstrap_delta(truth, a, b, roc_auc_score)
        ap_d = bootstrap_delta(truth, a, b, average_precision_score)
        ndcg_d = bootstrap_delta(truth, a, b, lambda yt, sc: ndcg_score([yt], [sc], k=20))
        print(
            f'  {pair_name}: '
            f'AUC {auc_d[0]:+.3f} [{auc_d[1]:+.3f}, {auc_d[2]:+.3f}] | '
            f'AP {ap_d[0]:+.3f} [{ap_d[1]:+.3f}, {ap_d[2]:+.3f}] | '
            f'NDCG@20 {ndcg_d[0]:+.3f} [{ndcg_d[1]:+.3f}, {ndcg_d[2]:+.3f}]'
        )


if __name__ == '__main__':
    main()
