# Lemon

Single-user secondhand clothing discovery, visual lens, and studio mannequin workbench.

Live write-up and archive snapshot: **https://lemon.ryhub.dev**

## Architecture

- `discovery_lab/` - Chronological offline evaluation (`Dec 19` train -> `Dec 23` test), SigLIP vs. CLIP vs. MiniLM vs. MODA-Fashion-Distilled vs. background-stripped (`u2netp`) benchmarks (`benchmark_bg_strip.py`), shared discovery logic (`discovery_ops.py`: category-aware price bands, deal-vs-median scoring, size normalization, conversational nudge parsing, multi-interest Inspo max-pooling, category/brand/Visual MMR diversity, dynamic brand discovery, closet outfit recipes), garment-segmented reverse image search (`lens.py`), Stage-0 deterministic filtering (`expert.py`), and frozen cohort ingestion (`ingest_cohort.py`).
- `lemon_app/` - Modular local Pinterest-style Explore web app:
  - `config.py` - paths, env overrides (`LEMON_DB_PATH`, `LEMON_CLOSET_DIR`, `LEMON_INSPO_DIR`), model constants.
  - `storage.py` - SQLite persistence (`ProspectStore`) for Style Threads, prospects, dismissed items, sessions, and blind cohort votes.
  - `catalog.py` - `CatalogIndex` for archive + fresh cohorts + Inspo embeddings + self-contained `--demo` synthetic catalog.
  - `ranking.py` - `FeedEngine` for multi-interest Explore ranking, conversational nudges, Lemon Lens brand discovery, and blind cohort evaluation.
  - `providers.py` - `VisionProviders` for Gemini 4-pillar critic, BFL FLUX.2, and Gemini mannequin try-on with `shoe_style`-aware caching.
  - `server.py` - Thin HTTP router and CLI entrypoint.
  - `static/` - Separated `index.html`, `styles.css`, `app.js`, and `architecture.html`.
- `personal_finder/` - Local feed ingestion, brand catalog, image caching, and profile ranking helpers.
- `swipe_deck/` - Earlier local swipe-deck and outfit composition app (`run_swipe_deck.py`).
- `tests/` - Unit and integration tests (`test_lemon_app.py`, `test_personal_finder.py`, `test_swipe_deck.py`) plus `discovery_lab/test_*.py` and GitHub Actions CI (`.github/workflows/ci.yml`).

## Privacy & data boundary

Raw SQLite databases (`personal_finder.sqlite`, `sell_tracker.sqlite`, `lemon_prospects.sqlite`), `.env` keys, cached embeddings (`.cache/`), personal style configs (`taste_bible.md`, `personal_style.json`), and personal closet/inspo photos are intentionally kept out of Git.

## Quick start (zero private data required)

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest -q tests/
python3 lemon_app/server.py --demo --port 8767
```

For full local ML encoders, garment segmentation, and background-stripped embeddings:

```bash
python3 -m pip install -e ".[ml,dev]"
cd discovery_lab
export HF_HUB_OFFLINE=1 LOKY_MAX_CPU_COUNT=4
python3 -m pytest -q test_policy.py test_ingest_cohort.py test_discovery_ops.py
python3 evaluate.py
python3 benchmark_moda.py
python3 benchmark_bg_strip.py
```

## Summary of current offline evidence (single-user, one held-out day)

- **Split:** 765 votes from Dec 19 (228 likes, 29.8% base rate) -> 527 votes from Dec 23 (134 likes, 25.4% base rate).
- **SigLIP B/16 logistic regression (raw):** ROC-AUC `0.728`, `31/50` likes in top 50 (`62.0%` precision, ~2.4x base rate) vs. `23/50` for 10-nearest-neighbor.
- **Background-stripped embeddings (`u2netp` in memory, original seller photos kept for display):**
  - `SigLIP (nobg)`: ROC-AUC `0.728 -> 0.751` (`+0.023`, 95% CI `[-0.005, +0.051]`), AP `0.461 -> 0.493`, `34/50` likes.
  - `MODA (nobg)`: ROC-AUC `0.717 -> 0.741` (`+0.023`, 95% CI `[+0.003, +0.045]`), AP `0.485 -> 0.504`, `34/50` likes.
  - `SigLIP+MODA combo (nobg)`: ROC-AUC `0.718 -> 0.747` (`+0.029`, 95% CI `[+0.004, +0.054]`), `35/50` likes (`70%` precision). Combining raw + nobg reached `36/50` (`72%`). Top-20 NDCG delta stayed within noise (`[-0.192, +0.097]`), and median top-50 asking price rose (`$125 -> $175`) as thrift-floor cues disappeared, motivating category-aware price bands and brand-median deal context.
- **MODA-Fashion-Distilled (raw):** Top-20 NDCG `0.452 -> 0.645` (95% bootstrap CI `[+0.003, +0.400]`), dropped an `$840` Stone Island pass from `#1 -> #46`, but lost to vanilla SigLIP under a flat `$40` cap (`8/20` vs `10/20`).
- **Deterministic Stage-0 filter:** Cuts 527 Dec 23 items to 111 valid under-`$40` in-size items (`18/111` likes, `16.2%` base rate) before any vision model runs; now defaults to category-aware price bands (`tops <= $55`, `knits <= $75`, `pants <= $95`, `outerwear <= $180`).
- **4-pillar critic (`discovery_lab/expert.py`):** On the top 37 ranked items from that 111-item pool (`10/37` liked, `27.0%` subset base rate), recommended 5 items (`4 BUY`, `1 MAYBE`) and passed on 32; `4/5` recommendations were real Dec 23 likes (`80%` precision, `4/10` recall; small sample `n = 37`, needs a fresh cohort).
- **Within noise (inconclusive at n=527):** Online order replay (`0.728 -> 0.737`), last-40 weighting (`0.725`), and offline bandit replay (`47` vs `51` likes of `105`).

## Complete production pipeline ablation & scaling (`discovery_lab/benchmark_pipeline.py`)

Evaluating the full production stack (`Dec 19` train -> `Dec 23` test; brand medians computed strictly on `Dec 19` to prevent leakage):

- **Learned 5-fold OOF meta-stacker (replaces hand-tuned weights in `lemon_app/catalog.py`):**
  - Standardized coefficients on `Dec 19`: `taste_nobg = +1.041`, `inspo_maxpool = +0.182`, `deal_boost = -0.013` (raw: `w_taste = +1.073`, `w_inspo = +2.722`, `w_deal = -0.072`).
  - Hand-tuned weights (`0.65 * taste + 3.2 * inspo + deal`) over-weighted Inspo and **hurt** full-test AUC (`0.747 -> 0.736`) and diversified `L@30` (`16/30`). Replacing them with OOF-learned weights restored `L@30` to **`19/30` (`63.3%`)** while cutting max-category concentration from **`23/30` jackets -> `10/30` across 5 categories**.
  - On the **Stage-0 in-size + Smart-bands pool** (`n = 198`, `44` likes, `22.2%` base rate): `combo_raw` got `0.737` AUC (`14/30` likes, `24/30` jackets); `combo_nobg` reached `0.770` AUC (`18/30`); `nobg + deal_boost` reached `0.782` AUC; `learned + diversify` held `17/30` likes (`56.7%`) while cutting jackets to `13/30`.
- **Diversification & multi-interest scaling (vectorized rolling-window MMR in `discovery_ops.py`):**
  - `N = 1,000`: `5.9 MB` vectors, `0.7 ms` multi-interest, **`10.3 ms`** `diversify_feed(limit=80)` (down from `182.3 ms` pre-vectorization).
  - `N = 10,000`: `58.6 MB` vectors, `6.8 ms` multi-interest, **`37.1 ms`** `diversify_feed(limit=80)`.
  - `N = 100,000`: `585.9 MB` vectors, `98.9 ms` multi-interest, **`158.0 ms`** `diversify_feed(limit=80)` (beyond ~100K items, move candidate generation to an ANN index like `faiss`/`pgvector` and keep `diversify_feed` on the top-K shortlist).
- **Remaining gap:** All offline metrics above still share the single held-out `Dec 23` test day (`n = 527`). Publishing blind ratings on fresh cohorts (`dec29`+) via the **Blind Eval** tab is the next required validation step.
