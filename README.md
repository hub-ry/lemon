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

## Fresh unseen cross-marketplace blind evaluation (`dec29`, `n = 1,355`)

All models below were trained **only** on Dec 19-23 Depop/Vinted votes (`n = 1,292`) and frozen before scraping **1,929 unseen Grailed listings** (`dec29`). Ryan blindly rated **1,355** items (`163` likes, **`12.0%`** strict "standout piece" base rate) across a 4-arm randomized interleaved queue (`siglip`, `moda`, `combo`, `random`) with scores hidden:

| Frozen Model (zero retraining) | ROC-AUC | Avg Precision | NDCG@20 | Likes@20 | Likes@50 |
|---|---:|---:|---:|---:|---:|
| **MODA (fashion-tuned SigLIP)** | **`0.7824`** | **`0.4596`** | **`0.8787`** | **`17/20` (85%)** | **`33/50` (66%)** |
| **SigLIP + MODA combo** | `0.7772` | `0.4562` | `0.8257` | `16/20` (80%) | `33/50` (66%) |
| **Vanilla SigLIP** | `0.7690` | `0.4315` | `0.7918` | `15/20` (75%) | `30/50` (60%) |
| *Random baseline (`12.0%`)* | *`0.5000`* | *`0.1203`* | - | *`2.4/20`* | *`6.0/50`* |

- **7.1x precision lift at top 20 (`17/20` standout likes vs. `12.0%` base rate)** with zero-shot cross-marketplace generalization from Depop/Vinted to Grailed.
- **Randomized blind arm hit rates across all 1,355 items:** `combo` `13.9%` (`47/339`), `moda` `13.6%` (`46/339`), `siglip` `13.6%` (`46/339`) vs. `random` `7.1%` (`24/338`) - ~2x lift across the entire queue.
- **MODA vs. SigLIP paired bootstrap 95% CI:** AUC `+0.0135 [-0.0049, +0.0319]`, NDCG@20 `+0.0859 [-0.0672, +0.2700]` (MODA leads every metric; gap to vanilla SigLIP still crosses zero slightly).
- **Per-category blind like rates (`dec29`):** Outerwear **`21.6%`** (`90/417`), Accessories **`14.3%`** (`11/77`), Knits **`9.9%`** (`35/355`), Pants **`5.1%`** (`19/374`), Tops **`3.8%`** (`12/320`). This confirmed quantitatively that Lemon is strongest as a **standout outerwear / knit / accessory finder** rather than a basics or secondhand-pants finder, and calibrated `diversify_feed`'s soft category shares accordingly.

## Offline pipeline ablation, scaling & HTTP latency (`discovery_lab/benchmark_pipeline.py`)

Evaluating the shared static ranking stack (`Dec 19` train -> `Dec 23` test; brand medians computed strictly on `Dec 19` to prevent leakage; live click-session decay from `POST /api/click` is excluded from static offline evaluation):

- **Shared unclipped 5-fold OOF meta-ranker (`discovery_ops.fit_meta_ranker` / `combine_rank_score`, used identically in `lemon_app` and benchmarks):**
  - Standardized coefficients on `Dec 19`: `taste_nobg = +1.041`, `inspo_maxpool = +0.182`, `deal_boost = -0.013` (raw unclipped: `w_taste = +1.0726`, `w_inspo = +2.7219`, `w_deal = -0.0720`).
  - Replacing earlier hand-tuned weights (`0.65 * taste + 3.2 * inspo + deal`, which hurt full-test AUC `0.747 -> 0.736`) with shared OOF weights restored diversified `L@30` to **`19/30` (`63.3%`)** while cutting max-category concentration from **`23/30` jackets -> `10/30` across 5 categories**.
  - On the **Stage-0 in-size + Smart-bands pool** (`n = 198`, `44` likes, `22.2%` base rate): `combo_raw` got `0.737` AUC (`14/30` likes, `24/30` jackets); `combo_nobg` reached `0.770` AUC (`18/30`); `nobg + deal_boost` reached `0.782` AUC; `learned_prod + diversify` held `17/30` likes (`56.7%`) while cutting jackets to `13/30`.
- **Realistic-distribution scaling (3 warm-ups, 15 timed runs, bootstrapped real embeddings, separate `tracemalloc` peak pass):**
  - `N = 1,000`: `5.9 MB` vectors, `2.5 MB` peak alloc, `multi_interest` `p50=0.5ms / p95=0.7ms`, `diversify_feed(limit=80)` **`p50=10.4ms / p95=10.5ms / p99=10.5ms`**.
  - `N = 10,000`: `58.6 MB` vectors, `4.6 MB` peak alloc, `multi_interest` `p50=6.7ms / p95=7.0ms`, `diversify_feed(limit=80)` **`p50=16.9ms / p95=22.2ms / p99=31.2ms`**.
  - `N = 100,000`: `585.9 MB` vectors, `44.8 MB` peak alloc, `multi_interest` `p50=67.8ms / p95=76.9ms`, `diversify_feed(limit=80)` **`p50=142.6ms / p95=146.6ms / p99=147.3ms`** (beyond ~100K items, move candidate generation to an ANN index like `faiss`/`pgvector` and keep `diversify_feed` on the top-K shortlist).
- **End-to-end live HTTP `GET /api/feed?max_price=bands` (3,221 real items):**
  - Sequential (30 reqs): **`p50=18.9ms / p95=21.2ms / p99=21.9ms`**.
  - 8 concurrent workers (40 reqs): **`p50=127.8ms / p95=200.3ms / p99=482.1ms`**, **`51.3 req/s`**.
- **Remaining gap:** Multi-user generalization (beyond a single user) and longitudinal post-purchase wear outcomes remain future work.
