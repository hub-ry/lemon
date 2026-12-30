# Lemon

Single-user secondhand clothing recommendation experiments and local exploration app.

Live write-up and archive snapshot: **https://lemon.ryhub.dev**

## What is in this repo

- `discovery_lab/` - Chronological offline evaluation (`Dec 19` train -> `Dec 23` test), SigLIP vs. CLIP vs. MiniLM vs. MODA-Fashion-Distilled benchmarks, Stage-0 deterministic fit/budget filter (`expert.py`), and the 4-pillar structured VLM critic.
- `lemon_app/` - Local Pinterest-style Explore UI (`server.py`, `static/index.html`, `static/architecture.html`) with Style Threads (`Dark`, `Dark Gorp`, `Indie`, `Wholesome`), session preface filtering, per-card visual similarity, AI-photo/dropship flagging (`audit_authenticity.py`), blind cohort evaluation, and studio mannequin try-on previews.
- `personal_finder/` - Local feed ingestion, brand catalog, image caching, and profile ranking helpers.
- `swipe_deck/` - Earlier local swipe-deck and outfit composition app (`run_swipe_deck.py`).
- `tests/` - Unit tests for `personal_finder` and `swipe_deck` (plus `discovery_lab/test_policy.py` and `discovery_lab/test_ingest_cohort.py`).

## Privacy & data boundary

Raw SQLite databases (`personal_finder.sqlite`, `sell_tracker.sqlite`, `lemon_prospects.sqlite`), `.env` keys, cached embeddings (`.cache/`), personal style configs (`taste_bible.md`, `personal_style.json`), and personal closet/inspo photos are intentionally kept out of Git.

## Running tests

```bash
python3 -m pytest -q tests/
cd discovery_lab && python3 -m pytest -q test_policy.py
```

## Running the offline benchmark (requires local SQLite + cached embeddings)

```bash
cd discovery_lab
export HF_HUB_OFFLINE=1 LOKY_MAX_CPU_COUNT=4
python3 evaluate.py
python3 benchmark_moda.py
```

## Running the local Explore UI

```bash
python3 lemon_app/server.py --port 8767
```

## Summary of current offline evidence (single-user, one held-out day)

- **Split:** 765 votes from Dec 19 (228 likes, 29.8% base rate) -> 527 votes from Dec 23 (134 likes, 25.4% base rate).
- **SigLIP B/16 logistic regression:** ROC-AUC `0.728`, `31/50` likes in top 50 (`62.0%` precision, ~2.4x base rate) vs. `23/50` for 10-nearest-neighbor (`p ~ 0.1` on one 50-item slice).
- **MODA-Fashion-Distilled:** Top-20 NDCG `0.452 -> 0.645` (95% bootstrap CI `[+0.003, +0.400]`, barely above zero on one day), dropped an `$840` Stone Island pass from `#1 -> #46`, but lost to vanilla SigLIP under a `$40` cap (`8/20` vs `10/20`).
- **Deterministic Stage-0 filter:** Cuts 527 Dec 23 items to 111 valid under-`$40` in-size items (`18/111` likes, `16.2%` base rate) before any vision model runs.
- **4-pillar critic (`discovery_lab/expert.py`):** On the top 37 ranked items from that 111-item pool (`10/37` liked, `27.0%` subset base rate), recommended 5 items (`4 BUY`, `1 MAYBE`) and passed on 32; `4/5` recommendations were real Dec 23 likes (`80%` precision, `4/10` recall; small sample `n = 37`, needs a fresh cohort).
- **Within noise (inconclusive at n=527):** Online order replay (`0.728 -> 0.737`), last-40 weighting (`0.725`), and offline bandit replay (`47` vs `51` likes of `105`).
