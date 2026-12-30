# Lemon

Lemon is a secondhand clothing recommender built for one person: me. I wanted to know how good a ranking model can get on a single user's votes, and whether it could act like an older brother I could text a listing to. Would this fit? What would I wear it with? Is the brand worth the price? Sometimes the right answer is to pass.

It ranks Depop, Vinted and Grailed listings with logistic regression on frozen image embeddings (SigLIP, plus MODA, a fashion-tuned SigLIP), trained on about 1,300 of my like/pass votes. The write-up and an archive snapshot are at https://lemon.ryhub.dev.

## The short version

I froze the models on my December 19-23 votes, scraped 1,929 Grailed listings they had never seen, and rated all 1,894 in-size ones with the scores hidden. I liked 171 of them (9%). The full ranker put 36 of those likes in its top 50. Random order would get about 4.5. ROC-AUC was 0.817.

There are two caveats. First, this is one person rating in one 25-minute session. Second, the rating queue showed top-ranked items first, so the lowest-ranked 28% came in the last five minutes, when I was tired and going faster. I liked 8 of those 539 items, at about 1.7 items a second, against 163 of the first 1,355 at about 1.1 a second. Some of the gap between high- and low-ranked items could be fatigue. The queue now shuffles uniformly and logs each vote's position and time, so the next cohort can check this directly.

## What the app does

`lemon_app/` is a local web app: a stdlib Python HTTP server, SQLite and plain JavaScript.

- Explore is a Pinterest-style feed. Each listing's score combines my taste model, similarity to 52 saved inspiration photos, and a deal score against that brand's median price, with weights fit out-of-fold. The feed won't put two items from the same category or brand back to back, and it penalizes outerwear once it passes 24% of the feed, because otherwise it fills up with jackets. Clicks give a short-term boost that decays by 0.78 per click. Saving a piece only boosts items in the same category. Items I already voted on stay out of the live feed, and listings that have sold are hidden.
- More Like This builds a board of visual neighbors for any listing.
- Lens takes an uploaded photo, cuts out the garment, searches the catalog by image, and suggests brands I haven't liked yet.
- The blind queue serves a fresh cohort in random order with scores hidden. That is how the evaluation above was collected.
- The critic sends Gemini the photo, title, size, price and local brand median and gets back BUY, MAYBE or PASS with notes on brand, price and fit.
- Peak Outfit Mode takes up to 24 items from the current feed plus my closet and plans up to four full outfits. Gemini proposes the outfits. Code then drops IDs that don't exist, refuses two jackets or two pairs of pants in one look, and adds bottoms when the plan forgets them. The prompt asks for at least one outfit with no closet pieces. Each look is rendered on a studio mannequin. Without an API key, a rule-based planner takes over.
- Try-on renders one listing with closet pieces on the mannequin, using FLUX.2 Klein 4B when a BFL key is set and Gemini otherwise.

## Run it

The demo uses a small synthetic catalog and needs no private data or API keys:

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest -q tests/
python3 lemon_app/server.py --demo --port 8767
```

The offline experiments need the ML extras, my vote database and the cached photos, so they only run on my machine:

```bash
python3 -m pip install -e ".[ml,dev]"
cd discovery_lab
export HF_HUB_OFFLINE=1 LOKY_MAX_CPU_COUNT=4
python3 -m pytest -q test_policy.py test_ingest_cohort.py test_discovery_ops.py
python3 evaluate.py
python3 benchmark_moda.py
python3 benchmark_bg_strip.py
```

## Results

### December 29 Grailed cohort

Trained only on December 19-23 Depop and Vinted votes (1,292), frozen before scraping, no retraining. 1,894 in-size listings, 171 likes.

| Ranker | ROC-AUC | Avg precision | NDCG@20 | Likes@20 | Likes@50 | Outerwear in top 30 |
|---|---:|---:|---:|---:|---:|---:|
| Full ranker (taste + inspo + deal, OOF weights) | 0.8173 | **0.4613** | 0.8777 | **17/20** | **36/50** | 25/30 |
| Full ranker + `diversify_feed` (live Explore) | - | - | - | 16/20 | 27/50 | **8/30** |
| MODA | **0.8180** | 0.4430 | **0.8787** | **17/20** | 33/50 | 25/30 |
| SigLIP + MODA combo | 0.8121 | 0.4394 | 0.8257 | 16/20 | 33/50 | 27/30 |
| SigLIP | 0.8037 | 0.4154 | 0.7918 | 15/20 | 30/50 | 25/30 |
| Inspo photos only (52 photos, no votes) | 0.6887 | 0.2409 | 0.4859 | 10/20 | 23/50 | 29/30 |
| Random | 0.5000 | 0.0903 | - | 1.8/20 | 4.5/50 | - |

Adding the inspo and deal signals to MODA raised average precision from 0.4430 to 0.4613 and Likes@50 from 33 to 36. The live feed gives some of that back on purpose: diversification drops the top 30 from 24 likes to 19 but cuts outerwear from 25 of 30 to 8, across all five categories.

MODA beat SigLIP on ROC-AUC by +0.0144, with a paired bootstrap 95% CI of [+0.0006, +0.0274]. That is barely above zero, from one session, and the presentation-order problem above applies to it too. The NDCG@20 difference (+0.0869, CI [-0.0665, +0.2552]) is noise.

During labeling, the queue interleaved four arms (SigLIP, MODA, combo, random) in a fixed draft order, top-ranked first. That is the fatigue problem described above. `get_blind_queue` in `lemon_app/ranking.py` now defaults to uniform random order, with seeded Team Draft Interleaving as an option, and `cohort_votes` stores `presented_idx` and `elapsed_ms` for every vote.

Like rates by category were very uneven: outerwear 20.1% (90/448), accessories 9.7% (14/144), knits 8.5% (36/423), pants 3.6% (19/532), tops 3.5% (12/347). Secondhand pants are opt-in behind a filter, and Explore subtracts `8.0 * (share - 0.24)` once outerwear passes 24% of the feed.

### December 19 to December 23 split

765 training votes from December 19 (228 likes, 29.8%) and 527 test votes from December 23 (134 likes, 25.4%). One held-out day.

| Model | ROC-AUC | Likes in top 50 |
|---|---:|---:|
| SigLIP B/16, logistic regression | 0.728 | 31 |
| CLIP | 0.709 | 28 |
| Title and brand text (MiniLM) | 0.625 | 18 |
| SigLIP + text | 0.721 | 31 |
| 10 nearest SigLIP votes | 0.632 | 23 |
| SigLIP, background removed | 0.751 | 34 |
| MODA, background removed | 0.741 | 34 |
| SigLIP + MODA, background removed | 0.747 | 35 |

Removing backgrounds with `u2netp` (the original photos are still what gets displayed) helped every encoder by about 0.02 to 0.03 AUC. The 95% CIs on that gain were [-0.005, +0.051] for SigLIP, [+0.003, +0.045] for MODA and [+0.004, +0.054] for the combo. Combining raw and background-removed embeddings reached 36 of 50. The catch was price: the median asking price in the top 50 rose from $125 to $175, because cheap-looking thrift photos stopped pulling scores down. That is why the app now has category price bands and brand-median deal scores.

MODA without background removal moved an $840 Stone Island jacket I had passed on from #1 to #46 and raised NDCG@20 from 0.452 to 0.645 (CI [+0.003, +0.400]). Under a flat $40 cap, though, it lost to plain SigLIP, 8 of 20 against 10 of 20.

A deterministic filter cuts the 527 test items to 111 that are in my size and under $40 (18 likes, 16.2%) before any model runs. It now defaults to price bands by category: tops up to $55, knits $75, pants $95, outerwear $180. On the top 37 of those 111 (10 liked), the critic recommended 5 (4 BUY, 1 MAYBE) and passed on 32. Four of the five were real likes. That is 37 items, too few to trust without a fresh cohort.

### Things that didn't help

None of these moved past noise at n = 527: refitting online in vote order (0.728 to 0.737), weighting the last 40 votes (0.725), and a contextual bandit that took an uncertainty pick every fifth selection (47 likes in 105 picks against greedy's 51). Treating 17 Vinted seller groups as a collaborative-filtering proxy still gave 31 of 50.

### Ranking weights

`discovery_ops.fit_meta_ranker` fits the blend weights with 5-fold out-of-fold scores, and the app and the benchmarks use the same function. Standardized coefficients on December 19 were +1.041 for taste (background removed), +0.182 for inspo and -0.013 for deal, so the deal score gets almost no weight. These replaced hand-tuned weights (`0.65 * taste + 3.2 * inspo + deal`) that had dropped test AUC from 0.747 to 0.736. With diversification on, the learned weights kept 18 of the top 30 as likes while cutting outerwear from 23 of 30 to 9 of 30. Brand medians come only from December 19 to avoid leakage, and the click boost is left out of offline evaluation.

On the 198-item pool that passes the size filter and price bands (44 likes, 22.2%), the raw combo got 0.737 AUC (14 of the top 30 liked, 24 of 30 jackets), background removal got 0.770 (18 of 30), and adding the deal score got 0.782. The diversified production ranker kept 14 of 30 likes and cut outerwear from 24 of 30 to 11.

### Speed

From `discovery_lab/benchmark_pipeline.py`, using bootstrapped real embeddings, 5 warm-ups, 100 timed runs (15 at 100K), and a separate `tracemalloc` pass for memory:

| Items | Vectors | Peak alloc | `multi_interest` p50 / p95 | `diversify_feed(limit=80)` p50 / p95 / p99 |
|---:|---:|---:|---:|---:|
| 1,000 | 5.9 MB | 2.5 MB | 0.6 / 1.0 ms | 10.1 / 11.2 / 15.1 ms |
| 10,000 | 58.6 MB | 4.6 MB | 6.9 / 7.3 ms | 16.8 / 34.3 / 42.2 ms |
| 100,000 | 585.9 MB | 44.8 MB | 70.2 / 77.9 ms | 147.1 / 175.0 / 198.1 ms |

Past about 100K items, candidate generation should move to an ANN index such as `faiss` or `pgvector`, with `diversify_feed` running only on the shortlist.

End to end, `GET /api/feed?max_price=bands` over 3,221 real items took p50 20.1 ms, p95 26.5 ms and p99 43.9 ms across 1,000 sequential requests. With 8 concurrent workers it was p50 143.1 ms, p95 186.2 ms and p99 213.4 ms at 54.5 requests a second, with no errors or timeouts.

## Layout

- `discovery_lab/` holds the offline experiments: the chronological evaluation, encoder and background-removal benchmarks, shared ranking logic in `discovery_ops.py`, garment-segmented image search in `lens.py`, the deterministic filter and critic prompt in `expert.py`, and cohort ingestion in `ingest_cohort.py`. Its [README](discovery_lab/README.md) has the details.
- `lemon_app/` is the app. `server.py` routes HTTP, `ranking.py` builds the feeds and the blind queue, `catalog.py` loads listings and embeddings (or the synthetic demo), `providers.py` calls Gemini and BFL, and `storage.py` wraps SQLite.
- `tests/` covers the app through its HTTP API, with Gemini and BFL faked at the network boundary. CI runs Ruff, `tests/`, and the lab's policy and `discovery_ops` tests.

## Data that stays local

My vote and sighting databases (`personal_finder.sqlite`, `sell_tracker.sqlite`, `lemon_prospects.sqlite`), `.env` keys, cached embeddings in `.cache/`, my style notes (`taste_bible.md`, `personal_style.json`) and closet and inspiration photos are not in Git.

## What's missing

Everything here comes from one person. I haven't run a cohort with the randomized queue yet, so the headline number still carries the fatigue caveat. I also don't track whether the things I buy actually get worn.
