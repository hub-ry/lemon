# Lemon discovery lab

The lab uses shared code from [lemon_app](../lemon_app/). Start with the
[real-data walkthrough](../README.md#running-on-real-data) to build the historical cache.
Run the commands below from `discovery_lab/` inside the installed environment.

## Script index

Active includes standalone experiments and tests. Archived scripts are kept for historical reference.

| Script | Status | Purpose |
| --- | --- | --- |
| `__init__.py` | Active | Marks the offline tools as a Python package. |
| `extract.py` | Active | Joins vote history to cached JPEGs, removes duplicate photos and encodes CLIP features. |
| `siglip.py` | Active | Encodes the same photos with SigLIP in archive order. |
| `text.py` | Active | Embeds brand and title text with MiniLM for a text baseline. |
| `ingest_cohort.py` | Active | Downloads listing photos, freezes scores and evaluates blind votes. |
| `blind_results.py` | Active | Computes paired bootstrap intervals for the historical rankers. |
| `benchmark_moda.py` | Active | Caches MODA embeddings and compares them with SigLIP. |
| `benchmark_bg_strip.py` | Active | Compares raw and background-stripped embeddings. |
| `benchmark_pipeline.py` | Active | Measures ranking ablations, latency and HTTP concurrency. |
| `evaluate.py` | Active | Evaluates held-out days and exports a visual audit. |
| `policy.py` | Active | Implements chronological scoring, collection signals and replay. |
| `rank.py` | Active | Ranks a directory of photos with optional creator collections. |
| `pinterest_capture.py` | Active | Forwards the original command to the app's board capture tool. |
| `scrape_plan.py` | Active | Emits marketplace queries grouped by brand and price. |
| `test_blind_results.py` | Active | Checks paired resampling and tied predictions. |
| `test_discovery_ops.py` | Active | Checks price bands, size parsing and feed diversity. |
| `test_ingest_cohort.py` | Active | Checks ingestion, cohort publication and ID reuse. |
| `test_pinterest_capture.py` | Active | Checks board parsing, capture and challenge detection. |
| `test_policy.py` | Active | Checks time splits, replay and collection signals. |
| `archive/compare_server.py` | Archived | Serves the previous side-by-side model comparison. |
| `archive/expert.py` | Archived | Runs the earlier batch critic against ranked listings. |

## Historical baselines

    export HF_HUB_OFFLINE=1 LOKY_MAX_CPU_COUNT=4
    python3 extract.py
    python3 siglip.py
    python3 text.py
    python3 evaluate.py
    python3 -m pytest -q test_policy.py

Extract accepts an optional directory of cached JPGs named by the first 24
hex characters of the URL's SHA256. It reads personal_votes in chronological
order and keeps the first copy of each exact photo. The three encoders use
the local Hugging Face caches for OpenAI CLIP ViT-B/32, timm ViT-B-16-SigLIP
and all-MiniLM-L6-v2. Rerun all three when votes change. Private vectors,
photo paths, votes and outputs stay in ../.cache/discovery.

## Rank new listings

    python3 rank.py /path/to/listing-photos
    python3 rank.py /path/to/listing-photos --creators /path/to/collections

Use one image per candidate. Optional collections contain one directory per
curator, with at least two separate garment images per directory. Use images
from before the decision. This prototype cannot segment a whole outfit.
Output is CSV sorted by signed taste score plus twice the experimental creator
signal. Scores are relative, not probabilities. No price, fit, availability
or quality check is included.

The creator experiment clusters training photos into 32 groups. Curators
connect groups by choosing pieces from both. A candidate receives a small
bonus or penalty from Ryan's above- or below-average vote rates on connected
groups. This tests shared curation across different inventories. It does not
assume every garment from a seller was worn together.

For a historical evaluation with actual curators, pass evaluate.py a CSV with
creator,listing_key columns containing only pre-cutoff choices. Unknown or
held-out IDs are ignored. Without a CSV, Vinted sellers with multiple
training items serve as a weak proxy. There were only 17 such groups.
The external photo path in rank.py is for scoring, not retrospective testing.

## December 29 run

Of 1,602 votes, 1,299 had photos and 1,292 were byte-distinct. Training on
December 19 gave 765 votes. The December 23 test had 134 likes among 527.
Photos missing from the cache could bias this sample. Near duplicates may
remain. These were already exposed listings, not a random marketplace sample.

| Method | ROC AUC | Average precision | Likes among first 50 |
|---|---:|---:|---:|
| Title and brand | .625 | .345 | 18 |
| CLIP | .709 | .449 | 28 |
| SigLIP | .728 | .461 | 31 |
| SigLIP and text | .721 | .456 | 31 |
| Ten nearest SigLIP votes | .632 | .367 | 23 |
| SigLIP with seller proxy | .730 | .462 | 31 |

Frozen encoders feed a logistic regression fitted to earlier votes. This
does not reproduce the existing app's entire ranking pipeline. AUC measures
how often a like outranks a pass, with half credit for ties. Random ordering
would average 12.7 likes in 50. The one-day comparison is exploratory.

Online refitting scored each timestamp before revealing its votes. AUC was
.737, versus .725 when adding a directional adjustment from the last 40
votes. Scores from different times are not a single deployable top 50.

In a separate simulation, choose one fifth of each consecutive batch of 50
previously rated examples and reveal only selected votes. A greedy ridge
policy got 51 likes in 105 choices. Adding an uncertainty bonus every fifth
slot changed 16 selections and got 47 likes. This is a fixed-pool simulation,
not a live experiment. It cannot measure longer-term discovery or satisfaction.

Inspect neighbors.jpg in the output directory. Each row begins with a liked
test item, followed by the five closest earlier images. ranking.csv contains
held-out scores. Neither file is committed. Reserve the next fresh session
for confirmation before changing the live deck.
