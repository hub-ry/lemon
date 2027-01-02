# Lemon

Lemon is a **personal secondhand clothing recommender** I built to experiment with data curation, recommendation algorithms, and applied ML on a problem I actually have: filtering on used clothing platforms is pretty bad, so finding good pieces means scrolling through thousands of listings that aren't your style, price range, or size.

<img src="assets/lemon.png" alt="Lemon" width="220" />

Under the hood, it's a local Python and SQLite web app that scores Depop, Vinted, and Grailed listings using frozen vision embeddings (SigLIP and MODA, a fashion-tuned SigLIP) over background-stripped photos (`u2netp`), a 5-fold out-of-fold logistic regression ranker, and vectorized diversity reranking in NumPy. It also has garment-segmented reverse image search, mannequin outfit try-on (FLUX.2 / Gemini), a 4-pillar listing critic, and a randomized blind evaluation queue. The full write-up is at [lemon.ryhub.dev](https://lemon.ryhub.dev) and the offline experiments live in [discovery_lab/](discovery_lab/README.md).

## Results

I trained on 1,292 Depop and Vinted votes and rated 1,894 Grailed listings blind. I liked 171 (9.0%). These are the December 29 scores before the current fit, condition and feedback changes.

| Ranker | ROC-AUC (95% bootstrap CI) | Likes@20 | Likes@50 | Outerwear in top 30 |
|---|---:|---:|---:|---:|
| Full ranker (taste, inspiration and price) | 0.817 (0.781 to 0.853) | 17/20 | 36/50 | 25/30 |
| Full ranker with diversity reranking | Top 50 only | 16/20 | 27/50 | 8/30 |
| MODA | 0.818 (0.782 to 0.853) | 17/20 | 33/50 | 25/30 |
| Vanilla SigLIP | 0.804 (0.766 to 0.841) | 15/20 | 30/50 | 25/30 |

MODA alone edged out the full ranker on ROC-AUC. The paired difference (full minus MODA) was -0.0007, with a 95% interval from -0.0085 to +0.0075. The difference against vanilla SigLIP was +0.0137 (+0.0055 to +0.0221). I keep the extra stages so I can steer the feed with visual references, account for price and make room for other categories. That last step cut outerwear from 25 to 8 of the first 30, at a cost of nine likes in the first 50. The top counts describe this sample only.

[Evaluation code](discovery_lab/blind_results.py) uses 5,000 paired bootstrap resamples (seed 7), drawing with replacement within likes and passes. Intervals hold the fitted models fixed and describe listing variation for one person. They do not measure variation across shoppers or retraining runs.

The photos, embeddings and votes stay private. With the original local files mounted, run `python3 -m discovery_lab.blind_results`. A clean checkout can check the calculation with synthetic tied scores using `python3 -m pytest -q discovery_lab/test_blind_results.py`. It cannot reproduce the personal scores without the private inputs.

## Run locally

Requires Python 3.11+. The `--demo` flag boots a synthetic catalog with no private data or API keys required.

```sh
git clone https://github.com/hub-ry/lemon.git
cd lemon
python3 -m pip install -e ".[dev]"
python3 lemon_app/server.py --demo --port 8767
```

The app runs at [http://127.0.0.1:8767](http://127.0.0.1:8767). Without API keys, the critic and mannequin try-on return offline placeholders and never write to your real caches.

### With live critic, try-on, and local ML encoders

1. Create `.env` in the repository root with keys for the 4-pillar critic (Gemini) and fast mannequin try-on (BFL FLUX.2, falls back to Gemini if omitted):

```dotenv
GEMINI_API_KEY=<your Gemini API key>
BFL_API_KEY=<your Black Forest Labs API key>
```

2. To run local vision encoding, background stripping, or the offline benchmarks in `discovery_lab/`, install the ML extras:

```sh
python3 -m pip install -e ".[ml,dev]"
```

3. Restart without `--demo` once your local SQLite databases and embeddings are in `.cache/discovery/`:

```sh
python3 lemon_app/server.py --port 8767
```

## Contributing

To report a bug, [open an issue](https://github.com/hub-ry/lemon/issues) with steps to reproduce it, what you expected, and what happened.

To contribute code, fork the repository and create a branch for your change:

1. Add a test for the behavior you're changing and run it with `pytest`. For example, `pytest tests/test_ranking.py` checks feed and similarity invariants.
2. Run the full suite and linter: `pytest -q` and `ruff check .`.
3. Open a pull request explaining what changed and how you tested it.
