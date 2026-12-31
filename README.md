# Lemon

<img src="assets/lemon.png" alt="Lemon" width="220" />

I wanted to experiment with data curation, recommendation algorithms, and applied ML to solve a problem I actually have: filtering on secondhand clothing platforms is pretty bad, so finding good pieces means scrolling through thousands of listings that aren't your style, price range, or size.

Under the hood, it's a Python and SQLite web app that ranks Depop, Vinted, and Grailed listings using frozen vision embeddings (SigLIP and MODA, a fashion-tuned SigLIP) over background-stripped photos (`u2netp`), a 5-fold out-of-fold scikit-learn logistic regression ranker, and vectorized diversity reranking in NumPy. It also includes garment-segmented reverse image search, mannequin outfit try-on (FLUX.2 / Gemini), and a randomized blind evaluation queue.

Full write-up at [lemon.ryhub.dev](https://lemon.ryhub.dev). Offline experiments live in [discovery_lab/](discovery_lab/README.md).
