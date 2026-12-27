# Rank photos by a sentence

[Interactive study](https://danlikendy.github.io/text-to-image-search-project/) · [Reproduction](#run)

A catalog query: English caption in, a relevance score in `[0, 1]` out, top-1 image from the gallery. Image tower is frozen **ResNet50** (ImageNet). Text tower is **all-MiniLM-L6-v2**. A small **MLP** reads the concatenated L2-normalized pair.

[Training and search notebook](notebooks/eda_and_training.ipynb) · [Run guide](docs/RUN.md)

**Pair scoring and retrieval answer different questions.** The MLP reduced validation MAE from 0.214 to 0.163, but the labeled image ranked first in 0 of 10 example queries. The two frozen encoders were trained separately.

Queries that mention children are refused (legal constraint on the catalog).

---

## Problem

**5 822** image–caption pairs on **1 000** photos. Three experts score match on a 1–4 scale; crowd gives a yes-share. Experts disagree on a slice of pairs — I drop those (need 2-of-3). Target is `0.6 × expert + 0.4 × crowd` when crowd exists, else expert only, mapped to `[0, 1]`. Mean target sits around **0.17**: most captions are a poor match. A dummy predictor is already “pretty good” on MAE. You have to beat that.

**288** images leave the train set because their `query_id` captions talk about children. That is prefix-of-`query_id`, not a vision detector.

## What I shipped

| Piece | Choice |
|---|---|
| Image | ResNet50, 2048-d, frozen |
| Text | MiniLM-L6-v2, 384-d (not TF-IDF — tried, lost) |
| Features | L2 per tower, concat **2432** |
| Split | `GroupShuffleSplit` on `image_id`, 70/30 — no photo in both sides |
| Metric | **MAE** (primary), ROC-AUC on a high/low cut |
| Model | Dummy → Ridge → MLP. Winner: **MLP (128)** |

| Model | MAE (val) | ROC-AUC |
|---|---:|---:|
| DummyRegressor | 0.214 | 0.500 |
| Ridge (α=10) | 0.197 | 0.723 |
| **MLP (128)** | **0.163** | **0.836** |

The ten-query demonstration is too small to estimate retrieval quality reliably. Run the full-gallery evaluation with trusted local model artifacts and the matching, policy-filtered catalog.

```bash
python scripts/search.py --evaluate data/test_queries.csv
```

The evaluator reports eligible and blocked counts, gallery size, Recall@1/5/10 and MRR. It requires a single labeled match per eligible query and fails on missing targets. Each query is encoded once. Raw scores determine rank, with exact ties broken by filename. Only the displayed top score is clipped. Compare a jointly trained encoder on identical queries and candidates before drawing conclusions about either architecture. Pairwise ROC-AUC cannot substitute for these metrics.

[Ranking metrics](src/ranking.py) accept one-based ranks for one labeled match per query. Export catalog names as NumPy Unicode arrays (`dtype=str`) and vectors as finite numeric rows of length 2048. Legacy object arrays require re-export. Only use trusted local joblib artifacts.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_dataset.py   # if data/ is empty
pytest tests/ -q
```

Notebook (EDA + encode + train + demo search): `notebooks/eda_and_training.ipynb`. First ResNet pass on CPU is ~15–20 min; embeddings cache under `cache/`.

After you dump `artifacts/mlp.joblib` + normalizers and `cache/test_image_embeddings.npz`:

```bash
python scripts/search.py "A brown dog sits in long grass."
```

Child-mention query prints the legal refusal string instead of a filename.

More: [docs/RUN.md](docs/RUN.md) · [docs/API.md](docs/API.md)

## Layout

```
src/           labels, child filter, SearchIndex
scripts/       download dataset, CLI search
notebooks/     full training path
tests/         labels + filter (no GPU)
data/          pairs, expert/crowd TSV, jpg catalogs
```

`cache/` and `artifacts/` are gitignored.

---

Artem Tsygantsov · [tsygantsov.ru](https://tsygantsov.ru) · MIT
