# Does the query change the ranking?

[Interactive study](https://danlikendy.github.io/text-to-image-search-project/) · [Training notebook](notebooks/eda_and_training.ipynb) · [Run guide](docs/RUN.md) · [API](docs/API.md)

The task is to recover a caption’s source photo from a fixed gallery. A linear regressor on concatenated image and text embeddings scores each pair as **image term + text term + intercept**. Changing the caption shifts every score equally. The ordering stays fixed even when the model predicts useful pair scores.

## Measured reference

The [annotation audit](src/protocol.py) reads the checked-in tables without loading images or model weights. Of 500 test captions, the keyword gate rejects 166. Excluding any photo with a flagged caption removes 43 photos and leaves another 49 captions without eligible targets. All remaining 285 queries search the same 57 photos, five queries per target.

| Scorer | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| Fixed filename order | 1.75% | 8.77% | 17.54% | 0.0812 |

With equal caption counts any fixed permutation gives the same aggregate metrics. A nonlinear MLP can learn interactions. Its revised retrieval results are pending. One labeled match measures exact recovery and can penalize other valid matches.

## Why the old numbers were retired

- The earlier ten-query demo skipped the first data row and counted four policy refusals as misses. Its 0/10 mixes refusal and retrieval.
- Grouping only by candidate photo left 572 of 644 validation query IDs in training. Filtering candidates alone retained 895 pairs with blocked captions. The historical MAE of 0.163 belongs to that protocol.
- The revised split assigns each photo once, whether it appears as a candidate or as the source of a caption. Training also excludes normalized validation captions. Of 3,115 eligible labeled pairs, 1,627 train the scorer and 300 measure pair error. The split omits 1,188 pairs to preserve separation. This changes the pair distribution, so validation MAE cannot be compared directly with the historical number.

The notebook compares median, Ridge and MLP pair scores. It then refits the prespecified MLP on all 3,115 pairs for a separate test gallery. The gallery has been inspected before. Use an untouched catalog for independent confirmation.

## Reproduce without a GPU

```bash
python -m pip install pandas numpy joblib pytest
python -m src.protocol
python -m pytest -q
```

For encoder setup and full evaluation see [RUN.md](docs/RUN.md). The interactive study uses only aggregate counts and synthetic scores.

Artem Tsygantsov · [Portfolio](https://tsygantsov.ru/)