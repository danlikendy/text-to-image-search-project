# Reproduce the retrieval study

Run from the repository root with Python 3.11. Use a clean environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.protocol
python -m pytest -q
jupyter notebook notebooks/eda_and_training.ipynb
```

The audit reads the training CSV, both annotation TSVs and both test CSVs under data/. Keep the full pipe-delimited query file including its first data row. The audit needs no photos or model weights.

## Train locally

Use the local train_images and test_images directories under data/. Run the notebook in order. The first encoder run requires access to ResNet50 ImageNet V1 weights and sentence-transformers/all-MiniLM-L6-v2. Record package versions and the encoder revision with any results.

Seed 42 controls the photo partition and MLP initialization. Frozen features have 2,048 image and 384 text dimensions. Each tower is L2 normalized separately. The export writes mlp.joblib, img_normalizer.joblib and text_normalizer.joblib under artifacts/ and test_image_embeddings.npz under cache/. Regenerate them together after any change. Only load trusted local joblib files. Keep photos, outputs and models out of published pages.

## Search and evaluate

```bash
python scripts/search.py "A dog running through grass"
python scripts/search.py --evaluate data/test_queries.csv
```

Use the complete reference manifest. An unfiltered 100-photo cache or a missing eligible photo stops evaluation. Compare the MLP with the filename baseline from the audit using the same queries and gallery. For uncertainty, resample target photos together with all their captions.