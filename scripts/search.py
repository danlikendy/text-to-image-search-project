"""Score a query against cached test-image embeddings (if present)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.config import ARTIFACTS_DIR, CACHE_DIR
from src.search import SearchIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Text → image search")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("query", nargs="?", help="English scene description")
    mode.add_argument("--evaluate", type=Path, help="Pipe-delimited test queries")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=CACHE_DIR / "test_image_embeddings.npz",
        help="npz with arrays `names` and `vectors`",
    )
    args = parser.parse_args()

    if not (ARTIFACTS_DIR / "mlp.joblib").exists():
        print(
            "No artifacts/. Train from the notebook (or dump mlp + normalizers to artifacts/).",
            file=sys.stderr,
        )
        sys.exit(1)
    if not args.catalog.exists():
        print(f"No catalog cache at {args.catalog}", file=sys.stderr)
        sys.exit(1)

    with np.load(args.catalog, allow_pickle=False) as blob:
        names, vectors = blob["names"], blob["vectors"]
        if names.ndim != 1 or names.dtype.kind != "U" or not len(names):
            parser.error("Expected a non-empty Unicode names array.")
        if vectors.shape != (len(names), 2048) or not np.isfinite(vectors).all():
            parser.error("Expected one finite 2048-vector per image.")
        if len(set(names)) != len(names):
            parser.error("Duplicate catalog names.")
        if len(set(names.tolist())) != len(names) or any(not name.strip() for name in names):
            parser.error("Catalog names must be nonempty and unique.")
        catalog = dict(zip(names.tolist(), vectors))
    index = SearchIndex()
    if args.evaluate:
        from src.ranking import evaluate_gallery
        with args.evaluate.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream, delimiter="|")
            queries = ((r["query_id"], r["query_text"], r["image"]) for r in rows)
            print(json.dumps(evaluate_gallery(queries, catalog, index.search), indent=2))
        return
    hit, _ = index.search(args.query, catalog)
    if hit.blocked:
        print(hit.message)
        return
    print(f"{hit.score:.3f}  {hit.image}")


if __name__ == "__main__":
    main()
