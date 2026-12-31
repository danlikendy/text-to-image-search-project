"""Score a query against cached test-image embeddings (if present)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.config import ARTIFACTS_DIR, CACHE_DIR
from src.search import SearchIndex
from src.filter import query_blocked
from src.config import DISCLAIMER
from src.protocol import test_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Text → image search")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("query", nargs="?", help="English scene description")
    mode.add_argument(
        "--evaluate", type=Path, help="Complete pipe-delimited test manifest"
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=CACHE_DIR / "test_image_embeddings.npz",
        help="npz with arrays `names` and `vectors`",
    )
    args = parser.parse_args()

    if args.query and query_blocked(args.query):
        print(DISCLAIMER)
        return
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
        if len(set(names.tolist())) != len(names) or any(
            not name.strip() for name in names
        ):
            parser.error("Catalog names must be nonempty and unique.")
        catalog = dict(zip(names.tolist(), vectors))
    rows, expected, counts = (
        test_manifest(args.evaluate) if args.evaluate else test_manifest()
    )
    if args.evaluate and set(expected) != set(test_manifest()[1]):
        parser.error("Evaluation gallery differs from the reference policy.")
    if set(catalog) != set(expected):
        parser.error(
            "Cache differs from eligible gallery. Rebuild from the full manifest."
        )
    index = SearchIndex()
    if args.evaluate:
        from src.ranking import evaluate_gallery

        result = evaluate_gallery(
            rows.itertuples(index=False, name=None), catalog, index.search
        )
        if result["blocked"] or result["eligible"] != counts["eligible"]:
            raise ValueError("Query gate changed after manifest preparation")
        print(json.dumps({**result, **counts}, indent=2))
        return
    hit, _ = index.search(args.query, catalog)
    if hit.blocked:
        print(hit.message)
        return
    print(f"{hit.score:.3f}  {hit.image}")


if __name__ == "__main__":
    main()
