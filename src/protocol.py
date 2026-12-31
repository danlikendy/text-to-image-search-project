"""Build training pairs and an evaluation manifest without loading images."""

import json
import random
from math import ceil

import pandas as pd

from .config import DATA_DIR, RANDOM_STATE
from .filter import banned_images_from_queries, image_from_query_id, query_blocked
from .labels import blend_target, expert_majority
from .ranking import evaluate


def names(series):
    if series.isna().any() or not series.str.strip().ne("").all():
        raise ValueError("Missing identifier or caption")
    return set(series)


def gallery(queries, images):
    """The complete caption manifest determines eligibility before scoring."""
    catalog = names(images)
    if len(catalog) != len(images) or not catalog:
        raise ValueError("Empty or duplicate gallery")
    if len(names(queries.query_id)) != len(queries):
        raise ValueError("Duplicate query ID")
    names(queries.query_text)
    if names(queries.image) != catalog:
        raise ValueError("Expected captions for exactly the manifest images")
    if not queries.query_id.map(image_from_query_id).eq(queries.image).all():
        raise ValueError("Caption source differs from target")
    blocked = queries.query_text.map(query_blocked)
    excluded = set(queries.loc[blocked, "image"])
    keep = ~queries.image.isin(excluded)
    if not keep.any():
        raise ValueError("No eligible queries")
    eligible = queries.loc[keep, ["query_id", "query_text", "image"]]
    stats = dict(
        total=len(queries),
        blocked=int(blocked.sum()),
        excluded_target=int((~blocked & ~keep).sum()),
        eligible=len(eligible),
        excluded_images=len(excluded),
        gallery=len(catalog - excluded),
    )
    return eligible, sorted(catalog - excluded), stats


def test_manifest(path=DATA_DIR / "test_queries.csv", root=DATA_DIR):
    queries = pd.read_csv(path, sep="|")
    return gallery(queries, pd.read_csv(root / "test_images.csv").image)


def training_pairs(root=DATA_DIR):
    keys = ["image", "query_id"]
    pairs = pd.read_csv(root / "train_dataset.csv")
    for col in keys + ["query_text"]:
        names(pairs[col])
    votes = pd.read_table(root / "ExpertAnnotations.tsv", names=keys + ["a", "b", "c"])
    crowd = pd.read_table(
        root / "CrowdAnnotations.tsv", names=keys + ["share", "yes", "no"]
    )
    banned = banned_images_from_queries(pairs.query_id, pairs.query_text)
    pairs["source"] = pairs.query_id.map(image_from_query_id)
    pairs = pairs.loc[~pairs.image.isin(banned) & ~pairs.source.isin(banned)]
    pairs = pairs.merge(votes, on=keys, how="left", validate="one_to_one")
    pairs = pairs.merge(crowd, on=keys, how="left", validate="one_to_one")
    pairs["rating"] = pairs[["a", "b", "c"]].apply(expert_majority, axis=1)
    pairs = pairs.dropna(subset=["rating"]).copy()
    pairs["target"] = [blend_target(v, p) for v, p in zip(pairs.rating, pairs.share)]
    if not pairs.target.between(0, 1).all():
        raise ValueError("Invalid pair target")
    return pairs.reset_index(drop=True)


def cold_split(pairs, seed=RANDOM_STATE):
    """Assign photos once, irrespective of their role in a pair."""
    photos = sorted(set(pairs.image) | set(pairs.source))
    held = set(random.Random(seed).sample(photos, ceil(0.3 * len(photos))))
    candidate = pairs.image.isin(held)
    source = pairs.source.isin(held)
    valid = pairs.loc[candidate & source]
    captions = pairs.query_text.str.casefold().str.split().str.join(" ")
    fit = pairs.loc[~candidate & ~source & ~captions.isin(captions.loc[valid.index])]
    if valid.empty or fit.empty:
        raise ValueError("Empty partition")
    return fit, valid


def audit():
    pairs = training_pairs()
    fit, valid = cold_split(pairs)
    queries, catalog, counts = test_manifest()
    test_photos = set(pd.read_csv(DATA_DIR / "test_images.csv").image)
    if (set(pairs.image) | set(pairs.source)) & test_photos:
        raise ValueError("Test photo present during training")
    # All equal scores resolve by filename. This baseline ignores the query.
    ranks = {name: i for i, name in enumerate(catalog, 1)}
    return {
        "pairs": len(pairs),
        "fit": len(fit),
        "validation": len(valid),
        "omitted": len(pairs) - len(fit) - len(valid),
        "test": counts,
        "filename_baseline": evaluate([ranks[x] for x in queries.image], len(catalog)),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
