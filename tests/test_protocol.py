import pandas as pd
import pytest

from src.protocol import audit, cold_split, gallery, training_pairs


def test_reference_manifest():
    report = audit()
    assert report["test"] == dict(
        total=500,
        blocked=166,
        excluded_target=49,
        eligible=285,
        excluded_images=43,
        gallery=57,
    )
    assert report["filename_baseline"]["recall@1"] == pytest.approx(1 / 57)
    assert report["filename_baseline"]["recall@10"] == pytest.approx(10 / 57)
    assert report["pairs"] == 3115


def test_no_shared_photo_or_caption():
    fit, valid = cold_split(training_pairs())
    assert not (
        (set(fit.image) | set(fit.source)) & (set(valid.image) | set(valid.source))
    )
    assert not set(fit.query_id).intersection(valid.query_id)
    assert not set(fit.query_text).intersection(valid.query_text)


def test_blocked_source_removes_siblings():
    frame = pd.DataFrame(
        {
            "query_id": ["a#0", "a#1", "b#0"],
            "query_text": ["a child", "a tree", "a boat"],
            "image": ["a", "a", "b"],
        }
    )
    rows, images, counts = gallery(frame, frame.image.drop_duplicates())
    assert list(rows.query_id) == ["b#0"]
    assert images == ["b"]
    assert counts["blocked"] == counts["excluded_target"] == 1
    with pytest.raises(ValueError):
        gallery(frame.iloc[2:], frame.image.drop_duplicates())
    with pytest.raises(ValueError):
        gallery(frame, frame.image)
    frame.loc[2, "query_id"] = "a#2"
    with pytest.raises(ValueError):
        gallery(frame, frame.image.drop_duplicates())


def test_cli_scores_every_eligible_query(tmp_path, monkeypatch, capsys):
    import json
    import sys
    import numpy as np
    from scripts import search
    from src.protocol import test_manifest

    _, names, _ = test_manifest()
    cache = tmp_path / "catalog.npz"
    (tmp_path / "mlp.joblib").touch()
    monkeypatch.setattr(search, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["search", "--evaluate", "data/test_queries.csv", "--catalog", str(cache)],
    )

    def constant(self, text, catalog):
        from src.search import SearchHit

        return SearchHit(min(catalog), 0, False), dict.fromkeys(catalog, 0.0)

    monkeypatch.setattr(search.SearchIndex, "search", constant)
    np.savez(cache, names=names, vectors=np.zeros((len(names), 2048)))
    search.main()
    report = json.loads(capsys.readouterr().out)
    assert report["eligible"] == 285
    assert report["blocked"] == 166
    assert report["mrr"] == pytest.approx(audit()["filename_baseline"]["mrr"])
    np.savez(cache, names=names[:-1], vectors=np.zeros((len(names) - 1, 2048)))
    with pytest.raises(SystemExit, match="2"):
        search.main()
