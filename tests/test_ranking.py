import pytest

from src.ranking import evaluate


def test_rank_metrics():
    assert evaluate([1, 2, 10, 20], 20) == {
        "recall@1": 0.25, "recall@5": 0.5, "recall@10": 0.75,
        "mrr": pytest.approx(0.4125),
    }


@pytest.mark.parametrize("ranks", [[], [0], [21], [1.5]])
def test_invalid_rank(ranks):
    with pytest.raises(ValueError):
        evaluate(ranks, 20)
