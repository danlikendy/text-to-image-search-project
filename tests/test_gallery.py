from unittest.mock import Mock

import numpy as np
import pytest

from src.ranking import evaluate_gallery
from src.search import SearchIndex


def index():
    model = SearchIndex()
    model._model = Mock()
    model._model.predict.return_value = np.array([1.1, 1.2])
    model._img_norm = model._text_norm = Mock()
    model._img_norm.transform.side_effect = lambda x: x
    model.encode_text = Mock(return_value=np.ones(384))
    return model


def test_raw_order_survives_display_clipping_and_filter():
    model = index()
    catalog = {"b": np.ones(2048), "a": np.zeros(2048)}
    result = evaluate_gallery([("1", "sky", "b"), ("2", "child", "a")],
                              catalog, model.search)
    assert result["eligible"] == result["blocked"] == 1
    assert result["recall@1"] == result["mrr"] == 1
    model.encode_text.assert_called_once_with("sky")
    assert model._model.predict.call_args.args[0].shape == (2, 2432)


def test_missing_target_and_invalid_scores():
    model = index()
    catalog = {"a": np.ones(2048), "b": np.zeros(2048)}
    with pytest.raises(ValueError, match="missing target"):
        evaluate_gallery([("1", "sky", "c")], catalog, model.search)
    model._model.predict.return_value = [np.nan, 0]
    with pytest.raises(ValueError, match="predictions"):
        model.search("sky", catalog)
