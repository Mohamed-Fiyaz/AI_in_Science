import pytest

from aiscience.analysis.figures import CATEGORICAL, MARKERS, model_styles


def test_model_styles_follow_sorted_order_not_input_order():
    a = model_styles(["b-model", "a-model"])
    b = model_styles(["a-model", "b-model"])
    assert a == b
    assert a["a-model"] == {"color": CATEGORICAL[0], "marker": MARKERS[0]}
    assert a["b-model"] == {"color": CATEGORICAL[1], "marker": MARKERS[1]}


def test_model_styles_refuse_more_models_than_colours():
    with pytest.raises(ValueError):
        model_styles([f"m{i}" for i in range(len(CATEGORICAL) + 1)])
