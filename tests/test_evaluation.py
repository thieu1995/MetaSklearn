import pytest
from sklearn.dummy import DummyRegressor

from metasklearn.utils.evaluation import get_metric_sklearn, get_metrics


def test_mixed_case_metric_preserves_sklearn_loss_direction():
    X, y = [[0], [1]], [1, 5]
    estimator = DummyRegressor(strategy="constant", constant=2).fit(X, y)

    scorer = get_metric_sklearn("regression", ["MedAE"])["MedAE"]

    assert scorer(estimator, X, y) == -2


def test_missing_metrics_raises_validation_error():
    with pytest.raises(ValueError, match="metrics parameter"):
        get_metrics("regression", [1, 5], [2, 2])
    assert get_metric_sklearn() == {}
