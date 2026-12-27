import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from metasklearn import IntegerVar, MetaSearchCV


def _search(**options):
    return MetaSearchCV(
        DecisionTreeClassifier(), IntegerVar(1, 4, name="max_depth"),
        scoring="accuracy", cv=3, seed=42, verbose=False,
        optim_params={"epoch": 1, "pop_size": 5}, **options,
    )


def test_refit_false_skips_full_data_fit_and_preserves_results(monkeypatch, tmp_path):
    X, y = load_iris(return_X_y=True)
    calls = []
    original_fit = DecisionTreeClassifier.fit

    def track_fit(estimator, X, y, **params):
        calls.append(len(X))
        return original_fit(estimator, X, y, **params)

    monkeypatch.setattr(DecisionTreeClassifier, "fit", track_fit)
    search = clone(_search(refit=False))
    with pytest.raises(NotFittedError):
        check_is_fitted(search)
    assert not hasattr(search, "predict")

    search.fit(X, y)

    check_is_fitted(search)
    assert calls and set(calls) == {100}
    assert search.best_params_ == search.best_params
    assert search.best_score_ == search.best_score
    assert len(search.loss_train) == 1
    assert search.best_estimator is None
    assert not any(hasattr(search, attr) for attr in ("best_estimator_", "classes_", "predict", "predict_proba", "score"))
    with pytest.raises(AttributeError, match="refit=True"):
        search.scores(X, y, ("BSL",))

    search.save_model(tmp_path)
    restored = MetaSearchCV.load_model(tmp_path)
    check_is_fitted(restored)
    assert not restored.refit
    assert restored.best_params_ == search.best_params_
    assert not hasattr(restored, "best_estimator_")


def test_repeated_search_can_turn_refit_off_and_back_on():
    X, y = load_iris(return_X_y=True)
    search = _search().fit(X, y)
    expected_params = search.best_params_.copy()
    expected_predictions = search.predict(X)
    assert search.best_estimator_ is search.best_estimator

    search.set_params(refit=False).fit(X, y)
    assert search.best_params_ == expected_params
    assert not hasattr(search, "best_estimator_")
    assert not hasattr(search.set_params(refit=True), "predict")

    search.fit(X, y)
    np.testing.assert_array_equal(search.predict(X), expected_predictions)


def test_legacy_search_loads_with_refit_enabled(tmp_path):
    X, y = load_iris(return_X_y=True)
    search = _search().fit(X, y)
    expected = search.predict(X)
    del search.refit  # Saved searches from before the option had no such field.
    search.save_model(tmp_path)

    restored = MetaSearchCV.load_model(tmp_path)

    assert restored.refit is True
    assert restored.best_params_ == search.best_params
    np.testing.assert_array_equal(restored.predict(X), expected)
