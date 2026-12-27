from inspect import signature

import numpy as np
import pytest
from sklearn import config_context, get_config
from sklearn.base import clone
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metasklearn import MetaSearchCV


def _working_memory_score(estimator, X, y):
    return get_config()["working_memory"]


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_parallel_scorer_uses_fit_configuration(mode):
    X, y = load_diabetes(return_X_y=True)
    with config_context(working_memory=37):
        search = MetaSearchCV(
            Ridge(), scoring=_working_memory_score, cv=2, seed=7, verbose=False,
            mode=mode, n_workers=2, optim_params={"epoch": 1, "pop_size": 5},
        ).fit(X[:40], y[:40])
    assert search.best_score_ == 37
    for split in range(search.n_splits_):
        np.testing.assert_array_equal(search.cv_results_[f"split{split}_test_score"], 37)


@pytest.mark.parametrize("scoring", ["RMSE", "neg_mean_squared_error"])
def test_pipeline_fit_parameters_are_sliced_per_fold_and_used_for_refit(scoring):
    X, y = load_diabetes(return_X_y=True)
    X, y = X[:60], y[:60]
    weights = np.linspace(1, 7, len(y))
    groups = np.repeat(np.arange(6), 10)
    model = make_pipeline(StandardScaler(), Ridge())
    search = MetaSearchCV(
        model, cv=GroupKFold(n_splits=3), scoring=scoring,
        seed=7, verbose=False, optim_params={"epoch": 1, "pop_size": 5},
    ).fit(X, y, groups=groups, ridge__sample_weight=weights)

    fold_scores = []
    for train, test in search.problem.kf.split(X, y):
        fold_model = clone(search.best_estimator).fit(X[train], y[train], ridge__sample_weight=weights[train])
        mse = np.mean((y[test] - fold_model.predict(X[test])) ** 2)
        fold_scores.append(np.sqrt(mse) if scoring == "RMSE" else -mse)
    assert search.best_score == pytest.approx(np.mean(fold_scores))
    actual = [search.cv_results_[f"split{i}_test_score"][search.best_index_] for i in range(search.n_splits_)]
    np.testing.assert_allclose(actual, fold_scores)

    expected = clone(search.best_estimator).fit(X, y, ridge__sample_weight=weights)
    np.testing.assert_allclose(search.predict(X), expected.predict(X))
    unweighted = clone(search.best_estimator).fit(X, y)
    assert not np.allclose(search.predict(X), unweighted.predict(X))


@pytest.mark.skipif("enable_metadata_routing" not in get_config(), reason="scikit-learn metadata routing is unavailable")
def test_sample_weight_with_metadata_routing():
    X, y = load_diabetes(return_X_y=True)
    X, y = X[:40], y[:40]
    weights = np.linspace(1, 3, len(y))
    with config_context(enable_metadata_routing=True):
        model = Ridge().set_fit_request(sample_weight=True).set_score_request(sample_weight=False)
        search = MetaSearchCV(model, cv=2, seed=7, verbose=False, optim_params={"epoch": 1, "pop_size": 5})
        search.fit(X, y, sample_weight=weights)
        expected = clone(search.best_estimator).fit(X, y, sample_weight=weights)
    np.testing.assert_allclose(search.predict(X), expected.predict(X))

    scores = []
    for train, test in search.problem.kf.split(X, y):
        fitted = clone(search.best_estimator).fit(X[train], y[train], sample_weight=weights[train])
        scores.append(fitted.score(X[test], y[test]))
    assert search.best_score == pytest.approx(np.mean(scores))


@pytest.mark.skipif("params" not in signature(cross_validate).parameters, reason="cross-validation routing is unavailable")
@pytest.mark.parametrize("mode", ["thread", "process"])
def test_parallel_pipeline_routes_sample_weight(mode):
    X, y = load_diabetes(return_X_y=True)
    X, y = X[:40], y[:40]
    weights = np.linspace(1, 3, len(y))
    with config_context(enable_metadata_routing=True):
        model = make_pipeline(
            StandardScaler().set_fit_request(sample_weight=False),
            Ridge().set_fit_request(sample_weight=True),
        )
        scoring = make_scorer(mean_squared_error, greater_is_better=False).set_score_request(sample_weight=True)
        search = MetaSearchCV(
            model, scoring=scoring, cv=2, seed=7, verbose=False,
            mode=mode, n_workers=2, optim_params={"epoch": 1, "pop_size": 5},
        ).fit(X, y, sample_weight=weights)
        for split, (train, test) in enumerate(search.problem.kf.split(X, y)):
            fitted = clone(search.best_estimator_).fit(X[train], y[train], sample_weight=weights[train])
            expected = -mean_squared_error(y[test], fitted.predict(X[test]), sample_weight=weights[test])
            assert search.cv_results_[f"split{split}_test_score"][search.best_index_] == pytest.approx(expected)
