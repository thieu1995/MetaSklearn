import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.dummy import DummyRegressor
from sklearn.metrics import accuracy_score, make_scorer, recall_score
from sklearn.tree import DecisionTreeClassifier

from metasklearn import IntegerVar, MetaSearchCV


@pytest.fixture
def regression_data():
    return np.arange(60).reshape(30, 2), np.zeros(30)


def _search(estimator, **options):
    return MetaSearchCV(
        estimator, IntegerVar(1, 4, name="max_depth"),
        cv=3, seed=7, verbose=False, optim_params={"epoch": 1, "pop_size": 5}, **options,
    )


def _search_constant(**options):
    return MetaSearchCV(
        DummyRegressor(strategy="constant"), IntegerVar(1, 2, name="constant"),
        cv=2, seed=0, verbose=False, optim_params={"epoch": 1, "pop_size": 5}, **options,
    )


def _mean_prediction(estimator, X, y):
    return estimator.predict(X).mean()


def _named_scores(estimator, X, y):
    predictions = estimator.predict(X)
    return {"neg_mae": -np.abs(y - predictions).mean(), "prediction": predictions.mean()}


@pytest.mark.parametrize("mode, n_workers", [("single", None), ("thread", 2), ("process", 2)])
def test_multimetric_results_match_each_fold_and_rank_directions(mode, n_workers, tmp_path):
    X, y = load_iris(return_X_y=True)
    search = _search(
        DecisionTreeClassifier(),
        scoring={"accuracy": "accuracy", "macro_recall": make_scorer(recall_score, average="macro"), "brier": "BSL"},
        refit="brier", mode=mode, n_workers=n_workers,
    ).fit(X, y)

    table = pd.DataFrame(search.cv_results_)
    assert len(table) == search.optimizer_.nfe_counter
    assert "mean_test_score" not in table
    assert search.multimetric_
    assert search.rank_metric_ == search.refit_metric_ == "brier"
    assert search.problem.minmax == "min"

    expected = {"accuracy": [], "macro_recall": [], "brier": []}
    for params in table["params"]:
        rows = {name: [] for name in expected}
        for train, test in search.problem.kf.split(X, y):
            model = clone(search.best_estimator_).set_params(**params).fit(X[train], y[train])
            predictions = model.predict(X[test])
            rows["accuracy"].append(accuracy_score(y[test], predictions))
            rows["macro_recall"].append(recall_score(y[test], predictions, average="macro"))
            one_hot = y[test, None] == model.classes_
            rows["brier"].append(np.sum((one_hot - model.predict_proba(X[test])) ** 2, axis=1).mean())
        for name in expected:
            expected[name].append(rows[name])

    for name in expected:
        scores = table[[f"split{i}_test_{name}" for i in range(search.n_splits_)]].to_numpy()
        np.testing.assert_allclose(scores, expected[name])
        means = scores.mean(axis=1)
        np.testing.assert_allclose(table[f"mean_test_{name}"], means)
        np.testing.assert_allclose(table[f"std_test_{name}"], scores.std(axis=1))
        ordered = means if name == "brier" else -means
        ranks = 1 + (ordered[None, :] < ordered[:, None]).sum(axis=1)
        np.testing.assert_array_equal(table[f"rank_test_{name}"], ranks)

    selected = table.loc[search.best_index_]
    assert search.best_params_ == selected["params"]
    assert search.best_score_ == selected["mean_test_brier"]
    assert selected["rank_test_brier"] == 1
    assert search.score(X, y) == pytest.approx(search.scores(X, y, ["BSL"])["BSL"])
    if mode == "process":
        search.save_model(tmp_path)
        restored = MetaSearchCV.load_model(tmp_path)
        pd.testing.assert_frame_equal(pd.DataFrame(restored.cv_results_), table)
        assert restored.score(X, y) == search.score(X, y)


@pytest.mark.parametrize("refit, expected", [("prediction", 2), (True, 1), (False, 1)])
def test_rank_metric_and_refit_can_select_different_candidates(regression_data, refit, expected):
    X, y = regression_data
    search = _search_constant(
        scoring={"loss": "RMSE", "prediction": _mean_prediction}, rank_metric="loss", refit=refit,
    ).fit(X, y)

    assert search.rank_metric_ == "loss"
    assert search.optimizer_.g_best.target.fitness == 1
    assert search.best_params_["constant"] == expected
    assert search.best_score_ == expected
    if refit:
        assert search.best_estimator_.constant == expected
        assert search.score(X, y) == expected
    else:
        assert search.refit_metric_ is None
        assert not hasattr(search, "best_estimator_")


@pytest.mark.parametrize("scoring", [["accuracy", "f1_macro"], ("accuracy", "f1_macro"), {"accuracy", "f1_macro"}])
def test_metric_collections_without_refit_optimize_the_first_metric(scoring):
    X, y = load_iris(return_X_y=True)
    search = clone(_search(DecisionTreeClassifier(), scoring=scoring, refit=False)).fit(X, y)

    assert search.rank_metric_ == "accuracy"
    assert search.cv_results_["rank_test_accuracy"][search.best_index_] == 1
    assert search.best_score_ == search.cv_results_["mean_test_accuracy"][search.best_index_]
    assert "mean_test_f1_macro" in search.cv_results_


def test_scoring_callable_can_return_named_scores(regression_data):
    X, y = regression_data
    search = _search_constant(scoring=_named_scores, refit="neg_mae", n_jobs=2).fit(X, y)

    scores = search.cv_results_
    assert search.best_params_["constant"] == 1
    assert set(scores["mean_test_neg_mae"]) == {-1, -2}
    np.testing.assert_array_equal(scores["split0_test_prediction"], -scores["split1_test_neg_mae"])
    assert scores["rank_test_neg_mae"][search.best_index_] == 1
    assert search.score(X, y) == -1


def test_multimetric_reuses_fold_fits_and_can_switch_back_to_scalar(monkeypatch):
    X, y = load_iris(return_X_y=True)
    original_fit = DecisionTreeClassifier.fit
    fit_sizes = []

    def track_fit(estimator, X, y, **kwargs):
        fit_sizes.append(len(X))
        return original_fit(estimator, X, y, **kwargs)

    monkeypatch.setattr(DecisionTreeClassifier, "fit", track_fit)
    search = _search(DecisionTreeClassifier(), scoring=["accuracy", "f1_macro"], refit="accuracy").fit(X, y)
    assert fit_sizes == [100] * (len(search.cv_results_["params"]) * 3) + [len(X)]

    search.set_params(scoring="accuracy", refit=False).fit(X, y)
    assert not search.multimetric_
    assert "mean_test_score" in search.cv_results_
    assert "mean_test_accuracy" not in search.cv_results_


@pytest.mark.parametrize(
    "options, message",
    [
        ({"scoring": ["accuracy", "f1_macro"]}, "refit to a metric name"),
        ({"scoring": ["accuracy", "accuracy"], "refit": False}, "must be unique"),
        ({"scoring": {}, "refit": False}, "at least one"),
        ({"scoring": {"": "accuracy"}, "refit": False}, "non-empty strings"),
        ({"scoring": {"acc": "accuracy"}, "rank_metric": "accuracy", "refit": False}, "rank_metric 'accuracy'"),
        ({"scoring": ["accuracy"], "refit": "balanced_accuracy", "rank_metric": "accuracy"}, "refit metric 'balanced_accuracy'"),
        ({"scoring": {"acc": object()}, "refit": "acc"}, "Invalid scorer"),
        ({"scoring": "accuracy", "refit": "accuracy"}, "requires multi-metric scoring"),
    ],
)
def test_invalid_multimetric_configuration(options, message):
    X, y = load_iris(return_X_y=True)
    search = _search(DecisionTreeClassifier(), **options)

    with pytest.raises(ValueError, match=message):
        search.fit(X, y)


def test_scoring_callable_must_return_the_selected_metric(regression_data):
    X, y = regression_data
    search = _search_constant(scoring=_named_scores, refit="missing")

    with pytest.raises(ValueError, match="did not return the selected metric"):
        search.fit(X, y)


def test_scoring_callable_cannot_add_metrics_in_later_folds(regression_data):
    X, y = regression_data

    def inconsistent_scores(estimator, X, y):
        scores = {"neg_mae": -np.abs(y - estimator.predict(X)).mean()}
        if X.min() >= 30:
            scores["mean_prediction"] = estimator.predict(X).mean()
        return scores

    search = _search_constant(scoring=inconsistent_scores, refit="neg_mae", shuffle=False)
    with pytest.raises(ValueError, match="same metric names in every fold"):
        search.fit(X, y)


def test_undefined_secondary_metric_can_be_reported_but_cannot_select_refit(regression_data):
    X, y = regression_data
    search = _search_constant(
        scoring={"loss": "RMSE", "undefined": lambda *_: np.nan}, refit="loss",
    ).fit(X, y)

    results = search.cv_results_
    assert np.isnan(results["mean_test_undefined"]).all()
    assert not np.isnan(results["mean_test_loss"]).any()

    search.set_params(rank_metric="loss", refit="undefined")
    with pytest.raises(ValueError, match="finite cross-validation score for 'undefined'"):
        search.fit(X, y)
    assert search.cv_results_ is results
