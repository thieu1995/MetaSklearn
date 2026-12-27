import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import load_diabetes, load_iris
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from metasklearn import IntegerVar, MetaSearchCV


@pytest.mark.parametrize(
    "mode, scoring, optim",
    [("single", "accuracy", "BaseGA"), ("swarm", "neg_mean_squared_error", "OriginalDE"),
     ("thread", "RMSE", "BaseGA"), ("process", "accuracy", "OriginalDE")],
)
def test_cv_results_capture_every_evaluation_and_rank_fold_scores(mode, scoring, optim, tmp_path):
    if scoring == "accuracy":
        X, y = load_iris(return_X_y=True)
        estimator = DecisionTreeClassifier()
    else:
        X, y = load_diabetes(return_X_y=True)
        X, y = X[:90], y[:90]
        estimator = DecisionTreeRegressor()
    search = MetaSearchCV(
        estimator, IntegerVar(1, 4, name="max_depth"),
        scoring=scoring, cv=3, seed=7, mode=mode, n_workers=2, refit=False, optim=optim,
        optim_params={"epoch": 1, "pop_size": 5}, verbose=False,
    )
    assert not hasattr(search, "cv_results_")
    search.fit(X, y)

    results = search.cv_results_
    table = pd.DataFrame(results)
    assert len(table) == search.optimizer_.nfe_counter > 4
    assert all(len(column) == len(table) for column in results.values())
    assert table["param_max_depth"].tolist() == [p["max_depth"] for p in results["params"]]
    assert table["param_max_depth"].duplicated().any()

    splits = list(search.problem.kf.split(X, y))
    expected = []
    for params in results["params"]:
        row = []
        for train, test in splits:
            model = clone(estimator).set_params(random_state=7, **params).fit(X[train], y[train])
            predictions = model.predict(X[test])
            if scoring == "accuracy":
                row.append(accuracy_score(y[test], predictions))
            else:
                mse = mean_squared_error(y[test], predictions)
                row.append(np.sqrt(mse) if scoring == "RMSE" else -mse)
        expected.append(row)

    scores = table[[f"split{i}_test_score" for i in range(search.n_splits_)]].to_numpy()
    np.testing.assert_allclose(scores, expected)
    means = scores.mean(axis=1)
    np.testing.assert_allclose(results["mean_test_score"], means)
    np.testing.assert_allclose(results["std_test_score"], scores.std(axis=1))
    assert np.unique(means).size > 1
    ordered = means if scoring == "RMSE" else -means
    ranks = 1 + (ordered[None, :] < ordered[:, None]).sum(axis=1)
    np.testing.assert_array_equal(results["rank_test_score"], ranks)
    assert ranks[search.best_index_] == 1
    assert search.best_params_ == results["params"][search.best_index_]
    assert search.best_score_ == means[search.best_index_]
    for time in ("mean_fit_time", "std_fit_time", "mean_score_time", "std_score_time"):
        assert np.isfinite(results[time]).all()
        assert (results[time] >= 0).all()

    if mode == "process":
        search.save_model(tmp_path)
        restored = MetaSearchCV.load_model(tmp_path)
        assert restored.best_index_ == search.best_index_
        pd.testing.assert_frame_equal(pd.DataFrame(restored.cv_results_), table)


def test_reporting_reuses_fits_and_replaces_results_on_refit(monkeypatch):
    X, y = load_iris(return_X_y=True)
    original_fit = DecisionTreeClassifier.fit
    fit_sizes = []

    def track_fit(estimator, X, y, **kwargs):
        fit_sizes.append(len(X))
        return original_fit(estimator, X, y, **kwargs)

    monkeypatch.setattr(DecisionTreeClassifier, "fit", track_fit)
    search = MetaSearchCV(
        DecisionTreeClassifier(), IntegerVar(1, 4, name="max_depth"),
        scoring="accuracy", cv=3, seed=7, verbose=False, optim_params={"epoch": 1, "pop_size": 5},
    ).fit(X, y)

    first_results = search.cv_results_
    assert fit_sizes == [100] * (len(first_results["params"]) * 3) + [len(X)]

    search.set_params(cv=2, refit=False).fit(X, y)

    assert search.cv_results_ is not first_results
    assert "split2_test_score" not in search.cv_results_
    assert len(search.cv_results_["params"]) == len(first_results["params"])


def test_failed_search_leaves_previous_results_intact():
    X, y = load_iris(return_X_y=True)
    search = MetaSearchCV(
        DecisionTreeClassifier(), IntegerVar(1, 2, name="max_depth"), scoring="accuracy",
        cv=2, seed=0, verbose=False, optim_params={"epoch": 1, "pop_size": 5},
    ).fit(X, y)
    previous_results, previous_index = search.cv_results_, search.best_index_

    def undefined_score(estimator, X, y):
        return np.nan

    search.set_params(scoring=undefined_score)
    with pytest.raises(ValueError, match="finite cross-validation score"):
        search.fit(X, y)

    assert search.cv_results_ is previous_results
    assert search.best_index_ == previous_index


def test_non_finite_scores_rank_last():
    X, y = load_iris(return_X_y=True)

    def scorer(estimator, X, y):
        return np.nan if estimator.max_depth == 1 else estimator.score(X, y)

    search = MetaSearchCV(
        DecisionTreeClassifier(), IntegerVar(1, 2, name="max_depth"),
        scoring=scorer, cv=2, seed=0, verbose=False, optim_params={"epoch": 1, "pop_size": 5},
    ).fit(X, y)

    table = pd.DataFrame(search.cv_results_)
    invalid = table["param_max_depth"] == 1
    assert invalid.any() and (~invalid).any()
    assert table.loc[invalid, "split0_test_score"].isna().all()
    assert (table.loc[invalid, "rank_test_score"] == (~invalid).sum() + 1).all()
    assert table.loc[search.best_index_, "rank_test_score"] == 1
    assert search.best_params_["max_depth"] == 2
    assert np.isfinite(search.best_score_)
