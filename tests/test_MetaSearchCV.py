#!/usr/bin/env python
# Created by "Thieu" at 00:03, 10/05/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import pandas as pd
import pytest
from mealpy import GA
from sklearn.base import clone
from sklearn.datasets import load_iris, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from metasklearn.core.search import MetaSearchCV
from metasklearn import IntegerVar


@pytest.fixture
def sample_data():
    X, y = make_classification(n_samples=100, n_features=10, random_state=42)
    return X, y


@pytest.fixture
def meta_search_instance():
    param_bounds = [
        IntegerVar(lb=10, ub=20, name="n_estimators"),
        IntegerVar(lb=1, ub=5, name="max_depth"),
    ]
    estimator = RandomForestClassifier(random_state=42)
    searcher = MetaSearchCV(
        estimator=estimator,
        param_bounds=param_bounds,
        task_type="classification",
        optim="BaseGA",
        optim_params={"epoch": 10, "pop_size": 20, "name": "GA"},
        cv=3,
        scoring="accuracy",
        seed=42,
        n_jobs=2,
        verbose=True
    )
    return searcher


def test_initialization(meta_search_instance):
    assert meta_search_instance.estimator is not None
    assert meta_search_instance.param_bounds is not None
    assert meta_search_instance.task_type == "classification"
    assert meta_search_instance.scoring_name == "accuracy"


def test_fit(meta_search_instance, sample_data):
    X, y = sample_data
    meta_search_instance.fit(X, y)
    assert meta_search_instance.best_params is not None
    assert meta_search_instance.best_estimator is not None
    assert meta_search_instance.problem.n_jobs == 2


def test_predict(meta_search_instance, sample_data):
    X, y = sample_data
    meta_search_instance.fit(X, y)
    predictions = meta_search_instance.predict(X)
    assert predictions is not None
    assert len(predictions) == len(y)


def test_score(meta_search_instance, sample_data):
    X, y = sample_data
    meta_search_instance.fit(X, y)
    score = meta_search_instance.score(X, y)
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0


def test_save_and_load_model(meta_search_instance, sample_data, tmp_path):
    X, y = sample_data
    meta_search_instance.fit(X, y)
    save_path = tmp_path / "model"
    save_path.mkdir()
    meta_search_instance.save_model(save_path=str(save_path), filename="test_model.pkl")

    loaded_model = MetaSearchCV.load_model(load_path=str(save_path), filename="test_model.pkl")
    assert loaded_model is not None
    assert loaded_model.best_params == meta_search_instance.best_params


def test_fit_keeps_configuration_and_uses_updated_scoring(sample_data, tmp_path):
    X, y = sample_data
    estimator = DecisionTreeClassifier(random_state=7)
    optimizer = GA.BaseGA(epoch=1, pop_size=10)
    optim_params = {"name": "Custom GA", "epoch": 2}
    search = MetaSearchCV(
        estimator, [IntegerVar(lb=1, ub=3, name="max_depth")],
        optim=optimizer, optim_params=optim_params, cv=2, seed=7, verbose=False,
        mode="thread", n_workers=2,
    )

    assert clone(search).get_params()["scoring"] is None
    search.fit(X, y)
    assert search.best_estimator is not estimator
    assert estimator.max_depth is None
    assert not hasattr(estimator, "tree_")
    assert search.optim is optimizer
    assert optim_params == {"name": "Custom GA", "epoch": 2}
    assert optimizer.epoch == 1
    assert search.optimizer_.epoch == 2
    assert search.optimizer_.name == "Custom GA"

    search.set_params(scoring="AS", shuffle=False).fit(X, y)
    assert search.problem.obj_name == "AS"
    assert not search.problem.kf.shuffle
    assert clone(search).get_params()["scoring"] == "AS"
    search.save_y_predicted(X[:1], y[:1], save_path=tmp_path)
    assert pd.read_csv(tmp_path / "y_predicted.csv").iloc[0].to_dict() == {
        "y_true": y[0], "y_pred": search.predict(X[:1])[0],
    }


@pytest.mark.parametrize(
    "task_type, estimator, expected_metrics",
    [("classification", DecisionTreeClassifier(), {"AS", "RS"}), ("regression", DecisionTreeRegressor(), {"RMSE", "MAE"})],
)
def test_save_performance_metrics_uses_task_metrics(tmp_path, task_type, estimator, expected_metrics):
    search = MetaSearchCV(estimator, [IntegerVar(lb=1, ub=3, name="max_depth")], task_type=task_type)
    y_true, y_pred = [0, 0, 1, 1], [0, 1, 1, 1]

    search.save_performance_metrics(y_true, y_pred, save_path=tmp_path)

    result = pd.read_csv(tmp_path / "metrics.csv").iloc[0].to_dict()
    assert set(result) == expected_metrics
    assert result == pytest.approx(search.evaluate(y_true, y_pred))


def test_multiclass_permetrics_search_and_evaluate():
    X, y = load_iris(return_X_y=True)
    search = MetaSearchCV(
        DecisionTreeClassifier(random_state=7), [IntegerVar(lb=1, ub=3, name="max_depth")],
        scoring="RS", optim_params={"epoch": 1, "pop_size": 10}, cv=2, seed=7, verbose=False,
    )

    search.fit(X, y)

    assert 0 <= search.best_score <= 1
    result = search.scores(X, y, list_metrics=("AS", "RS", "PS", "F1S"))
    assert set(result) == {"AS", "RS", "PS", "F1S"}
    assert all(0 <= score <= 1 for score in result.values())


@pytest.mark.parametrize(
    "optim, mode, n_workers, n_jobs, scoring, effective_mode",
    [
        ("BaseGA", "single", None, 2, "accuracy", "single"),
        ("OriginalGWO", "swarm", None, 1, "accuracy", "swarm"),
        ("OriginalDE", "thread", 2, 1, "AS", "thread"),
        ("BaseGA", "process", 2, 1, "accuracy", "process"),
        ("OriginalPSO", "process", 2, 1, "accuracy", "single"),
    ],
)
def test_same_seed_reproduces_search_and_refit(sample_data, optim, mode, n_workers, n_jobs, scoring, effective_mode):
    X, y = sample_data
    estimator = Pipeline([
        ("quantiles", QuantileTransformer(n_quantiles=10, subsample=50, random_state=17)),
        ("model", RandomForestClassifier(n_estimators=5)),
    ])
    settings = dict(
        param_bounds=[IntegerVar(lb=1, ub=6, name="model__max_depth")],
        cv=3, scoring=scoring, seed=np.int64(0), verbose=False, mode=mode, n_workers=n_workers, n_jobs=n_jobs,
    )
    one = MetaSearchCV(estimator, optim=optim, optim_params={"epoch": 2, "pop_size": 5}, **settings).fit(X, y)
    fitted_optimizer = one.optimizer_
    fitted_problem = fitted_optimizer.problem
    fitted_history = fitted_optimizer.history
    two = MetaSearchCV(estimator, optim=fitted_optimizer, **settings).fit(X, y)

    assert one.mode == two.mode == mode
    assert one.optimizer_.mode == two.optimizer_.mode == effective_mode
    assert two.optimizer_ is not fitted_optimizer
    assert two.optimizer_.problem is not fitted_problem
    assert fitted_optimizer.problem is fitted_problem
    assert fitted_optimizer.history is fitted_history
    assert estimator.named_steps["model"].random_state is None
    assert one.best_estimator.named_steps["model"].random_state == 0
    assert one.best_estimator.named_steps["quantiles"].random_state == 17
    assert one.best_params == two.best_params
    assert one.best_score == two.best_score
    np.testing.assert_array_equal(one.loss_train, two.loss_train)
    np.testing.assert_array_equal(one.predict(X), two.predict(X))
    assert one.cv_results_["params"] == two.cv_results_["params"]
    assert one.best_index_ == two.best_index_
    for key in ("split0_test_score", "split1_test_score", "split2_test_score", "rank_test_score"):
        np.testing.assert_array_equal(one.cv_results_[key], two.cv_results_[key])

    one.fit(X, y)
    assert one.optimizer_ is not fitted_optimizer
    np.testing.assert_array_equal(one.loss_train, two.loss_train)
    np.testing.assert_array_equal(one.predict(X), two.predict(X))


def test_searched_random_state_takes_precedence(sample_data):
    X, y = sample_data
    estimator = DecisionTreeClassifier(random_state=7)
    search = MetaSearchCV(
        estimator, IntegerVar(lb=11, ub=20, name="random_state"), seed=0,
        optim_params={"epoch": 1, "pop_size": 5}, cv=2, verbose=False,
    ).fit(X, y)

    assert search.best_estimator.random_state == search.best_params["random_state"]
    assert estimator.random_state == 7
