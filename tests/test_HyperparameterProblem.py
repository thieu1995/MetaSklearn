#!/usr/bin/env python
# Created by "Thieu" at 23:52, 09/05/2025 ----------%
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from permetrics import ClassificationMetric
from metasklearn import IntegerVar
from metasklearn.core.problem import HyperparameterProblem


@pytest.fixture
def sample_data():
    X, y = make_classification(n_samples=100, n_features=10, random_state=42)
    return train_test_split(X, y, test_size=0.2, random_state=42)


@pytest.fixture
def problem_instance(sample_data):
    X_train, X_test, y_train, y_test = sample_data
    estimator = RandomForestClassifier(random_state=42)
    metric_class = ClassificationMetric
    bounds = [
        IntegerVar(lb=10, ub=100, name="n_estimators"),
        IntegerVar(lb=1, ub=5, name="max_depth"),
        IntegerVar(lb=1, ub=5, name="min_samples_leaf"),
    ]
    return HyperparameterProblem(bounds=bounds, X=X_train, y=y_train, estimator=estimator,
                                 metric_class=metric_class, obj_name="AS", sklearn_score=False, cv=3)


def test_initialization(problem_instance):
    assert problem_instance.estimator is not None
    assert problem_instance.X is not None
    assert problem_instance.y is not None
    assert problem_instance.cv == 3
    assert problem_instance.shuffle is True


def test_get_custom_score(problem_instance):
    score = problem_instance._get_custom_score()
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0


def test_obj_func(problem_instance):
    x = [[3], [2], [2]]
    encoded_x = problem_instance.encode_solution(x)
    score = problem_instance.obj_func(encoded_x)
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0


@pytest.mark.parametrize("sklearn_score", [True, False])
def test_cv_uses_configured_split_and_preserves_input_estimator(monkeypatch, sklearn_score):
    from metasklearn.core import problem

    X = pd.DataFrame({"value": range(12)}, index=range(100, 112))
    y = pd.Series([0] * 8 + [1] * 4, index=X.index)
    estimator = DecisionTreeClassifier(random_state=7)
    search_problem = HyperparameterProblem(
        bounds=IntegerVar(lb=1, ub=3, name="max_depth"),
        X=X, y=y, estimator=estimator, metric_class=ClassificationMetric,
        obj_name="accuracy" if sklearn_score else "AS", sklearn_score=sklearn_score,
        cv=2, n_jobs=2, shuffle=False, seed=7,
    )
    cross_val_score = problem.cross_val_score

    def check_cv(candidate, X, y, *, cv, n_jobs, **kwargs):
        assert n_jobs == 2
        assert not cv.shuffle
        assert all(y.iloc[test].sum() == 2 for _, test in cv.split(X, y))
        return cross_val_score(candidate, X, y, cv=cv, n_jobs=1, **kwargs)

    monkeypatch.setattr(problem, "cross_val_score", check_cv)
    scores = [search_problem.obj_func(np.array([2])) for _ in range(2)]
    assert 0 <= scores[0] == scores[1] <= 1
    assert estimator.max_depth is None
    assert not hasattr(estimator, "tree_")


def test_set_seed_updates_cross_validation(problem_instance):
    X, y = problem_instance.X, problem_instance.y
    unseeded_folds = list(problem_instance.kf.split(X, y))
    for (_, first), (_, second) in zip(unseeded_folds, problem_instance.kf.split(X, y)):
        np.testing.assert_array_equal(first, second)

    problem_instance.set_seed(np.int64(0))
    seeded_folds = list(problem_instance.kf.split(X, y))
    assert problem_instance.kf.random_state == 0
    assert type(problem_instance.seed) is int

    problem_instance.set_seed(1)
    assert any(not np.array_equal(old, new) for (_, old), (_, new) in zip(seeded_folds, problem_instance.kf.split(X, y)))

    problem_instance.set_seed(0)
    for (_, first), (_, second) in zip(seeded_folds, problem_instance.kf.split(X, y)):
        np.testing.assert_array_equal(first, second)
