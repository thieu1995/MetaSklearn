import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error

from metasklearn import MetaSearchCV


def _negative_maximum_error(estimator, X, y):
    return -np.max(np.abs(y - estimator.predict(X)))


@pytest.mark.parametrize("scorer", [_negative_maximum_error, make_scorer(mean_absolute_error, greater_is_better=False)])
def test_search_accepts_scalar_scorers_and_maximizes_their_return_value(scorer):
    X, y = load_diabetes(return_X_y=True)
    X, y = X[:60], y[:60]
    search = MetaSearchCV(
        Ridge(), scoring=scorer, cv=3, seed=7, n_jobs=2, verbose=False,
        optim_params={"epoch": 1, "pop_size": 5},
    ).fit(X, y)

    scores = []
    for train, test in search.problem.kf.split(X, y):
        fitted = clone(search.best_estimator).fit(X[train], y[train])
        scores.append(scorer(fitted, X[test], y[test]))
    assert search.problem.minmax == "max"
    assert search.best_score == pytest.approx(np.mean(scores))


def test_callable_must_return_a_single_score():
    X, y = load_diabetes(return_X_y=True)

    def multiple_scores(estimator, X, y):
        return {"r2": estimator.score(X, y)}

    search = MetaSearchCV(
        Ridge(), scoring=multiple_scores, cv=2, verbose=False, optim_params={"epoch": 1, "pop_size": 5},
    )
    with pytest.raises(ValueError, match="scoring must return a number"):
        search.fit(X[:40], y[:40])
