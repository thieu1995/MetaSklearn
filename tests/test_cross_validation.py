import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, ShuffleSplit, TimeSeriesSplit

from metasklearn import MetaSearchCV


@pytest.fixture
def data():
    X = np.arange(60.0).reshape(30, 2)
    return X, X[:, 0] + np.sin(X[:, 1]), np.repeat(np.arange(6), 5)


def _search(cv):
    return MetaSearchCV(Ridge(), cv=cv, scoring="RMSE", seed=7, verbose=False, optim_params={"epoch": 1, "pop_size": 5})


def test_group_cv_keeps_groups_out_of_other_folds(data):
    X, y, groups = data
    search = _search(GroupKFold(n_splits=3)).fit(X, y, groups=groups)

    assert search.n_splits_ == 3
    for train, test in search.problem.kf.split(X, y):
        assert not np.intersect1d(groups[train], groups[test]).size
    assert np.isfinite(search.best_score)


def test_time_series_cv_preserves_temporal_order(data):
    X, y, _ = data
    cv = TimeSeriesSplit(n_splits=3, gap=1)
    search = _search(cv).fit(X, y)

    assert search.n_splits_ == 3
    for (train, test), (expected_train, expected_test) in zip(search.problem.kf.split(X, y), cv.split(X)):
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(test, expected_test)
        assert train.max() + 1 < test.min()


def test_random_splitter_is_reused_and_caller_rng_is_preserved(data):
    X, y, _ = data
    rng = np.random.RandomState(3)
    before = rng.get_state()
    search = _search(ShuffleSplit(n_splits=2, random_state=rng)).fit(X, y)
    splits = list(search.problem.kf.split(X, y))

    search.problem.set_seed(17)

    np.testing.assert_equal(rng.get_state(), before)
    for actual, expected in zip(search.problem.kf.split(X, y), splits):
        np.testing.assert_equal(actual, expected)


def test_one_shot_cv_iterator_is_consumed_once(data):
    X, y, _ = data
    cv = TimeSeriesSplit(n_splits=2)
    search = _search(cv.split(X)).set_params(scoring="neg_mean_squared_error").fit(X, y)

    assert search.n_splits_ == 2
    assert np.isfinite(search.best_score)


def test_cv_validates_groups_and_empty_splits(data):
    X, y, groups = data
    with pytest.raises(ValueError, match="group-aware cv splitter"):
        _search(3).fit(X, y, groups=groups)
    with pytest.raises(ValueError, match="at least one train/test split"):
        _search([]).fit(X, y)
