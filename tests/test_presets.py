import numpy as np
import pytest
from sklearn.base import clone, is_classifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    ElasticNet,
    HuberRegressor,
    Lasso,
    LogisticRegression,
    PoissonRegressor,
    Ridge,
    RidgeClassifier,
    SGDClassifier,
    SGDRegressor,
)
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from metasklearn import BoolVar, IntegerVar, MetaSearchCV, get_param_bounds


@pytest.fixture
def dataset():
    X = np.random.default_rng(42).uniform(size=(96, 5))
    return X, np.argmax(X[:, :3], axis=1), 1 + 2 * X[:, 0] + X[:, 1]


@pytest.mark.parametrize(
    "estimator",
    [
        LogisticRegression(), RidgeClassifier(), LinearSVC(dual=False), SGDClassifier(),
        GaussianNB(), MultinomialNB(), ExtraTreesClassifier(), HistGradientBoostingClassifier(),
        Ridge(), Lasso(), ElasticNet(), SGDRegressor(), HuberRegressor(), KernelRidge(),
        LinearSVR(dual=True, max_iter=5_000), ExtraTreesRegressor(), HistGradientBoostingRegressor(), PoissonRegressor(),
    ],
    ids=lambda estimator: type(estimator).__name__,
)
def test_preset_searches_and_refits_each_estimator(estimator, dataset):
    X, labels, target = dataset
    bounds = get_param_bounds(estimator)
    classification = is_classifier(estimator)
    y = labels if classification else target
    scoring = "accuracy" if classification else "RMSE"
    search = MetaSearchCV(estimator, scoring=scoring, cv=2, seed=7, verbose=False, optim_params={"epoch": 1, "pop_size": 5})

    with threadpool_limits(limits=1):
        search.fit(X, y)

    assert np.isfinite(search.best_score)
    assert set(search.best_params) == {bound.name for bound in bounds}
    assert search.best_estimator is not estimator
    assert search.predict(X).shape == y.shape
    assert search.param_bounds is None


def test_nested_pipeline_preset_uses_sklearn_parameter_names(dataset):
    X, _, y = dataset
    pipeline = Pipeline([("model", Pipeline([("scale", StandardScaler()), ("ridge", Ridge())]))])
    bounds = get_param_bounds(pipeline)
    bounds[0].name = "changed"
    assert [bound.name for bound in get_param_bounds(pipeline)] == ["model__ridge__alpha", "model__ridge__fit_intercept"]

    search = clone(MetaSearchCV(pipeline, scoring="RMSE", cv=2, seed=0, verbose=False, optim_params={"epoch": 1, "pop_size": 5}))
    search.fit(X, y)

    assert search.problem.minmax == "min"
    assert set(search.scores(X, y)) == {"RMSE", "MAE"}


def test_explicit_bounds_override_presets_and_work_for_unlisted_estimators(dataset):
    X, y, _ = dataset
    settings = dict(cv=2, seed=7, verbose=False, optim_params={"epoch": 1, "pop_size": 5})

    with pytest.raises(ValueError, match="No built-in hyperparameter bounds for DecisionTreeClassifier"):
        MetaSearchCV(DecisionTreeClassifier(), **settings).fit(X, y)

    search = MetaSearchCV(DecisionTreeClassifier(), [IntegerVar(1, 3, name="max_depth")], **settings).fit(X, y)
    assert set(search.best_params) == {"max_depth"}

    search = MetaSearchCV(LogisticRegression(), [BoolVar(name="fit_intercept")], **settings).fit(X, y)
    assert set(search.best_params) == {"fit_intercept"}


def test_logistic_preset_selects_the_installed_regularization_parameter():
    estimator = LogisticRegression()
    params = estimator.get_params(deep=False)
    regularization = "alpha" if "alpha" in params else "C"
    assert get_param_bounds(estimator)[0].name == regularization

    if "C" in params:
        legacy_estimator = LogisticRegression(C=0.1)
        assert get_param_bounds(legacy_estimator)[0].name == "C"
