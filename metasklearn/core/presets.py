"""Default hyperparameter bounds for scikit-learn estimators."""

from mealpy import BoolVar, CategoricalVar, FloatVar, IntegerVar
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
from sklearn.svm import LinearSVC, LinearSVR


_ALPHA = ("alpha", CategoricalVar, (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0))
_C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)
_C = ("C", CategoricalVar, _C_VALUES)
_LOGISTIC_ALPHA = ("alpha", CategoricalVar, tuple(1 / value for value in _C_VALUES))
_FIT_INTERCEPT = ("fit_intercept", BoolVar)
_CLASS_WEIGHT = ("class_weight", CategoricalVar, (None, "balanced"))
_TOL = ("tol", CategoricalVar, (1e-5, 1e-4, 1e-3))
_SGD = (
    ("alpha", CategoricalVar, (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)),
    ("average", BoolVar),
    _FIT_INTERCEPT,
)
_EXTRA_TREES = (
    ("n_estimators", IntegerVar, 16, 96),
    ("max_depth", IntegerVar, 2, 20),
    ("min_samples_leaf", IntegerVar, 1, 8),
    ("max_features", FloatVar, 0.3, 1.0),
)
_HIST_GRADIENT_BOOSTING = (
    ("learning_rate", FloatVar, 0.02, 0.2),
    ("max_iter", IntegerVar, 30, 120),
    ("max_leaf_nodes", IntegerVar, 8, 48),
    ("min_samples_leaf", IntegerVar, 5, 24),
    ("l2_regularization", CategoricalVar, (0.0, 0.01, 0.1, 1.0, 10.0)),
)

_PRESETS = {
    LogisticRegression: (_C, _FIT_INTERCEPT, _CLASS_WEIGHT),
    RidgeClassifier: (_ALPHA, _FIT_INTERCEPT, _CLASS_WEIGHT),
    LinearSVC: (_C, _TOL, _CLASS_WEIGHT),
    SGDClassifier: (*_SGD, _CLASS_WEIGHT),
    GaussianNB: (("var_smoothing", CategoricalVar, (1e-11, 1e-9, 1e-7, 1e-5, 1e-3)),),
    MultinomialNB: (_ALPHA, ("fit_prior", BoolVar)),
    ExtraTreesClassifier: (*_EXTRA_TREES, _CLASS_WEIGHT),
    HistGradientBoostingClassifier: _HIST_GRADIENT_BOOSTING,
    Ridge: (_ALPHA, _FIT_INTERCEPT),
    Lasso: (_ALPHA, _FIT_INTERCEPT),
    ElasticNet: (_ALPHA, ("l1_ratio", FloatVar, 0.1, 0.9), _FIT_INTERCEPT),
    SGDRegressor: _SGD,
    HuberRegressor: (_ALPHA, ("epsilon", FloatVar, 1.1, 2.5), _FIT_INTERCEPT),
    KernelRidge: (
        _ALPHA,
        ("kernel", CategoricalVar, ("linear", "rbf")),
        ("gamma", CategoricalVar, (0.001, 0.01, 0.1, 1.0, 10.0)),
    ),
    LinearSVR: (("C", CategoricalVar, (0.01, 0.1, 1.0, 10.0)), ("epsilon", FloatVar, 0.0, 0.3), _TOL),
    ExtraTreesRegressor: _EXTRA_TREES,
    HistGradientBoostingRegressor: _HIST_GRADIENT_BOOSTING,
    PoissonRegressor: (_ALPHA, _FIT_INTERCEPT),
}


def get_param_bounds(estimator):
    """Return fresh Mealpy bounds for a supported estimator instance.

    For a scikit-learn Pipeline, the preset targets its final estimator and
    uses parameter names such as ``model__alpha``. Nested pipelines are supported.
    Pass your own ``param_bounds`` to MetaSearchCV to customize the search or
    to tune an estimator without a built-in preset.
    """
    steps = []
    while isinstance(estimator, Pipeline) and estimator.steps:
        name, estimator = estimator.steps[-1]
        steps.append(name)

    preset = _PRESETS.get(type(estimator))
    if preset is None:
        name = type(estimator).__name__
        raise ValueError(f"No built-in hyperparameter bounds for {name}. Pass param_bounds explicitly.")

    if type(estimator) is LogisticRegression:
        params = estimator.get_params(deep=False)
        # scikit-learn 1.10 introduced alpha = 1/C and deprecated C.
        if "alpha" in params and params.get("C", "deprecated") == "deprecated":
            preset = (_LOGISTIC_ALPHA, *preset[1:])

    return [variable(*values, name="__".join([*steps, name])) for name, variable, *values in preset]
