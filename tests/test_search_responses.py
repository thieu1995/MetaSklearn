import numpy as np
import pytest
from sklearn.base import is_classifier, is_regressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.datasets import load_diabetes, load_iris
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import get_scorer
from sklearn.neighbors import KernelDensity
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from metasklearn import FloatVar, IntegerVar, MetaSearchCV


@pytest.fixture
def classifier_search():
    estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return MetaSearchCV(estimator, cv=2, seed=7, verbose=False, optim_params={"epoch": 1, "pop_size": 5})


@pytest.fixture
def projection_search():
    return MetaSearchCV(
        PLSRegression(), IntegerVar(1, 3, name="n_components"),
        scoring="neg_mean_squared_error", cv=2, seed=7, verbose=False, optim_params={"epoch": 1, "pop_size": 5},
    )


def test_predict_proba_delegates_with_class_order(classifier_search):
    X, encoded_y = load_iris(return_X_y=True)
    y = np.array(["zebra", "ant", "bear"])[encoded_y]

    assert is_classifier(classifier_search)
    assert is_regressor(MetaSearchCV(Ridge()))
    assert hasattr(classifier_search, "predict_proba")
    assert not hasattr(classifier_search, "classes_")
    with pytest.raises(NotFittedError):
        classifier_search.predict_proba(X)
    assert not hasattr(MetaSearchCV(LinearSVC()), "predict_proba")

    classifier_search.fit(X, y)

    np.testing.assert_array_equal(classifier_search.classes_, classifier_search.best_estimator.classes_)
    np.testing.assert_allclose(classifier_search.predict_proba(X), classifier_search.best_estimator.predict_proba(X))
    scorer = get_scorer("neg_log_loss")
    assert scorer(classifier_search, X, y) == pytest.approx(scorer(classifier_search.best_estimator, X, y))


def test_predict_log_proba_delegates_to_fitted_estimator(classifier_search):
    X, y = load_iris(return_X_y=True)
    with pytest.raises(NotFittedError):
        classifier_search.predict_log_proba(X)
    assert not hasattr(MetaSearchCV(LinearSVC()), "predict_log_proba")

    classifier_search.fit(X, y)

    log_probabilities = classifier_search.predict_log_proba(X)
    np.testing.assert_allclose(log_probabilities, classifier_search.best_estimator.predict_log_proba(X))
    np.testing.assert_allclose(np.exp(log_probabilities), classifier_search.predict_proba(X))


def test_decision_function_supports_margin_based_scorers():
    X, y = load_iris(return_X_y=True)
    X, y = X[y < 2], y[y < 2]
    search = MetaSearchCV(
        make_pipeline(StandardScaler(), LinearSVC(dual=False)),
        cv=2, seed=7, verbose=False, optim_params={"epoch": 1, "pop_size": 5},
    )
    with pytest.raises(NotFittedError):
        search.decision_function(X)
    assert not hasattr(MetaSearchCV(Ridge()), "decision_function")

    search.fit(X, y)

    np.testing.assert_allclose(search.decision_function(X), search.best_estimator.decision_function(X))
    scorer = get_scorer("roc_auc")
    assert scorer(search, X, y) == pytest.approx(scorer(search.best_estimator, X, y))


def test_transform_uses_the_selected_number_of_components(projection_search):
    X, y = load_diabetes(return_X_y=True)
    with pytest.raises(NotFittedError):
        projection_search.transform(X)
    assert not hasattr(MetaSearchCV(Ridge()), "transform")

    projection_search.fit(X, y)

    scores = projection_search.transform(X[:8])
    assert scores.shape == (8, projection_search.best_params["n_components"])
    np.testing.assert_allclose(scores, projection_search.best_estimator.transform(X[:8]))


def test_inverse_transform_uses_the_selected_projection(projection_search):
    X, y = load_diabetes(return_X_y=True)
    with pytest.raises(NotFittedError):
        projection_search.inverse_transform(X)
    assert not hasattr(MetaSearchCV(Ridge()), "inverse_transform")

    projection_search.fit(X, y)

    projected = projection_search.transform(X[:8])
    reconstructed = projection_search.inverse_transform(projected)
    assert reconstructed.shape == X[:8].shape
    np.testing.assert_allclose(reconstructed, projection_search.best_estimator.inverse_transform(projected))


def test_score_samples_for_an_estimator_without_targets():
    X = np.random.default_rng(42).normal(size=(60, 2))
    search = MetaSearchCV(
        KernelDensity(), FloatVar(0.1, 1.0, name="bandwidth"),
        cv=3, seed=7, verbose=False, optim_params={"epoch": 1, "pop_size": 5},
    )
    assert not hasattr(MetaSearchCV(Ridge()), "score_samples")
    assert hasattr(search, "score_samples")
    assert not hasattr(search, "predict")
    with pytest.raises(NotFittedError):
        search.score_samples(X)

    search.fit(X)

    expected = KernelDensity(**search.best_params).fit(X).score_samples(X[:8])
    assert not hasattr(search, "predict")
    assert np.isfinite(search.best_score)
    np.testing.assert_allclose(search.score_samples(X[:8]), expected)
    assert search.score(X[:8]) == pytest.approx(expected.sum())
