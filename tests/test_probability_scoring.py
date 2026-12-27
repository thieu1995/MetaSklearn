import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.svm import LinearSVC

from metasklearn import MetaSearchCV
from metasklearn.utils.evaluation import get_metric_sklearn


@pytest.fixture
def binary_data():
    X, y = make_classification(n_samples=90, n_features=6, class_sep=0.8, random_state=7)
    return X, np.where(y, "yes", "no")


def _search(estimator, scoring):
    return MetaSearchCV(
        estimator, scoring=scoring, cv=3, seed=7, verbose=False, optim_params={"epoch": 1, "pop_size": 5},
    )


def test_brier_search_and_mixed_metrics_use_classifier_probabilities(binary_data):
    X, y = binary_data
    search = _search(LogisticRegression(), "BSL").fit(X, y)

    losses = []
    for train, test in search.problem.kf.split(X, y):
        fitted = clone(search.best_estimator).fit(X[train], y[train])
        losses.append(brier_score_loss(y[test] == "yes", fitted.predict_proba(X[test])[:, 1]))
    assert search.problem.minmax == "min"
    assert search.best_score == pytest.approx(np.mean(losses))

    names = ("AS", "BSL", "CEL", "KLDL", "ECE", "MCE", "ROC-AUC", "APS")
    scores = search.scores(X, y, names)
    probabilities = search.predict_proba(X)
    brier = brier_score_loss(y == "yes", probabilities[:, 1])
    assert tuple(scores) == names
    assert scores["AS"] == search.score(X, y)
    assert scores["BSL"] == pytest.approx(brier)
    assert scores["CEL"] == pytest.approx(log_loss(y, probabilities))
    assert scores["KLDL"] == pytest.approx(scores["CEL"])
    assert 0 <= scores["ECE"] <= scores["MCE"] <= 1
    assert scores["ROC-AUC"] == pytest.approx(roc_auc_score(y == "yes", probabilities[:, 1]))
    assert scores["APS"] == pytest.approx(average_precision_score(y == "yes", probabilities[:, 1]))

    scorer = get_metric_sklearn("classification", ["BSL"])["BSL"]
    assert scorer(search, X, y) == pytest.approx(-brier)


def test_binary_ranking_metrics_accept_decision_scores(binary_data):
    X, y = binary_data
    search = _search(LinearSVC(dual=False), "AUC").fit(X, y)

    scores = search.scores(X, y, ("AUC", "APS"))
    margins = search.decision_function(X)
    assert np.isfinite(search.best_score)
    assert scores["AUC"] == pytest.approx(roc_auc_score(y == "yes", margins))
    assert scores["APS"] == pytest.approx(average_precision_score(y == "yes", margins))
    with pytest.raises(ValueError, match="requires predict_proba"):
        search.scores(X, y, ("ECE",))


def test_probability_losses_handle_holdouts_missing_classes():
    X, labels = load_iris(return_X_y=True)
    y = np.array(["zebra", "ant", "bear"])[labels]
    search = _search(LogisticRegression(max_iter=1000), "CEL").fit(X, y)

    holdout = labels == 0
    scores = search.scores(X[holdout], y[holdout], ("BSL", "CEL", "TKAS"))
    probabilities = search.predict_proba(X[holdout])
    one_hot = (y[holdout, None] == search.classes_).astype(int)
    assert scores["BSL"] == pytest.approx(np.mean(np.sum((one_hot - probabilities) ** 2, axis=1)))
    assert scores["CEL"] == pytest.approx(log_loss(y[holdout], probabilities, labels=search.classes_))
    assert 0 <= scores["TKAS"] <= 1
