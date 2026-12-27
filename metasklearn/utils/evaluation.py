#!/usr/bin/env python
# Created by "Thieu" at 06:52, 10/08/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from functools import partial

import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import cross_validate
from sklearn.model_selection import learning_curve
from sklearn.model_selection import permutation_test_score
from sklearn.model_selection import validation_curve
from permetrics.regression import RegressionMetric
from permetrics.classification import ClassificationMetric
from sklearn.metrics import make_scorer
from sklearn.utils.validation import check_consistent_length, column_or_1d


_PROBABILITY_LOSSES = {"BSL", "CEL", "KLDL"}
_RANKING_METRICS = {"APS", "AUC", "GINI", "ROC", "ROC-AUC", "TKAS"}
_CLASS_RESPONSE_METRICS = _PROBABILITY_LOSSES | _RANKING_METRICS | {"ECE", "MCE"}
_LABEL_ORDER_METRICS = {"APS", "ECE", "MCE", "TKAS"}


def _classification_metric_params(y_true):
    if (y_true.ndim == 1 or (y_true.ndim == 2 and y_true.shape[1] == 1)) and np.unique(y_true).size > 2:
        return {"average": "macro"}
    return {}


def _score_predictions(y_true, y_pred, metric_class, metric_name):
    y_true = np.asarray(y_true)
    metric = metric_class(y_true, np.asarray(y_pred))
    if isinstance(metric, ClassificationMetric):
        return metric.get_metric_by_name(metric_name, _classification_metric_params(y_true))[metric_name]
    return metric.get_metric_by_name(metric_name)[metric_name]


def _score_class_responses(estimator, X, y, metric_names, metric_class=ClassificationMetric):
    classes = np.asarray(getattr(estimator, "classes_", ()))
    if classes.ndim != 1 or classes.size < 2:
        raise ValueError("Class score metrics require a single target with at least two fitted classes.")

    if hasattr(estimator, "predict_proba"):
        responses = np.asarray(estimator.predict_proba(X))
        if responses.ndim != 2 or responses.shape[1] != classes.size:
            raise ValueError("predict_proba must return one column per class.")
    elif classes.size == 2 and _RANKING_METRICS.issuperset(metric_names) and hasattr(estimator, "decision_function"):
        responses = estimator.decision_function(X)
    else:
        raise ValueError(
            f"Scoring {', '.join(metric_names)} requires predict_proba. "
            "Binary ranking metrics can also use decision_function."
        )

    target = column_or_1d(y)
    check_consistent_length(target, responses)
    indices = {label: index for index, label in enumerate(classes)}
    try:
        encoded = np.array([indices[label] for label in target], dtype=np.intp)
    except KeyError as exc:
        raise ValueError(f"Target label {exc.args[0]!r} is absent from the fitted classes.") from exc

    labels = {"labels": np.arange(classes.size)}
    response_params = {
        name: labels if name in _LABEL_ORDER_METRICS else {}
        for name in metric_names if name not in _PROBABILITY_LOSSES
    }
    scores = metric_class(encoded, responses).get_metrics_by_dict(response_params) if response_params else {}

    loss_names = [name for name in metric_names if name in _PROBABILITY_LOSSES]
    if loss_names:
        # Use the model's class order even when some classes are absent from this fold.
        one_hot = np.zeros_like(responses, dtype=int)
        one_hot[np.arange(len(encoded)), encoded] = 1
        scores.update(metric_class(one_hot, responses).get_metrics_by_list_names(loss_names))
    return scores


def _score_class_response(estimator, X, y, *, metric_class, metric_name, sign):
    return sign * _score_class_responses(estimator, X, y, (metric_name,), metric_class)[metric_name]


def _make_permetrics_scorer(metric_class, metric_name, greater_is_better=True):
    if metric_name in _CLASS_RESPONSE_METRICS and isinstance(metric_class, type) and issubclass(metric_class, ClassificationMetric):
        return partial(
            _score_class_response, metric_class=metric_class, metric_name=metric_name,
            sign=1 if greater_is_better else -1,
        )
    return make_scorer(
        _score_predictions, greater_is_better=greater_is_better, metric_class=metric_class, metric_name=metric_name,
    )


def get_metrics(problem, y_true, y_pred, metrics=None, testcase="test"):
    """
    Calculates metrics for regression or classification tasks.

    This function takes the true labels (y_true), predicted labels (y_pred), problem type
    (regression or classification), a dictionary or list of metrics to calculate, and an
    optional test case name. It returns a dictionary containing the calculated metrics with
    descriptive names.

    Args:
        problem (str): The type of problem, either "regression" or "classification".
        y_true (array-like): The true labels.
        y_pred (array-like): The predicted labels.
        metrics (dict or list, optional): A dictionary or list of metrics to calculate. Defaults to None.
        testcase (str, optional): An optional test case name to prepend to the metric names. Defaults to "test".

    Returns:
        dict: A dictionary containing the calculated metrics with descriptive names.

    Raises:
        ValueError: If the `metrics` parameter is not a list or dictionary.
    """
    if not isinstance(metrics, (dict, list, tuple)):
        raise ValueError("metrics parameter should be a list, tuple or dict")

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if problem == "regression":
        evaluator = RegressionMetric(y_true, y_pred)
        params = {}
    else:
        evaluator = ClassificationMetric(y_true, y_pred)
        params = {"average": "weighted"}
    if isinstance(metrics, dict):
        result = evaluator.get_metrics_by_dict(metrics)
    else:
        result = evaluator.get_metrics_by_list_names(metrics, [params] * len(metrics))
    final_result = {}
    for key, value in result.items():
        if testcase is None or testcase == "":
            final_result[f"{key}"] = value              # Add metric name without test case prefix if not provided
        else:
            final_result[f"{key}_{testcase}"] = value   # Add metric name with test case prefix
    return final_result


def get_all_regression_metrics():
    """
    Gets a dictionary of all supported regression metrics.

    This function returns a dictionary where keys are metric names and values are their optimization types ("min" or "max").

    Returns:
        dict: A dictionary containing all supported regression metrics.
    """
    UNUSED_METRICS = ("RE", "RB", "AE", "SE", "SLE")        # List of unused metrics
    dict_results = {}
    for key, value in RegressionMetric.SUPPORT.items():
        if (key not in UNUSED_METRICS) and (value["type"] in ("min", "max")):
            dict_results[key] = value["type"]
    return dict_results


def get_all_classification_metrics():
    """
    Gets a dictionary of all supported classification metrics.

    This function returns a dictionary where keys are metric names and values are their optimization types ("min" or "max").

    Returns:
        dict: A dictionary containing all supported classification metrics.
    """
    dict_results = {}
    for key, value in ClassificationMetric.SUPPORT.items():
        if value["type"] in ("min", "max"):
            dict_results[key] = value["type"]   # Add supported metrics and their optimization types
    return dict_results


def get_metric_sklearn(task="classification", metric_names=None):
    """
      Creates a dictionary of scorers for scikit-learn cross-validation.

      This function takes the task type (classification or regression) and a list of metric names.
      It creates an appropriate metrics instance (ClassificationMetric or RegressionMetric) and iterates
      through the provided metric names. For each metric name, it checks if it exists in the metrics
      instance and retrieves the corresponding method. Finally, it uses `make_scorer` to convert the
      method to a scorer and adds it to a dictionary.

      Args:
          task (str, optional): The task type, either "classification" or "regression". Defaults to "classification".
          metric_names (list, optional): A list of metric names. Defaults to None.

      Returns:
          dict: A dictionary of scorers for scikit-learn cross-validation.
      """
    metric_class = ClassificationMetric if task == "classification" else RegressionMetric
    if metric_names is None:
        return {}
    supported_names = {name.casefold(): name for name in metric_class.SUPPORT}
    scorers = {}
    for metric_name in metric_names:
        name = supported_names.get(metric_name.casefold())
        if name is None or not hasattr(metric_class, name):
            continue
        scorers[metric_name] = _make_permetrics_scorer(
            metric_class, name, greater_is_better=metric_class.SUPPORT[name]["type"] != "min",
        )
    return scorers
