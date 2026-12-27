#!/usr/bin/env python
# Created by "Thieu" at 07:11, 08/05/2025 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import pickle
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
from permetrics import RegressionMetric, ClassificationMetric
from sklearn.base import BaseEstimator, is_regressor
from sklearn.metrics import get_scorer_names
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted
from mealpy import get_optimizer_by_class, Optimizer
from metasklearn.core.presets import get_param_bounds
from metasklearn.core.problem import HyperparameterProblem
from metasklearn.core.results import _format_cv_results
from metasklearn.core.scoring import _METRIC_COLLECTIONS, _is_metric_name, _resolve_multimetric_scoring
from metasklearn.utils import validation
from metasklearn.utils.evaluation import (
    _CLASS_RESPONSE_METRICS,
    _classification_metric_params,
    _score_class_responses,
    get_all_classification_metrics,
    get_all_regression_metrics,
)

try:
    from sklearn.utils import get_tags
except ImportError:
    get_tags = None  # scikit-learn before 1.6


def _estimator_has(method):
    def check(search):
        if not search.refit or (search.best_params is not None and search.best_estimator is None):
            return False
        estimator = search.estimator if search.best_estimator is None else search.best_estimator
        if method == "score" and getattr(search, "multimetric_", False):
            return True
        return hasattr(estimator, method)

    return check


class MetaSearchCV(BaseEstimator):
    """
    A metaheuristic-powered hyperparameter optimization framework for scikit-learn models.

    This class uses metaheuristic optimization algorithms from the Mealpy library to perform
    hyperparameter tuning for scikit-learn-compatible models via cross-validation.

    Parameters:
        estimator (BaseEstimator):
            The scikit-learn-compatible model to optimize. It must support fitting
            and the selected scoring strategy.

        param_bounds (Mealpy variable or sequence of Mealpy variables, optional):
            The bounds of the hyperparameters to optimize.
            When omitted, use the built-in preset for the estimator.

        task_type (str, optional):
            The type of task: 'classification' or 'regression'. Defaults to regression for
            scikit-learn regressors and classification otherwise.

        optim (str or Optimizer, default='BaseGA'):
            The name of the metaheuristic algorithm to use (from Mealpy), or an Optimizer instance.
            Each fit copies an optimizer instance and stores the fitted copy in ``optimizer_``.

        optim_params (dict, optional):
            Dictionary of additional parameters passed to the optimizer (e.g., pop_size, epoch, etc.).

        cv (int, splitter or iterable, default=5):
            Number of cross-validation folds, a scikit-learn splitter, or an iterable
            of train/test index pairs. A custom splitter controls its own randomness.

        scoring (str, callable, sequence or dict, optional):
            A scikit-learn scorer name, a PerMetrics metric name, or a scorer callable.
            Defaults to the estimator's own score. For multiple metrics, pass a
            collection of names, a dictionary mapping names to scoring metrics or
            callables, or a callable returning a dictionary of named scores.

        seed (int, optional):
            Random seed for Mealpy, shuffled folds and unset estimator random states.
            Explicit and searched `random_state` values take precedence.

        n_jobs (int, default=1):
            Number of jobs to run in parallel during cross-validation.

        verbose (bool, default=True):
            Whether to display logs and progress during optimization.

        mode (str, default='single'):
            Optimizer execution mode. 'single' and 'swarm' run sequentially. 'thread' and
            'process' evaluate candidates in parallel when the optimizer supports them.
            Mealpy uses 'single' for unsupported parallel modes. See ``optimizer_.mode``
            for the effective mode after fitting.

        n_workers (int, optional):
            Number of parallel workers used by the optimizer in threaded or multiprocessing mode.

        termination (dict, optional):
            Dictionary defining custom termination conditions for the optimizer.

        shuffle (bool, default=True):
            Whether to shuffle samples before assigning folds when cv is an integer.

        refit (bool or str, default=True):
            Fit the selected estimator on all the input data. With multiple metrics,
            a metric name selects the parameters for the final fit. Set to False
            to keep the search results without fitting a final model.

        rank_metric (str, optional):
            Metric the optimizer uses for a multi-metric search. Defaults to the
            metric named in refit. With refit=False and a collection of metrics,
            the first metric is used when rank_metric is omitted.

        **kwargs:
            Additional keyword arguments passed to the internal problem definition.

    Attributes:
        best_params (dict):
            The best hyperparameter configuration found during optimization.

        best_estimator (BaseEstimator):
            A clone of the input estimator trained with the best-found parameters,
            or None when refit is disabled.

        best_score (float):
            Score of the selected candidate for the refit metric, or for the
            optimization metric when refit is disabled.

        loss_train (list):
            A list of best scores over iterations.

        problem (HyperparameterProblem):
            Internal representation of the hyperparameter optimization problem.

        optimizer_ (Optimizer):
            Fitted Mealpy optimizer.

        n_splits_ (int):
            Number of cross-validation splits used during the search.

        cv_results_ (dict):
            Column arrays with one row per evaluation, including parameters,
            test scores for each split, rank, and fit and score timings.

        best_index_ (int):
            Row of the selected evaluation in ``cv_results_``.

        multimetric_ (bool):
            Whether the fitted search evaluated multiple metrics.

        rank_metric_ (str):
            Score column suffix for the metric used by the optimizer.

        refit_metric_ (str or None):
            Score column suffix for the refit metric, or None without a final fit.
    """

    SUPPORTED_CLS_METRICS = get_all_classification_metrics()
    SUPPORTED_REG_METRICS = get_all_regression_metrics()

    def __init__(self, estimator, param_bounds=None, task_type=None,
                 optim="BaseGA", optim_params=None,
                 cv=5, scoring=None, seed=None, n_jobs=1, verbose=True,
                 mode='single', n_workers=None, termination=None, shuffle=True, refit=True, rank_metric=None, **kwargs):
        self.estimator = estimator
        self.param_bounds = param_bounds
        self.task_type = task_type
        self.scoring = scoring
        self.optim = optim
        self.optim_params = optim_params
        self.cv = cv
        self.seed = seed
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.shuffle = shuffle
        self.refit = refit
        self.rank_metric = rank_metric

        self.best_params = None
        self.best_estimator = None
        self.best_score = None
        self.loss_train = None
        self.problem = None
        self.kwargs = kwargs
        self._configure_scoring()

    def _configure_scoring(self):
        if self.task_type is not None:
            validation.check_str("task_type", self.task_type, ("classification", "regression"))
        if self._is_regression:
            self.metric_class = RegressionMetric
            metrics = self.SUPPORTED_REG_METRICS
        else:
            self.metric_class = ClassificationMetric
            metrics = self.SUPPORTED_CLS_METRICS

        self.scoring_name = self.scoring
        self.sklearn_score = self.scoring is None or callable(self.scoring) or isinstance(self.scoring, _METRIC_COLLECTIONS)
        if isinstance(self.scoring, str):
            self.sklearn_score = self.scoring in get_scorer_names()
        self.minmax = "max"
        if not self.sklearn_score:
            self.minmax = metrics[validation.check_str("scoring", self.scoring, metrics)]
        return metrics

    def _configure_multimetric(self, metrics):
        if not isinstance(self.refit, (bool, np.bool_)) and not _is_metric_name(self.refit):
            raise ValueError("refit must be True, False, or a metric name for multi-metric scoring.")
        if self.rank_metric is not None and not _is_metric_name(self.rank_metric):
            raise ValueError("rank_metric must be a non-empty metric name or None.")

        named_selection = self.rank_metric is not None or isinstance(self.refit, str)
        if isinstance(self.scoring, _METRIC_COLLECTIONS) or (callable(self.scoring) and named_selection):
            scoring = _resolve_multimetric_scoring(self.scoring, self.refit, self.rank_metric, self.metric_class, metrics)
            self.scoring_name = scoring.rank_metric
            self.minmax = scoring.directions.get(scoring.rank_metric, "max")
            return scoring
        if named_selection:
            raise ValueError("A named refit or rank_metric requires multi-metric scoring.")
        return None

    @property
    def _is_regression(self):
        if self.task_type is None:
            return is_regressor(self.estimator)
        return self.task_type == "regression"

    @property
    def _estimator_type(self):
        return getattr(self.estimator, "_estimator_type", None)

    if get_tags is not None:
        def __sklearn_tags__(self):
            tags = super().__sklearn_tags__()
            estimator_tags = get_tags(self.estimator)
            tags.estimator_type = estimator_tags.estimator_type
            tags.classifier_tags = estimator_tags.classifier_tags
            tags.regressor_tags = estimator_tags.regressor_tags
            tags.input_tags.pairwise = estimator_tags.input_tags.pairwise
            tags.input_tags.sparse = estimator_tags.input_tags.sparse
            return tags

    def __sklearn_is_fitted__(self):
        return self.best_params is not None

    def __setstate__(self, state):
        # Older saved searches stored only scoring_name and kept the fitted optimizer in optim.
        state.setdefault("scoring", state.get("scoring_name"))
        state.setdefault("shuffle", True)
        state.setdefault("refit", True)
        state.setdefault("rank_metric", None)
        state.setdefault("multimetric_", False)
        if state.get("problem") is not None:
            state.setdefault("optimizer_", state["optim"])
        super().__setstate__(state)

    def _set_optimizer(self, optim=None, optim_params=None):
        """
        Sets the optimizer for the hyperparameter search.

        Args:
            optim: The name of the optimizer or an Optimizer instance.
            optim_params: Parameters for the optimizer.

        Returns:
            Optimizer: An instance of the optimizer.

        Raises:
            TypeError: If the `optim` parameter is not a string or Optimizer instance.
        """
        if isinstance(optim, str):
            opt_class = get_optimizer_by_class(optim)
            if optim_params is None:
                optim_params = {"epoch": 250, "pop_size": 20}
            return opt_class(**optim_params)
        if isinstance(optim, Optimizer):
            optim = deepcopy(optim)
            params = dict(optim_params or {})
            name = params.pop("name", optim.name)
            if params:
                optim.set_parameters(params)
            optim.name = name
            return optim
        raise TypeError("`optim` must be a Mealpy optimizer name or instance.")

    def fit(self, X, y=None, *, groups=None, **fit_params):
        """
        Fits the model using the provided data and performs hyperparameter optimization.

        Args:
            X: The feature matrix.
            y: Target values. Omit for estimators that fit without targets.
            groups: Group labels when using a group-aware cv splitter.
            **fit_params: Parameters such as sample weights for the estimator's fit method.
                scikit-learn slices sample-aligned parameters for each training fold.

        Returns:
            MetaSearchCV: The fitted instance.
        """
        multimetric = self._configure_multimetric(self._configure_scoring())
        param_bounds = get_param_bounds(self.estimator) if self.param_bounds is None else self.param_bounds
        optimizer = self._set_optimizer(self.optim, self.optim_params)
        problem_kwargs = {"log_to": "console" if self.verbose else "None", **self.kwargs}
        problem = HyperparameterProblem(param_bounds, self.minmax, X, y,
                                        self.estimator, self.metric_class,
                                        obj_name=self.scoring_name, sklearn_score=self.sklearn_score,
                                        cv=self.cv, n_jobs=self.n_jobs, shuffle=self.shuffle, seed=self.seed,
                                        groups=groups, fit_params=fit_params,
                                        multimetric_scoring=multimetric,
                                        **problem_kwargs)
        use_processes = self.mode == "process" and optimizer.is_parallelizable
        with problem._record_evaluations(use_processes) as records:
            best = optimizer.solve(problem, mode=self.mode, n_workers=self.n_workers, termination=self.termination, seed=problem.seed)
            evaluations = list(records)
        if optimizer.mode in ("thread", "process"):
            # Keep candidate order independent of the order in which workers finish.
            evaluations.sort(key=lambda evaluation: tuple(evaluation.solution))
        cv_results, best_index, best_score = _format_cv_results(evaluations, best, problem.minmax, multimetric)
        best_params = cv_results["params"][best_index]
        best_estimator = None
        if self.refit:
            best_estimator = problem._make_estimator(best_params)
            if y is None:
                best_estimator.fit(X, **fit_params)
            else:
                best_estimator.fit(X, y, **fit_params)

        self.optimizer_ = optimizer
        self.problem = problem
        self.best_params = best_params
        self.best_estimator = best_estimator
        self.best_score = best_score
        self.loss_train = optimizer.history.list_global_best_fit
        self.n_splits_ = problem.kf.get_n_splits()
        self.cv_results_ = cv_results
        self.best_index_ = best_index
        self.multimetric_ = multimetric is not None
        self.rank_metric_ = multimetric.rank_metric if self.multimetric_ else "score"
        selection_metric = multimetric.selection_metric if self.multimetric_ else "score"
        self.refit_metric_ = selection_metric if self.refit else None
        return self

    @property
    def best_params_(self):
        """Selected hyperparameters after a completed search."""
        check_is_fitted(self)
        return self.best_params

    @property
    def best_score_(self):
        """Cross-validation score of the selected hyperparameters for the selection metric."""
        check_is_fitted(self)
        return self.best_score

    @property
    def best_estimator_(self):
        """Selected estimator fitted on all the data when refit is enabled."""
        check_is_fitted(self)
        if self.best_estimator is None:
            raise AttributeError("best_estimator_ is available after fitting with refit=True.")
        return self.best_estimator

    @available_if(_estimator_has("predict"))
    def predict(self, X):
        """
        Predicts the target values for the given feature matrix.

        Args:
            X: The feature matrix.

        Returns:
            np.ndarray: The predicted target values.

        Raises:
            ValueError: If the model is not trained.
        """
        return self.best_estimator_.predict(X)

    @property
    def classes_(self):
        """Class labels in the order used by the fitted classifier."""
        return self.best_estimator_.classes_

    @available_if(_estimator_has("predict_proba"))
    def predict_proba(self, X):
        """Return probabilities from the fitted estimator when supported.

        For single-output classification, columns follow ``classes_``.
        """
        return self.best_estimator_.predict_proba(X)

    @available_if(_estimator_has("predict_log_proba"))
    def predict_log_proba(self, X):
        """Return log-probabilities from the fitted estimator when supported."""
        return self.best_estimator_.predict_log_proba(X)

    @available_if(_estimator_has("decision_function"))
    def decision_function(self, X):
        """Return decision scores from the fitted estimator when supported."""
        return self.best_estimator_.decision_function(X)

    @available_if(_estimator_has("transform"))
    def transform(self, X):
        """Transform features with the fitted estimator when supported."""
        return self.best_estimator_.transform(X)

    @available_if(_estimator_has("inverse_transform"))
    def inverse_transform(self, X):
        """Map transformed features back with the fitted estimator when supported."""
        return self.best_estimator_.inverse_transform(X)

    @available_if(_estimator_has("score_samples"))
    def score_samples(self, X):
        """Return the fitted estimator's score for each sample of X."""
        return self.best_estimator_.score_samples(X)

    @available_if(_estimator_has("score"))
    def score(self, X, y=None):
        """
        Return the refit metric for a multi-metric search, or the model's default score.

        Args:
            X: The feature matrix.
            y: Target values. Omit when the estimator scores features alone.

        Returns:
            float: The score of the model.

        Raises:
            ValueError: If the model is not trained.
        """
        estimator = self.best_estimator_
        if self.multimetric_:
            scorers = self.problem.multimetric_scoring.scorers
            args = (estimator, X) if y is None else (estimator, X, y)
            if isinstance(scorers, dict):
                return scorers[self.refit_metric_](*args)
            return scorers(*args)[self.refit_metric_]
        if y is None:
            return estimator.score(X)
        return estimator.score(X, y)

    def evaluate(self, y_true, y_pred, list_metrics=None):
        """
        Evaluates the model's predictions using the specified metrics.

        Args:
            y_true: The ground truth target values.
            y_pred: The predicted target values.
            list_metrics: Metric names. Defaults to RMSE and MAE for regression, or AS and RS for classification.
                Multiclass metrics that support averaging use the macro average.

        Returns:
            dict: A dictionary of metric names and their corresponding values.
        """
        if self._is_regression:
            metric_class, default_metrics = RegressionMetric, ("RMSE", "MAE")
        else:
            metric_class, default_metrics = ClassificationMetric, ("AS", "RS")
        y_true = np.asarray(y_true)
        metric = metric_class(y_true, np.asarray(y_pred))
        names = default_metrics if list_metrics is None else list_metrics
        params = _classification_metric_params(y_true) if metric_class is ClassificationMetric else {}
        return metric.get_metrics_by_list_names(names, [params] * len(names))

    def scores(self, X, y, list_metrics=None):
        """
        Computes evaluation metrics for the model's predictions.

        Args:
            X: The feature matrix.
            y: The target vector.
            list_metrics: Metric names. Probability and ranking metrics use the
                fitted classifier's probabilities or supported decision scores.

        Returns:
            dict: A dictionary of metric names and their corresponding values.
        """
        estimator = self.best_estimator_
        if self._is_regression or list_metrics is None:
            return self.evaluate(y, self.predict(X), list_metrics)

        names = tuple(list_metrics)
        response_names = [name for name in names if name in _CLASS_RESPONSE_METRICS]
        if not response_names:
            return self.evaluate(y, self.predict(X), names)

        label_names = [name for name in names if name not in _CLASS_RESPONSE_METRICS]
        scores = self.evaluate(y, self.predict(X), label_names) if label_names else {}
        scores.update(_score_class_responses(estimator, X, y, response_names))
        return {name: scores[name] for name in names}

    def save_convergence(self, save_path="history", filename="convergence.csv"):
        """
        Save the convergence (fitness value) during the training process to csv file.

        Parameters
        ----------
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".csv" extension
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if self.loss_train is None:
            print(f"{self.__class__.__name__} network doesn't have training loss!")
        else:
            data = {"epoch": list(range(1, len(self.loss_train) + 1)), "loss": self.loss_train}
            pd.DataFrame(data).to_csv(f"{save_path}/{filename}", index=False)

    def save_performance_metrics(self, y_true, y_pred, list_metrics=None, save_path="history", filename="metrics.csv"):
        """
        Save evaluation metrics to csv file

        Parameters
        ----------
        y_true : ground truth data
        y_pred : predicted output
        list_metrics : list of evaluation metrics
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".csv" extension
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        results = self.evaluate(y_true, y_pred, list_metrics)
        df = pd.DataFrame.from_dict(results, orient='index').T
        df.to_csv(f"{save_path}/{filename}", index=False)

    def save_y_predicted(self, X, y_true, save_path="history", filename="y_predicted.csv"):
        """
        Save the predicted results to csv file

        Parameters
        ----------
        X : The features data, nd.ndarray
        y_true : The ground truth data
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".csv" extension
        """
        y_pred = self.predict(X)
        data = {"y_true": np.atleast_1d(np.asarray(y_true).squeeze()), "y_pred": np.atleast_1d(np.asarray(y_pred).squeeze())}
        Path(save_path).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(data).to_csv(f"{save_path}/{filename}", index=False)

    def save_model(self, save_path="history", filename="network.pkl"):
        """
        Save network to pickle file

        Parameters
        ----------
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".pkl" extension
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if filename[-4:] != ".pkl":
            filename += ".pkl"
        pickle.dump(self, open(f"{save_path}/{filename}", 'wb'))

    @staticmethod
    def load_model(load_path="history", filename="network.pkl"):
        """
        Load a saved model from a pickle file.

        Parameters
        ----------
        load_path : str, default="history"
            Directory containing the saved file.
        filename : str, default="network.pkl"
            Name of the file (must end with `.pkl`).

        Returns
        -------
        model : BaseRVFL
            Loaded model instance.
        """
        if filename[-4:] != ".pkl":
            filename += ".pkl"
        return pickle.load(open(f"{load_path}/{filename}", 'rb'))
