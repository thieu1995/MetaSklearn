#!/usr/bin/env python
# Created by "Thieu" at 07:31, 08/05/2025 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from inspect import signature
from numbers import Integral
from tempfile import TemporaryDirectory

import numpy as np
from sklearn import config_context, get_config
from sklearn.base import clone, is_classifier
from sklearn.metrics import check_scoring
from sklearn.model_selection import check_cv, cross_validate
from sklearn.utils import indexable
from mealpy import Problem

from metasklearn.core.results import _Evaluation, _ProcessEvaluations
from metasklearn.utils.evaluation import _make_permetrics_scorer


_CV_FIT_PARAMETER = "params" if "params" in signature(cross_validate).parameters else "fit_params"


class HyperparameterProblem(Problem):
    """
    A class to define a hyperparameter optimization problem for machine learning models.

    Inherits from the `Problem` class in the `mealpy` library and provides functionality
    to evaluate hyperparameter configurations using cross-validation.

    Attributes:
        estimator: The machine learning model to optimize.
        X: The feature matrix.
        y: The target vector.
        metric_class: A custom metric class for evaluation.
        obj_name: The name of the objective metric.
        cv: The number of generated folds or a tuple of explicit train/test splits.
        n_jobs: The number of parallel jobs for cross-validation.
        shuffle: Whether to shuffle the data before splitting into folds.
        kf: The cross-validator used for every candidate.
        get_obj_score_: The scoring function to use (either sklearn or custom).
    """

    def __init__(self, bounds=None, minmax="max", X=None, y=None, estimator=None, metric_class=None,
                 obj_name=None, sklearn_score=None, cv=None, n_jobs=None, shuffle=True, seed=None,
                 groups=None, fit_params=None, multimetric_scoring=None, **kwargs):
        """
        Initializes the HyperparameterProblem instance.

        Args:
            bounds: The bounds for the hyperparameters.
            minmax: The optimization direction ("max" for maximization, "min" for minimization).
            X: The feature matrix.
            y: The target vector.
            estimator: The machine learning model to optimize.
            metric_class: A custom metric class for evaluation.
            obj_name: The objective metric name or a scikit-learn scorer callable.
            sklearn_score: Whether to use sklearn's scoring function.
            cv: Number of folds, a scikit-learn splitter or an iterable of index pairs.
            n_jobs: The number of parallel jobs for cross-validation.
            shuffle: Whether to shuffle the data when cv is an integer.
            seed: The random seed for the bounds, shuffled folds and unset estimator random states.
            groups: Group labels for a group-aware cross-validation splitter.
            fit_params: Parameters forwarded to the estimator when fitting each fold.
            multimetric_scoring: Resolved scorers and objective metric for a multi-metric search.
            **kwargs: Additional arguments for the parent class.
        """
        self.estimator = estimator
        self.X = X
        self.y = y
        self.metric_class = metric_class
        self.obj_name = obj_name
        self.fit_params = fit_params
        self.multimetric_scoring = multimetric_scoring
        self._evaluations = None

        if multimetric_scoring is not None:
            self.get_obj_score_ = self._get_multimetric_score
        elif sklearn_score:
            self.get_obj_score_ = self._get_sklearn_score
        else:
            self.get_obj_score_ = self._get_custom_score

        self.cv = self._prepare_cv(cv, groups)
        self.n_jobs = n_jobs
        self.shuffle = shuffle
        seed = self._normalize_seed(seed)
        super().__init__(bounds, minmax, seed=seed, **kwargs)
        self._set_cv(seed)

    @staticmethod
    def _normalize_seed(seed):
        if seed is None:
            return None
        if not isinstance(seed, Integral) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer between 0 and 2**32 - 1, or None.")
        return int(seed)

    def set_seed(self, seed=None):
        """Reset Mealpy's random state and any internally generated folds."""
        seed = self._normalize_seed(seed)
        super().set_seed(seed)
        self._set_cv(seed)

    def _prepare_cv(self, cv, groups):
        if cv is None or isinstance(cv, Integral):
            if groups is not None:
                raise ValueError("Provide a group-aware cv splitter when passing groups.")
            return 2 if cv is None else max(2, cv)

        # Snapshot custom splits once so all candidates see the same folds.
        splitter = check_cv(deepcopy(cv) if hasattr(cv, "split") else cv)
        splits = tuple(
            (np.asarray(train).copy(), np.asarray(test).copy())
            for train, test in splitter.split(*indexable(self.X, self.y, groups))
        )
        if not splits:
            raise ValueError("cv must provide at least one train/test split.")
        return splits

    def _set_cv(self, seed):
        splitter = check_cv(self.cv, self.y, classifier=is_classifier(self.estimator))
        if not isinstance(self.cv, Integral):
            self.kf = splitter
            return

        random_state = None
        if self.shuffle:
            # Keep the same folds for every candidate, even without an explicit seed.
            random_state = seed if seed is not None else int(np.random.default_rng().integers(2**32))
        self.kf = type(splitter)(n_splits=self.cv, shuffle=self.shuffle, random_state=random_state)

    def _make_estimator(self, params=None):
        estimator = clone(self.estimator)
        params = params if params is not None else {}
        if params:
            estimator.set_params(**clone(params, safe=False))
        if self.seed is not None:
            random_states = {
                name: self.seed
                for name, value in estimator.get_params(deep=True).items()
                if name.rsplit("__", 1)[-1] == "random_state" and value is None and name not in params
            }
            if random_states:
                estimator.set_params(**random_states)
        return estimator

    @contextmanager
    def _record_evaluations(self, use_processes):
        storage = TemporaryDirectory(prefix="metasklearn-cv-") if use_processes else nullcontext()
        with storage as directory:
            self._evaluations = _ProcessEvaluations(directory) if use_processes else []
            self._sklearn_config = get_config()
            try:
                yield self._evaluations
            finally:
                self._evaluations = None
                self._sklearn_config = None

    def _get_sklearn_score(self, estimator=None, *, candidate=None):
        """
        Computes the cross-validation score using sklearn's scoring function.

        Returns:
            float: The mean cross-validation score.
        """
        error_score = "raise" if callable(self.obj_name) else np.nan
        return self._cross_val_score(estimator, self.obj_name, error_score=error_score, candidate=candidate)

    def _get_custom_score(self, estimator=None, *, candidate=None):
        """
        Computes the cross-validation score using a custom scoring function from PerMetrics library

        Returns:
            float: The mean cross-validation score.
        """
        # Mealpy applies the metric's optimization direction to the raw score.
        scorer = _make_permetrics_scorer(self.metric_class, self.obj_name)
        return self._cross_val_score(estimator, scorer, error_score="raise", candidate=candidate)

    def _get_multimetric_score(self, estimator=None, *, candidate=None):
        scorers = self.multimetric_scoring.scorers
        error_score = "raise" if callable(scorers) else np.nan
        return self._cross_val_score(estimator, scorers, error_score=error_score, candidate=candidate)

    def _cross_val_score(self, estimator, scoring, *, error_score, candidate):
        estimator = self._make_estimator() if estimator is None else estimator
        multimetric = getattr(self, "multimetric_scoring", None)
        objective = "score"
        if multimetric is None:
            scoring = {"score": check_scoring(estimator, scoring=scoring)}
        else:
            objective = multimetric.rank_metric
        fit_params = getattr(self, "fit_params", None)  # Older saved searches have no fit parameters.
        options = {_CV_FIT_PARAMETER: fit_params} if fit_params else {}
        results = cross_validate(
            estimator, self.X, self.y, cv=self.kf, scoring=scoring, n_jobs=self.n_jobs,
            error_score=error_score, **options,
        )
        if callable(scoring):
            # The callable reserves the empty metric name for the per-fold metric count.
            metric_counts = results.pop("test_")
            if not np.all(metric_counts == sum(key.startswith("test_") for key in results)):
                raise ValueError("The scoring callable must return the same metric names in every fold.")
        if candidate is not None:
            self._evaluations.append(_Evaluation(*candidate, results))
        return np.mean(results[f"test_{objective}"], dtype=np.float64)

    def obj_func(self, x):
        """
        Objective function to evaluate a hyperparameter configuration.

        Args:
            x: The encoded hyperparameter configuration.

        Returns:
            float: The evaluation score for the given configuration.
        """
        # Mealpy's executors do not propagate scikit-learn's thread-local settings.
        config = getattr(self, "_sklearn_config", None) or {}
        with config_context(**config):
            params = self.decode_solution(x)
            estimator = self._make_estimator(params)
            if getattr(self, "_evaluations", None) is None:
                return self.get_obj_score_(estimator)
            return self.get_obj_score_(estimator, candidate=(np.asarray(x).copy(), params))
