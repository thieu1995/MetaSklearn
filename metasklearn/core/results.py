"""Collect and format cross-validation evaluations."""

import os
import pickle
from pathlib import Path
from threading import get_ident
from typing import NamedTuple

import numpy as np
from scipy.stats import rankdata


class _Evaluation(NamedTuple):
    solution: np.ndarray
    params: dict
    details: dict


class _ProcessEvaluations:
    """Keep evaluations in a private temporary directory shared with workers."""

    def __init__(self, directory):
        self.directory = Path(directory)

    def append(self, evaluation):
        # A separate file for each worker avoids concurrent writes to the same file.
        path = self.directory / f"{os.getpid()}-{get_ident()}.pkl"
        with path.open("ab") as stream:
            pickle.dump(evaluation, stream, protocol=pickle.HIGHEST_PROTOCOL)

    def __iter__(self):
        for path in sorted(self.directory.glob("*.pkl")):
            with path.open("rb") as stream:
                while stream.peek(1):
                    yield pickle.load(stream)


def _test_score_columns(results, details, metric, direction, weight):
    test_scores = np.asarray([result[f"test_{metric}"] for result in details], dtype=float)
    with np.errstate(invalid="ignore"):
        means = test_scores.mean(axis=1)
        results[f"mean_test_{metric}"] = means
        results[f"std_test_{metric}"] = test_scores.std(axis=1)
        fitness = means * weight

    valid = np.isfinite(fitness)
    ranked_scores = fitness[valid] if direction == "min" else -fitness[valid]
    ranks = np.full(len(details), valid.sum() + 1, dtype=np.int32)
    ranks[valid] = rankdata(ranked_scores, method="min")
    results[f"rank_test_{metric}"] = ranks
    for split, scores in enumerate(test_scores.T):
        results[f"split{split}_test_{metric}"] = scores
    return fitness, ranks, valid


def _format_cv_results(evaluations, best, minmax, multimetric=None):
    if not evaluations:
        raise ValueError("The optimizer did not evaluate any hyperparameter configurations.")

    solutions, params, details = zip(*evaluations)
    rank_metric = selection_metric = "score"
    directions = {"score": minmax}
    if multimetric is not None:
        rank_metric, selection_metric = multimetric.rank_metric, multimetric.selection_metric
        directions = multimetric.directions or {
            key[len("test_"):]: "max" for key in details[0] if key.startswith("test_")
        }
        if any(result.keys() != details[0].keys() for result in details):
            raise ValueError("The scoring callable must return the same metric names for every candidate.")

    results = {"params": list(params)}
    for metric, direction in directions.items():
        weight = best.target.weights[0] if metric == rank_metric else 1.0
        fitness, ranks, valid = _test_score_columns(results, details, metric, direction, weight)
        if metric in (rank_metric, selection_metric) and not valid.any():
            raise ValueError(f"No hyperparameter configuration produced a finite cross-validation score for {metric!r}.")
        if metric == selection_metric:
            selected_scores, selected_ranks = fitness, ranks

    top = np.flatnonzero(selected_ranks == 1)
    best_index = int(top[0])
    if selection_metric == rank_metric:
        # Keep Mealpy's choice among equal scores when it matches a recorded evaluation.
        best_index = next(
            (int(index) for index in top
             if selected_scores[index] == best.target.fitness and np.array_equal(solutions[index], best.solution)),
            best_index,
        )

    for name in params[0]:
        column = np.empty(len(params), dtype=object)
        column[:] = [candidate[name] for candidate in params]
        results[f"param_{name}"] = column
    for key in ("fit_time", "score_time"):
        times = np.asarray([result[key] for result in details])
        results[f"mean_{key}"] = times.mean(axis=1)
        results[f"std_{key}"] = times.std(axis=1)

    return results, best_index, selected_scores[best_index]
