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


def _format_cv_results(evaluations, best, minmax):
    if not evaluations:
        raise ValueError("The optimizer did not evaluate any hyperparameter configurations.")

    solutions, params, details = zip(*evaluations)
    test_scores = np.asarray([result["test_score"] for result in details], dtype=float)
    with np.errstate(invalid="ignore"):
        means = test_scores.mean(axis=1)
        stds = test_scores.std(axis=1)
        fitness = means * best.target.weights[0]

    valid = np.isfinite(fitness)
    if not valid.any():
        raise ValueError("No hyperparameter configuration produced a finite cross-validation score.")

    ranked_scores = fitness[valid] if minmax == "min" else -fitness[valid]
    ranks = np.full(len(params), valid.sum() + 1, dtype=np.int32)
    ranks[valid] = rankdata(ranked_scores, method="min")
    top = np.flatnonzero(ranks == 1)
    # Keep Mealpy's choice among equal scores when it matches a recorded evaluation.
    best_index = next(
        (int(index) for index in top
         if fitness[index] == best.target.fitness and np.array_equal(solutions[index], best.solution)),
        int(top[0]),
    )

    results = {"params": list(params), "mean_test_score": means, "std_test_score": stds, "rank_test_score": ranks}
    for name in params[0]:
        column = np.empty(len(params), dtype=object)
        column[:] = [candidate[name] for candidate in params]
        results[f"param_{name}"] = column
    for split, scores in enumerate(test_scores.T):
        results[f"split{split}_test_score"] = scores
    for key in ("fit_time", "score_time"):
        times = np.asarray([result[key] for result in details])
        results[f"mean_{key}"] = times.mean(axis=1)
        results[f"std_{key}"] = times.std(axis=1)

    return results, best_index, fitness[best_index]
