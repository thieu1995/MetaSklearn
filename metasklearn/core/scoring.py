"""Resolve the scorers and selection metric for a multi-metric search."""

from collections.abc import Mapping
from functools import partial
from typing import Callable, NamedTuple, Union

from sklearn.metrics import get_scorer, get_scorer_names

from metasklearn.utils.evaluation import _make_permetrics_scorer


_METRIC_COLLECTIONS = (Mapping, list, tuple, set, frozenset)


class _MultimetricScoring(NamedTuple):
    scorers: Union[dict, Callable]
    directions: dict
    rank_metric: str
    selection_metric: str


def _is_metric_name(name):
    return isinstance(name, str) and bool(name.strip())


def _score_named_metrics(scorer, required, *args, **kwargs):
    scores = scorer(*args, **kwargs)
    if not isinstance(scores, dict) or not scores or not all(map(_is_metric_name, scores)):
        raise ValueError("A multi-metric scoring callable must return a non-empty dict with metric names as keys.")
    missing = required.difference(scores)
    if missing:
        raise ValueError(f"The scoring callable did not return the selected metric(s) {sorted(missing)}.")
    # cross_validate uses the first fold's keys. Keep the metric count so extra
    # keys returned by a later fold cannot be silently dropped.
    return {"": len(scores), **scores}


def _metric_specs(scoring):
    if not scoring:
        raise ValueError("Multi-metric scoring must contain at least one metric.")
    if not all(map(_is_metric_name, scoring)):
        raise ValueError("Metric names must be non-empty strings.")
    if isinstance(scoring, Mapping):
        return scoring
    if len(set(scoring)) != len(scoring):
        raise ValueError("Metric names must be unique.")
    names = sorted(scoring) if isinstance(scoring, (set, frozenset)) else scoring
    return {name: name for name in names}


def _resolve_multimetric_scoring(scoring, refit, rank_metric, metric_class, supported_metrics):
    refit_metric = refit if isinstance(refit, str) else None
    if rank_metric is None:
        rank_metric = refit_metric

    if callable(scoring):
        selection_metric = refit_metric or rank_metric
        scorer = partial(_score_named_metrics, scoring, {rank_metric, selection_metric})
        if hasattr(scoring, "get_metadata_routing"):
            scorer.get_metadata_routing = scoring.get_metadata_routing
        return _MultimetricScoring(scorer, {}, rank_metric, selection_metric)

    specs = _metric_specs(scoring)
    if rank_metric is None:
        if refit:
            raise ValueError("For multi-metric scoring, set refit to a metric name or specify rank_metric.")
        rank_metric = next(iter(specs))
    if refit_metric is not None and refit_metric not in specs:
        raise ValueError(f"refit metric {refit_metric!r} must be one of {list(specs)}.")
    if rank_metric not in specs:
        raise ValueError(f"rank_metric {rank_metric!r} must be one of {list(specs)}.")

    sklearn_metrics = set(get_scorer_names())
    scorers, directions = {}, {}
    for name, spec in specs.items():
        if callable(spec):
            scorers[name], directions[name] = spec, "max"
        elif isinstance(spec, str) and spec in sklearn_metrics:
            scorers[name], directions[name] = get_scorer(spec), "max"
        elif isinstance(spec, str) and spec in supported_metrics:
            scorers[name] = _make_permetrics_scorer(metric_class, spec)
            directions[name] = supported_metrics[spec]
        else:
            raise ValueError(f"Invalid scorer {spec!r} for metric {name!r}. Use a supported metric name or a scorer callable.")
    return _MultimetricScoring(scorers, directions, rank_metric, refit_metric or rank_metric)
