import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, TimeSeriesSplit

from metasklearn import MetaSearchCV


def main():
    rng = np.random.default_rng(42)
    options = dict(scoring="RMSE", seed=42, verbose=False, optim_params={"epoch": 2, "pop_size": 10})

    groups = np.repeat(np.arange(12), 6)
    X = rng.normal(size=(len(groups), 3))
    y = X[:, 0] + rng.normal(size=12)[groups]
    grouped = MetaSearchCV(Ridge(), cv=GroupKFold(n_splits=3), **options).fit(X, y, groups=groups)
    print("Grouped CV RMSE:", grouped.best_score, "folds:", grouped.n_splits_)

    time = np.arange(72)
    X = np.column_stack([time, np.sin(time / 4)])
    y = 0.1 * time + np.cos(time / 4) + rng.normal(0, 0.05, size=len(time))
    chronological = MetaSearchCV(Ridge(), cv=TimeSeriesSplit(n_splits=3, gap=2), **options).fit(X, y)
    print("Time-series CV RMSE:", chronological.best_score, "folds:", chronological.n_splits_)


if __name__ == "__main__":
    main()
