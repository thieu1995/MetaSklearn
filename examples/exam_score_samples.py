import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KernelDensity

from metasklearn import FloatVar, MetaSearchCV


def main():
    rng = np.random.default_rng(42)
    X = np.concatenate([rng.normal(-2, 0.6, (80, 1)), rng.normal(2, 0.6, (80, 1))])
    X_train, X_test = train_test_split(X, test_size=0.25, random_state=42)
    search = MetaSearchCV(
        KernelDensity(), FloatVar(0.05, 1.5, name="bandwidth"),
        cv=3, seed=42, verbose=False, optim_params={"epoch": 2, "pop_size": 10},
    ).fit(X_train)

    log_densities = search.score_samples(X_test)
    print("Selected bandwidth:", search.best_params["bandwidth"])
    print("First five holdout log densities:", log_densities[:5])
    print("Total holdout log-likelihood:", search.score(X_test))


if __name__ == "__main__":
    main()
