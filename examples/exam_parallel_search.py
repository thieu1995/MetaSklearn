import numpy as np
from mealpy import DE
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from metasklearn import IntegerVar, MetaSearchCV


def main():
    X, y = load_iris(return_X_y=True)
    optimizer = DE.OriginalDE(epoch=2, pop_size=6)
    search = MetaSearchCV(
        DecisionTreeClassifier(), IntegerVar(lb=1, ub=6, name="max_depth"),
        optim=optimizer, scoring=["accuracy", "f1_macro"], refit="f1_macro",
        cv=3, seed=42, mode="process", n_workers=2, n_jobs=1, verbose=False,
    ).fit(X, y)

    first_results = search.cv_results_
    search.fit(X, y)
    assert search.cv_results_["params"] == first_results["params"]
    for column, scores in first_results.items():
        if column.startswith("split"):
            np.testing.assert_array_equal(search.cv_results_[column], scores)

    assert optimizer.problem is None
    print("Execution mode:", search.optimizer_.mode)
    print("Best parameters:", search.best_params_)
    print("Best mean F1 macro:", search.best_score_)


if __name__ == "__main__":
    main()
