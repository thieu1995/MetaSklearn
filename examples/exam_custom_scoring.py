import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import train_test_split

from metasklearn import MetaSearchCV


def asymmetric_absolute_error(y_true, y_pred):
    error = y_true - y_pred
    return np.mean(np.where(error > 0, 3 * error, -error))


def main():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scorer = make_scorer(asymmetric_absolute_error, greater_is_better=False)
    search = MetaSearchCV(
        Ridge(), scoring=scorer, cv=3, seed=42, verbose=False, optim_params={"epoch": 2, "pop_size": 10},
    ).fit(X_train, y_train)

    print("Best parameters:", search.best_params)
    print("Cross-validation cost:", -search.best_score)
    print("Holdout cost:", asymmetric_absolute_error(y_test, search.predict(X_test)))


if __name__ == "__main__":
    main()
