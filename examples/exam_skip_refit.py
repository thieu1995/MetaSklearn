from sklearn.base import clone
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from metasklearn import MetaSearchCV


def main():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    estimator = Ridge()
    search = MetaSearchCV(
        estimator, scoring="MAE", cv=3, seed=42, refit=False, verbose=False,
        optim_params={"epoch": 2, "pop_size": 10},
    ).fit(X_train, y_train)

    print("Selected parameters:", search.best_params_)
    print("Cross-validation MAE:", search.best_score_)

    model = clone(estimator).set_params(**search.best_params_).fit(X_train, y_train)
    print("Holdout MAE after fitting separately:", mean_absolute_error(y_test, model.predict(X_test)))


if __name__ == "__main__":
    main()
