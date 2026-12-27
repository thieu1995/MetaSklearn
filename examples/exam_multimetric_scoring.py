import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from metasklearn import MetaSearchCV


def main():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    search = MetaSearchCV(
        Ridge(),
        scoring={"rmse": "RMSE", "neg_mae": "neg_mean_absolute_error", "r2": "r2"},
        rank_metric="rmse",
        refit="neg_mae",
        cv=3,
        seed=42,
        verbose=False,
        optim_params={"epoch": 2, "pop_size": 5},
    ).fit(X_train, y_train)

    results = pd.DataFrame(search.cv_results_)
    columns = ["param_alpha", "param_fit_intercept", "mean_test_rmse", "rank_test_rmse",
               "mean_test_neg_mae", "rank_test_neg_mae", "mean_test_r2"]
    top = results.sort_values("rank_test_neg_mae", kind="stable").drop_duplicates(["param_alpha", "param_fit_intercept"])
    print(top[columns].head().to_string(index=False))

    winner = results.loc[search.best_index_]
    print("Selected parameters:", winner["params"])
    print("Selected fold scores:")
    print(winner.filter(like="split").to_string())
    print("Holdout MAE:", -search.score(X_test, y_test))


if __name__ == "__main__":
    main()
