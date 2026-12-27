import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge

from metasklearn import MetaSearchCV


def main():
    X, y = load_diabetes(return_X_y=True)
    search = MetaSearchCV(
        Ridge(), scoring="RMSE", cv=3, seed=42, refit=False, verbose=False,
        optim_params={"epoch": 2, "pop_size": 5},
    ).fit(X, y)

    results = pd.DataFrame(search.cv_results_)
    split_columns = [f"split{i}_test_score" for i in range(search.n_splits_)]
    columns = ["param_alpha", "param_fit_intercept", *split_columns, "mean_test_score", "std_test_score", "rank_test_score"]
    # Show the best visit to each configuration while keeping all visits in cv_results_.
    top = results.sort_values("rank_test_score", kind="stable").drop_duplicates(["param_alpha", "param_fit_intercept"]).head()
    print(top[columns].to_string(index=False))
    print("Selected evaluation:", search.best_index_)
    print("Selected parameters:", results.loc[search.best_index_, "params"])


if __name__ == "__main__":
    main()
