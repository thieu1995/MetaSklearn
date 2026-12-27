import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metasklearn import MetaSearchCV


def main():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    weights = np.where(y_train > np.median(y_train), 2.0, 1.0)
    model = make_pipeline(StandardScaler(), Ridge())
    search = MetaSearchCV(
        model, scoring="RMSE", cv=3, seed=42, verbose=False, optim_params={"epoch": 2, "pop_size": 10},
    ).fit(X_train, y_train, ridge__sample_weight=weights)

    print("Selected parameters:", search.best_params)
    print("Holdout metrics:", search.scores(X_test, y_test))


if __name__ == "__main__":
    main()
