from sklearn.cross_decomposition import PLSRegression
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from metasklearn import IntegerVar, MetaSearchCV


def main():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    search = MetaSearchCV(
        PLSRegression(), IntegerVar(1, 6, name="n_components"),
        scoring="neg_mean_squared_error", cv=3, seed=42, verbose=False,
        optim_params={"epoch": 2, "pop_size": 10},
    ).fit(X_train, y_train)

    components = search.transform(X_test)
    print("Selected number of components:", search.best_params["n_components"])
    print("Projected holdout shape:", components.shape)
    reconstructed = search.inverse_transform(components)
    print("Reconstructed holdout shape:", reconstructed.shape)


if __name__ == "__main__":
    main()
