from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metasklearn import MetaSearchCV


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    search = MetaSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        scoring="BSL", cv=3, seed=42, verbose=False, optim_params={"epoch": 2, "pop_size": 10},
    ).fit(X_train, y_train)

    print("Selected parameters:", search.best_params)
    print("Cross-validation Brier loss:", search.best_score)
    print("Holdout probability and label metrics:", search.scores(X_test, y_test, ("AS", "BSL", "CEL", "ECE", "ROC-AUC")))


if __name__ == "__main__":
    main()
