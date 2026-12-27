from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from metasklearn import MetaSearchCV


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    search = MetaSearchCV(
        make_pipeline(StandardScaler(), LinearSVC(dual=False)),
        scoring="roc_auc", cv=3, seed=42, verbose=False,
        optim_params={"epoch": 2, "pop_size": 10},
    ).fit(X_train, y_train)

    margins = search.decision_function(X_test)
    print("First five margins:", margins[:5])
    print("Test ROC AUC:", roc_auc_score(y_test, margins))


if __name__ == "__main__":
    main()
