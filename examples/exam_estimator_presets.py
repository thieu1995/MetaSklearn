from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metasklearn import MetaSearchCV


def main():
    options = dict(cv=3, seed=42, verbose=False, optim_params={"epoch": 2, "pop_size": 10})

    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    classifier = MetaSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1_000)),
        scoring="roc_auc",
        **options,
    ).fit(X_train, y_train)
    print("Logistic regression parameters:", classifier.best_params)
    positive_class = list(classifier.classes_).index(1)
    probabilities = classifier.predict_proba(X_test)[:, positive_class]
    print("Test ROC AUC:", roc_auc_score(y_test, probabilities))
    print("Log-probabilities for the first test row:", classifier.predict_log_proba(X_test[:1])[0])

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    regressor = MetaSearchCV(HistGradientBoostingRegressor(), scoring="RMSE", **options).fit(X_train, y_train)
    print("Histogram gradient boosting parameters:", regressor.best_params)
    print("Test regression metrics:", regressor.scores(X_test, y_test))


if __name__ == "__main__":
    main()
