# MetaSklearn: A Metaheuristic-Powered Hyperparameter Optimization Framework for Scikit-Learn Models.

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/MetaSklearn)](https://github.com/thieu1995/MetaSklearn/releases)
[![PyPI version](https://badge.fury.io/py/metasklearn.svg)](https://badge.fury.io/py/metasklearn)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/metasklearn.svg)
![PyPI - Downloads](https://img.shields.io/pypi/dm/metasklearn.svg)
[![Downloads](https://pepy.tech/badge/metasklearn)](https://pepy.tech/project/metasklearn)
[![Tests & Publishes to PyPI](https://github.com/thieu1995/MetaSklearn/actions/workflows/publish-package.yml/badge.svg)](https://github.com/thieu1995/MetaSklearn/actions/workflows/publish-package.yml)
[![Documentation Status](https://readthedocs.org/projects/metasklearn/badge/?version=latest)](https://metasklearn.readthedocs.io/en/latest/?badge=latest)
[![Chat](https://img.shields.io/badge/Chat-on%20Telegram-blue)](https://t.me/+fRVCJGuGJg1mNDg1)
[![DOI](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.28978805-blue)](https://doi.org/10.6084/m9.figshare.28978805)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)


---

## 🌟 Overview

**MetaSklearn** is a flexible and extensible Python library that brings metaheuristic optimization to 
hyperparameter tuning of `scikit-learn` models. It provides a seamless interface to optimize hyperparameters 
using nature-inspired algorithms from the [Mealpy](https://github.com/thieu1995/mealpy) library.
It is designed to be user-friendly and efficient, making it easy to integrate into your machine learning workflow.


## 🚀 Features

- ✅ Hyperparameter optimization by **metaheuristic algorithms** with [`mealpy`](https://github.com/thieu1995/mealpy).
- ✅ Compatible with any **scikit-learn** model (SVM, RandomForest, XGBoost, etc.)
- ✅ Supports **classification** and **regression** tasks
- ✅ Custom and scikit-learn scoring support
- ✅ Integration with [`PerMetrics`](https://github.com/thieu1995/permetrics) for rich evaluation metrics
- ✅ Scikit-learn compatible API: `.fit()`, `.predict()`, `.score()`


## 📦 Installation

The 1.0 development version supports Python 3.8 and later, with Mealpy 3.1.0 and PerMetrics 2.2.0 or later.

Install the latest version using pip:

```bash
pip install metasklearn
```

After that, check the version to ensure successful installation:

```sh
$ python
>>> import metasklearn
>>> metasklearn.__version__
```

## 🧠 How It Works

`MetaSklearn` defines a custom `MetaSearchCV` class that wraps your model and performs hyperparameter tuning using 
any optimizer supported by Mealpy. The framework evaluates model performance using either 
scikit-learn’s metrics or additional ones from `PerMetrics` library.

Set `seed` to reproduce a search with the same data, library versions, optimizer mode,
and search settings. It controls Mealpy, shuffled cross-validation folds, and unset
`random_state` parameters on the estimator and nested pipeline steps. Explicit and
searched `random_state` values take precedence. Seed preprocessing outside the search
separately. For repeatable stopping, use an iteration or evaluation limit.

Each fit uses a fresh solver run and stores the fitted optimizer in
`optimizer_`. Use `mode="thread"` or `mode="process"` with `n_workers` to
evaluate candidates concurrently on compatible optimizers. Mealpy falls back
to `single` for optimizers that disable parallel evaluation. Inspect
`optimizer_.mode` after fitting. `n_jobs` controls folds within each candidate.
[Parallel search example](examples/exam_parallel_search.py)

The [search guide](docs/source/pages/quick_start.rst#searcher-class) covers custom
scorers, grouped and chronological cross-validation, sample weights, and
probability, decision-score, and feature-transformation methods.
After fitting, use `pd.DataFrame(searcher.cv_results_)` to inspect each
evaluation's fold scores, timings, and rank. [Results example](examples/exam_cv_results.py)

To score a search with multiple metrics, pass `scoring={"rmse": "RMSE", "r2": "r2"}`
and `refit="rmse"`. Results include `split0_test_rmse`, `rank_test_rmse`, and
the corresponding columns for `r2`. Set `rank_metric` separately to steer the
optimizer by one metric and refit by another. [Multi-metric example](examples/exam_multimetric_scoring.py)

## 🚀 Quick Start

### Built-in hyperparameter presets

Omit `param_bounds` to use a preset for one of the estimators below. MetaSearchCV
infers the task from the estimator and uses the final model's preset for a
scikit-learn pipeline, including its step name in the tuned parameters.

| Classification | Regression |
| --- | --- |
| `LogisticRegression`, `RidgeClassifier`, `LinearSVC`, `SGDClassifier` | `Ridge`, `Lasso`, `ElasticNet`, `SGDRegressor`, `HuberRegressor`, `LinearSVR` |
| `GaussianNB`, `MultinomialNB` | `KernelRidge`, `PoissonRegressor` |
| `ExtraTreesClassifier`, `HistGradientBoostingClassifier` | `ExtraTreesRegressor`, `HistGradientBoostingRegressor` |

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metasklearn import MetaSearchCV

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1_000))
searcher = MetaSearchCV(model, scoring="accuracy", seed=42, optim_params={"epoch": 5, "pop_size": 10})
searcher.fit(X_train, y_train)
```

Call `get_param_bounds(model)` to inspect or customize a preset. Pass explicit
`param_bounds` to tune other estimators or define your own ranges, as shown
in the SVM examples below. Use nonnegative features with `MultinomialNB`
and nonnegative targets with a positive sum for `PoissonRegressor`.
[Complete classification and regression example](examples/exam_estimator_presets.py)

#### 📘 Example with SVM model for regression task


```python
from sklearn.svm import SVR
from sklearn.datasets import load_diabetes
from metasklearn import MetaSearchCV, FloatVar, StringVar, Data

## Load data object
X, y = load_diabetes(return_X_y=True)
data = Data(X, y)

## Split train and test
data.split_train_test(test_size=0.2, random_state=42, inplace=True)
print(data.X_train.shape, data.X_test.shape)

## Scaling dataset
data.X_train, scaler_X = data.scale(data.X_train, scaling_methods=("standard", "minmax"))
data.X_test = scaler_X.transform(data.X_test)

data.y_train, scaler_y = data.scale(data.y_train, scaling_methods=("standard", "minmax"))
data.y_train = data.y_train.ravel()
data.y_test = scaler_y.transform(data.y_test.reshape(-1, 1)).ravel()

# Define param bounds for SVC

# param_bounds = {          ==> This is for GridSearchCV, show you how to convert to our MetaSearchCV
#     "C": [0.1, 100],
#     "gamma": [1e-4, 1],
#     "kernel": ["linear", "rbf", "poly"]
# }

param_bounds = [
    FloatVar(lb=0.1, ub=100., name="C"),
    FloatVar(lb=1e-4, ub=1., name="gamma"),
    StringVar(valid_sets=("linear", "rbf", "poly"), name="kernel")
]

# Initialize and fit MetaSearchCV
searcher = MetaSearchCV(
    estimator=SVR(),
    param_bounds=param_bounds,
    task_type="regression",
    optim="BaseGA",
    optim_params={"epoch": 20, "pop_size": 30, "name": "GA"},
    cv=3,
    scoring="MSE",  # or any custom scoring like "F1_macro"
    seed=42,
    n_jobs=2,
    verbose=True,
    mode='single', n_workers=None, termination=None
)

searcher.fit(data.X_train, data.y_train)
print("Best parameters (Classification):", searcher.best_params)
print("Best model: ", searcher.best_estimator)
print("Best score during searching: ", searcher.best_score)

# Make prediction after re-fit
y_pred = searcher.predict(data.X_test)
print("Test Accuracy:", searcher.score(data.X_test, data.y_test))
print("Test Score: ", searcher.scores(data.X_test, data.y_test, list_metrics=("RMSE", "R", "KGE", "NNSE")))
```

#### 📘 Example with SVM model for classification task

```python
from sklearn.svm import SVC
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from metasklearn import MetaSearchCV, FloatVar, StringVar

# Load dataset
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define param bounds for SVC

# param_bounds = {          ==> This is for GridSearchCV, show you how to convert to our MetaSearchCV
#     "C": [0.1, 100],
#     "gamma": [1e-4, 1],
#     "kernel": ["linear", "rbf", "poly"]
# }

param_bounds = [
    FloatVar(lb=0.1, ub=100., name="C"),
    FloatVar(lb=1e-4, ub=1., name="gamma"),
    StringVar(valid_sets=("linear", "rbf", "poly"), name="kernel")
]

# Initialize and fit MetaSearchCV
searcher = MetaSearchCV(
    estimator=SVC(),
    param_bounds=param_bounds,
    task_type="classification",
    optim="BaseGA",
    optim_params={"epoch": 20, "pop_size": 30, "name": "GA"},
    cv=3,
    scoring="AS",  # or any custom scoring like "F1_macro"
    seed=42,
    n_jobs=2,
    verbose=True,
    mode='single', n_workers=None, termination=None
)

searcher.fit(X_train, y_train)
print("Best parameters (Classification):", searcher.best_params)
print("Best model: ", searcher.best_estimator)
print("Best score during searching: ", searcher.best_score)

# Make prediction after re-fit
y_pred = searcher.predict(X_test)
print("Test Accuracy:", searcher.score(X_test, y_test))
print("Test Score: ", searcher.scores(X_test, y_test, list_metrics=("AS", "RS", "PS", "F1S")))
```

As can be seen, you do it like any other model from Scikit-Learn library such as Random Forest, Decision Tree, XGBoost,...

## 📋 Parameters - Variable Types in MetaSearchCV. How to choose them?

This section explains how to use different types of variables from the `MetaSearchCV` library when defining hyperparameter 
search spaces. Each variable type is suitable for different kinds of optimization parameters.

#### 1. `IntegerVar` – Integer Variable
```python
from metasklearn import IntegerVar

var = IntegerVar(lb=1, ub=100, name="n_estimators")
```
Used for discrete numerical parameters like number of neighbors in KNN, number of estimators in ensembles, etc.

#### 2. `FloatVar` – Float/Continuous Variable
```python
from metasklearn import FloatVar

var = FloatVar(lb=0.001, ub=1.0, name="learning_rate")
```
Used for continuous numerical parameters such as `learning_rate`, `C`, `gamma`, etc.

#### 3. `StringVar` – Categorical/String Variable
```python
from metasklearn import StringVar

var = StringVar(valid_sets=("linear", "poly", "rbf"), name="kernel")
```
Used for string parameters with a limited number of choices, e.g., `kernel` in SVM. Value None can be set also.

#### 4. `BinaryVar` – Binary Variable (0 or 1)
```python
from metasklearn import BinaryVar

var = BinaryVar(n_vars=1, name="feature_selected")
```
Used in binary feature selection problems or any 0/1-based decision.

#### 5. `BoolVar` – Boolean Variable (True or False)
```python
from metasklearn import BoolVar

var = BoolVar(n_vars=1, name="use_bias")
```
Used for Boolean-type arguments such as `fit_intercept`, `use_bias`, etc.

#### 6. `CategoricalVar` - A set of mixed discrete variables such as int, float, string, None
```python
from metasklearn import CategoricalVar

var = CategoricalVar(valid_sets=((3., None, "alpha"), (5, 12, 32), ("auto", "exp", "sin")), name="categorical")
```

This type of variable is useful when a hyperparameter can take on a predefined set of mixed values, 
such as: Mixed types of parameters in optimization tasks (int, string, bool, float,...).

#### 7. `SequenceVar` - Variables as tuple, list, or set
```python
from metasklearn import SequenceVar

var = SequenceVar(valid_sets=((10, ), (20, 15), (30, 10, 5)), return_type=list, name="hidden_layer_sizes")
```

This type of variable is useful for defining hyperparameters that represent sequences, such as the sizes of hidden layers in a neural network.

#### 8. `PermutationVar` – Permutation Variable
```python
from metasklearn import PermutationVar

var = PermutationVar(valid_set=(1, 2, 5, 10), name="job_order")
```
Used for optimization problems involving permutations, like scheduling or routing.

#### 9. `TransferBinaryVar` – Transfer Binary Variable
```python
from metasklearn import TransferBinaryVar

var = TransferBinaryVar(n_vars=1, tf_func="vstf_01", lb=-8., ub=8., all_zeros=True, name="transfer_binary")
```
Used in binary search spaces that support transformation-based metaheuristics.

#### 10. `TransferBoolVar` – Transfer Boolean Variable
```python
from metasklearn import TransferBoolVar

var = TransferBoolVar(n_vars=1, tf_func="vstf_01", lb=-8., ub=8., name="transfer_bool")
```
Used in Boolean search spaces with transferable logic between states.

#### 🔧 Example: Define a Mixed Search Space

```python
from metasklearn import (IntegerVar, FloatVar, StringVar, BinaryVar, BoolVar, 
        PermutationVar, CategoricalVar, SequenceVar, TransferBinaryVar, TransferBoolVar)

param_bounds = [
    IntegerVar(lb=1, ub=20, name="n_neighbors"),
    FloatVar(lb=0.001, ub=1.0, name="alpha"),
    StringVar(valid_sets=["uniform", "distance"], name="weights"),
    BinaryVar(name="use_feature"),
    BoolVar(name="fit_bias"),
    PermutationVar(valid_set=(1, 2, 5, 10), name="job_order"),
    CategoricalVar(valid_sets=[0.1, "relu", False, None, 3], name="activation_choice"),
    SequenceVar(valid_sets=((10,), (20, 10), (30, 50, 5)), name="mixed_choice"),
    TransferBinaryVar(name="bin_transfer"),
    TransferBoolVar(name="bool_transfer")
]
```
Use this format when designing hyperparameter spaces for advanced models in `MetaSearchCV`.


## ⚙ Supported Optimizers

`MetaSklearn` integrates all metaheuristic algorithms from Mealpy, including:

+ AOA (Arithmetic Optimization Algorithm)
+ GWO (Grey Wolf Optimizer)
+ PSO (Particle Swarm Optimization)
+ DE (Differential Evolution)
+ WOA, SSA, MVO, and many more...

You can pass any optimizer name or an instantiated optimizer object to MetaSearchCV. For more details, please refer to the [link](https://mealpy.readthedocs.io/en/latest/pages/support.html#classification-table)


## 📊 Custom Metrics
You can use custom scoring functions from:

+ sklearn.metrics.get_scorer_names()

+ permetrics.RegressionMetric and ClassificationMetric

For details on `PerMetrics` library, please refer to the [link](https://permetrics.readthedocs.io/en/latest/pages/support.html#all-performance-metrics)


## 📚 Documentation

Documentation is available at: 👉 https://metasklearn.readthedocs.io

You can build the documentation locally:

```shell
cd docs
make html
```

## 🧪 Testing
You can run unit tests using:

```shell
pytest tests/
```

## 🤝 Contributing
We welcome contributions to `MetaSklearn`! If you have suggestions, improvements, or bug fixes, feel free to fork 
the repository, create a pull request, or open an issue.


## 📄 License
This project is licensed under the GPLv3 License. See the LICENSE file for more details.


## Citation Request
Please include these citations if you plan to use this library:

```bibtex
@software{thieu20250510MetaSklearn,
  author       = {Nguyen Van Thieu},
  title        = {MetaSklearn: A Metaheuristic-Powered Hyperparameter Optimization Framework for Scikit-Learn Models},
  month        = June,
  year         = 2025,
  doi         = {10.6084/m9.figshare.28978805},
  url          = {https://github.com/thieu1995/MetaSklearn}
}
```

## Official Links 

* Official source code repo: https://github.com/thieu1995/MetaSklearn
* Official document: https://metasklearn.readthedocs.io/
* Download releases: https://pypi.org/project/metasklearn/
* Issue tracker: https://github.com/thieu1995/MetaSklearn/issues
* Notable changes log: https://github.com/thieu1995/MetaSklearn/blob/master/ChangeLog.md
* Official chat group: https://t.me/+fRVCJGuGJg1mNDg1

---

Developed by: [Thieu](mailto:nguyenthieu2102@gmail.com?Subject=MetaSklearn_QUESTIONS) @ 2025
