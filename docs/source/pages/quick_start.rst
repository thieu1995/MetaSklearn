============
Installation
============

* Install the `current PyPI release <https://pypi.org/project/metasklearn/>`_

.. code-block:: bash

    $ pip install metasklearn


* Install directly from source code.

.. code-block:: bash

    $ git clone https://github.com/thieu1995/MetaSklearn.git
    $ cd MetaSklearn
    $ python -m pip install .

* In case, you want to install the development version from Github

.. code-block:: bash

   $ pip install git+https://github.com/thieu1995/MetaSklearn


After installation, you can check the version of installed MetaSklearn::

   $ python
   >>> import metasklearn
   >>> metasklearn.__version__

The development version supports Python 3.8 and later and requires Mealpy 3.1.0
and PerMetrics 2.2.0 or later.

=========
Tutorials
=========

In this section, we will explore the usage of the MetaSklearn model with the assistance of a dataset. While all the
preprocessing steps mentioned below can be replicated using Scikit-Learn, we have implemented some utility functions
to provide users with convenience and faster usage.


Provided classes
----------------

Classes that hold Searcher and Dataset

.. code-block:: python

	from metasklearn import DataTransformer, Data
	from metasklearn import MetaSearchCV


`DataTransformer` class
-----------------------

We provide many scaler classes that you can select and make a combination of transforming your data via
`DataTransformer` class. For example: scale data by `Loge` and then `Sqrt` and then `MinMax`.

.. code-block:: python

	from metasklearn import DataTransformer
	import pandas as pd
	from sklearn.model_selection import train_test_split

	dataset = pd.read_csv('Position_Salaries.csv')
	X = dataset.iloc[:, 1:5].values
	y = dataset.iloc[:, 5].values
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

	dt = DataTransformer(scaling_methods=("loge", "sqrt", "minmax"))
	X_train_scaled = dt.fit_transform(X_train)
	X_test_scaled = dt.transform(X_test)


`Data` class
------------

+ You can load your dataset into Data class
+ You can split dataset to train and test set
+ You can scale dataset without using DataTransformer class
+ You can scale labels using LabelEncoder

.. code-block:: python

	from metasklearn import Data
	import pandas as pd

	dataset = pd.read_csv('Position_Salaries.csv')
	X = dataset.iloc[:, 1:5].values
	y = dataset.iloc[:, 5].values

	data = Data(X, y, name="position_salaries")

	#### Split dataset into train and test set
	data.split_train_test(test_size=0.2, shuffle=True, random_state=100, inplace=True)

	#### Feature Scaling
	data.X_train, scaler_X = data.scale(data.X_train, scaling_methods=("standard", "minmax"))
	data.X_test = scaler_X.transform(data.X_test)

	data.y_train, scaler_y = data.encode_label(data.y_train)  # This is for classification problem only
	data.y_test = scaler_y.transform(data.y_test)


`Searcher` class
----------------

Reproducibility and parallel execution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``seed`` to control Mealpy, shuffled folds generated from an integer
``cv``, and unset ``random_state`` parameters on the estimator and its nested
steps. Explicit and searched ``random_state`` values take precedence. Set a
seed on any stochastic custom splitter and seed preprocessing outside the
search separately. To repeat a search, keep the data, library versions,
optimizer mode, and search settings the same. Use repeatable estimators and
scorers, and choose an iteration or evaluation limit for repeatable stopping.

Each ``fit`` starts a new search and replaces the fitted results. You can pass
the same Mealpy optimizer object to several searches. Each fit copies that
object and stores the fitted copy in ``optimizer_``.

The ``single`` and ``swarm`` modes run candidate evaluations sequentially.
Mealpy applies updates during a ``single`` iteration and batches updates in
``swarm`` mode. For algorithms that support parallel evaluation, use
``mode="thread"`` or ``mode="process"`` and set ``n_workers``. Mealpy falls
back to ``single`` for optimizers that disable parallel evaluation, such as
``OriginalPSO``. Read ``searcher.optimizer_.mode`` to see the mode used.

``n_jobs`` controls cross-validation within each candidate. Start with
``n_jobs=1`` when using optimizer workers to avoid competing worker pools.
Worker evaluations use the scikit-learn configuration active when calling
``fit``, including metadata routing in versions that support it. Process
mode requires picklable inputs. Define custom scorer functions at module
scope and start the search inside an ``if __name__ == "__main__":`` block
when running a script.

Run ``python -m examples.exam_parallel_search`` from a source checkout to
repeat a seeded process-mode search and compare its per-fold results.

Grouped, time-series, and predefined cross-validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass a splitter such as ``GroupKFold(n_splits=3)`` and call
``searcher.fit(X, y, groups=groups)`` to keep records from the same group
together. Pass ``TimeSeriesSplit`` for chronological folds. You can also
provide an iterable of ``(train_indices, test_indices)`` pairs as ``cv``.
Use a splitter or a list of folds when fitting repeatedly or saving the search.

Every candidate uses the same splits. With a custom splitter, configure
shuffling and random state on that splitter. After fitting,
``searcher.n_splits_`` reports the number of folds.

Inspecting cross-validation results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After ``fit``, ``searcher.cv_results_`` contains one row per evaluation,
including repeat visits to the same parameters. Convert it to a DataFrame
to compare candidates and use ``searcher.best_index_`` to locate the
selected evaluation. The report uses scores from the original evaluations
and is also available with ``refit=False``.

.. code-block:: python

    import pandas as pd

    results = pd.DataFrame(searcher.cv_results_)
    top = results.sort_values("rank_test_score", kind="stable").head()
    winner = results.loc[searcher.best_index_]

``params`` contains the dictionaries passed to the estimator, and
``param_<name>`` contains the values of one tuned parameter. Columns such
as ``split0_test_score`` contain scores on each held-out fold.
``mean_test_score`` and ``std_test_score`` summarize the folds.
``mean_fit_time``, ``std_fit_time``, ``mean_score_time``, and
``std_score_time`` report times in seconds.

Rank 1 is best and ties share the same rank. The search maximizes the value
returned by named scikit-learn scorers and custom scorer callables. PerMetrics
losses such as ``RMSE`` keep their original values and are ranked from lowest to
highest. If you supply Mealpy objective weights, ranks follow the weighted
objective while the test score columns show the raw scorer output. Non-finite
scores rank after finite scores. The search needs at least one finite score.

From a source checkout, run ``python -m examples.exam_cv_results`` to see a
ranked table with every fold score for the leading candidates.

Scoring with multiple metrics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass a list or tuple of scorer names, or a dictionary whose keys name the
result columns and whose values are scikit-learn names, PerMetrics names,
or scalar scorer callables. You can also pass a callable that returns a
dictionary with the same metric names on every fold and for every candidate.
All metrics are evaluated on the same fit for each fold.

.. code-block:: python

    import pandas as pd
    from sklearn.linear_model import Ridge

    from metasklearn import MetaSearchCV

    searcher = MetaSearchCV(
        Ridge(),
        scoring={"rmse": "RMSE", "r2": "r2"},
        refit="rmse",
        seed=42,
        optim_params={"epoch": 2, "pop_size": 5},
    ).fit(X_train, y_train)

    results = pd.DataFrame(searcher.cv_results_)
    columns = ["params", "split0_test_rmse", "mean_test_rmse", "rank_test_rmse", "rank_test_r2"]
    print(results.sort_values("rank_test_rmse")[columns])

Each metric has its own ``split<i>_test_<name>``, ``mean_test_<name>``,
``std_test_<name>``, and ``rank_test_<name>`` columns. PerMetrics losses
keep their natural direction. Scikit-learn scorers and callable values are
ranked with larger values first.

``refit="rmse"`` uses RMSE to steer the optimizer and select the final
estimator. Set ``rank_metric`` to steer the optimizer by one metric and
``refit`` to select the best evaluated candidate by another. In that case,
``loss_train`` follows ``rank_metric`` while ``best_index_``,
``best_params_``, ``best_score_``, and the fitted model's ``score(X, y)``
follow the refit metric. Set ``refit=True`` with an explicit
``rank_metric`` to use that metric for both steps.

With ``refit=False``, ``rank_metric`` selects the objective and best row
without a final fit. If you omit it with a named collection, the first metric
is used, in alphabetical order for sets. A dictionary-returning callable
requires a metric name in ``refit`` or ``rank_metric``.

Run ``python -m examples.exam_multimetric_scoring`` from a source checkout
to see separate optimization and refit metrics in action.

Custom scoring functions
~~~~~~~~~~~~~~~~~~~~~~~~

Pass ``scoring`` a callable with signature ``scorer(estimator, X, y)`` that
returns a single number. The search maximizes the returned score. For a
prediction loss, use ``make_scorer(loss, greater_is_better=False)``; in this
case, ``best_score`` is the negative mean cross-validation loss. Define
custom scorer functions at module scope when using process mode or saving a search.

Sample weights and fit parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass estimator fit parameters as keyword arguments to ``searcher.fit``.
For example, use ``searcher.fit(X, y, sample_weight=weights)`` for a model
that accepts sample weights. With default scikit-learn configuration, use
the step prefix for a pipeline, such as ``ridge__sample_weight=weights``.
The array is sliced to each fold's training rows and the full array is
passed when the winning estimator is refit on all rows.

When scikit-learn metadata routing is enabled, configure the fit and score
requests explicitly. For example, with ``Ridge`` and default estimator
scoring, use ``Ridge().set_fit_request(sample_weight=True).set_score_request(sample_weight=False)``
to apply the sample weights during fitting and use an unweighted validation score.

Search without a final refit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``refit=False`` to select hyperparameters using cross-validation and skip
training on the full dataset. After ``fit``, use ``best_params_`` to configure
an estimator for training separately and ``best_score_`` to inspect the
selected cross-validation score. The prediction and transformation methods
require a final fitted model.

With the default ``refit=True``, ``best_estimator_`` returns the fitted
model. The existing ``best_params``, ``best_score`` and ``best_estimator``
attributes are also available. From a source checkout, run
``python -m examples.exam_skip_refit`` to try the manual fit workflow.

Built-in hyperparameter presets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Omit ``param_bounds`` to select a built-in preset. MetaSearchCV infers
classification or regression from the estimator and can use presets for
the final estimator of a scikit-learn pipeline.

.. list-table::
   :header-rows: 1

   * - Classification
     - Regression
   * - ``LogisticRegression``, ``RidgeClassifier``, ``LinearSVC``, ``SGDClassifier``
     - ``Ridge``, ``Lasso``, ``ElasticNet``, ``SGDRegressor``, ``HuberRegressor``, ``LinearSVR``
   * - ``GaussianNB``, ``MultinomialNB``
     - ``KernelRidge``, ``PoissonRegressor``
   * - ``ExtraTreesClassifier``, ``HistGradientBoostingClassifier``
     - ``ExtraTreesRegressor``, ``HistGradientBoostingRegressor``

Use :func:`metasklearn.core.presets.get_param_bounds` to inspect a preset.
Pass explicit bounds to customize a preset or tune another estimator.

In this example, we will use `MetaSearchCV` to search for the best hyper-parameters of the SVM model.

.. code-block:: python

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
        optim="BaseGA",     # Using Genetic Algorithm for hyper-parameter optimization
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


Please check out the examples for more details on how to use the `MetaSearchCV` class.

Predicted class probabilities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After fitting a classifier that supports probabilities, call
``searcher.predict_proba(X_test)``. The output columns follow
``searcher.classes_`` for a single target. You can also pass the fitted
search to scikit-learn scorers that use class probabilities.

Call ``searcher.predict_log_proba(X_test)`` for log-probabilities when the
underlying classifier provides that method, for example when using
``LogisticRegression``.

Decision scores
~~~~~~~~~~~~~~~

For margin-based classifiers such as ``LinearSVC``, use
``searcher.decision_function(X_test)`` to obtain the fitted model's decision
scores. For binary classification, a scorer such as ``roc_auc_score`` can use
these scores directly to evaluate ranking performance.

PerMetrics probability and ranking metrics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use PerMetrics codes such as ``BSL`` (Brier loss), ``CEL`` (cross-entropy),
``KLDL``, ``ECE`` and ``MCE`` with a classifier that implements
``predict_proba``. Ranking metrics such as ``ROC-AUC`` and ``APS`` can
also use ``decision_function`` for a binary classifier. These metrics use
the selected response during cross-validation and holdout evaluation.

For example, set ``scoring="BSL"`` to minimize the mean Brier loss, then
call ``searcher.scores(X_test, y_test, ("AS", "BSL", "ROC-AUC"))`` to
report accuracy, probability loss, and ranking performance together.

Feature transformation
~~~~~~~~~~~~~~~~~~~~~~

For fitted models that also transform features, such as ``PLSRegression``,
call ``searcher.transform(X_test)`` to apply the selected transformation.
For example, tune ``n_components`` to choose the size of the projected
feature space by cross-validation.

When the estimator provides an inverse mapping, call
``searcher.inverse_transform(searcher.transform(X_test))`` to reconstruct
features in the original space. A dimension-reducing transformation
typically produces an approximate reconstruction.

Per-sample scores
~~~~~~~~~~~~~~~~~

Call ``searcher.score_samples(X_test)`` when the fitted estimator provides
one score per row. For example, search over the ``bandwidth`` of
``KernelDensity`` with explicit ``param_bounds``, then call
``searcher.fit(X_train)`` without targets. For that model, ``score_samples``
returns log density per row and ``score(X_test)`` returns the total
log-likelihood. The full example runs with
``python -m examples.exam_score_samples`` from a source checkout.

.. toctree::
   :maxdepth: 4

.. toctree::
   :maxdepth: 4

.. toctree::
   :maxdepth: 4
