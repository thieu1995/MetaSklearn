# Version 1.0.0

+ Upgrade to Mealpy 3.1.0 and PerMetrics 2.2.0 while retaining Python 3.8 support.
+ Apply the search seed to shuffled folds and unset estimator random states, including nested pipeline steps.
+ Verify seeded, repeatable fits and optimizer reuse across single, swarm, thread, and process modes on representative Mealpy algorithms.
+ Carry the active scikit-learn configuration into optimizer workers so parallel evaluations honor metadata routing and other settings.
+ Add hyperparameter presets for 18 scikit-learn estimators, including presets for the final estimator in a pipeline.
+ Infer classification or regression from the estimator when `task_type` is omitted.
+ Expose `predict_proba` and `classes_` for compatible classifiers and propagate estimator type to scikit-learn.
+ Add `predict_log_proba` for estimators that provide class log-probabilities.
+ Add `decision_function` for models such as LinearSVC that provide margins.
+ Accept custom cross-validation splitters and explicit folds, support grouped fits, and expose `n_splits_`.
+ Accept scalar scorer callables, including scikit-learn scorers created with `make_scorer`.
+ Forward fit parameters such as sample weights to cross-validation and to the final refit.
+ Expose `transform` when the fitted estimator provides feature transformation.
+ Expose `inverse_transform` when the fitted estimator provides an inverse mapping.
+ Use probabilities or binary decision scores for PerMetrics probability and ranking metrics during search and evaluation.
+ Expose `score_samples` and allow fitting and scoring without targets for estimators such as KernelDensity.
+ Add `refit=False` for searches without a final fit and scikit-learn-style `best_params_`, `best_score_` and `best_estimator_` attributes.
+ Report fold scores, timings, and ranks for every evaluated candidate in `cv_results_` and expose the selected row as `best_index_`.
+ Support multi-metric scoring with per-metric fold results and ranks, and allow separate metrics for optimization and refitting.

-----------------------------------------------------------------------------------------------

# Version 0.3.0

+ Update requirements for scikit-learn to `>=1.2.0`
+ Add more parameters to `MetaSearchCV` class in `search` module include `mode`, `n_workers`, and `termination`.
+ Add docstrings for `data_handler`, `validation`, and `scaler` modules.
+ Fix bugs in `DataTransformer` class in `data_handler` module.
+ Use consistent cross-validation folds and honor `n_jobs` for both scoring backends. Classifiers use stratified folds for binary and multiclass targets.
+ Preserve estimator and optimizer configuration during search. The fitted Mealpy optimizer is available as `optimizer_`.
+ Fix Yeo–Johnson scaling, multiclass PerMetrics scores, and CSV export for performance metrics.
+ Require Mealpy 3.0.3 or newer to support explicit worker counts in parallel modes.
+ Update workflows, examples, tests, documents, citations, and README.

-----------------------------------------------------------------------------------------------

# Version 0.2.0

+ Update the latest version of `mealpy==3.0.2`
+ Add `CategoricalVar` and `SequenceVar` in hyper-parameter space.
+ Replace `get_optimizer_by_name` by `get_optimizer_by_class` in `search` module.
+ Update setup, requirements, documents, examples, and README.

-----------------------------------------------------------------------------------------------

# Version 0.1.0

The first official release of `MetaSklearn` includes:

+ Add information (CODE_OF_CONDUCT.md, MANIFEST.in, LICENSE, requirements.txt, CITAION.cff)
+ Add `utils` modules (`validation`, `scaler`, `data_handler`, `evaluation`)
+ Add `HyperparameterProblem` class in `problem` module.
+ Add `MetaSearchCV` class in `search` module.
+ Add publish workflow
+ Add examples, tests folder, and documentation website
