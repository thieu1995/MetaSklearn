import numpy as np
import pytest
from scipy.stats import yeojohnson
from sklearn.base import clone
from sklearn.pipeline import make_pipeline

from metasklearn import Data, DataTransformer


@pytest.mark.parametrize("lmbda", [None, 0, 0.5, 2])
def test_yeo_johnson_round_trip(lmbda):
    X = np.array([[-10.0, -0.5], [0.0, 1.0], [2.0, 10.0]])
    transformer = DataTransformer("yeo-johnson", {"lmbda": lmbda})
    expected = yeojohnson(X.ravel(), lmbda=lmbda)
    if lmbda is None:
        expected, _ = expected

    transformed = transformer.fit_transform(X)

    np.testing.assert_allclose(transformed, expected.reshape(X.shape))
    np.testing.assert_allclose(transformer.inverse_transform(transformed), X)


def test_transformer_clone_and_parameter_update():
    X = np.array([[1.0], [3.0], [7.0]])
    transformer = clone(DataTransformer("standard"))
    transformer.set_params(scaling_methods=("minmax", "sqrt"))

    np.testing.assert_allclose(transformer.fit_transform(X), [[0.0], [np.sqrt(1 / 3)], [1.0]])

    transformer.set_params(list_dict_paras=[{}])
    with pytest.raises(ValueError, match="one parameter dictionary per scaling method"):
        transformer.fit(X)


def test_transformer_works_as_pipeline_final_step():
    X = np.array([[1.0], [3.0], [7.0]])
    pipeline = make_pipeline(DataTransformer("minmax")).fit(X)

    np.testing.assert_allclose(pipeline.transform(X), [[0.0], [1 / 3], [1.0]])


def test_scale_preserves_single_row_and_split_without_inplace():
    X = np.array([[1.0, 2.0, 3.0]])
    scaled, _ = Data.scale(X)
    assert scaled.shape == X.shape
    np.testing.assert_array_equal(scaled, np.zeros_like(X))

    data = Data(np.arange(12).reshape(6, 2), np.arange(6))
    X_train, X_test, y_train, y_test = data.split_train_test(test_size=2, shuffle=False, inplace=False)
    np.testing.assert_array_equal(X_train, data.X[:4])
    np.testing.assert_array_equal(X_test, data.X[4:])
    np.testing.assert_array_equal(y_train, data.y[:4])
    np.testing.assert_array_equal(y_test, data.y[4:])
    assert all(value is None for value in (data.X_train, data.X_test, data.y_train, data.y_test))
