import numpy as np

from logistic_regression import MyOwnLogisticRegression


def test_logistic_regression_on_synthetic_data():
    rng = np.random.RandomState(42)
    class_0 = 0.5 * rng.randn(100, 2) + [1, 1]
    class_1 = 0.5 * rng.randn(100, 2) + [3, 3]
    X = np.vstack([class_0, class_1])
    y = np.repeat([0, 1], 100)

    model = MyOwnLogisticRegression(learning_rate=0.1, n_iters=2000)
    model.fit(X, y)

    predictions = model.predict(X)
    accuracy = np.mean(predictions == y)
    assert accuracy > 0.95

def test_predict_returns_correct_shape():
    model = MyOwnLogisticRegression()
    model.weights = np.array([1.0, -1.0])
    model.bias = 0.0

    X = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    predictions = model.predict(X)

    assert predictions.shape == (3,)
    np.testing.assert_array_equal(predictions, [0, 1, 1])