import numpy as np


class MyOwnLogisticRegression:
    def __init__(self, learning_rate=0.001, n_iters=10000):
        self.lr = learning_rate
        self.n_iters = n_iters

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            scores = X @ self.weights + self.bias
            probabilities = self._sigmoid(scores)
            error = probabilities - y

            weight_gradient = (X.T @ error) / n_samples
            bias_gradient = np.mean(error)

            self.weights -= self.lr * weight_gradient
            self.bias -= self.lr * bias_gradient

    def predict(self, X):
        scores = X @ self.weights + self.bias
        probabilities = self._sigmoid(scores)
        return (probabilities >= 0.5).astype(int)

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-z))