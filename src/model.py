from typing import Dict
import numpy as np

## Check README for theory behind code

class TwoLayerMLP:
    """2-Layer Multi-Layer Perceptron for binary classification using pure NumPy."""

    def __init__(self,input_dim: int,hidden_dim: int,output_dim: int = 1,seed: int = 42,) -> None:
        # The learnable weights and biases for the 2 layers (W1, W2, b1, b2)
        self.params: Dict[str, np.ndarray] = {}
        # Intermediate values for X, Z1, A1, Z2, A2
        self.cache: Dict[str, np.ndarray] = {}
        # Computed gradients dW1, dW2, db1, db2
        self.grads: Dict[str, np.ndarray] = {}

        # Random number generator
        random_num_gen = np.random.default_rng(seed = seed)
        # Makes a normally distributed sample from 2 to 16 dim
        W1 = random_num_gen.standard_normal((input_dim, hidden_dim)) * ((np.sqrt(2.0 / input_dim)))
        # Makes a normally distributed sample from 16 to 1 dim
        W2 = random_num_gen.standard_normal((hidden_dim, output_dim)) * ((np.sqrt(2.0 / hidden_dim)))
        # Biases can start at 0, only the weights need to be randomly created
        b1 = np.zeros(shape=(1,hidden_dim))
        b2 = np.zeros(shape=(1,output_dim))
        self.params = {"W1" : W1, "W2" : W2, "b1" : b1, "b2" : b2}

    @staticmethod
    def _relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0,z)

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return (1/(1 + np.exp(-1 * (np.clip(z, -500.0, 500.0)))))

    def forward(self, X: np.ndarray) -> np.ndarray:
        Z1 = X @ self.params["W1"] + self.params["b1"]
        A1 = self._relu(Z1)
        Z2 = A1 @ self.params["W2"] + self.params["b2"]
        A2 = self._sigmoid(Z2)
        self.cache = {"X" : X,"Z1" : Z1,"A1" : A1,"Z2" : Z2,"A2": A2}
        return A2


    def compute_loss(self, y_true: np.ndarray, y_hat: np.ndarray) -> float:
        y_hat_clipped = np.clip(y_hat, 1e-15, 1.0 - 1e-15)
        return float(-np.mean(y_true * np.log(y_hat_clipped) + (1.0 - y_true) * np.log(1.0 - y_hat_clipped)))

    def backward(self, y_true: np.ndarray) -> None:
        X = self.cache["X"]
        Z1 = self.cache["Z1"]
        A1 = self.cache["A1"]
        A2 = self.cache["A2"]
        W2 = self.params["W2"]
        batch_size = X.shape[0]
        output_gradient = (A2 - y_true) / batch_size
        # Layer 2 gradients
        dW2 = A1.T @ output_gradient
        db2 = np.sum(output_gradient, axis = 0, keepdims=True)
        # Impact on Layer 1
        dA1 = output_gradient @ W2.T
        dZ1 = dA1 * (Z1 > 0)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis = 0, keepdims=True)
        self.grads = {"dW1" : dW1, "db1" : db1, "dW2" : dW2, "db2" : db2}

    def step(self, learning_rate: float) -> None:
        for key in self.params.keys():
            self.params[key] -= learning_rate * self.grads[f"d{key}"]


if __name__ == "__main__":
    model = TwoLayerMLP(input_dim=2, hidden_dim=16)
    X_dummy = np.random.default_rng(0).standard_normal((16,2))
    preds = model.forward(X_dummy)
    assert preds.shape == (16,1)
    assert np.all((preds >= 0.0) & (preds <= 1.0))
    
    y_dummy = np.random.default_rng(1).integers(0, 2, size=(16, 1)).astype(float)
    preds = model.forward(X_dummy)
    model.backward(y_dummy)
    analytical = model.grads["dW1"][0, 0]

    eps = 1e-5
    orig = model.params["W1"][0, 0]
    model.params["W1"][0, 0] = orig + eps
    loss_plus = model.compute_loss(y_dummy, model.forward(X_dummy))
    model.params["W1"][0, 0] = orig - eps
    loss_minus = model.compute_loss(y_dummy, model.forward(X_dummy))
    model.params["W1"][0, 0] = orig

    numerical = (loss_plus - loss_minus) / (2 * eps)
    assert np.isclose(analytical, numerical, atol=1e-6), f"{analytical} != {numerical}"
    model.step(learning_rate=0.01)
    print("Milestone 2 passed! Gradient check diff:", abs(analytical - numerical))