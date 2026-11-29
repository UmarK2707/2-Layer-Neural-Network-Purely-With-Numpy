from typing import Dict, List, Tuple
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from src.model import TwoLayerMLP


def prepare_data(n_samples: int = 1000,noise: float = 0.2,test_size: float = 0.2,seed: int = 42,) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    y = y.reshape(-1,1).astype(np.float64)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    return (X_train, X_test, y_train, y_test)


def compute_accuracy(y_true: np.ndarray, y_hat: np.ndarray) -> float:
    preds = (y_hat >= 0.5).astype(np.float64)
    return float(np.mean(preds == y_true))


def train_model(model: TwoLayerMLP,X_train: np.ndarray,y_train: np.ndarray,X_val: np.ndarray,y_val: np.ndarray,epochs: int = 1000,learning_rate: float = 0.1,log_interval: int = 100,) -> Dict[str, List[float]]:
    history: Dict[str, List[float]] = {
    "train_loss": [],
    "val_loss": [],
    "train_acc": [],
    "val_acc": [],
    }
    for epoch in range(1, epochs + 1):
        y_hat_train = model.forward(X_train)
        train_loss = model.compute_loss(y_train, y_hat_train)
        model.backward(y_train)
        model.step(learning_rate=learning_rate)
        y_hat_val = model.forward(X_val)
        val_loss = model.compute_loss(y_val, y_hat_val)
        train_acc = compute_accuracy(y_train, y_hat_train)
        val_acc = compute_accuracy(y_val, y_hat_val)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
    return history


if __name__ == "__main__":
    X_train, X_val, y_train, y_val = prepare_data()
    model = TwoLayerMLP(input_dim=2, hidden_dim=16)
    history = train_model(model=model, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)