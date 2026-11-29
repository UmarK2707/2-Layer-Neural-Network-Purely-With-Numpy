from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np

from src.model import TwoLayerMLP


def plot_decision_boundary_and_curves(model: TwoLayerMLP,X: np.ndarray,y: np.ndarray,history: Dict[str, List[float]],output_path: str = "outputs/decision_boundary.png",grid_steps: int = 300,) -> None:
    x_min = X[:,0].min() - 0.5
    x_max = X[:,0].max() + 0.5
    y_min = X[:,1].min() - 0.5
    y_max = X[:,1].max() + 0.5
    x_lin = np.linspace(x_min, x_max, grid_steps)
    y_lin = np.linspace(y_min, y_max, grid_steps)
    xx, yy = np.meshgrid(x_lin, y_lin)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    probs = model.forward(grid_points)
    Z = probs.reshape(xx.shape)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.contourf(xx, yy, Z, levels=25, cmap="RdBu", alpha=0.8)
    ax1.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=2)
    ax1.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="RdBu", edgecolors="k", s=25)
    ax2.plot(history["train_loss"], label="Train Loss")
    ax2.plot(history["val_loss"], label="Val Loss")
    ax2.set_title("Binary Cross-Entropy Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)