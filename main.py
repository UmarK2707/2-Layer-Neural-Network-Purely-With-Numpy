from src.model import TwoLayerMLP
from src.visualize import plot_decision_boundary_and_curves
from src.train import prepare_data, train_model
    
def main() -> None: 
        X_train, X_val, y_train, y_val = prepare_data()
        model = TwoLayerMLP(input_dim=2, hidden_dim=16)
        history = train_model(model=model, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
        print(history["val_acc"][-1])
        plot_decision_boundary_and_curves(model = model, X = X_val, y = y_val, history=history)

if __name__ == "__main__":
    main()