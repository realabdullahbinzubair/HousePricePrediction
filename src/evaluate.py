from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print(f"Model: {model.__class__.__name__}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R² Score: {r2:.4f}")
    print('-' * 30)

    return rmse, r2

def plot_predictions(model, X_test, y_test, model_name="Model"):
    predictions = model.predict(X_test)

    plt.figure(figsize=(8,6))
    plt.scatter(y_test, predictions, alpha=0.4, color='royalblue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title(f"{model_name} — Actual vs Predicted Prices")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'outputs/{model_name}_predictions.png')
    plt.show()
