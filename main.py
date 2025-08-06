from src.preprocessing import load_data, preprocess_data
from src.model import train_linear_model, train_random_forest
from src.evaluate import evaluate_model, plot_predictions

# Load and preprocess
df = load_data()
X_train, X_test, y_train, y_test, pipeline = preprocess_data(df)

# Train models
lr_model = train_linear_model(X_train, y_train)
rf_model = train_random_forest(X_train, y_train)

print("Models trained successfully.")

# Load and preprocess
df = load_data()
X_train, X_test, y_train, y_test, pipeline = preprocess_data(df)

# Train models
lr_model = train_linear_model(X_train, y_train)
rf_model = train_random_forest(X_train, y_train)

# Evaluate models
print("Evaluating Linear Regression:")
evaluate_model(lr_model, X_test, y_test)

print("Evaluating Random Forest:")
evaluate_model(rf_model, X_test, y_test)


# Visualize predictions
plot_predictions(lr_model, X_test, y_test, model_name="LinearRegression")
plot_predictions(rf_model, X_test, y_test, model_name="RandomForest")

from src.save_model import save_model

# Save the best model (choose one)
save_model(rf_model, 'outputs/final_model.pkl')
