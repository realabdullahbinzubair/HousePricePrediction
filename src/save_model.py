import joblib

def save_model(model, filename='outputs/final_model.pkl'):
    joblib.dump(model, filename)
    print(f"Model saved to: {filename}")
