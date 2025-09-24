import os
import json
import pickle
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from src.split import split_data
from src.scale import scale
from src.encode import encode


def train(
    data_path: str = 'data/preprocessed/clean_data.csv',
    target: str = "Energy_Generated_MWh",
    model_path: str = "artifacts/model.pkl",
    metrics_path: str = "reports/metrics.json"
) -> None:
    """
    Loads data, preprocesses it, trains a RandomForestRegressor, evaluates it,
    saves the trained model, and stores evaluation metrics in JSON format.
    """
    # 1. Load dataset
    df = pd.read_csv(data_path)

    # 2. Split into train/test sets
    X_train, X_test, y_train, y_test = split_data(df, target=target)

    # 3. Encode categorical columns
    X_train_enc, X_test_enc = encode(X_train, X_test)

    # 4. Scale numeric features
    X_train_scaled, X_test_scaled = scale(X_train_enc, X_test_enc)

    # 5. Train the model
    model = RandomForestRegressor(random_state=42)
    model.fit(X_train_scaled, y_train)

    # 6. Evaluate the model
    y_pred = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # 7. Save evaluation metrics to JSON
    metrics = {
        "Mean_Squared_Error": round(mse, 4),
        "Mean_Absolute_Error": round(mae, 4),
        "R2_Score": round(r2, 4)
    }
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"📊 Metrics saved to: {os.path.abspath(metrics_path)}")

    # 8. Save the trained model
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"📁 Model saved to: {os.path.abspath(model_path)}")


def main():
    train()


if __name__ == "__main__":
    main()
