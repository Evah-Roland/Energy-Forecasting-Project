import os
import pickle
from typing import Tuple
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def scale(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler_path: str = "artifacts/scaler.pkl"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Scales numeric columns in the training and testing DataFrames using StandardScaler.
    Saves the fitted scaler to a pickle file for reuse.

    Parameters:
        X_train (pd.DataFrame): Training feature set.
        X_test (pd.DataFrame): Testing feature set.
        scaler_path (str): File path where the scaler will be saved.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: Scaled versions of X_train and X_test.
    """
    # Copy inputs to avoid modifying the originals
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    # Identify numeric columns
    numeric_cols = X_train_scaled.select_dtypes(include=[np.number]).columns.tolist()

    # Fit and apply scaler
    scaler = StandardScaler()
    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train_scaled[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test_scaled[numeric_cols])

    # Ensure output directory exists
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)

    # Save the fitted scaler
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"Scaler saved to: {os.path.abspath(scaler_path)}")

    return X_train_scaled, X_test_scaled
