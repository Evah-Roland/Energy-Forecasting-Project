import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from typing import Tuple, Dict
import pickle
import os

def encode(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    encoders_path: str = "artifacts/encoders.pkl"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Encode categorical columns:
    - Columns with >3 categories -> OneHotEncoder
    - Columns with ≤3 categories -> LabelEncoder
    Save fitted encoders to a pickle file.
    """
    X_train_copy = X_train.copy()
    X_test_copy = X_test.copy()

    
    cat_cols = X_train_copy.select_dtypes(exclude=[np.number]).columns.tolist()

    encoders: Dict[str, object] = {}  

    for col in cat_cols:
        unique_vals = X_train_copy[col].nunique()

        
        if unique_vals > 3:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
            train_encoded = ohe.fit_transform(X_train_copy[[col]])
            test_encoded = ohe.transform(X_test_copy[[col]])

            encoded_cols = [f"{col}_{cat}" for cat in ohe.categories_[0]]
            train_ohe_df = pd.DataFrame(train_encoded, columns=encoded_cols, index=X_train_copy.index)
            test_ohe_df = pd.DataFrame(test_encoded, columns=encoded_cols, index=X_test_copy.index)

            X_train_copy = X_train_copy.drop(columns=[col]).join(train_ohe_df)
            X_test_copy = X_test_copy.drop(columns=[col]).join(test_ohe_df)

            encoders[col] = ohe

        else:
            le = LabelEncoder()
            X_train_copy[col] = le.fit_transform(X_train_copy[col])
            mapping = {cls: idx for idx, cls in enumerate(le.classes_)}
            X_test_copy[col] = X_test_copy[col].map(mapping).fillna(-1).astype(int)

            encoders[col] = le

    # Save encoders to pickle file
    with open(encoders_path, "wb") as f:
        pickle.dump(encoders, f)

    print(f"Encoders saved to: {os.path.abspath(encoders_path)}")

    return X_train_copy, X_test_copy
