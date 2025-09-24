import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple
import os
import json


def load_data(file_path: str = 'data/preprocessed/clean_data.csv') -> pd.DataFrame:
    try:
        if not os.path.exists(file_path):
            print('File Not Found')

        df = pd.read_csv(file_path)

        if not df.empty:
            return df
        else:
            return pd.DataFrame()
        
    except (
        Exception, FileNotFoundError
    ) as e:
        print(f'Error: {e}')



def split_data(
    df: pd.DataFrame,
    target: str = 'Energy_Generated_MWh'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df.drop(columns=[target, "Unnamed: 0","Datetime"])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )


    data = {
        'training_length': len(X_train),
        'testing_length': len(X_test),
        'columns': X_train.columns.tolist()
    }

    with open('reports/split_info.json', 'w') as file:
        json.dump(data, file, indent= 4)

    return X_train, X_test, y_train, y_test

    
def main():
    df = load_data('data/preprocessed/clean_data.csv')
    _,_,_,_, = split_data(df)

if __name__ == '__main__':
    main()