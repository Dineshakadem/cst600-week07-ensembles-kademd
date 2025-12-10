# src/data_load.py
from sklearn.datasets import load_breast_cancer
import pandas as pd

def load_data():
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = data.target
    feature_names = data.feature_names.tolist()  # return feature names
    
    df = pd.concat([X, y], axis=1)
    print("Data shape:", df.shape)
    print("Target distribution:\n", df['target'].value_counts())
    return X, y, feature_names  # return 3 values
