# src/preprocess.py
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def create_pipeline():
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean'))
        # For tree-based models, scaling is not required
    ])
    return pipeline
