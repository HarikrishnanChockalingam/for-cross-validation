import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import os

def load_data(data_path='data/adult.csv'):
    """
    Fetches the Adult Census Income dataset from OpenML or loads from local CSV if exists.
    Returns X (features) and y (target) as dataframes/series.
    """
    if os.path.exists(data_path):
        print(f"Loading data from {data_path}...")
        df = pd.read_csv(data_path)
    else:
        print("Fetching 'adult' dataset from OpenML... This may take a moment.")
        # version 2 is a common standard for this dataset
        data = fetch_openml(name='adult', version=2, as_frame=True, parser='auto')
        df = data.frame
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        print(f"Saving data to {data_path}...")
        df.to_csv(data_path, index=False)
    
    # Simple cleaning: drop rows with extremely rare missing indicators if necessary,
    # but the pipeline will handle NaNs.
    
    # Target column is usually 'class' in this version
    target_col = 'class'
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Encode target to 0/1
    # Check unique values to ensure correct mapping
    # Usually: '<=50K', '>50K' or similar variations. 
    # OpenML version might have different formatting (e.g. with .).
    # We strip and check.
    y = y.astype(str).str.strip().map(lambda x: 1 if '>50K' in x else 0)
    
    print(f"Data loaded. Shape: {X.shape}")
    return X, y

def get_preprocessor(X):
    """
    Creates a sklearn ColumnTransformer for the given dataset X.
    Applies StandardScaler to numerics and OneHotEncoder to categoricals.
    """
    # Identify numeric and categorical columns
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = X.select_dtypes(include=['object', 'category']).columns
    
    print(f"Numeric features: {len(numeric_features)}")
    print(f"Categorical features: {len(categorical_features)}")

    # Create transformers
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Combine into a preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
        
    return preprocessor

if __name__ == "__main__":
    # Test the loader
    X, y = load_data()
    print(X.head())
    print("Target distribution:")
    print(y.value_counts())
