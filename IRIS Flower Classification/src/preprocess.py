import pandas as pd
import numpy as np

def load_and_preprocess(path):
    df = pd.read_csv(path)

    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]

    rename_map = {
        'sepal length': 'sepal_length',
        'sepal length (cm)': 'sepal_length',
        'sepal width': 'sepal_width',
        'sepal width (cm)': 'sepal_width',
        'petal length': 'petal_length',
        'petal length (cm)': 'petal_length',
        'petal width': 'petal_width',
        'petal width (cm)': 'petal_width',
        'class': 'species',
        'variety': 'species'
    }

    df = df.rename(columns=rename_map)

    feature_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

    # Convert numeric columns
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=feature_cols + ['species'])

    return df, feature_cols
