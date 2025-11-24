
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(path):
    df = pd.read_csv(path)

    # Fix dataset label name if needed
    if 'Class' not in df.columns and 'class' in df.columns:
        df = df.rename(columns={'class': 'Class'})

    X = df.drop("Class", axis=1)
    y = df["Class"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler
