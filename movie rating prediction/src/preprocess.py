import pandas as pd
import numpy as np

def load_and_preprocess(path):
    df = pd.read_csv(path, encoding='latin1')

    df = df.rename(columns={
        "Name":"title","Year":"year","Duration":"duration","Genre":"genre",
        "Rating":"rating","Votes":"votes","Director":"director",
        "Actor 1":"actor1","Actor 2":"actor2","Actor 3":"actor3"
    })

    df = df.dropna(subset=['rating']).copy()

    for col in ['genre','director','actor1','actor2','actor3']:
        df[col] = df[col].fillna('Unknown').astype(str)

    df['year'] = pd.to_numeric(df['year'], errors='coerce')
    df['year'] = df['year'].fillna(2000).astype(int)

    df['votes'] = pd.to_numeric(df['votes'], errors='coerce')
    df['votes'] = df['votes'].fillna(0)

    df['actors'] = df['actor1'] + ", " + df['actor2'] + ", " + df['actor3']

    X = df[['year','genre','director','actors','votes']]
    y = df['rating'].astype(float)

    return X, y, df
