import streamlit as st
import pandas as pd
import pickle

st.title("🎬 Movie Rating Predictor (IMDb India)")
st.write("Enter movie details below to predict its IMDb rating.")

# Load trained model
model = pickle.load(open("models/rf_model.pkl", "rb"))

# Inputs
year = st.number_input("Release Year", min_value=1950, max_value=2030, value=2020)
genre = st.text_input("Genre (e.g., Drama)")
director = st.text_input("Director Name")
actors = st.text_input("Actors (comma separated)")
votes = st.number_input("Number of Votes", min_value=0, value=1000)

if st.button("Predict Rating"):
    sample = pd.DataFrame({
        "year": [year],
        "genre": [genre],
        "director": [director],
        "actors": [actors],
        "votes": [votes]
    })

    prediction = model.predict(sample)[0]
    st.success(f"⭐ Predicted IMDb Rating: {prediction:.2f} / 10")
