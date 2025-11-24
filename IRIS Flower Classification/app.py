import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Iris Flower Classifier", layout="centered")

# Load model safely
with open("models/iris_model.pkl", "rb") as f:
    data = pickle.load(f)

model = data.get("model")

# Load encoder safely
encoder = (
    data.get("label_encoder")
    or data.get("encoder")
    or data.get("le")
)

# If no encoder was saved, recreate manually
if encoder is None:
    from sklearn.preprocessing import LabelEncoder
    encoder = LabelEncoder()
    encoder.fit(["Iris-setosa", "Iris-versicolor", "Iris-virginica"])

st.title("🌼 Iris Flower Classification")
st.write("Enter flower measurements to predict the species.")

sepal_length = st.number_input("Sepal Length (cm)", 0.0, 10.0, 5.1)
sepal_width = st.number_input("Sepal Width (cm)", 0.0, 10.0, 3.5)
petal_length = st.number_input("Petal Length (cm)", 0.0, 10.0, 1.4)
petal_width = st.number_input("Petal Width (cm)", 0.0, 10.0, 0.2)

if st.button("Predict"):
    sample = pd.DataFrame({
        "sepal_length": [sepal_length],
        "sepal_width": [sepal_width],
        "petal_length": [petal_length],
        "petal_width": [petal_width],
    })

    pred = model.predict(sample)
    species = encoder.inverse_transform(pred)[0]

    st.success(f"🌸 Predicted Species: **{species.upper()}**")
