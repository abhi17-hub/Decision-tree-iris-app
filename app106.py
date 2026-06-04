import streamlit as st
import pickle
import numpy as np

# Load model
with open('decision_tree.pkl', 'rb') as file:
    model = pickle.load(file)

st.title("🌸 Iris Flower Prediction App")

st.write("Enter flower measurements below:")

# User Inputs
sepal_length = st.number_input("Sepal Length", min_value=0.0)
sepal_width = st.number_input("Sepal Width", min_value=0.0)
petal_length = st.number_input("Petal Length", min_value=0.0)
petal_width = st.number_input("Petal Width", min_value=0.0)

if st.button("Predict"):

    features = np.array([[sepal_length,
                          sepal_width,
                          petal_length,
                          petal_width]])

    prediction = model.predict(features)

    species = {
        0: "Setosa",
        1: "Versicolor",
        2: "Virginica"
    }

    st.success(
        f"Predicted Flower: {species[prediction[0]]}"
    )