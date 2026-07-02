import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC

# ----------------------------
# Page Configuration
# ----------------------------

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Diabetes Prediction System")
st.write("Predict whether a patient is likely to have diabetes using an SVM model.")

# ----------------------------
# Load Dataset
# ----------------------------

@st.cache_data
def load_data():
    return pd.read_csv("diabetes - diabetes.csv")

df = load_data()

@st.cache_resource
def train_model():

    cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[cols] = df[cols].replace(0, df[cols].median())

    x = df.drop(columns=['Outcome'])
    y = df['Outcome']

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=0
    )

    best_model = SVC(
    kernel="linear",
    C=0.01,
    gamma=0.01
)

    best_model.fit(x_train, y_train)

    return best_model

best_model = train_model()

# ----------------------------
# User Input
# ----------------------------

st.header("Patient Information")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, value=1)
    glucose = st.number_input("Glucose", min_value=0, value=120)
    blood_pressure = st.number_input("Blood Pressure", min_value=0, value=70)
    skin_thickness = st.number_input("Skin Thickness", min_value=0, value=20)

with col2:
    insulin = st.number_input("Insulin", min_value=0, value=79)
    bmi = st.number_input("BMI", min_value=0.0, value=25.0)
    pedigree = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        value=0.47,
        format="%.3f"
    )
    age = st.number_input("Age", min_value=1, value=30)

st.divider()

if st.button("Predict", use_container_width=True):

    patient = pd.DataFrame({
        "Pregnancies": [pregnancies],
        "Glucose": [glucose],
        "BloodPressure": [blood_pressure],
        "SkinThickness": [skin_thickness],
        "Insulin": [insulin],
        "BMI": [bmi],
        "DiabetesPedigreeFunction": [pedigree],
        "Age": [age]
    })

    prediction = best_model.predict(patient)

    if prediction[0] == 1:
        st.error("⚠️ The patient is likely to have Diabetes.")
    else:
        st.success("✅ The patient is unlikely to have Diabetes.")



















