# Diabetes Prediction System

## Overview

This project is a machine learning application that predicts whether a patient is likely to have diabetes based on several medical measurements. The model was built using the Pima Indians Diabetes dataset and deployed as an interactive web application with Streamlit.

## Features

- Predicts diabetes using patient medical data
- Interactive web interface built with Streamlit
- Data preprocessing and missing value handling
- Support Vector Machine (SVM) classifier
- Simple and easy-to-use interface

## Dataset

The project uses the Pima Indians Diabetes Dataset.

Input features include:

- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

Target:

- Outcome (0 = No Diabetes, 1 = Diabetes)

## Model

The machine learning workflow includes:

- Data cleaning
- Replacing invalid zero values with median values
- Train-test split
- Support Vector Machine (SVM) model training
- Hyperparameter tuning during experimentation
- Final model selection for deployment

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit

## Project Structure

```
Diabetes-Prediction-System/
│
├── app.py
├── assign8.ipynb
├── diabetes - diabetes.csv
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Diabetes-Prediction-System.git
```

Move into the project directory:

```bash
cd Diabetes-Prediction-System
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Future Improvements

Some possible improvements include:

- Saving the trained model using Joblib
- Displaying prediction confidence
- Comparing multiple machine learning models
- Deploying the application online

## Author

Omar El-Zoghby

Business Information Technology Student