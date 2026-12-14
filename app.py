import streamlit as st
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(
    page_title="Weather Prediction Using KNN",
    page_icon="🌦️",
    layout="centered"
)

st.title("🌦️ Weather Prediction Using KNN")
st.write("Enter weather details to predict whether it may rain tomorrow.")

@st.cache_resource
def train_weather_model():
    df = pd.read_csv("weather_data.csv")
    df.columns = df.columns.str.strip()

    if "RainTomorrow" not in df.columns:
        raise ValueError("Dataset must contain a 'RainTomorrow' column.")

    df["RainTomorrow"] = (
        df["RainTomorrow"].astype(str).str.strip().str.title()
    )
    df = df[df["RainTomorrow"].isin(["Yes", "No"])].copy()

    X = df.drop(columns=["RainTomorrow", "Date"], errors="ignore")
    y = df["RainTomorrow"].map({"No": 0, "Yes": 1})

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    transformers = []

    if numeric_cols:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_cols))

    if categorical_cols:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(transformers)

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("knn", KNeighborsClassifier(n_neighbors=7))
    ])

    model.fit(X, y)
    return model, X, numeric_cols, categorical_cols

try:
    model, X, numeric_cols, categorical_cols = train_weather_model()
except Exception as error:
    st.error("The model could not be trained.")
    st.error(str(error))
    st.info("Please make sure 'weather_data.csv' is in the same folder on GitHub.")
    st.stop()

st.success("KNN model is ready!")

values = {}
st.subheader("Enter Weather Details")

for col in numeric_cols:
    default_value = float(X[col].median())
    minimum = float(X[col].min())
    maximum = float(X[col].max())

    if minimum == maximum:
        minimum -= 1.0
        maximum += 1.0

    values[col] = st.number_input(
        col,
        min_value=minimum,
        max_value=maximum,
        value=default_value
    )

for col in categorical_cols:
    choices = sorted(X[col].dropna().astype(str).unique().tolist())
    if choices:
        values[col] = st.selectbox(col, choices)
    else:
        values[col] = ""

if st.button("Predict Weather"):
    input_data = pd.DataFrame([values], columns=X.columns)
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    confidence = probabilities[prediction] * 100

    st.subheader("Prediction Result")

    if prediction == 1:
        st.warning(f"🌧️ Rain Tomorrow: YES (Confidence: {confidence:.1f}%)")
    else:
        st.success(f"☀️ Rain Tomorrow: NO (Confidence: {confidence:.1f}%)")

    st.caption(
        "Educational project using the supplied dataset. "
        "This is not an official weather forecast."
    )
