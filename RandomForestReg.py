import streamlit as st
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Title
st.title("🏠 California House Price Prediction (Random Forest Regressor)")

# Load dataset
housing = fetch_california_housing()

X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = housing.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Sidebar hyperparameters
st.sidebar.header("Hyperparameters")

n_estimators = st.sidebar.slider("n_estimators", 10, 300, 100)
max_depth = st.sidebar.slider("max_depth", 1, 30, 10)
min_samples_split = st.sidebar.slider("min_samples_split", 2, 10, 2)
min_samples_leaf = st.sidebar.slider("min_samples_leaf", 1, 10, 1)

# Model
model = RandomForestRegressor(
    n_estimators=n_estimators,
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# R2 Score
r2 = r2_score(y_test, y_pred)

st.subheader("Model Performance")
st.success(f"R² Score: {r2:.2f}")

# Prediction Section
st.subheader("Predict House Price")

input_data = []

for feature in housing.feature_names:

    value = st.slider(
        feature,
        float(X[feature].min()),
        float(X[feature].max()),
        float(X[feature].mean())
    )

    input_data.append(value)

# Prediction button
if st.button("Predict Price"):

    input_df = pd.DataFrame([input_data], columns=housing.feature_names)

    prediction = model.predict(input_df)

    # Convert to real price
    final_price = prediction[0] * 100000

    st.success(f"🏠 Final Predicted House Price: ${final_price:,.0f}")

# Show dataset
if st.checkbox("Show Dataset"):
    st.write(X.head())