import streamlit as st
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Page Title
st.title("Wine Classification using Random Forest")

# Load Dataset
wine = load_wine()

# Create DataFrame
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target

# Sidebar
st.sidebar.header("Hyperparameters")

# Hyperparameters
n_estimators = st.sidebar.slider(
    "Number of Trees (n_estimators)",
    10, 300, 100
)

max_depth = st.sidebar.slider(
    "Maximum Depth",
    1, 20, 5
)

min_samples_split = st.sidebar.slider(
    "Minimum Samples Split",
    2, 10, 2
)

min_samples_leaf = st.sidebar.slider(
    "Minimum Samples Leaf",
    1, 10, 1
)

criterion = st.sidebar.selectbox(
    "Criterion",
    ("gini", "entropy")
)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = RandomForestClassifier(
    n_estimators=n_estimators,
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    criterion=criterion,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

# Show Accuracy
st.subheader("Model Accuracy")
st.write(f"Accuracy Score: {accuracy:.2f}")

# Show Dataset
if st.checkbox("Show Dataset"):
    st.subheader("Wine Dataset")
    st.write(X.head())

# Feature Importance
importance_df = pd.DataFrame({
    "Feature": wine.feature_names,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

st.subheader("Feature Importance")
st.write(importance_df)

# User Input Section
st.subheader("Predict Wine Class")

input_data = []

# Sliders for all features
for feature in wine.feature_names:

    min_value = float(X[feature].min())
    max_value = float(X[feature].max())
    mean_value = float(X[feature].mean())

    value = st.slider(
        f"Select {feature}",
        min_value=min_value,
        max_value=max_value,
        value=mean_value
    )

    input_data.append(value)

# Predict Button
if st.button("Predict"):

    prediction = model.predict([input_data])

    predicted_class = wine.target_names[prediction[0]]

    st.success(f"Predicted Wine Class: {predicted_class}")