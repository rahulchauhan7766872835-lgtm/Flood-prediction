import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt
import seaborn as sns

# Title
st.title("🌊 Flood Prediction Dashboard")

# Load Dataset
df = pd.read_csv("flood_data.csv")

st.subheader("📊 Dataset Preview")
st.write(df.head())

# ---------------------------
# Data Visualization
# ---------------------------
st.subheader("📈 Data Visualization")

feature = st.selectbox("Select Feature", df.columns[:-1])

fig, ax = plt.subplots()
sns.histplot(df[feature], kde=True, ax=ax)
st.pyplot(fig)

# ---------------------------
# Correlation Heatmap
# ---------------------------
st.subheader("🔥 Correlation Heatmap")

fig, ax = plt.subplots(figsize=(10,6))
sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
st.pyplot(fig)

# ---------------------------
# Model Training
# ---------------------------
X = df.drop("FloodProbability", axis=1)
y = df["FloodProbability"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=200)
model.fit(X_train, y_train)

# ---------------------------
# User Input Section
# ---------------------------
st.subheader("🧠 Predict Flood Probability")

input_data = []

for col in X.columns:
    val = st.slider(col, 0.0, 10.0, 5.0)
    input_data.append(val)

input_data = np.array(input_data).reshape(1, -1)
input_data = scaler.transform(input_data)

# Prediction
if st.button("Predict"):
    prediction = model.predict(input_data)
    st.success(f"🌊 Flood Probability: {prediction[0]:.2f}")

# ---------------------------
# Feature Importance
# ---------------------------
st.subheader("⭐ Feature Importance")

importance = model.feature_importances_

fig, ax = plt.subplots(figsize=(8,6))
sns.barplot(x=importance, y=X.columns, ax=ax)
st.pyplot(fig)