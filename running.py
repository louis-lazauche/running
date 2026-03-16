import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Running Analytics Dashboard", layout="wide")

st.title("🏃 Running Performance Analytics")

# -------------------------
# Generate dataset
# -------------------------

@st.cache_data
def generate_data():

    np.random.seed(42)

    n = 300

    distance = np.random.uniform(3, 25, n)
    pace = np.random.normal(5.3, 0.5, n)
    heart_rate = np.random.normal(155, 12, n)
    elevation = np.random.uniform(0, 300, n)

    time = distance * pace

    df = pd.DataFrame({
        "distance_km": distance,
        "pace_min_km": pace,
        "heart_rate": heart_rate,
        "elevation_gain": elevation,
        "time_minutes": time
    })

    df["training_load"] = df["distance_km"] * df["heart_rate"]

    df["predicted_10k"] = df["pace_min_km"] * 10 + np.random.normal(0, 1.5, n)

    return df


df = generate_data()

# -------------------------
# Sidebar filters
# -------------------------

st.sidebar.header("Filters")

distance_range = st.sidebar.slider(
    "Distance (km)",
    float(df.distance_km.min()),
    float(df.distance_km.max()),
    (5.0, 20.0)
)

hr_range = st.sidebar.slider(
    "Heart rate",
    int(df.heart_rate.min()),
    int(df.heart_rate.max()),
    (140, 170)
)

filtered = df[
    (df.distance_km >= distance_range[0]) &
    (df.distance_km <= distance_range[1]) &
    (df.heart_rate >= hr_range[0]) &
    (df.heart_rate <= hr_range[1])
]

# -------------------------
# KPIs
# -------------------------

col1, col2, col3 = st.columns(3)

col1.metric("Average distance", f"{filtered.distance_km.mean():.2f} km")
col2.metric("Average pace", f"{filtered.pace_min_km.mean():.2f} min/km")
col3.metric("Average HR", f"{filtered.heart_rate.mean():.0f} bpm")

# -------------------------
# Graph 1 pace vs distance
# -------------------------

fig1 = px.scatter(
    filtered,
    x="distance_km",
    y="pace_min_km",
    color="heart_rate",
    title="Pace vs Distance",
)

st.plotly_chart(fig1, use_container_width=True)

# -------------------------
# Graph 2 training load
# -------------------------

fig2 = px.histogram(
    filtered,
    x="training_load",
    nbins=30,
    title="Training Load Distribution"
)

st.plotly_chart(fig2, use_container_width=True)

# -------------------------
# Graph 3 elevation impact
# -------------------------

fig3 = px.scatter(
    filtered,
    x="elevation_gain",
    y="pace_min_km",
    trendline="ols",
    title="Elevation vs Pace"
)

st.plotly_chart(fig3, use_container_width=True)

# -------------------------
# Machine learning model
# -------------------------

features = filtered[[
    "distance_km",
    "pace_min_km",
    "heart_rate",
    "elevation_gain",
    "training_load"
]]

target = filtered["predicted_10k"]

model = LinearRegression()
model.fit(features, target)

st.header("10K Performance Predictor")

col1, col2, col3 = st.columns(3)

input_distance = col1.number_input("Distance (km)", 5.0, 25.0, 10.0)
input_pace = col2.number_input("Pace (min/km)", 3.0, 8.0, 5.0)
input_hr = col3.number_input("Heart rate", 120, 190, 155)

input_elev = st.slider("Elevation gain", 0, 400, 50)

training_load = input_distance * input_hr

prediction = model.predict([[

    input_distance,
    input_pace,
    input_hr,
    input_elev,
    training_load

]])

st.success(f"Predicted 10K time: {prediction[0]:.2f} minutes")