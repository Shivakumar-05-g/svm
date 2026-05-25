import streamlit as st
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="SVM Wine Classification Dashboard",
    page_icon="🍷",
    layout="wide"
)

# ---------------- LOAD CSS ---------------- #

def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

# ---------------- TITLE ---------------- #

st.markdown("""
<div class="main-title">
    <h1>🍷 SVM Wine Classification Dashboard</h1>
    <p>Classify Wine Types using <b>Support Vector Machine (SVM)</b> with Different Kernels</p>
</div>
""", unsafe_allow_html=True)

# ---------------- LOAD DATASET ---------------- #

@st.cache_data
def load_data():

    wine = load_wine()

    df = pd.DataFrame(
        wine.data,
        columns=wine.feature_names
    )

    df["target"] = wine.target

    return df, wine

df, wine = load_data()

# ---------------- SIDEBAR ---------------- #

st.sidebar.header("⚙️ Dashboard Settings")

show_data = st.sidebar.checkbox("Show Dataset", True)
show_stats = st.sidebar.checkbox("Show Statistics", True)
show_heatmap = st.sidebar.checkbox("Show Correlation Heatmap", True)

kernel = st.sidebar.selectbox(
    "Select Kernel",
    ["linear", "rbf", "poly", "sigmoid"]
)

test_size = st.sidebar.slider(
    "Test Size",
    min_value=0.1,
    max_value=0.4,
    value=0.2,
    step=0.05
)

random_state = st.sidebar.slider(
    "Random State",
    1,
    100,
    42
)

# ---------------- DATASET ---------------- #

st.markdown("---")

if show_data:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("📋 Dataset Preview")

    st.dataframe(df, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

if show_stats:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("📊 Dataset Statistics")

    st.dataframe(df.describe(), use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- FEATURES & TARGET ---------------- #

x = df.drop("target", axis=1)
y = df["target"]

# ---------------- TRAIN TEST SPLIT ---------------- #

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=test_size,
    random_state=random_state,
    stratify=y
)

# ---------------- SCALING ---------------- #

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# ---------------- MODEL ---------------- #

model = SVC(
    kernel=kernel,
    probability=True
)

model.fit(x_train_scaled, y_train)

y_pred = model.predict(x_test_scaled)

# ---------------- METRICS ---------------- #

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

# ---------------- PERFORMANCE ---------------- #

st.markdown("## 🚀 Model Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", f"{accuracy:.2f}")
c2.metric("Precision", f"{precision:.2f}")
c3.metric("Recall", f"{recall:.2f}")
c4.metric("F1 Score", f"{f1:.2f}")

# ---------------- GRAPHS ---------------- #

st.markdown("---")

col1, col2 = st.columns(2)

with col1:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("📉 Alcohol vs Color Intensity")

    fig = px.scatter(
        df,
        x="alcohol",
        y="color_intensity",
        color=df["target"].map({
            0: "Class 0",
            1: "Class 1",
            2: "Class 2"
        }),
        title="Wine Distribution"
    )

    fig.update_layout(height=500)

    st.plotly_chart(fig, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

with col2:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("🧩 Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig2, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Class 0", "Class 1", "Class 2"],
        yticklabels=["Class 0", "Class 1", "Class 2"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig2)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- HEATMAP ---------------- #

if show_heatmap:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("🔥 Correlation Heatmap")

    corr = df.corr()

    fig3, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        corr,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig3)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- CLASSIFICATION REPORT ---------------- #

st.markdown("---")

st.markdown("""
<div class="card">
<h3>🧠 Classification Report</h3>
</div>
""", unsafe_allow_html=True)

report = classification_report(
    y_test,
    y_pred
)

st.text(report)

# ---------------- PREDICTION SECTION ---------------- #

st.markdown("---")

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("🎯 Predict Wine Class")

alcohol = st.slider(
    "Alcohol",
    float(df["alcohol"].min()),
    float(df["alcohol"].max()),
    13.0
)

malic_acid = st.slider(
    "Malic Acid",
    float(df["malic_acid"].min()),
    float(df["malic_acid"].max()),
    2.0
)

color_intensity = st.slider(
    "Color Intensity",
    float(df["color_intensity"].min()),
    float(df["color_intensity"].max()),
    5.0
)

proline = st.slider(
    "Proline",
    float(df["proline"].min()),
    float(df["proline"].max()),
    700.0
)

# ---------------- INPUT DATA ---------------- #

input_data = np.zeros((1, x.shape[1]))

feature_names = x.columns.tolist()

input_values = {
    "alcohol": alcohol,
    "malic_acid": malic_acid,
    "color_intensity": color_intensity,
    "proline": proline
}

for i, feature in enumerate(feature_names):

    if feature in input_values:
        input_data[0, i] = input_values[feature]

    else:
        input_data[0, i] = df[feature].mean()

# ---------------- SCALE INPUT ---------------- #

input_scaled = scaler.transform(input_data)

# ---------------- PREDICTION ---------------- #

prediction = model.predict(input_scaled)[0]

probability = np.max(
    model.predict_proba(input_scaled)
)

# ---------------- RESULT ---------------- #

st.markdown(f"""
<div class="prediction-box">
    🍷 Predicted Wine Class:
    <br><br>
    <b>Class {prediction}</b>
    <br><br>
    📌 Confidence:
    <b>{probability:.2%}</b>
</div>
""", unsafe_allow_html=True)

st.progress(float(probability))

st.markdown('</div>', unsafe_allow_html=True)

# ---------------- DOWNLOAD PREDICTIONS ---------------- #

st.markdown("---")

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📥 Download Predictions")

pred_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

csv = pred_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download CSV",
    data=csv,
    file_name="svm_wine_predictions.csv",
    mime="text/csv"
)

st.markdown('</div>', unsafe_allow_html=True)

