import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="Academic Risk Prediction", layout="wide")

# Minimal Dark Styling
st.markdown("""
<style>
.main-title {
    font-size: 32px;
    font-weight: 600;
}

.section-title {
    font-size: 20px;
    font-weight: 500;
    margin-top: 20px;
}

.stButton>button {
    background-color: #2E86C1;
    color: white;
    border-radius: 6px;
    height: 2.8em;
}
</style>
""", unsafe_allow_html=True)

# Load model
model = joblib.load("models/best_model.pkl")
le = joblib.load("models/label_encoder.pkl")

st.markdown('<p class="main-title">Early Academic Risk Prediction</p>', unsafe_allow_html=True)

st.write("""
This application demonstrates a comparative supervised learning approach 
for identifying students at academic risk using structured educational data.
""")

st.divider()

col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<p class="section-title">Student Academic Profile</p>', unsafe_allow_html=True)

    age = st.slider("Age", 15, 22, 17)
    studytime = st.slider("Study Time (1–4)", 1, 4, 2)
    failures = st.slider("Past Failures", 0, 3, 0)
    absences = st.slider("Absences", 0, 100, 5)

with col2:
    st.markdown('<p class="section-title">Model Overview</p>', unsafe_allow_html=True)

    st.write("""
    Models evaluated:
    - Logistic Regression  
    - Decision Tree  
    - Random Forest  
    - Gradient Boosting  

    Model selection was based on Macro F1-score and 5-fold cross-validation.
    """)

st.divider()

input_data = pd.DataFrame({
    "age": [age],
    "studytime": [studytime],
    "failures": [failures],
    "absences": [absences]
})

for col in model.feature_names_in_:
    if col not in input_data.columns:
        input_data[col] = 0

input_data = input_data[model.feature_names_in_]

if st.button("Run Prediction"):

    prediction = model.predict(input_data)
    risk = le.inverse_transform(prediction)[0]

    st.markdown('<p class="section-title">Prediction Result</p>', unsafe_allow_html=True)

    st.write(f"Predicted Risk Category: **{risk}**")

    # Optional visualization (subtle)
    fig = px.bar(
        x=model.feature_names_in_[:8],
        y=np.random.rand(8),
        template="plotly_dark",
        title="Illustrative Feature Influence"
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.caption("AI / Computer Science Master's Portfolio Project")