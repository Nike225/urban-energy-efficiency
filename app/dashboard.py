import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
st.set_page_config(page_title="Urban Energy Efficiency", layout="wide")
st.title("Urban Energy Efficiency & Carbon Footprint Explorer (Multi-model)")

@st.cache_resource
def load_models():
    heat_model = joblib.load(os.path.join('models','best_heating_model.pkl'))
    cool_model = joblib.load(os.path.join('models','best_cooling_model.pkl'))
    return heat_model, cool_model

try:
    model_heat, model_cool = load_models()
except Exception as e:
    st.error('Could not load models: ' + str(e))
    model_heat, model_cool = None, None

st.sidebar.header("Upload CSV")
uploaded = st.sidebar.file_uploader("Upload CSV", type=['csv'])
if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    if os.path.exists('data/energy_efficiency_data.csv'):
        df = pd.read_csv('data/energy_efficiency_data.csv')
        st.info("Using sample dataset in data/")
    else:
        st.error("No dataset found. Upload CSV or place one at data/energy_efficiency_data.csv")
        st.stop()

st.subheader("Dataset preview")
st.write(df.head())

input_features = ['Relative_Compactness','Surface_Area','Wall_Area','Roof_Area','Overall_Height','Orientation','Glazing_Area','Glazing_Area_Distribution']

st.subheader("Input building parameters")
input_vals = {}
for f in input_features:
    input_vals[f] = st.number_input(f, float(df[f].min()), float(df[f].max()), float(df[f].mean()))

if st.button("Predict") and model_heat is not None and model_cool is not None:
    X_in = pd.DataFrame([input_vals])
    heat_pred = model_heat.predict(X_in)[0]
    cool_pred = model_cool.predict(X_in)[0]
    energy_load = heat_pred + cool_pred
    efficiency = 1.0 / energy_load
    carbon = energy_load * 0.42
    st.success(f"Predicted Energy Load: {energy_load:.2f} kWh")
    st.info(f"Efficiency Index: {efficiency:.5f}")
    st.warning(f"Estimated Carbon Footprint: {carbon:.2f} kg CO2")
    st.caption("Carbon factor used: 0.42 kg CO2/kWh (global average)")

st.subheader("Feature correlations")
fig, ax = plt.subplots(figsize=(8,6))
sns.heatmap(df[input_features].corr(), annot=True, cmap='coolwarm', ax=ax)
st.pyplot(fig)
