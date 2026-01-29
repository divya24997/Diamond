import streamlit as st
import pandas as pd
import numpy as np
import pickle


# ---------- Dual background ----------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #ff5c8a 0%, #ffffff 50%, #ff5c8a 100%);
        background-attachment: fixed;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------
# Load Models
# ---------------------------
with open("diamond_best_model.pkl", "rb") as f:
    price_model = pickle.load(f)

with open("diamond_clustering_model.pkl", "rb") as f:
    cluster_model = pickle.load(f)


# ---------------------------
# Mapping dictionaries
# ---------------------------
cut_map = {'Fair': 1, 'Good': 2, 'Very Good': 3, 'Premium': 4, 'Ideal': 5}
color_map = {'J': 1, 'I': 2, 'H': 3, 'G': 4, 'F': 5, 'E': 6, 'D': 7}
clarity_map = {'I1': 1, 'SI2': 2, 'SI1': 3, 'VS2': 4, 'VS1': 5, 'VVS2': 6, 'VVS1': 7, 'IF': 8}


# ---------------------------
# User Inputs
# ---------------------------
st.title("💎 Diamond Price & Market Segment Predictor")

carat = st.number_input("Carat", value=1.0, step=0.01)
x = st.number_input("X (mm)", value=5.0, step=0.01)
y = st.number_input("Y (mm)", value=5.0, step=0.01)
z = st.number_input("Z (mm)", value=3.0, step=0.01)
depth = st.number_input("Depth (%)", value=60.0, step=0.1)
table = st.number_input("Table (%)", value=57.0, step=0.1)

cut = st.selectbox("Cut", ["Fair", "Good", "Very Good", "Premium", "Ideal"])
color = st.selectbox("Color", ["D","E","F","G","H","I","J"])
clarity = st.selectbox("Clarity", ["I1","SI2","SI1","VS2","VS1","VVS2","VVS1","IF"])


# ---------------------------
# Create Input for Price Model
# ---------------------------
volume = x * y * z

input_df_price = pd.DataFrame([{
    "carat": carat,
    "color": color_map[color],
    "clarity": clarity_map[clarity],
    "x": x,
    "y": y,
    "volume": volume
}])


# ---------------------------
# Create Input for Cluster Model
# ---------------------------
input_df_cluster = pd.DataFrame([{
    "carat": carat,
    "cut": cut_map[cut],
    "color": color_map[color],
    "clarity": clarity_map[clarity],
    "x": x,
    "y": y,
    "z": z,
    "depth": depth,
    "table": table
}])


# ---------------------------
# Price Prediction Module
# ---------------------------
st.markdown("## 💰 Price Prediction")

if st.button("Predict Price"):
    pred_log = price_model.predict(input_df_price)[0]
    price = np.exp(pred_log)
    st.success(f"Predicted Price: ₹ {price:,.2f}")


# ---------------------------
# Cluster Prediction Module
# ---------------------------
st.markdown("## 📊 Market Segment Prediction")

if st.button("Predict Cluster"):
    cluster_num = cluster_model.predict(input_df_cluster)[0]

    cluster_map = {
        0: "Premium Heavy Diamonds",
        1: "Affordable Small Diamonds"
    }
    cluster_name = cluster_map.get(cluster_num, "Unknown Cluster")

    st.success(f"Cluster: {cluster_num} — {cluster_name}")
