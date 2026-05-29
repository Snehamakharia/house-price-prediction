import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import json
from models import HousePricePredictor

# Set page config
st.set_page_config(
    page_title="Parisian House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern premium glassmorphism design
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main Background & Container styling */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    /* Card Glassmorphism Effect */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 16px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 24px;
        transition: all 0.3s ease;
    }
    
    .glass-card:hover {
        border-color: rgba(99, 102, 241, 0.4);
        box-shadow: 0 8px 32px 0 rgba(99, 102, 241, 0.1);
    }
    
    /* Header Styling */
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(to right, #6366f1, #a855f7, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 30px;
    }
    
    /* Styled metric values */
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #38bdf8;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_style_html=True)

# Load predictor
@st.cache_resource
def get_predictor():
    return HousePricePredictor()

try:
    predictor = get_predictor()
except Exception as e:
    st.error(f"Error loading models: {e}. Please run the training script first.")
    st.stop()

# Load metrics for display
@st.cache_data
def get_model_metrics():
    metrics_path = "models/metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            return json.load(f)
    return {}

model_metrics = get_model_metrics()

# Sidebar Setup
st.sidebar.markdown("<h2 style='color:#818cf8;'>🏠 Paris Estates</h2>", unsafe_style_html=True)
st.sidebar.markdown("---")

st.sidebar.subheader("About the Models")
st.sidebar.info(
    "This web application predicts house prices in Paris using three machine learning algorithms trained on the Paris Housing Dataset:\n"
    "- **Linear Regression**: High speed, baseline performance.\n"
    "- **Random Forest**: Captures non-linearities efficiently.\n"
    "- **XGBoost Regressor**: High performance gradient boosting."
)

st.sidebar.subheader("Feature Highlights")
st.sidebar.markdown(
    "- 🤖 **Multi-Model comparison** in real-time.\n"
    "- 📊 **Interactive visual analytics** using Plotly.\n"
    "- 🛡️ **Robust client-side validation**."
)

# Title block
st.markdown("<h1 class='main-title'>Parisian House Price Predictor</h1>", unsafe_style_html=True)
st.markdown("<p class='subtitle'>Analyze, compare, and estimate properties using state-of-the-art regression models.</p>", unsafe_style_html=True)

# Main Form Container
st.markdown("<div class='glass-card'><h3>🔍 Enter Property Characteristics</h3></div>", unsafe_style_html=True)

# Grid Layout for inputs
col1, col2, col3 = st.columns(3)

with col1:
    square_meters = st.number_input("Total Area (Square Meters)", min_value=1.0, max_value=200000.0, value=75.0, step=1.0, help="Total area of the house in sq meters")
    num_rooms = st.number_input("Number of Rooms", min_value=1, max_value=200, value=3, step=1)
    has_yard = st.selectbox("Has Yard", ["No", "Yes"], index=0)
    has_pool = st.selectbox("Has Pool", ["No", "Yes"], index=0)
    floors = st.number_input("Number of Floors", min_value=1, max_value=150, value=1, step=1)

with col2:
    city_code = st.number_input("City Code (ZIP-like)", min_value=1, max_value=100000, value=75001, step=1)
    city_part_range = st.slider("City Part Premium Range (1-Cheapest, 10-Most Expensive)", min_value=1, max_value=10, value=5)
    num_prev_owners = st.slider("Number of Previous Owners", min_value=1, max_value=20, value=1)
    made_year = st.number_input("Year Built", min_value=1800, max_value=2026, value=2015, step=1)
    is_new_built = st.selectbox("Is New Built", ["No", "Yes"], index=0)

with col3:
    has_storm_protector = st.selectbox("Has Storm Protector", ["No", "Yes"], index=0)
    basement = st.number_input("Basement Size (Square Meters)", min_value=0.0, max_value=50000.0, value=0.0, step=1.0)
    attic = st.number_input("Attic Size (Square Meters)", min_value=0.0, max_value=50000.0, value=0.0, step=1.0)
    garage = st.number_input("Garage Size (Square Meters)", min_value=0.0, max_value=10000.0, value=20.0, step=1.0)
    has_storage_room = st.selectbox("Has Storage Room", ["No", "Yes"], index=0)
    num_guest_rooms = st.number_input("Number of Guest Rooms", min_value=0, max_value=50, value=0, step=1)

# Convert selects to binary int representation
yard_binary = 1 if has_yard == "Yes" else 0
pool_binary = 1 if has_pool == "Yes" else 0
new_built_binary = 1 if is_new_built == "Yes" else 0
storm_binary = 1 if has_storm_protector == "Yes" else 0
storage_binary = 1 if has_storage_room == "Yes" else 0

# Validation Checks
validation_warnings = []
if square_meters < (basement + attic + garage):
    validation_warnings.append("⚠️ Total area is less than sum of basement, attic, and garage sizes. Please verify.")
if made_year > 2026:
    validation_warnings.append("⚠️ The build year cannot be in the future.")

if validation_warnings:
    for warning in validation_warnings:
        st.warning(warning)

# Input data formatted for predictor
input_data = {
    "squareMeters": square_meters,
    "numberOfRooms": num_rooms,
    "hasYard": yard_binary,
    "hasPool": pool_binary,
    "floors": floors,
    "cityCode": city_code,
    "cityPartRange": city_part_range,
    "numPrevOwners": num_prev_owners,
    "made": made_year,
    "isNewBuilt": new_built_binary,
    "hasStormProtector": storm_binary,
    "basement": basement,
    "attic": attic,
    "garage": garage,
    "hasStorageRoom": storage_binary,
    "hasGuestRoom": num_guest_rooms
}

# Run Predictions
pred_lr, pred_rfr, pred_xgb = predictor.predict(input_data)

st.markdown("---")
st.markdown("### 📊 Estimation Dashboard")

col_metric1, col_metric2, col_metric3 = st.columns(3)

with col_metric1:
    st.markdown(
        f"<div class='glass-card'>"
        f"<div class='metric-label'>Linear Regression (Baseline)</div>"
        f"<div class='metric-value'>€ {pred_lr:,.2f}</div>"
        f"<p style='color:#a855f7; margin-top:8px; font-size:0.85rem;'>R² Score: {model_metrics.get('Linear Regression', {}).get('R2', 1.0):.4f}</p>"
        f"</div>",
        unsafe_style_html=True
    )

with col_metric2:
    st.markdown(
        f"<div class='glass-card'>"
        f"<div class='metric-label'>Random Forest Regressor</div>"
        f"<div class='metric-value'>€ {pred_rfr:,.2f}</div>"
        f"<p style='color:#a855f7; margin-top:8px; font-size:0.85rem;'>R² Score: {model_metrics.get('Random Forest', {}).get('R2', 1.0):.4f}</p>"
        f"</div>",
        unsafe_style_html=True
    )

with col_metric3:
    st.markdown(
        f"<div class='glass-card'>"
        f"<div class='metric-label'>XGBoost Regressor</div>"
        f"<div class='metric-value'>€ {pred_xgb:,.2f}</div>"
        f"<p style='color:#a855f7; margin-top:8px; font-size:0.85rem;'>R² Score: {model_metrics.get('XGBoost', {}).get('R2', 1.0):.4f}</p>"
        f"</div>",
        unsafe_style_html=True
    )

# Visual analysis tabs
tab1, tab2 = st.tabs(["📉 Price Trend Visualization", "📋 Comparison Table & Export"])

with tab1:
    st.subheader("Price Projection vs Area")
    # Generate simple line plot to show price trend based on square meters
    sq_m_range = np.linspace(max(1.0, square_meters - 50), square_meters + 50, 100)
    
    # Estimate prices using the linear regression model for simplicity
    prices_lr = []
    for sq in sq_m_range:
        temp_input = input_data.copy()
        temp_input["squareMeters"] = sq
        # Predict using predictor
        l, r, x = predictor.predict(temp_input)
        prices_lr.append(l)
        
    plot_df = pd.DataFrame({
        "Square Meters": sq_m_range,
        "Estimated Price (€)": prices_lr
    })
    
    fig = px.line(
        plot_df, 
        x="Square Meters", 
        y="Estimated Price (€)", 
        title="Est. Price Scaling (Linear Trendline)",
        template="plotly_dark"
    )
    fig.add_trace(go.Scatter(
        x=[square_meters],
        y=[pred_lr],
        mode="markers+text",
        name="Current Property",
        text=["Current Property"],
        textposition="top left",
        marker=dict(color="#ec4899", size=12)
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_family='Outfit',
        font_color='#f8fafc'
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Detailed Model Estimates")
    comparison_df = pd.DataFrame({
        "Model": ["Linear Regression", "Random Forest Regressor", "XGBoost Regressor"],
        "Estimated Price (€)": [pred_lr, pred_rfr, pred_xgb],
        "Mean Absolute Error (Test)": [
            model_metrics.get("Linear Regression", {}).get("MAE", 0),
            model_metrics.get("Random Forest", {}).get("MAE", 0),
            model_metrics.get("XGBoost", {}).get("MAE", 0)
        ]
    })
    
    st.dataframe(comparison_df.style.format({"Estimated Price (€)": "€{:,.2f}", "Mean Absolute Error (Test)": "€{:,.2f}"}), use_container_width=True)
    
    # Export CSV Option
    csv = comparison_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Prediction Report (CSV)",
        data=csv,
        file_name="paris_house_price_prediction_report.csv",
        mime="text/csv"
    )
