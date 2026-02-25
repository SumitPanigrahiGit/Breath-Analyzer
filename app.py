"""
============================================
BREATH-ANALYZER - Air Quality Monitoring System
Real-time Data + Machine Learning Predictions
Developer: Sumit Panigrahi{Team Zenith}
============================================
"""

import streamlit as st  #type:ignore
import pandas as pd  #type:ignore
import numpy as np  #type:ignore
import plotly.graph_objects as go  #type:ignore
import plotly.express as px  #type:ignore
from datetime import datetime, timedelta
import time

# Import project files
from api_keys import *
from data_collector import RealTimeDataCollector
from ml_model import AirQualityMLModel
from interpolator import SpatialInterpolator

# ============================================
# PAGE SETUP
# ============================================
st.set_page_config(
    page_title="Breath-Analyzer",
    page_icon="🌬️",
    layout="wide"
)

# Custom styles
st.markdown("""
    <style>
    .header {
        font-size: 3rem;
        color: #1F618D;
        text-align: center;
        padding: 25px;
        background: #E8F8F5;
        border-radius: 15px;
        margin-bottom: 25px;
    }
    .metric-box {
        background: white;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1F618D;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .alert-danger {
        background: #FADBD8;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #C0392B;
    }
    .alert-warning {
        background: #FCF3CF;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #F39C12;
    }
    .alert-success {
        background: #D5F5E3;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #27AE60;
    }
    .footer {
        text-align: center;
        padding: 15px;
        background: #E8F8F5;
        border-radius: 10px;
        margin-top: 30px;
        font-size: 0.9rem;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================
# INITIALIZE SESSION
# ============================================
if 'data_collector' not in st.session_state:
    st.session_state.data_collector = RealTimeDataCollector()
    
if 'ml_model' not in st.session_state:
    st.session_state.ml_model = AirQualityMLModel()
    
if 'last_update' not in st.session_state:
    st.session_state.last_update = None
    
if 'current_data' not in st.session_state:
    st.session_state.current_data = None

# ============================================
# HEADER
# ============================================
st.markdown('<div class="header">🌬️ BREATH-ANALYZER</div>', unsafe_allow_html=True)
st.markdown("### Real-time Air Quality Monitoring with Machine Learning")
st.markdown("---")

# ============================================
# SIDEBAR
# ============================================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/air-quality.png", width=70)
    st.title("Controls")
    
    # API Status
    st.subheader("API Status")
    
    if OPENWEATHER_API_KEY and "YOUR" not in OPENWEATHER_API_KEY:
        st.success("✅ OpenWeatherMap Ready")
    else:
        st.warning("⚠️ OpenWeatherMap Key Missing")
        st.info("Get key: https://home.openweathermap.org/api_keys")
    
    if WAQI_API_KEY and "YOUR" not in WAQI_API_KEY:
        st.success("✅ WAQI Ready")
    else:
        st.warning("⚠️ WAQI Key Missing")
        st.info("Get token: https://aqicn.org/data-platform/token/")
    
    st.markdown("---")
    
    # Settings
    st.subheader("Settings")
    forecast_hours = st.slider("Forecast Hours", 6, 48, 24)
    use_ml = st.checkbox("Use ML Predictions", value=True)
    
    # Train ML Button
    if use_ml and not st.session_state.ml_model.is_trained:
        if st.button("Train ML Model"):
            with st.spinner("Training on historical data..."):
                historical = st.session_state.data_collector.get_historical_data(days=30)
                st.session_state.ml_model.train(historical, force_retrain=True)
                st.success("Model trained!")
    
    # Refresh
    auto_refresh = st.selectbox("Auto Refresh", ["Off", "30s", "1min", "5min"])
    
    if st.button("Refresh Now"):
        st.cache_data.clear()
        st.session_state.last_update = None
        st.rerun()
    
    st.markdown("---")
    st.markdown("**Developer:** Sumit Panigrahi")
    st.markdown("**Team:** Prakshaale Jain (8755455008), Krish Kumar (9877095813)")

# ============================================
# AUTO REFRESH
# ============================================
if auto_refresh != "Off":
    seconds = int(auto_refresh.replace("s", "").replace("min", ""))
    if "min" in auto_refresh:
        seconds = seconds * 60
    time.sleep(seconds)
    st.rerun()

# ============================================
# FETCH DATA
# ============================================
with st.spinner("Fetching real-time data..."):
    current_data = st.session_state.data_collector.get_current_data()
    st.session_state.current_data = current_data
    st.session_state.last_update = datetime.now()

# ============================================
# METRICS ROW
# ============================================
col1, col2, col3, col4 = st.columns(4)

with col1:
    avg_val = current_data['pm25'].mean()
    st.metric("Average PM2.5", f"{avg_val:.1f}", f"{avg_val-50:.1f} vs Safe")

with col2:
    max_val = current_data['pm25'].max()
    max_loc = current_data.loc[current_data['pm25'].idxmax(), 'station_name'][:15]
    st.metric("Peak Pollution", f"{max_val:.1f}", f"at {max_loc}...")

with col3:
    min_val = current_data['pm25'].min()
    min_loc = current_data.loc[current_data['pm25'].idxmin(), 'station_name'][:15]
    st.metric("Cleanest Area", f"{min_val:.1f}", f"at {min_loc}...")

with col4:
    total = len(current_data)
    safe = len(current_data[current_data['pm25'] < 100])
    st.metric("Active Stations", total, f"{safe} Safe")

st.markdown("---")

# ============================================
# MAP
# ============================================
st.subheader(f"Live Map - {st.session_state.last_update.strftime('%I:%M %p')}")

# Create heatmap
with st.spinner("Creating pollution map..."):
    interpolator = SpatialInterpolator()
    interpolator.fit(current_data)
    lat_grid, lon_grid, values = interpolator.predict_grid(resolution=50)

# Build map
fig = go.Figure()

# Heatmap layer
fig.add_trace(go.Densitymapbox(
    lat=lat_grid.flatten(),
    lon=lon_grid.flatten(),
    z=values.flatten(),
    radius=20,
    colorscale='RdYlGn_r',
    zmin=0,
    zmax=300,
    opacity=0.6,
    name="Pollution Levels",
    colorbar=dict(title="PM2.5")
))

# Station markers
for _, station in current_data.iterrows():
    size = 12 + (station['pm25'] / 20)
    
    fig.add_trace(go.Scattermapbox(
        lat=[station['latitude']],
        lon=[station['longitude']],
        mode='markers+text',
        marker=dict(size=size, color=station['aqi_color'], opacity=0.9),
        text=station['station_name'],
        textposition="top center",
        hovertext=f"<b>{station['station_name']}</b><br>PM2.5: {station['pm25']}<br>AQI: {station['aqi_category']}",
        showlegend=False
    ))

# Layout
fig.update_layout(
    mapbox=dict(
        style="open-street-map",
        center=dict(lat=23.6, lon=78.9),
        zoom=4.2
    ),
    height=550,
    margin={"r":0, "t":0, "l":0, "b":0}
)

st.plotly_chart(fig, use_container_width=True)

# ============================================
# ML PREDICTIONS
# ============================================
if use_ml and st.session_state.ml_model.is_trained:
    st.subheader("ML Forecast")
    
    with st.spinner("Generating predictions..."):
        predictions = st.session_state.ml_model.predict_future(current_data, hours=forecast_hours)
    
    if predictions is not None:
        # Prepare data
        hourly = predictions.groupby('hour')['pm25_predicted'].mean().reset_index()
        hourly = hourly.sort_values('hour')
        hours = [f"{int(h):02d}:00" for h in hourly['hour']]
        
        # Create chart
        fig_pred = go.Figure()
        
        fig_pred.add_trace(go.Scatter(
            x=hours,
            y=hourly['pm25_predicted'],
            mode='lines+markers',
            name='Predicted PM2.5',
            line=dict(color='#E74C3C', width=3),
            marker=dict(size=8),
            fill='tozeroy'
        ))
        
        # Add guidelines
        fig_pred.add_hline(y=50, line_dash="dash", line_color="green", annotation_text="Safe")
        fig_pred.add_hline(y=100, line_dash="dash", line_color="orange", annotation_text="Moderate")
        fig_pred.add_hline(y=150, line_dash="dash", line_color="red", annotation_text="Unhealthy")
        
        fig_pred.update_layout(
            title=f"{forecast_hours}-Hour Forecast",
            xaxis_title="Time",
            yaxis_title="PM2.5",
            height=400,
            hovermode='x'
        )
        
        st.plotly_chart(fig_pred, use_container_width=True)
        
        # Model info
        with st.expander("Model Details"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Model:** Random Forest")
                st.write("**Features:** Time, Weather, Location")
                st.write("**Training:** 30 days historical")
            
            with col2:
                if st.session_state.ml_model.feature_importance is not None:
                    top_features = st.session_state.ml_model.feature_importance.head(5)
                    st.write("**Top Features:**")
                    for _, row in top_features.iterrows():
                        st.write(f"- {row['feature']}: {row['importance']:.2f}")

# ============================================
# ZONE CLASSIFICATION
# ============================================
st.subheader("Zone Classification")

zone1, zone2, zone3 = st.columns(3)

with zone1:
    st.markdown("**🟢 Safe (PM2.5 < 50)**")
    safe_areas = current_data[current_data['pm25'] < 50]
    for _, area in safe_areas.iterrows():
        st.write(f"✅ {area['station_name']}: {area['pm25']}")

with zone2:
    st.markdown("**🟡 Moderate (50-150)**")
    moderate = current_data[(current_data['pm25'] >= 50) & (current_data['pm25'] < 150)]
    for _, area in moderate.head(8).iterrows():
        st.write(f"⚠️ {area['station_name']}: {area['pm25']}")

with zone3:
    st.markdown("**🔴 Danger (PM2.5 > 150)**")
    danger = current_data[current_data['pm25'] >= 150]
    for _, area in danger.iterrows():
        st.write(f"🚨 {area['station_name']}: {area['pm25']}")

# ============================================
# ALERTS
# ============================================
st.subheader("Live Alerts")

worst_area = current_data.loc[current_data['pm25'].idxmax()]

if worst_area['pm25'] > 200:
    st.markdown(f"""
    <div class="alert-danger">
    🚨 <b>CRITICAL ALERT</b><br>
    {worst_area['station_name']}: PM2.5 = {worst_area['pm25']}<br>
    Status: {worst_area['aqi_category']}<br>
    Recommendation: Avoid outdoor activities
    </div>
    """, unsafe_allow_html=True)
elif worst_area['pm25'] > 150:
    st.markdown(f"""
    <div class="alert-warning">
    ⚠️ <b>WARNING</b><br>
    {worst_area['station_name']}: PM2.5 = {worst_area['pm25']}<br>
    Status: {worst_area['aqi_category']}<br>
    Recommendation: Sensitive individuals stay indoors
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div class="alert-success">
    ✅ <b>ALL CLEAR</b><br>
    Highest PM2.5: {worst_area['pm25']} at {worst_area['station_name']}<br>
    Air quality is acceptable
    </div>
    """, unsafe_allow_html=True)

# ============================================
# DATA TABLE
# ============================================
st.subheader("Station Details")

table_data = current_data[['station_name', 'city', 'pm25', 'aqi_category', 'source']].copy()
table_data = table_data.sort_values('pm25', ascending=False)
table_data.columns = ['Station', 'City', 'PM2.5', 'AQI', 'Source']

st.dataframe(table_data, use_container_width=True, height=350)

# ============================================
# FOOTER
# ============================================
st.markdown("---")
st.markdown(f"""
<div class="footer">
    🌬️ Breath-Analyzer | Data: OpenAQ, WAQI, OpenWeatherMap<br>
    Last Updated: {st.session_state.last_update.strftime('%Y-%m-%d %H:%M:%S')}<br>
    Developed by Sumit Panigrahi | Eco-Hackathon 2026
</div>
""", unsafe_allow_html=True)