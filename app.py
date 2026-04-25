"""
SafeRoute AI — Streamlit Dashboard
Phase 4: Presentation Layer

Interactive safety analytics dashboard with dark-mode map visualization,
real-time safety scoring, and SHAP explainability charts.
"""

import streamlit as st
import requests
import pandas as pd
import numpy as np
import altair as alt
import folium
from streamlit_folium import st_folium
import json

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SafeRoute AI — Public Transport Safety",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom CSS for Premium Dark Theme
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Hero header */
    .hero-header {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(0, 212, 170, 0.2);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    .hero-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00D4AA, #00B4D8, #48CAE4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .hero-header p {
        color: #94A3B8;
        font-size: 1rem;
        font-weight: 300;
    }

    /* Score card */
    .score-card {
        background: linear-gradient(145deg, #1A1F2E, #252B3B);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 4px 24px rgba(0,0,0,0.2);
        transition: transform 0.3s ease;
    }
    .score-card:hover {
        transform: translateY(-2px);
    }
    .score-value {
        font-size: 4rem;
        font-weight: 800;
        line-height: 1;
    }
    .score-label {
        font-size: 0.9rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-top: 0.5rem;
    }
    .grade-safe { color: #10B981; }
    .grade-moderate { color: #F59E0B; }
    .grade-unsafe { color: #EF4444; }

    /* Info cards */
    .info-card {
        background: linear-gradient(145deg, #1A1F2E, #252B3B);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        border: 1px solid rgba(255,255,255,0.06);
        margin-bottom: 0.8rem;
    }
    .info-card h4 {
        color: #00D4AA;
        margin-bottom: 0.5rem;
        font-weight: 600;
    }
    .info-card p {
        color: #CBD5E1;
        font-size: 0.9rem;
        margin: 0;
    }

    /* Alt route card */
    .alt-route {
        background: linear-gradient(135deg, #1e3a5f 0%, #1a2744 100%);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        border-left: 4px solid #00B4D8;
        margin-top: 1rem;
    }
    .alt-route h4 {
        color: #48CAE4;
        font-size: 1rem;
        margin-bottom: 0.3rem;
    }
    .alt-route p {
        color: #94A3B8;
        font-size: 0.85rem;
        margin: 0;
    }

    /* Stop table */
    .stop-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-safe { background: rgba(16,185,129,0.15); color: #10B981; }
    .badge-moderate { background: rgba(245,158,11,0.15); color: #F59E0B; }
    .badge-unsafe { background: rgba(239,68,68,0.15); color: #EF4444; }

    /* Hide streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Slider label */
    .stSlider > div > div > div {
        color: #00D4AA !important;
    }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #00D4AA, #00B4D8) !important;
        color: #0E1117 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.7rem 2rem !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
        width: 100% !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(0, 212, 170, 0.3) !important;
    }

    /* Selectbox */
    .stSelectbox > div > div {
        background-color: #1A1F2E !important;
        border: 1px solid rgba(0, 212, 170, 0.3) !important;
        border-radius: 8px !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero-header">
    <h1>🛡️ SafeRoute AI</h1>
    <p>AI-Powered Public Transport Safety Analytics Platform  •  Bengaluru, India</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# API Config
# ---------------------------------------------------------------------------
API_URL = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Bus stop data (for local fallback rendering)
# ---------------------------------------------------------------------------
BUS_STOPS = [
    {"stop_id": 1, "stop_name": "HSR BDA Complex", "lat": 12.9116, "lon": 77.6389},
    {"stop_id": 2, "stop_name": "HSR 27th Main", "lat": 12.9130, "lon": 77.6410},
    {"stop_id": 3, "stop_name": "Agara Junction", "lat": 12.9170, "lon": 77.6440},
    {"stop_id": 4, "stop_name": "Agara Lake Stop", "lat": 12.9210, "lon": 77.6470},
    {"stop_id": 5, "stop_name": "ORR Iblur Junction", "lat": 12.9260, "lon": 77.6510},
    {"stop_id": 6, "stop_name": "Iblur Underpass", "lat": 12.9310, "lon": 77.6550},
    {"stop_id": 7, "stop_name": "Bellandur Gate", "lat": 12.9360, "lon": 77.6590},
    {"stop_id": 8, "stop_name": "Bellandur Junction", "lat": 12.9400, "lon": 77.6620},
    {"stop_id": 9, "stop_name": "Bellandur Lake View", "lat": 12.9430, "lon": 77.6650},
    {"stop_id": 10, "stop_name": "Bellandur Eco Space", "lat": 12.9462, "lon": 77.6680},
]

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def get_route_color(score):
    """Return color based on safety score."""
    if score > 7:
        return "#10B981"  # Green
    elif score > 4:
        return "#F59E0B"  # Yellow / Amber
    else:
        return "#EF4444"  # Red


def get_grade_class(score):
    if score > 7:
        return "grade-safe", "SAFE"
    elif score > 4:
        return "grade-moderate", "MODERATE"
    else:
        return "grade-unsafe", "UNSAFE"


def create_map(stop_details=None, overall_score=7.0):
    """Create a dark-mode Folium map with route."""
    center_lat = 12.9290
    center_lon = 77.6530
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=14,
        tiles="CartoDB dark_matter",
        control_scale=True,
    )

    # Route coordinates
    if stop_details:
        coords = [(s["latitude"], s["longitude"]) for s in stop_details]
        scores = [s["safety_score"] for s in stop_details]
    else:
        coords = [(s["lat"], s["lon"]) for s in BUS_STOPS]
        scores = [7.0] * len(BUS_STOPS)

    # Draw route line
    route_color = get_route_color(overall_score)
    folium.PolyLine(
        coords,
        color=route_color,
        weight=6,
        opacity=0.85,
        dash_array=None,
    ).add_to(m)

    # Add glow effect
    folium.PolyLine(
        coords,
        color=route_color,
        weight=14,
        opacity=0.15,
    ).add_to(m)

    # Add stop markers
    if stop_details:
        for s in stop_details:
            score = s["safety_score"]
            color = get_route_color(score)
            popup_html = f"""
            <div style="font-family: Inter, sans-serif; min-width: 180px;">
                <b style="color: {color}; font-size: 14px;">
                    {s['stop_name']}
                </b><br>
                <hr style="margin: 4px 0; border-color: #333;">
                <span style="font-size: 12px;">
                    🛡️ Safety: <b>{score:.1f}</b>/10<br>
                    🚨 Crime Rate: {s['crime_rate']:.1f}<br>
                    📶 Crowd Density: {s['crowd_density']:.0f}<br>
                    🚔 Police: {s['police_proximity']:.2f} km<br>
                    💡 Lighting: {'✅ Yes' if s['lighting_status'] else '❌ No'}
                </span>
            </div>
            """
            folium.CircleMarker(
                location=[s["latitude"], s["longitude"]],
                radius=8,
                color=color,
                fill=True,
                fillColor=color,
                fillOpacity=0.7,
                popup=folium.Popup(popup_html, max_width=250),
                tooltip=f"{s['stop_name']} — Score: {score:.1f}",
            ).add_to(m)
    else:
        for s in BUS_STOPS:
            folium.CircleMarker(
                location=[s["lat"], s["lon"]],
                radius=6,
                color="#00D4AA",
                fill=True,
                fillColor="#00D4AA",
                fillOpacity=0.5,
                tooltip=s["stop_name"],
            ).add_to(m)

    # Origin marker
    origin = coords[0]
    folium.Marker(
        location=origin,
        popup="🟢 HSR BDA Complex (Origin)",
        icon=folium.Icon(color="green", icon="play", prefix="fa"),
    ).add_to(m)

    # Destination marker
    dest = coords[-1]
    folium.Marker(
        location=dest,
        popup="🔴 Bellandur Eco Space (Destination)",
        icon=folium.Icon(color="red", icon="stop", prefix="fa"),
    ).add_to(m)

    return m


def create_shap_chart(shap_data):
    """Create a horizontal bar chart for SHAP breakdown."""
    # Map feature names to readable labels
    label_map = {
        "crime_rate": "🚨 Crime Rate",
        "5g_crowd_density": "📶 5G Crowd Density",
        "police_proximity": "🚔 Police Proximity",
        "lighting_status": "💡 Street Lighting",
        "time_of_day": "🕐 Time of Day",
    }

    df = pd.DataFrame([
        {
            "Feature": label_map.get(k, k),
            "SHAP Value": v,
            "Impact": "Positive ↑" if v >= 0 else "Negative ↓",
        }
        for k, v in shap_data.items()
    ])

    df = df.sort_values("SHAP Value", ascending=True)

    chart = alt.Chart(df).mark_bar(
        cornerRadiusTopRight=6,
        cornerRadiusBottomRight=6,
        cornerRadiusTopLeft=6,
        cornerRadiusBottomLeft=6,
    ).encode(
        x=alt.X("SHAP Value:Q",
                 title="Impact on Safety Score",
                 axis=alt.Axis(
                     labelColor="#94A3B8",
                     titleColor="#CBD5E1",
                     gridColor="#2D3748",
                 )),
        y=alt.Y("Feature:N",
                 sort=None,
                 title=None,
                 axis=alt.Axis(labelColor="#CBD5E1", labelFontSize=13)),
        color=alt.condition(
            alt.datum["SHAP Value"] >= 0,
            alt.value("#10B981"),  # green for positive
            alt.value("#EF4444"),  # red for negative
        ),
        tooltip=[
            alt.Tooltip("Feature:N", title="Feature"),
            alt.Tooltip("SHAP Value:Q", title="SHAP Value", format=".3f"),
            alt.Tooltip("Impact:N", title="Effect"),
        ],
    ).properties(
        height=250,
    ).configure(
        background="transparent",
    ).configure_view(
        strokeWidth=0,
    )

    return chart


# ---------------------------------------------------------------------------
# Layout: Input Controls
# ---------------------------------------------------------------------------
col_input1, col_input2, col_input3, col_input4 = st.columns([2, 2, 2, 1.5])

with col_input1:
    origin = st.selectbox(
        "📍 Origin",
        ["HSR Layout BDA Complex"],
        index=0,
        key="origin",
    )

with col_input2:
    destination = st.selectbox(
        "🎯 Destination",
        ["Bellandur Eco Space"],
        index=0,
        key="destination",
    )

with col_input3:
    hour = st.slider(
        "🕐 Departure Hour",
        min_value=0,
        max_value=23,
        value=18,
        format="%d:00",
        key="hour",
    )

with col_input4:
    st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
    calculate = st.button("🛡️ Calculate Safety", key="calc_btn", use_container_width=True)

st.markdown("---")

# ---------------------------------------------------------------------------
# Main Content
# ---------------------------------------------------------------------------
if calculate:
    with st.spinner("🔄 Analyzing route safety with AI..."):
        try:
            response = requests.post(
                f"{API_URL}/predict_route",
                json={
                    "origin": origin,
                    "destination": destination,
                    "departure_time": f"{hour:02d}:00",
                },
                timeout=15,
            )
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.ConnectionError:
            st.error("⚠️ Cannot connect to the FastAPI backend. Make sure it's running on port 8000.")
            st.code("python main.py  # Start the backend first", language="bash")
            st.stop()
        except Exception as e:
            st.error(f"⚠️ API Error: {e}")
            st.stop()

    overall_score = data["overall_safety_score"]
    grade_class, grade_text = get_grade_class(overall_score)
    route_color = get_route_color(overall_score)

    # Two-column layout: Map | Analytics
    col_map, col_analytics = st.columns([3, 2])

    # ---- LEFT: Map ----
    with col_map:
        st.markdown("#### 🗺️ Route Map")
        route_map = create_map(data["route_details"], overall_score)
        st_folium(route_map, height=520, use_container_width=True, returned_objects=[])

    # ---- RIGHT: Analytics ----
    with col_analytics:
        # Safety Score Card
        st.markdown(f"""
        <div class="score-card">
            <div class="score-value {grade_class}">{overall_score}</div>
            <div class="score-label">Overall Safety Score</div>
            <div style="margin-top: 0.8rem;">
                <span class="stop-badge badge-{'safe' if grade_text=='SAFE' else 'moderate' if grade_text=='MODERATE' else 'unsafe'}">
                    {grade_text}
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        # Key metrics row
        m1, m2, m3 = st.columns(3)
        avg_crime = np.mean([s["crime_rate"] for s in data["route_details"]])
        avg_crowd = np.mean([s["crowd_density"] for s in data["route_details"]])
        lit_stops = sum(1 for s in data["route_details"] if s["lighting_status"])
        m1.metric("🚨 Avg Crime", f"{avg_crime:.1f}", delta=None)
        m2.metric("📶 Avg Crowd", f"{avg_crowd:.0f}", delta=None)
        m3.metric("💡 Lit Stops", f"{lit_stops}/10", delta=None)

        # SHAP Explainability Chart
        st.markdown("#### 🧠 AI Explainability (SHAP)")
        st.markdown(
            "<p style='color:#94A3B8; font-size:0.85rem;'>"
            "How each feature impacts the safety score</p>",
            unsafe_allow_html=True,
        )
        shap_chart = create_shap_chart(data["shap_breakdown"])
        st.altair_chart(shap_chart, use_container_width=True)

        # Alternative Route Card
        alt = data["recommended_alternative"]
        alt_color = "#10B981" if alt["estimated_score"] > 7 else "#F59E0B"
        st.markdown(f"""
        <div class="alt-route">
            <h4>🔀 Recommended Alternative</h4>
            <p style="color: #E2E8F0; font-weight: 600; font-size: 0.95rem;">
                {alt['route']}
            </p>
            <p>
                Score: <span style="color: {alt_color}; font-weight: 700;">
                    {alt['estimated_score']}</span>/10
                &nbsp;•&nbsp; {alt['reason']}
            </p>
        </div>
        """, unsafe_allow_html=True)

    # ---- Per-Stop Details Table ----
    st.markdown("---")
    st.markdown("#### 📊 Per-Stop Safety Breakdown")

    stop_df = pd.DataFrame(data["route_details"])
    stop_df = stop_df.rename(columns={
        "stop_name": "Stop",
        "safety_score": "Safety Score",
        "crime_rate": "Crime Rate",
        "crowd_density": "Crowd Density",
        "police_proximity": "Police (km)",
        "lighting_status": "Lighting",
    })
    stop_df["Lighting"] = stop_df["Lighting"].map({1: "✅", 0: "❌"})
    display_cols = ["Stop", "Safety Score", "Crime Rate", "Crowd Density", "Police (km)", "Lighting"]

    # Color the safety score column
    def color_score(val):
        if isinstance(val, (int, float)):
            if val > 7:
                return "color: #10B981; font-weight: 700"
            elif val > 4:
                return "color: #F59E0B; font-weight: 700"
            else:
                return "color: #EF4444; font-weight: 700"
        return ""

    styled = stop_df[display_cols].style.map(
        color_score, subset=["Safety Score"]
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

else:
    # Default state — show map without predictions
    col_map, col_info = st.columns([3, 2])

    with col_map:
        st.markdown("#### 🗺️ Route Preview — HSR Layout to Bellandur")
        default_map = create_map()
        st_folium(default_map, height=520, use_container_width=True, returned_objects=[])

    with col_info:
        st.markdown(f"""
        <div class="score-card" style="margin-bottom: 1.2rem;">
            <div class="score-value" style="color: #00D4AA;">—</div>
            <div class="score-label">Safety Score</div>
            <p style="color: #64748B; margin-top: 1rem; font-size: 0.85rem;">
                Select departure time and click<br>
                <b style="color: #00D4AA;">Calculate Safety</b> to analyze
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h4>🛡️ How SafeRoute AI Works</h4>
            <p>Our AI model analyzes <b>5 key safety factors</b> using a
            Random Forest ensemble trained on synthetic urban safety data:</p>
        </div>
        """, unsafe_allow_html=True)

        features = [
            ("🚨", "Crime Rate", "Historical crime density per zone (0-10)"),
            ("📶", "5G Crowd Density", "Real-time pedestrian density via telecom CRS"),
            ("🚔", "Police Proximity", "Distance to nearest station (km)"),
            ("💡", "Street Lighting", "Streetlight coverage along route"),
            ("🕐", "Time of Day", "Temporal risk variation (0-23 hours)"),
        ]
        for icon, name, desc in features:
            st.markdown(f"""
            <div class="info-card">
                <h4>{icon} {name}</h4>
                <p>{desc}</p>
            </div>
            """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#475569; font-size:0.8rem;'>"
    "SafeRoute AI v1.0 • Built with FastAPI, Scikit-learn, SHAP & Streamlit "
    "• © 2026 EliteHer Hackathon</p>",
    unsafe_allow_html=True,
)
