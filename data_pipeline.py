"""
SafeRoute AI - Data Pipeline
Phase 1: Data Generation & ETL

Generates synthetic safety data for the HSR Layout to Bellandur corridor.
Uses OSMnx for spatial data, Poisson distribution for 5G crowd simulation,
and synthetic crime data generation.
"""

import os
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Spatial Setup — Bus Stops along the Outer Ring Road (ORR)
# ---------------------------------------------------------------------------

# 10 bus stops along ORR from HSR BDA Complex to Bellandur Eco Space
# Real-world approximate coordinates
BUS_STOPS = pd.DataFrame({
    "stop_id": list(range(1, 11)),
    "stop_name": [
        "HSR BDA Complex",
        "HSR 27th Main",
        "Agara Junction",
        "Agara Lake Stop",
        "ORR Iblur Junction",
        "Iblur Underpass",
        "Bellandur Gate",
        "Bellandur Junction",
        "Bellandur Lake View",
        "Bellandur Eco Space",
    ],
    "latitude": [
        12.9116, 12.9130, 12.9170, 12.9210, 12.9260,
        12.9310, 12.9360, 12.9400, 12.9430, 12.9462,
    ],
    "longitude": [
        77.6389, 77.6410, 77.6440, 77.6470, 77.6510,
        77.6550, 77.6590, 77.6620, 77.6650, 77.6680,
    ],
})

# Police Stations in the HSR–Bellandur corridor (real approximate locations)
POLICE_STATIONS = pd.DataFrame({
    "name": [
        "HSR Layout Police Station",
        "Bellandur Police Station",
        "Agara Police Outpost",
    ],
    "latitude": [12.9120, 12.9470, 12.9200],
    "longitude": [77.6350, 77.6700, 77.6430],
})

# Streetlight node positions — sampled along the corridor
# In production this would come from OSMnx nodes; here we pre-generate
np.random.seed(42)
NUM_STREETLIGHTS = 60
STREETLIGHT_LATS = np.random.uniform(12.9100, 12.9480, NUM_STREETLIGHTS)
STREETLIGHT_LONS = np.random.uniform(77.6370, 77.6700, NUM_STREETLIGHTS)


def _try_osmnx_download():
    """
    Attempt to download the street network via OSMnx and extract
    node coordinates as proxy streetlight positions.
    Falls back to pre-generated random coordinates on failure.
    """
    global STREETLIGHT_LATS, STREETLIGHT_LONS
    try:
        import osmnx as ox

        print("[OSMnx] Downloading street network for HSR Layout → Bellandur …")
        G = ox.graph_from_place(
            "HSR Layout, Bengaluru, India",
            network_type="walk",
        )
        nodes, _ = ox.graph_to_gdfs(G)
        # Sample 60 node positions as streetlight proxies
        sampled = nodes.sample(n=min(NUM_STREETLIGHTS, len(nodes)), random_state=42)
        STREETLIGHT_LATS = sampled.geometry.y.values
        STREETLIGHT_LONS = sampled.geometry.x.values
        print(f"[OSMnx] Extracted {len(STREETLIGHT_LATS)} streetlight proxy positions.")
    except Exception as e:
        print(f"[OSMnx] Download failed ({e}). Using fallback coordinates.")


# ---------------------------------------------------------------------------
# 2. The 5G Telecom Simulator
# ---------------------------------------------------------------------------


def simulate_5g_crs_load(hour: int, rng: np.random.Generator | None = None) -> float:
    """
    Simulate a '5G Crowd Density Proxy' score (0-100) using a Poisson
    distribution whose λ varies with the time of day.

    Parameters
    ----------
    hour : int
        Hour of the day (0-23).
    rng : numpy Generator, optional
        Random generator for reproducibility.

    Returns
    -------
    float
        Crowd density proxy clipped to [0, 100].
    """
    if rng is None:
        rng = np.random.default_rng()

    # Determine λ based on the hour
    if 8 <= hour <= 10:       # Morning commute
        lam = 70
    elif 17 <= hour <= 19:    # Evening commute
        lam = 72
    elif 10 < hour < 17:      # Midday
        lam = 45
    elif 19 < hour <= 21:     # Evening wind-down
        lam = 35
    else:                      # Night / early morning
        lam = 10

    raw = rng.poisson(lam)
    return float(np.clip(raw, 0, 100))


# ---------------------------------------------------------------------------
# 3. Historical Crime Mock
# ---------------------------------------------------------------------------

# Base crime rate per stop (daytime, 0-5)
_BASE_CRIME = {
    1: 1.5, 2: 2.0, 3: 1.8, 4: 2.5, 5: 3.0,
    6: 3.5, 7: 2.8, 8: 2.2, 9: 1.9, 10: 1.2,
}


def get_crime_rate(stop_id: int, hour: int, rng: np.random.Generator | None = None) -> float:
    """Return synthetic crime rate (0-10) for a stop at a given hour."""
    if rng is None:
        rng = np.random.default_rng()
    base = _BASE_CRIME.get(stop_id, 2.0)
    if hour >= 21 or hour < 5:
        # Night-time spike
        base += rng.uniform(2.0, 5.0)
    elif hour >= 19:
        base += rng.uniform(0.5, 1.5)
    return float(np.clip(base, 0, 10))


# ---------------------------------------------------------------------------
# 4. Utility: Haversine distance
# ---------------------------------------------------------------------------


def haversine_km(lat1, lon1, lat2, lon2):
    """Compute great-circle distance in km between two points."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


# ---------------------------------------------------------------------------
# 5. Feature Engineering
# ---------------------------------------------------------------------------


def compute_police_proximity(lat, lon):
    """Return distance (km) to the nearest police station."""
    dists = [
        haversine_km(lat, lon, row.latitude, row.longitude)
        for _, row in POLICE_STATIONS.iterrows()
    ]
    return min(dists)


def compute_lighting_status(lat, lon, threshold_km=0.3):
    """Return 1 if a streetlight node is within threshold_km, else 0."""
    dists = np.sqrt(
        (STREETLIGHT_LATS - lat) ** 2 + (STREETLIGHT_LONS - lon) ** 2
    ) * 111  # rough degree-to-km conversion
    return 1 if np.min(dists) < threshold_km else 0


def compute_safety_score(crime_rate, crowd_density, police_km, lighting):
    """
    Derive a safety score (0-10) that weights high crime and low crowd
    density (isolation) negatively.
    """
    score = (
        10
        - 0.60 * crime_rate                # High crime → lower score
        - 0.025 * (100 - crowd_density)     # Low crowd → isolation → lower score
        + 0.4 * max(0, 1.0 / (police_km + 0.01))  # Closer police → higher score
        + 0.3 * lighting                     # Lit streets → higher score
    )
    return float(np.clip(score, 0, 10))


# ---------------------------------------------------------------------------
# 6. Build Master Dataset
# ---------------------------------------------------------------------------


def build_dataset(use_osmnx: bool = True) -> pd.DataFrame:
    """
    Generate the complete feature matrix: 10 stops × 24 hours = 240 rows.
    """
    if use_osmnx:
        _try_osmnx_download()

    rng = np.random.default_rng(seed=2024)
    rows = []

    for _, stop in BUS_STOPS.iterrows():
        police_km = compute_police_proximity(stop.latitude, stop.longitude)
        lighting = compute_lighting_status(stop.latitude, stop.longitude)

        for hour in range(24):
            crime = get_crime_rate(stop.stop_id, hour, rng)
            crowd = simulate_5g_crs_load(hour, rng)
            safety = compute_safety_score(crime, crowd, police_km, lighting)

            rows.append({
                "stop_id": stop.stop_id,
                "stop_name": stop.stop_name,
                "latitude": stop.latitude,
                "longitude": stop.longitude,
                "time_of_day": hour,
                "crime_rate": round(crime, 2),
                "5g_crowd_density": round(crowd, 2),
                "police_proximity": round(police_km, 4),
                "lighting_status": lighting,
                "safety_score": round(safety, 2),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  SafeRoute AI — Data Pipeline")
    print("=" * 60)

    df = build_dataset(use_osmnx=True)

    outpath = os.path.join(os.path.dirname(__file__), "route_features_master.csv")
    df.to_csv(outpath, index=False)

    print(f"\n✅  Dataset saved → {outpath}")
    print(f"   Rows : {len(df)}")
    print(f"   Cols : {list(df.columns)}")
    print(f"\nSample:\n{df.head(10).to_string(index=False)}")
    print(f"\nDescriptive stats:\n{df.describe().to_string()}")
