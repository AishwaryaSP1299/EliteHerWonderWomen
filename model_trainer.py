"""
SafeRoute AI - Model Trainer
Phase 2: AI Model & Explainability

Trains a RandomForestRegressor on the safety features and generates
SHAP explainability artifacts for Explainable AI.
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "route_features_master.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

FEATURE_COLS = [
    "time_of_day",
    "crime_rate",
    "5g_crowd_density",
    "police_proximity",
    "lighting_status",
]
TARGET_COL = "safety_score"


def train_model():
    """Train the RandomForest safety model and SHAP explainer."""
    # ------------------------------------------------------------------
    # 1. Load Data
    # ------------------------------------------------------------------
    print("[1/5] Loading dataset …")
    df = pd.read_csv(DATA_PATH)
    print(f"      {len(df)} rows, {len(df.columns)} columns")

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    # ------------------------------------------------------------------
    # 2. Train / Test Split
    # ------------------------------------------------------------------
    print("[2/5] Splitting train/test (80/20) …")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ------------------------------------------------------------------
    # 3. Train RandomForestRegressor
    # ------------------------------------------------------------------
    print("[3/5] Training RandomForestRegressor …")
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"      MAE  = {mae:.4f}")
    print(f"      R²   = {r2:.4f}")

    # Feature importance (built-in)
    importances = dict(zip(FEATURE_COLS, model.feature_importances_))
    print("      Feature importances:")
    for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
        print(f"        {feat:25s} → {imp:.4f}")

    # ------------------------------------------------------------------
    # 4. SHAP Explainer
    # ------------------------------------------------------------------
    print("[4/5] Creating SHAP TreeExplainer …")
    import shap
    explainer = shap.TreeExplainer(model)

    # Quick validation
    sample_shap = explainer.shap_values(X_test.iloc[:3])
    print(f"      SHAP values shape: {sample_shap.shape}")

    # ------------------------------------------------------------------
    # 5. Export Artifacts
    # ------------------------------------------------------------------
    print("[5/5] Exporting model artifacts …")
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "safety_model.joblib")
    explainer_path = os.path.join(MODEL_DIR, "shap_explainer.joblib")

    joblib.dump(model, model_path)
    joblib.dump(explainer, explainer_path)

    # Also save feature column names for the API
    joblib.dump(FEATURE_COLS, os.path.join(MODEL_DIR, "feature_cols.joblib"))

    print(f"\n✅  Model saved     → {model_path}")
    print(f"✅  Explainer saved → {explainer_path}")
    print(f"✅  R² Score        → {r2:.4f}")

    return model, explainer


if __name__ == "__main__":
    print("=" * 60)
    print("  SafeRoute AI — Model Trainer")
    print("=" * 60)
    train_model()
