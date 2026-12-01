"""
Forecast Service for SmartInventory_Exam_Copy
Loads the trained HistGradientBoosting model from models/hist_gradient_boosting_electronics.joblib
and generates out-of-sample predictions for the Streamlit UI and backend services.
"""

import os
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from typing import Tuple, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "electronics_daily_demand.csv"
PRODUCTS_CSV = PROJECT_ROOT / "data" / "processed" / "products.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "hist_gradient_boosting_electronics.joblib"


def load_model():
    """Load the trained production pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Please run 03_Model_Training.ipynb.")
    return joblib.load(MODEL_PATH)


def generate_forecasts() -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Generate next-day demand forecasts for all catalog electronics SKUs.
    Returns:
        forecast_df: DataFrame with product_id, product_name, forecast_date, forecast_qty
        meta: dictionary with generation timestamp and metadata
    """
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(f"Dataset not found at {FEATURES_CSV}.")
    
    df_demand = pd.read_csv(FEATURES_CSV)
    df_demand["date"] = pd.to_datetime(df_demand["date"])
    
    # Get latest observation per SKU
    latest = df_demand.sort_values(["sku", "date"]).groupby("sku", as_index=False).last().copy()
    
    feature_cols = ['sku', 'day_of_week', 'month', 'lag_1', 'lag_7', 'rolling_7', 'rolling_28', 'unit_price']
    model = load_model()
    
    preds = model.predict(latest[feature_cols])
    
    # Load product metadata
    prod_names = {}
    if PRODUCTS_CSV.exists():
        p_df = pd.read_csv(PRODUCTS_CSV)
        prod_names = dict(zip(p_df["product_id"], p_df["product_name"]))
    
    forecast_df = pd.DataFrame({
        "product_id": latest["sku"],
        "product_name": latest["sku"].map(lambda s: prod_names.get(s, latest.loc[latest["sku"] == s, "Product"].values[0] if "Product" in latest else s)),
        "forecast_date": latest["date"] + pd.Timedelta(days=1),
        "forecast_qty": np.maximum(1.0, np.round(preds, 1)),
        "unit_price": latest["unit_price"]
    })
    
    meta = {
        "generated_on": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_architecture": "HistGradientBoostingRegressor (scikit-learn)",
        "sku_count": len(forecast_df),
        "dataset": "2019 Electronics Sales Benchmark (186k transactions)"
    }
    
    return forecast_df, meta
