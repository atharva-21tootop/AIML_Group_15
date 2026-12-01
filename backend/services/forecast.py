"""
Demand Forecasting & ML Model Serving Service
SmartInventory_Exam_Copy Backend

Integrates the trained HistGradientBoostingRegressor pipeline (models/hist_gradient_boosting_electronics.joblib)
for real-time inference and supply chain replenishment planning.
"""

import os
import datetime
import joblib
import pandas as pd
import numpy as np

# Path to trained model artifact
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(BASE_DIR, "models", "hist_gradient_boosting_electronics.joblib")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "electronics_daily_demand.csv")
PRODUCTS_PATH = os.path.join(BASE_DIR, "data", "processed", "products.csv")

_pipeline = None


def get_ml_pipeline():
    """Lazy loader for the serialized Scikit-Learn forecasting pipeline."""
    global _pipeline
    if _pipeline is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model not found at '{MODEL_PATH}'. "
                "Please run 'notebooks/03_Model_Training.ipynb' first."
            )
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


def predict_sku_demand(sku: str, day_of_week: int, month: int, lag_1: float, lag_7: float,
                       rolling_7: float, rolling_28: float, unit_price: float) -> float:
    """
    Generate demand prediction for a single product using the ML pipeline.
    """
    model = get_ml_pipeline()
    input_df = pd.DataFrame([{
        "sku": sku,
        "day_of_week": day_of_week,
        "month": month,
        "lag_1": lag_1,
        "lag_7": lag_7,
        "rolling_7": rolling_7,
        "rolling_28": rolling_28,
        "unit_price": unit_price
    }])
    pred = model.predict(input_df)[0]
    return max(0.0, float(round(pred, 2)))


def generate_all_sku_forecasts(horizon_days: int = 14) -> pd.DataFrame:
    """
    Generate future demand forecasts for all 19 electronics products.
    Utilizes historical lag features and projects demand over the forecast horizon.
    """
    model = get_ml_pipeline()
    if not os.path.exists(PROCESSED_DATA_PATH) or not os.path.exists(PRODUCTS_PATH):
        raise FileNotFoundError("Processed demand data or products catalog not found.")
    
    df_demand = pd.read_csv(PROCESSED_DATA_PATH)
    df_prods = pd.read_csv(PRODUCTS_PATH)
    
    latest_features = df_demand.sort_values("date").groupby("sku").last().reset_index()
    feature_cols = ["sku", "day_of_week", "month", "lag_1", "lag_7", "rolling_7", "rolling_28", "unit_price"]
    
    # Predict base daily demand
    preds = model.predict(latest_features[feature_cols])
    
    forecasts = []
    prod_names = dict(zip(df_prods["product_id"], df_prods["product_name"]))
    unit_prices = dict(zip(df_prods["product_id"], df_prods["base_price"]))
    
    for idx, row in latest_features.iterrows():
        sku = row["sku"]
        d_daily = max(1.0, float(preds[idx]))
        projected_horizon_demand = int(np.ceil(d_daily * horizon_days))
        unit_price = unit_prices.get(sku, float(row["unit_price"]))
        
        forecasts.append({
            "product_id": sku,
            "product_name": prod_names.get(sku, row["Product"] if "Product" in row else sku),
            "predicted_daily_demand": round(d_daily, 2),
            "forecast_horizon_days": horizon_days,
            "projected_total_demand": projected_horizon_demand,
            "unit_price": unit_price,
            "projected_revenue": round(projected_horizon_demand * unit_price, 2)
        })
    
    return pd.DataFrame(forecasts).sort_values("projected_total_demand", ascending=False)


def generate_forecast(forecast_horizon_days: int = 30) -> dict:
    """
    Backward-compatible forecast summary for the backend API and health checks.
    """
    df_fc = generate_all_sku_forecasts(horizon_days=forecast_horizon_days)
    total_qty = int(df_fc["projected_total_demand"].sum())
    today = datetime.date.today()
    
    return {
        "status": "success",
        "algorithm": "HistGradientBoostingRegressor",
        "model_path": MODEL_PATH,
        "forecast_horizon_days": forecast_horizon_days,
        "forecast_date": (today + datetime.timedelta(days=forecast_horizon_days)).isoformat(),
        "projected_total_quantity": total_qty,
        "total_projected_revenue": round(float(df_fc["projected_revenue"].sum()), 2),
        "sku_count": len(df_fc)
    }
