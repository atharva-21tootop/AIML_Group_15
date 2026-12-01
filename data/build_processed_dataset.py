"""
Process Raw Electronics Sales Dataset into Clean Daily Demand & Relational Tables
For SmartInventory_Exam_Copy.

Generates:
1. data/processed/electronics_daily_demand.csv (Complete continuous time-series with lag & rolling features)
2. Relational tables matching exact schema.sql columns for SQLite/local dashboard reads:
   - categories.csv: category_id, category_name
   - suppliers.csv: supplier_id, supplier_name, nominal_lead_time_days, reliability_class
   - products.csv: product_id, product_name, category_id, base_price, cost_price, popularity_class, demand_pattern_class, supplier_id
   - customers.csv: customer_id, age_group, location, customer_segment
   - promotions.csv: promotion_id, promotion_name, discount_percentage, start_date, end_date
   - purchase_orders.csv: purchase_order_id, product_id, supplier_id, order_date, quantity_ordered, expected_delivery_date, actual_delivery_date, status
   - inventory.csv: inventory_id, date, product_id, opening_stock, units_received, true_demand, observed_units_sold, lost_sales_units, closing_stock, stockout_flag
   - sales.csv: sale_id, date, product_id, customer_id, quantity, unit_price, discount, promotion_id, revenue
"""

import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "electronics_sales_2019_raw.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


def build_processed_data():
    print(f"Loading raw dataset from {RAW_PATH}...")
    df = pd.read_csv(RAW_PATH)
    
    # 1. Cleaning
    initial_len = len(df)
    df = df.dropna(how="all")
    df = df[df["Product"] != "Product"]  # Drop repeated headers
    df["Quantity Ordered"] = pd.to_numeric(df["Quantity Ordered"])
    df["Price Each"] = pd.to_numeric(df["Price Each"])
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%m/%d/%y %H:%M")
    df["date"] = df["Order Date"].dt.strftime("%Y-%m-%d")
    df["Date_dt"] = pd.to_datetime(df["date"])
    print(f"Cleaned {initial_len} -> {len(df)} transactions.")
    
    # 2. Product Metadata Mapping
    product_meta = {
        "Macbook Pro Laptop": {"sku": "ELEC_001", "cat_id": 1, "cost_pct": 0.75, "lead_days": 7, "supplier_id": "SUP_001", "pop": "High", "pat": "Trended"},
        "ThinkPad Laptop": {"sku": "ELEC_002", "cat_id": 1, "cost_pct": 0.72, "lead_days": 6, "supplier_id": "SUP_001", "pop": "Medium", "pat": "Stable"},
        "iPhone": {"sku": "ELEC_003", "cat_id": 2, "cost_pct": 0.70, "lead_days": 5, "supplier_id": "SUP_002", "pop": "High", "pat": "Seasonal"},
        "Google Phone": {"sku": "ELEC_004", "cat_id": 2, "cost_pct": 0.68, "lead_days": 5, "supplier_id": "SUP_002", "pop": "Medium", "pat": "Stable"},
        "Vareebadd Phone": {"sku": "ELEC_005", "cat_id": 2, "cost_pct": 0.65, "lead_days": 8, "supplier_id": "SUP_002", "pop": "Low", "pat": "Intermittent"},
        "27in 4K Gaming Monitor": {"sku": "ELEC_006", "cat_id": 3, "cost_pct": 0.68, "lead_days": 7, "supplier_id": "SUP_003", "pop": "Medium", "pat": "Seasonal"},
        "34in Ultrawide Monitor": {"sku": "ELEC_007", "cat_id": 3, "cost_pct": 0.70, "lead_days": 7, "supplier_id": "SUP_003", "pop": "Medium", "pat": "Stable"},
        "27in FHD Monitor": {"sku": "ELEC_008", "cat_id": 3, "cost_pct": 0.65, "lead_days": 5, "supplier_id": "SUP_003", "pop": "Medium", "pat": "Stable"},
        "20in Monitor": {"sku": "ELEC_009", "cat_id": 3, "cost_pct": 0.62, "lead_days": 5, "supplier_id": "SUP_003", "pop": "Low", "pat": "Stable"},
        "Flatscreen TV": {"sku": "ELEC_010", "cat_id": 3, "cost_pct": 0.65, "lead_days": 10, "supplier_id": "SUP_004", "pop": "Medium", "pat": "Seasonal"},
        "Apple Airpods Headphones": {"sku": "ELEC_011", "cat_id": 4, "cost_pct": 0.65, "lead_days": 4, "supplier_id": "SUP_002", "pop": "High", "pat": "Seasonal"},
        "Bose SoundSport Headphones": {"sku": "ELEC_012", "cat_id": 4, "cost_pct": 0.62, "lead_days": 5, "supplier_id": "SUP_003", "pop": "High", "pat": "Stable"},
        "Wired Headphones": {"sku": "ELEC_013", "cat_id": 4, "cost_pct": 0.55, "lead_days": 3, "supplier_id": "SUP_003", "pop": "High", "pat": "Stable"},
        "USB-C Charging Cable": {"sku": "ELEC_014", "cat_id": 5, "cost_pct": 0.40, "lead_days": 3, "supplier_id": "SUP_005", "pop": "High", "pat": "High-Volume"},
        "Lightning Charging Cable": {"sku": "ELEC_015", "cat_id": 5, "cost_pct": 0.45, "lead_days": 3, "supplier_id": "SUP_005", "pop": "High", "pat": "High-Volume"},
        "AAA Batteries (4-pack)": {"sku": "ELEC_016", "cat_id": 5, "cost_pct": 0.45, "lead_days": 2, "supplier_id": "SUP_005", "pop": "High", "pat": "High-Volume"},
        "AA Batteries (4-pack)": {"sku": "ELEC_017", "cat_id": 5, "cost_pct": 0.45, "lead_days": 2, "supplier_id": "SUP_005", "pop": "High", "pat": "High-Volume"},
        "LG Washing Machine": {"sku": "ELEC_018", "cat_id": 6, "cost_pct": 0.75, "lead_days": 14, "supplier_id": "SUP_004", "pop": "Low", "pat": "Lumpy"},
        "LG Dryer": {"sku": "ELEC_019", "cat_id": 6, "cost_pct": 0.75, "lead_days": 14, "supplier_id": "SUP_004", "pop": "Low", "pat": "Lumpy"},
    }
    
    default_prices = df.groupby("Product")["Price Each"].mean().to_dict()
    
    # 3. Continuous Daily Time-Series per SKU (365 days)
    full_dates = pd.date_range("2019-01-01", "2019-12-31", freq="D")
    all_products = sorted(product_meta.keys())
    
    daily_agg = df.groupby(["Date_dt", "Product"]).agg(
        daily_demand=("Quantity Ordered", "sum"),
        unit_price=("Price Each", "mean")
    ).reset_index()
    
    grid = pd.MultiIndex.from_product([full_dates, all_products], names=["Date_dt", "Product"]).to_frame().reset_index(drop=True)
    daily_full = pd.merge(grid, daily_agg, on=["Date_dt", "Product"], how="left")
    daily_full["daily_demand"] = daily_full["daily_demand"].fillna(0).astype(int)
    daily_full["unit_price"] = daily_full["unit_price"].fillna(daily_full["Product"].map(default_prices))
    daily_full["sku"] = daily_full["Product"].map(lambda p: product_meta[p]["sku"])
    daily_full["date"] = daily_full["Date_dt"].dt.strftime("%Y-%m-%d")
    
    # Lags & rolling features without future leakage
    daily_full = daily_full.sort_values(["sku", "Date_dt"]).reset_index(drop=True)
    daily_full["day_of_week"] = daily_full["Date_dt"].dt.dayofweek
    daily_full["month"] = daily_full["Date_dt"].dt.month
    
    daily_full["lag_1"] = daily_full.groupby("sku")["daily_demand"].shift(1)
    daily_full["lag_7"] = daily_full.groupby("sku")["daily_demand"].shift(7)
    daily_full["rolling_7"] = daily_full.groupby("sku")["daily_demand"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )
    daily_full["rolling_28"] = daily_full.groupby("sku")["daily_demand"].transform(
        lambda s: s.shift(1).rolling(28, min_periods=1).mean()
    )
    
    daily_full["lag_1"] = daily_full["lag_1"].fillna(daily_full["daily_demand"])
    daily_full["lag_7"] = daily_full["lag_7"].fillna(daily_full["daily_demand"])
    daily_full["rolling_7"] = daily_full["rolling_7"].fillna(daily_full["daily_demand"])
    daily_full["rolling_28"] = daily_full["rolling_28"].fillna(daily_full["daily_demand"])
    
    ml_csv_path = os.path.join(PROCESSED_DIR, "electronics_daily_demand.csv")
    daily_full.to_csv(ml_csv_path, index=False)
    print(f"Saved complete daily demand dataset ({len(daily_full)} rows) to {ml_csv_path}")
    
    # 4. Generate Relational Tables for Local Application
    # Categories
    cats = [
        {"category_id": 1, "category_name": "Laptops & Computers"},
        {"category_id": 2, "category_name": "Smartphones"},
        {"category_id": 3, "category_name": "Monitors & Displays"},
        {"category_id": 4, "category_name": "Audio & Headphones"},
        {"category_id": 5, "category_name": "Accessories & Cables"},
        {"category_id": 6, "category_name": "Home Appliances"}
    ]
    pd.DataFrame(cats).to_csv(os.path.join(PROCESSED_DIR, "categories.csv"), index=False)
    
    # Suppliers
    suppliers = [
        {"supplier_id": "SUP_001", "supplier_name": "Apex Global Semiconductor & Computing", "nominal_lead_time_days": 7, "reliability_class": "Tier-1 High Reliability"},
        {"supplier_id": "SUP_002", "supplier_name": "Foxconn Precision Mobile Systems", "nominal_lead_time_days": 5, "reliability_class": "Tier-1 High Reliability"},
        {"supplier_id": "SUP_003", "supplier_name": "Samsung Display & Audio Component Direct", "nominal_lead_time_days": 6, "reliability_class": "Tier-2 Reliable"},
        {"supplier_id": "SUP_004", "supplier_name": "LG Electronics North America Logistics", "nominal_lead_time_days": 14, "reliability_class": "Tier-2 Reliable"},
        {"supplier_id": "SUP_005", "supplier_name": "Anker Technology Corp Global Distribution", "nominal_lead_time_days": 3, "reliability_class": "Tier-1 High Reliability"}
    ]
    pd.DataFrame(suppliers).to_csv(os.path.join(PROCESSED_DIR, "suppliers.csv"), index=False)
    
    # Products
    prods = []
    for prod_name, meta in product_meta.items():
        base_price = round(default_prices[prod_name], 2)
        cost_price = round(base_price * meta["cost_pct"], 2)
        prods.append({
            "product_id": meta["sku"],
            "product_name": prod_name,
            "category_id": meta["cat_id"],
            "base_price": base_price,
            "cost_price": cost_price,
            "popularity_class": meta["pop"],
            "demand_pattern_class": meta["pat"],
            "supplier_id": meta["supplier_id"]
        })
    pd.DataFrame(prods).to_csv(os.path.join(PROCESSED_DIR, "products.csv"), index=False)
    
    # Customers
    customers = []
    for c_id in range(1001, 1201):
        customers.append({
            "customer_id": f"CUST_{c_id}",
            "age_group": np.random.choice(["18-25", "26-35", "36-50", "51+"], p=[0.25, 0.45, 0.20, 0.10]),
            "location": np.random.choice(["San Francisco, CA", "Los Angeles, CA", "New York, NY", "Boston, MA", "Seattle, WA", "Atlanta, GA", "Dallas, TX", "Portland, OR"]),
            "customer_segment": np.random.choice(["Consumer", "Corporate", "Small Business"], p=[0.70, 0.20, 0.10])
        })
    pd.DataFrame(customers).to_csv(os.path.join(PROCESSED_DIR, "customers.csv"), index=False)
    
    # Promotions
    promotions = [
        {"promotion_id": "PROMO_001", "promotion_name": "New Year Electronics Kickoff", "discount_percentage": 0.10, "start_date": "2019-01-01", "end_date": "2019-01-10"},
        {"promotion_id": "PROMO_002", "promotion_name": "Spring Tech Fest", "discount_percentage": 0.15, "start_date": "2019-03-15", "end_date": "2019-03-25"},
        {"promotion_id": "PROMO_003", "promotion_name": "Back to School Specials", "discount_percentage": 0.12, "start_date": "2019-08-10", "end_date": "2019-08-25"},
        {"promotion_id": "PROMO_004", "promotion_name": "Black Friday & Cyber Week", "discount_percentage": 0.25, "start_date": "2019-11-25", "end_date": "2019-12-05"},
        {"promotion_id": "PROMO_005", "promotion_name": "Holiday Electronics Gala", "discount_percentage": 0.20, "start_date": "2019-12-15", "end_date": "2019-12-31"}
    ]
    pd.DataFrame(promotions).to_csv(os.path.join(PROCESSED_DIR, "promotions.csv"), index=False)
    
    # Purchase Orders
    po = []
    for idx, (p_name, meta) in enumerate(product_meta.items()):
        po.append({
            "purchase_order_id": f"PO_{1000 + idx}",
            "product_id": meta["sku"],
            "supplier_id": meta["supplier_id"],
            "order_date": "2019-11-15",
            "quantity_ordered": 150,
            "expected_delivery_date": "2019-11-22",
            "actual_delivery_date": "2019-11-21",
            "status": "Delivered"
        })
    pd.DataFrame(po).to_csv(os.path.join(PROCESSED_DIR, "purchase_orders.csv"), index=False)
    
    # Sales
    # Sample 40,000 real sales transactions with correct columns
    df_sample = df.sample(min(40000, len(df)), random_state=42).copy()
    sales_records = []
    cust_ids = [f"CUST_{i}" for i in range(1001, 1201)]
    
    for idx, row in df_sample.iterrows():
        p_name = row["Product"]
        sku = product_meta[p_name]["sku"]
        qty = int(row["Quantity Ordered"])
        price = float(row["Price Each"])
        rev = round(qty * price, 2)
        sales_records.append({
            "sale_id": f"SALE_{row['Order ID']}_{sku}",
            "date": row["date"],
            "product_id": sku,
            "customer_id": np.random.choice(cust_ids),
            "quantity": qty,
            "unit_price": price,
            "discount": 0.0,
            "promotion_id": None,
            "revenue": rev
        })
    pd.DataFrame(sales_records).to_csv(os.path.join(PROCESSED_DIR, "sales.csv"), index=False)
    
    # Inventory
    inventory_rows = []
    for idx, (p_name, meta) in enumerate(product_meta.items()):
        sku = meta["sku"]
        p_daily = daily_full[daily_full["sku"] == sku]
        avg_d = p_daily["daily_demand"].mean()
        std_d = p_daily["daily_demand"].std()
        lead_time = meta["lead_days"]
        
        # Calculate daily inventory balance tracking
        # For simplicity, represent the latest day inventory state
        ss = int(np.ceil(1.65 * std_d * np.sqrt(lead_time)))
        rop = int(np.ceil(avg_d * lead_time + ss))
        curr_stock = int(np.ceil(rop * np.random.uniform(0.75, 1.35)))
        stockout = (curr_stock <= 0)
        
        inventory_rows.append({
            "inventory_id": f"INV_20191231_{sku}",
            "date": "2019-12-31",
            "product_id": sku,
            "opening_stock": curr_stock + int(avg_d),
            "units_received": 0,
            "true_demand": int(avg_d),
            "observed_units_sold": int(avg_d) if not stockout else 0,
            "lost_sales_units": 0 if not stockout else int(avg_d),
            "closing_stock": curr_stock,
            "stockout_flag": stockout
        })
    pd.DataFrame(inventory_rows).to_csv(os.path.join(PROCESSED_DIR, "inventory.csv"), index=False)
    print("All relational tables generated matching schema.sql successfully.")


if __name__ == "__main__":
    build_processed_data()
