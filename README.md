# Smart Inventory & Demand Intelligence (`SmartInventory_Exam_Copy`)
## Academic Practical & University Examination Version

An examination-ready, self-contained implementation of the **Smart Inventory & Demand Prediction** application powered by a real-world electronics retail sales benchmark (186,850 historical transactions) and a step-by-step Jupyter Notebook ML pipeline.

---

## 📌 Project Overview

This copy is structured for student demonstration and external faculty viva voce examination:
- **Real Benchmark Dataset**: 2019 Electronics Sales Dataset (Keith Galli / Kaggle Open Data) covering 19 product SKUs across 12 full calendar months ($34.49M GMV, 209k units).
- **Zero-Leakage ML Pipeline**: Strict chronological splitting (Train/Val/Test), backward-looking lag (`lag_1`, `lag_7`) and rolling (`rolling_7`, `rolling_28`) features.
- **5 Academic Jupyter Notebooks**: Step-by-step progression through Data Collection/EDA, Preprocessing, Model Training, Out-of-Sample Evaluation, and Inventory Optimization.
- **Full Application Integration**: Preserves the complete Streamlit web UI and backend services, running out-of-the-box on local SQLite tables with zero mandatory external database dependencies.

---

## 📂 Project Architecture

```
SmartInventory_Exam_Copy/
├── frontend/                                   # Streamlit Web User Interface
│   ├── app.py                                  # Main dashboard application entry point
│   ├── data/dashboard_queries.py               # Local SQLite / relational query manager
│   └── utils/                                  # Visual chart generators and OCR helpers
├── backend/                                    # Business Logic & Security
│   ├── security/                               # Role-Based Access Control (RBAC) & auth
│   └── services/
│       ├── forecast.py                         # Production ML forecast serving service
│       └── inventory.py                        # Inventory tracking, guards & movements
├── ml/                                         # Machine Learning Subsystems
│   ├── forecasting/                            # Forecasting pipeline runners
│   └── inventory_decision/
│       └── forecast_service.py                 # Live inference bridge for frontend UI
├── data/
│   ├── raw/
│   │   └── electronics_sales_2019_raw.csv      # Unedited 186k raw transactions (16.4 MB)
│   └── processed/
│       ├── electronics_daily_demand.csv        # Continuous daily SKU time-series (6,935 rows)
│       └── *.csv                               # Relational tables (products, inventory, sales, etc.)
├── notebooks/                                  # 5 Academic Practical Notebooks
│   ├── 01_Data_Collection_and_EDA.ipynb        # Ingestion, null audit, GMV trends & charts
│   ├── 02_Data_Preprocessing.ipynb             # Daily aggregation & zero-leakage feature engineering
│   ├── 03_Model_Training.ipynb                 # Naive, Ridge, Random Forest & HistGradientBoosting
│   ├── 04_Model_Evaluation.ipynb               # Out-of-sample metrics, residuals & feature ablation
│   └── 05_Inventory_Optimization.ipynb         # Lead-time demand, Safety Stock & Reorder Points
├── models/
│   └── hist_gradient_boosting_electronics.joblib # Serialized Scikit-Learn pipeline (313 KB)
├── docs/
│   ├── DATA_SOURCES.md                         # Provenance, license, URLs & schema metadata
│   └── ML_PIPELINE_EXPLAINED.md                # Criteria A-I rubric guide & 10 viva defense questions
├── run_all_notebooks.py                        # Headless batch notebook runner
├── requirements.txt                            # Lightweight Python dependencies
└── README.md                                   # This demonstration guide
```

---

## ⚡ Quickstart & Examination Walkthrough

### 1. Environment Setup & Installation
Activate a clean virtual environment and install the lightweight dependencies:

```bash
cd SmartInventory_Exam_Copy

# On Windows:
python -m venv .venv
.venv\Scripts\activate

# Install dependencies:
pip install -r requirements.txt
```

### 2. Run the 5 Jupyter Notebooks
Launch the interactive Jupyter notebook environment:

```bash
jupyter notebook notebooks/
```

Or execute all 5 notebooks headlessly in one automated command:
```bash
python run_all_notebooks.py
```

### 3. Launch the Streamlit Web Application
Run the complete interactive retail analytics and forecasting dashboard:

```bash
streamlit run frontend/app.py
```
*The web browser will open at `http://localhost:8501`.*
- Navigate to **"AI/ML Pipeline"** -> **"11. Forecast Inference"** to view real-time ML demand forecasts for all 19 electronics products.
- Navigate to **"Dashboard / Overview"** and **"Product Analytics"** to inspect sales volume, GMV, and inventory health.

### 4. Test Backend Model Inference
Test the backend model serving directly from the terminal:

```bash
python -c "from backend.services.forecast import generate_forecast; print(generate_forecast(30))"
```

---

## 📊 Benchmark Model Performance (Holdout Test Period)

Evaluated on unseen peak season data (**Nov 16 to Dec 31, 2019**, 874 SKU observations):

| Model Architecture | MAE (Units) | RMSE (Units) | WAPE (%) | $R^2$ Score | Rank |
|---|---|---|---|---|:---:|
| **HistGradientBoostingRegressor** | **2.88** | **4.81** | **9.54%** | **0.9572** | 🥇 **Selected** |
| Random Forest Regressor | 3.12 | 5.28 | 10.33% | 0.9486 | 🥈 Runner-Up |
| Ridge Regression ($\alpha=10$) | 4.45 | 6.99 | 14.73% | 0.9097 | 🥉 Linear |
| Naive 7-Day Baseline | 6.21 | 9.06 | 20.55% | 0.8483 | 4th Baseline |

---

## 🛡️ Academic Isolation & Integrity Guarantee
- **Original Project Untouched**: The parent `SmartInventoryDemandPrediction` directory was **not modified**.
- **No PostgreSQL Mandatory**: All application dashboards and models run automatically using local relational data tables.
- **Zero Synthetic Data**: All transactions are derived from real 2019 retail sales.
