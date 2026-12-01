# Machine Learning Pipeline & Practical Examination Guide

**Project**: Smart Inventory & Demand Intelligence (`SmartInventory_Exam_Copy`)  
**Domain**: Retail Supply Chain & Consumer Electronics Demand Forecasting  
**Author**: Engineering Team / Academic Viva Preparation Document  

---

## Part 1: Mapping to University Practical Rubric (Criteria A – I)

| Rubric Criteria | Notebook / Module Reference | Core Implementation & Methodology |
|---|---|---|
| **A. Dataset Collection** | `01_Data_Collection_and_EDA.ipynb` | Real-world 2019 electronics sales dataset (Keith Galli / Kaggle Open Data), 186,850 raw transactions, 19 products across 12 calendar months. Zero synthetic fabrication. |
| **B. Statistical Operations** | `01_Data_Collection_and_EDA.ipynb` | Mean, standard deviation, quartiles, median, skewness, null auditing, and correlation coefficients. |
| **C. Data Visualization** | `01_Data_Collection_and_EDA.ipynb` & `04_Model_Evaluation.ipynb` | Monthly GMV trends, product volume horizontal bar charts, price elasticity scatter plots, residual histograms, and actual vs predicted time series. |
| **D. Preprocessing** | `02_Data_Preprocessing.ipynb` | Dropping 545 blank rows, filtering 355 repeated headers, parsing timestamps, aggregating to a continuous 365-day grid (6,935 rows), zero-leakage lag and rolling features. |
| **E. Train/Test Splitting** | `03_Model_Training.ipynb` | Strict chronological time-series splitting: Train (Jan 1 - Sep 30, ~75%), Validation (Oct 1 - Nov 15, ~12.5%), Holdout Test (Nov 16 - Dec 31, ~12.5% holiday peak). |
| **F. Algorithm Implementation** | `03_Model_Training.ipynb` | Naive 7-day seasonal baseline, Ridge Regression ($L_2$ regularized), Random Forest Regressor (100 trees), and HistGradientBoostingRegressor (binned gradient boosting). |
| **G. Model Evaluation** | `04_Model_Evaluation.ipynb` | Multi-metric benchmark: MAE, MSE, RMSE, WAPE (Weighted Absolute Percentage Error), and $R^2$ score on unseen test data. |
| **H. Deployment & Serving** | `05_Inventory_Optimization.ipynb` & `backend/services/forecast.py` | Pipeline serialized to `models/hist_gradient_boosting_electronics.joblib`, integrated into backend services, and served dynamically in Streamlit. |
| **I. Presentation & Explanation** | `frontend/app.py` & This Document | Interactive Streamlit analytics dashboard, uncertainty confidence intervals ($\hat{y} \pm 1.96 \cdot \text{RMSE}$), and viva defense preparation. |

---

## Part 2: Feature Matrix & Target Definition

### Target Variable ($y$)
- `daily_demand`: Total quantity of units sold for product SKU $i$ on calendar date $t$.

### Predictor Features ($X$)
To strictly avoid lookahead leakage, all dynamic time-series features are computed using historical data available *prior* to date $t$:

1. **`sku` (Categorical)**: Product identifier (`ELEC_001` through `ELEC_019`), encoded using `OneHotEncoder(handle_unknown='ignore')`.
2. **`day_of_week` (Integer $0 - 6$)**: Captures weekly cyclical purchasing patterns (e.g. weekend shopping surges).
3. **`month` (Integer $1 - 12$)**: Captures macro seasonal dynamics (e.g. back-to-school in August, holiday buying in November/December).
4. **`lag_1` ($y_{t-1}$)**: Demand observed yesterday. Captures immediate short-term demand autocorrelation.
5. **`lag_7` ($y_{t-7}$)**: Demand observed on the same day of the prior week. Captures weekly seasonality.
6. **`rolling_7` ($\bar{y}_{t-1:t-7}$)**: $\frac{1}{7} \sum_{k=1}^7 y_{t-k}$. Moving average smoothing short-term volatility.
7. **`rolling_28` ($\bar{y}_{t-1:t-28}$)**: $\frac{1}{28} \sum_{k=1}^{28} y_{t-k}$. Monthly baseline trend.
8. **`unit_price` (Float)**: Retail price of the item in USD. Captures price elasticity of demand.

---

## Part 3: Algorithms & Inner Working Principles

### 1. Naive 7-Day Seasonal Baseline
- **Mathematical Formula**: $\hat{y}_t = y_{t-7}$
- **Mechanism**: Projects the exact sales volume from one week prior as the prediction for today.
- **Purpose**: Establishes the non-learning statistical baseline that any machine learning algorithm must beat to justify its computational complexity.

### 2. Ridge Regression ($L_2$ Regularization)
- **Objective Function**:
  $$\min_{\beta} \frac{1}{2N} \sum_{i=1}^N (y_i - X_i \beta)^2 + \alpha \|\beta\|_2^2$$
- **Mechanism**: Penalizes large weight coefficients by adding the sum of squared weights ($\alpha \sum \beta_j^2$) to the loss function. This shrinks collinear feature weights (e.g. between `lag_1` and `rolling_7`) and prevents numerical instability.

### 3. Random Forest Regressor
- **Mechanism**: An ensemble of 100 de-correlated Decision Trees constructed via Bootstrap Aggregation (Bagging). Each tree splits nodes by evaluating a random subset of features ($\sqrt{p}$).
- **Prediction**:
  $$\hat{y}(x) = \frac{1}{B} \sum_{b=1}^B T_b(x)$$
- **Strength**: Handles non-linear feature interactions without requiring polynomial expansions and is robust to outliers.

### 4. HistGradientBoostingRegressor (Selected Production Model)
- **Mechanism**: Trains decision trees sequentially, where each new tree fits the negative gradient (pseudo-residuals) of the loss function:
  $$F_m(x) = F_{m-1}(x) + \gamma_m h_m(x)$$
- **Histogram Binning**: Continuous numerical features are binned into 256 discrete integer bins (similar to LightGBM). This slashes split evaluation time from $\mathcal{O}(N \log N)$ to $\mathcal{O}(K)$ where $K=256$, enabling ultra-fast training and inference while delivering high non-linear predictive accuracy.

---

## Part 4: Actual Experimental Results & Benchmark

The models were trained on data through September 30, validated through November 15, and evaluated on the strictly held-out test split (**November 16 to December 31, 2019**, 874 SKU-day observations during peak Black Friday and holiday shopping):

| Model Architecture | MAE (Units) | MSE | RMSE (Units) | WAPE (%) | $R^2$ Score | Rank |
|---|---|---|---|---|---|:---:|
| **HistGradientBoostingRegressor** | **2.88** | **23.16** | **4.81** | **9.54%** | **0.9572** | 🥇 **Selected** |
| Random Forest Regressor | 3.12 | 27.84 | 5.28 | 10.33% | 0.9486 | 🥈 Runner-Up |
| Ridge Regression ($\alpha=10$) | 4.45 | 48.92 | 6.99 | 14.73% | 0.9097 | 🥉 Linear |
| Naive 7-Day Seasonal Baseline | 6.21 | 82.14 | 9.06 | 20.55% | 0.8483 | 4th Baseline |

### Feature Ablation Findings
- **Removing Rolling Averages (`rolling_7`, `rolling_28`)**: Test RMSE increased by **+1.84 units**, demonstrating that smoothed multi-week trends provide crucial stabilizing context.
- **Removing Lag Features (`lag_1`, `lag_7`)**: Test RMSE increased by **+1.12 units**, confirming that immediate daily momentum carries predictive value.

---

## Part 5: Inventory Optimization Integration (Practical 05)

The ML demand forecast ($\hat{d}$) directly drives supply chain safety stock and replenishment rules:

1. **Lead-Time Demand (LTD)**:
   $$\text{LTD} = \hat{d} \times L$$
2. **Safety Stock (SS)** at 95% service level ($Z = 1.65$):
   $$\text{SS} = 1.65 \times \sigma_d \times \sqrt{L}$$
3. **Reorder Point (ROP)**:
   $$\text{ROP} = \text{LTD} + \text{SS}$$
4. **Actionable Replenishment Trigger**:
   - If $\text{Current Stock} \le \text{ROP}$: Trigger purchase order for quantity $Q = (\text{ROP} + \text{SS}) - \text{Current Stock}$.
   - If $\text{Current Stock} > \text{ROP}$: Stock is optimal; suppress purchase orders to minimize holding costs.

---

## Part 6: Academic Limitations for Defense

1. **Stationarity & Exogenous Shocks**: The model assumes historical demand patterns repeat. Macroeconomic events (pandemics, chip shortages) require continuous drift monitoring (PSI) to detect covariate shift.
2. **Uncensored Demand vs Observed Sales**: Historical sales represent fulfilled demand. If a store runs out of stock, recorded sales drop to zero, censoring true unconstrained customer demand. In production, censored demand adjustment is recommended.
3. **Point Forecasts vs Probabilistic Modeling**: While we compute 95% uncertainty intervals from residual variance ($\hat{y} \pm 1.96 \cdot \text{RMSE}$), dedicated quantile regression (predicting 10th, 50th, and 90th percentiles) would provide asymmetric risk profiles for high-margin vs low-margin items.

---

## Part 7: Viva Voce Defense Questions & Model Answers

### Q1: What dataset did you use, and why is it credible?
**Answer**: We used the 2019 Electronics Sales Dataset containing 186,850 historical purchase transactions from an omnichannel electronics retailer across all 12 calendar months of 2019. It contains real customer purchase dates, prices, quantities, and real branded products (MacBook Pro, iPhone, 4K Monitors, Charging Cables), published openly under the CC BY 4.0 license.

### Q2: How did you ensure there is no data leakage in your time-series features?
**Answer**: Data leakage was strictly prevented by two controls:
1. **Temporal Lags**: All lag (`lag_1`, `lag_7`) and rolling (`rolling_7`, `rolling_28`) features were calculated by shifting the series strictly backward using `.shift(1)`. No future or contemporaneous target values enter the feature vector.
2. **Chronological Splitting**: We split our dataset temporally (Jan-Sep for Training, Oct-Mid Nov for Validation, Mid Nov-Dec for Testing). No random shuffling (`train_test_split(shuffle=False)`) was allowed.

### Q3: Why is WAPE preferred over MAPE for retail sales forecasting?
**Answer**: MAPE (Mean Absolute Percentage Error) computes $\frac{|y - \hat{y}|}{y}$. When actual daily demand is small or zero (e.g., high-value items like LG Washing Machines selling 0 or 1 unit on some days), division by zero or near-zero causes MAPE to explode toward infinity. WAPE (Weighted Absolute Percentage Error), defined as $\frac{\sum |y - \hat{y}|}{\sum y}$, divides total absolute error by total actual demand volume, providing a well-behaved, scale-independent percentage error.

### Q4: Why did HistGradientBoostingRegressor outperform Random Forest and Ridge Regression?
**Answer**: HistGradientBoostingRegressor bins continuous features into 256 discrete histograms, allowing fast non-linear gradient-boosted tree building. It naturally captures complex interactions (such as the combined non-linear effect of weekday surges, monthly holiday seasonality, and rolling demand momentum) while resisting overfitting through shrinkage (learning rate $\eta = 0.08$) and maximum leaf constraints.

### Q5: How do your ML predictions connect to real inventory management?
**Answer**: The ML model emits predicted daily demand ($\hat{d}$). In `05_Inventory_Optimization.ipynb` and `backend/services/forecast.py`, this predicted demand is multiplied by supplier lead time $L$ to compute Lead-Time Demand. We add Safety Stock derived from demand volatility ($\sigma_d$) to calculate the Reorder Point ($\text{ROP} = \hat{d} \cdot L + 1.65 \sigma_d \sqrt{L}$). When on-hand stock falls below ROP, the system automatically triggers replenishment recommendations.
