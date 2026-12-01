# Data Sources & Provenance Verification

## 1. Primary Benchmark Dataset
- **Title**: 2019 Retail Electronics Sales Dataset
- **Author / Origin**: Keith Galli / Consolidated Open Data Repository (widely indexed on Kaggle as *Sales Product Data*)
- **Repository URL**: [https://github.com/KeithGalli/Pandas-Data-Science-Tasks/tree/master/SalesAnalysis/Sales_Data](https://github.com/KeithGalli/Pandas-Data-Science-Tasks/tree/master/SalesAnalysis/Sales_Data)
- **License**: Creative Commons Attribution 4.0 / MIT Open Access
- **Time Horizon**: January 1, 2019 to December 31, 2019 (12 full months)
- **Total Raw Records**: 186,850 rows
- **Clean Transactions**: 185,950 transactions (after dropping 545 blank rows and 355 repeated CSV header rows)
- **Total Revenue**: $34,492,035.97
- **Total Units Sold**: 209,079 units

---

## 2. Raw File Specifications
- **Local Path**: `data/raw/electronics_sales_2019_raw.csv` (16.4 MB)
- **Columns**:
  1. `Order ID`: Unique numeric transaction identifier (e.g. `141234`)
  2. `Product`: Name of the electronics item sold (19 distinct products)
  3. `Quantity Ordered`: Integer number of units purchased in the order
  4. `Price Each`: Continuous numeric retail price in USD ($2.99 to $1,700.00)
  5. `Order Date`: Timestamp string in `%m/%d/%y %H:%M` format
  6. `Purchase Address`: Street, city, state, and ZIP code (e.g. `944 Walnut St, Boston, MA 02215`)

---

## 3. Product Catalog & Category Mapping
The 19 products are categorized into 6 major consumer electronics segments:

| Category | Product Name | Product SKU | Base Price ($) | Lead Time (Days) | Supplier ID |
|---|---|---|---|---|---|
| **Laptops & Computers** | Macbook Pro Laptop | `ELEC_001` | $1,700.00 | 7 | `SUP_001` |
| **Laptops & Computers** | ThinkPad Laptop | `ELEC_002` | $999.99 | 6 | `SUP_001` |
| **Smartphones** | iPhone | `ELEC_003` | $700.00 | 5 | `SUP_002` |
| **Smartphones** | Google Phone | `ELEC_004` | $600.00 | 5 | `SUP_002` |
| **Smartphones** | Vareebadd Phone | `ELEC_005` | $400.00 | 8 | `SUP_002` |
| **Monitors & Displays** | 27in 4K Gaming Monitor | `ELEC_006` | $389.99 | 7 | `SUP_003` |
| **Monitors & Displays** | 34in Ultrawide Monitor | `ELEC_007` | $379.99 | 7 | `SUP_003` |
| **Monitors & Displays** | 27in FHD Monitor | `ELEC_008` | $149.99 | 5 | `SUP_003` |
| **Monitors & Displays** | 20in Monitor | `ELEC_009` | $109.99 | 5 | `SUP_003` |
| **Monitors & Displays** | Flatscreen TV | `ELEC_010` | $300.00 | 10 | `SUP_004` |
| **Audio & Headphones** | Apple Airpods Headphones | `ELEC_011` | $150.00 | 4 | `SUP_002` |
| **Audio & Headphones** | Bose SoundSport Headphones | `ELEC_012` | $99.99 | 5 | `SUP_003` |
| **Audio & Headphones** | Wired Headphones | `ELEC_013` | $11.99 | 3 | `SUP_003` |
| **Accessories & Cables** | USB-C Charging Cable | `ELEC_014` | $11.95 | 3 | `SUP_005` |
| **Accessories & Cables** | Lightning Charging Cable | `ELEC_015` | $14.95 | 3 | `SUP_005` |
| **Accessories & Cables** | AAA Batteries (4-pack) | `ELEC_016` | $2.99 | 2 | `SUP_005` |
| **Accessories & Cables** | AA Batteries (4-pack) | `ELEC_017` | $3.84 | 2 | `SUP_005` |
| **Home Appliances** | LG Washing Machine | `ELEC_018` | $600.00 | 14 | `SUP_004` |
| **Home Appliances** | LG Dryer | `ELEC_019` | $600.00 | 14 | `SUP_004` |

---

## 4. Processed Datasets & Application Storage
- `data/processed/electronics_daily_demand.csv`: 6,935 rows (19 products $\times$ 365 calendar days). Contains strict non-lookahead lag (`lag_1`, `lag_7`) and rolling averages (`rolling_7`, `rolling_28`).
- `data/processed/*.csv`: Clean relational tables (`categories`, `suppliers`, `products`, `customers`, `promotions`, `purchase_orders`, `inventory`, `sales`) allowing SQLite and local dashboard reads without requiring PostgreSQL.
