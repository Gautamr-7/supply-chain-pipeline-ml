# Supply Chain Data Pipeline

An end-to-end data preprocessing and analysis pipeline built on a logistics/transit dataset. The pipeline handles real-world data quality issues and prepares the data for ML-based delay prediction.

Built as part of the **Hack2Skill Smart Supply Chains Challenge 2026**.

---

## What it does

- Generates a synthetic supply chain dataset (orders, warehouses, carriers, delivery times)
- Cleans missing values using category-aware imputation
- Detects and removes outliers using IQR
- Engineers features like delay days, order value, stock-to-order ratio
- Encodes categoricals and normalizes numeric features
- Trains a delay prediction model (Logistic Regression + Random Forest)

---

## Project Structure

```
supply-chain-pipeline/
├── data/
│   ├── generate_data.py        # generates synthetic dataset
│   ├── supply_chain_raw.csv    # raw data (after generation)
│   └── supply_chain_processed.csv
├── pipeline.py                 # preprocessing pipeline
├── eda.py                      # exploratory analysis + plots
├── model.py                    # delay prediction model
├── requirements.txt
└── README.md
```

---

## How to run

```bash
pip install -r requirements.txt

# Step 1 — generate dataset
python data/generate_data.py

# Step 2 — run the pipeline
python pipeline.py

# Step 3 — explore the data
python eda.py

# Step 4 — train the model
python model.py
```

---

## Dataset features

| Column | Description |
|---|---|
| order_id | Unique order identifier |
| warehouse | Dispatch location |
| product_category | Type of product |
| carrier | Logistics partner |
| order_quantity | Units ordered |
| unit_price | Price per unit |
| distance_km | Delivery distance |
| warehouse_stock | Stock at time of order |
| weather_condition | Weather during transit |
| promised_days | Committed delivery time |
| actual_days | Actual delivery time |

---

## Pipeline steps

**Missing value handling**
- `unit_price` — filled with category median
- `distance_km` — filled with overall median
- `warehouse_stock` — filled with 0 (out of stock assumption)

**Outlier removal**
- IQR method on `order_quantity` and `unit_price`
- Removed ~1.5% of rows

**Feature engineering**
- `delay_days` = actual_days - promised_days
- `is_delayed` = binary target (1 if delayed)
- `order_value` = quantity × unit_price
- `stock_to_order_ratio` = stock / (quantity + 1)
- Month, day of week, weekend flag from order date

---

## Results

Random Forest outperformed Logistic Regression on delay prediction.

Top features by importance: `distance_km`, `weather_condition`, `promised_days`, `carrier`, `warehouse_stock`

---

## Tech stack

Python · Pandas · NumPy · Scikit-learn · Matplotlib
