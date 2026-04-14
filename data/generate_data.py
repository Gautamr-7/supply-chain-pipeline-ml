import pandas as pd
import numpy as np

np.random.seed(42)
n = 2000

warehouses = ['Mumbai', 'Delhi', 'Chennai', 'Kolkata', 'Hyderabad']
categories = ['Electronics', 'Apparel', 'Food', 'Pharma', 'Automotive']
carriers = ['BlueDart', 'Delhivery', 'DTDC', 'Ecom Express']
weather = ['Clear', 'Rain', 'Fog', 'Storm']

df = pd.DataFrame({
    'order_id': [f'ORD{str(i).zfill(5)}' for i in range(1, n+1)],
    'warehouse': np.random.choice(warehouses, n),
    'product_category': np.random.choice(categories, n),
    'carrier': np.random.choice(carriers, n),
    'order_quantity': np.random.randint(1, 200, n),
    'unit_price': np.round(np.random.uniform(50, 5000, n), 2),
    'distance_km': np.random.randint(50, 2500, n),
    'warehouse_stock': np.random.randint(0, 1000, n),
    'weather_condition': np.random.choice(weather, n, p=[0.5, 0.25, 0.15, 0.1]),
    'promised_days': np.random.randint(1, 10, n),
    'actual_days': None
})

# actual delivery days influenced by distance, weather, carrier
delay_factor = (df['distance_km'] / 500).values
weather_map = {'Clear': 0, 'Rain': 1, 'Fog': 1.5, 'Storm': 3}
weather_impact = df['weather_condition'].map(weather_map).values

df['actual_days'] = np.round(
    df['promised_days'] + delay_factor + weather_impact + np.random.normal(0, 1, n)
).clip(1).astype(int)

# inject some missing values
for col in ['warehouse_stock', 'unit_price', 'distance_km']:
    mask = np.random.rand(n) < 0.05
    df.loc[mask, col] = np.nan

# inject some outliers
outlier_idx = np.random.choice(n, 30, replace=False)
df.loc[outlier_idx, 'order_quantity'] = np.random.randint(5000, 10000, 30)

df['order_date'] = pd.date_range('2023-01-01', periods=n, freq='8h')

df.to_csv('data/supply_chain_raw.csv', index=False)
print(f"Dataset saved — {n} rows, {df.shape[1]} columns")
print(df.head())
