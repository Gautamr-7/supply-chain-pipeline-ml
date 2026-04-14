import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')


def load_data(path):
    df = pd.read_csv(path)
    df['order_date'] = pd.to_datetime(df['order_date'])
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def check_missing(df):
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("No missing values found")
        return
    print("\nMissing values:")
    print(missing)
    print(f"Total missing: {missing.sum()} ({(missing.sum() / (df.shape[0] * df.shape[1]) * 100):.2f}% of dataset)\n")


def handle_missing(df):
    df['unit_price'].fillna(df.groupby('product_category')['unit_price'].transform('median'), inplace=True)
    df['distance_km'].fillna(df['distance_km'].median(), inplace=True)
    df['warehouse_stock'].fillna(0, inplace=True)

    remaining = df.isnull().sum().sum()
    if remaining > 0:
        df.dropna(inplace=True)
        print(f"Dropped rows with remaining nulls — {remaining} values removed")

    print(f"After handling missing: {df.shape[0]} rows remain")
    return df


def remove_outliers(df, columns):
    initial = len(df)
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df = df[(df[col] >= lower) & (df[col] <= upper)]

    removed = initial - len(df)
    print(f"Outlier removal: dropped {removed} rows across {columns}")
    return df.reset_index(drop=True)


def feature_engineering(df):
    df['order_value'] = df['order_quantity'] * df['unit_price']
    df['delay_days'] = df['actual_days'] - df['promised_days']
    df['is_delayed'] = (df['delay_days'] > 0).astype(int)
    df['stock_to_order_ratio'] = df['warehouse_stock'] / (df['order_quantity'] + 1)

    df['order_month'] = df['order_date'].dt.month
    df['order_dayofweek'] = df['order_date'].dt.dayofweek
    df['is_weekend'] = (df['order_dayofweek'] >= 5).astype(int)

    print(f"Delay rate: {df['is_delayed'].mean() * 100:.1f}%")
    print(f"Avg delay when late: {df[df['is_delayed'] == 1]['delay_days'].mean():.2f} days")
    return df


def encode_categoricals(df):
    cat_cols = ['warehouse', 'product_category', 'carrier', 'weather_condition']
    le = LabelEncoder()
    for col in cat_cols:
        df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
    return df


def normalize_features(df, columns):
    scaler = MinMaxScaler()
    df[columns] = scaler.fit_transform(df[columns])
    return df, scaler


def run_pipeline(input_path, output_path):
    print("=" * 50)
    print("Supply Chain Data Pipeline")
    print("=" * 50)

    df = load_data(input_path)
    check_missing(df)

    df = handle_missing(df)
    df = remove_outliers(df, ['order_quantity', 'unit_price'])
    df = feature_engineering(df)
    df = encode_categoricals(df)

    scale_cols = ['distance_km', 'order_value', 'warehouse_stock', 'stock_to_order_ratio']
    df, _ = normalize_features(df, scale_cols)

    df.drop(columns=['order_id', 'order_date'], inplace=True)

    df.to_csv(output_path, index=False)
    print(f"\nProcessed data saved to {output_path}")
    print(f"Final shape: {df.shape}")
    print("=" * 50)
    return df


if __name__ == "__main__":
    run_pipeline('data/supply_chain_raw.csv', 'data/supply_chain_processed.csv')
