import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')


FEATURES = [
    'distance_km', 'order_quantity', 'promised_days',
    'warehouse_stock', 'order_month', 'order_dayofweek', 'is_weekend',
    'warehouse_encoded', 'product_category_encoded',
    'carrier_encoded', 'weather_condition_encoded'
]


def load_processed(path='data/supply_chain_processed.csv'):
    df = pd.read_csv(path)
    if 'is_delayed' not in df.columns:
        raise ValueError("Run pipeline.py first to generate processed data")
    return df


def split(df):
    X = df[FEATURES]
    y = df['is_delayed']
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    print(f"\n{'='*40}")
    print(f"Model: {name}")
    print('='*40)
    print(classification_report(y_test, preds, target_names=['On Time', 'Delayed']))

    cm = confusion_matrix(y_test, preds)
    print("Confusion Matrix:")
    print(cm)


def feature_importance(model, feature_names):
    if not hasattr(model, 'feature_importances_'):
        return
    importance = pd.Series(model.feature_importances_, index=feature_names)
    print("\nTop features:")
    print(importance.sort_values(ascending=False).head(7).round(4))


def run():
    df = load_processed()
    X_train, X_test, y_train, y_test = split(df)
    print(f"Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
    print(f"Delay rate in train: {y_train.mean() * 100:.1f}%")

    lr = LogisticRegression(max_iter=500)
    lr.fit(X_train, y_train)
    evaluate("Logistic Regression", lr, X_test, y_test)

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    evaluate("Random Forest", rf, X_test, y_test)
    feature_importance(rf, FEATURES)


if __name__ == "__main__":
    run()
