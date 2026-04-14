import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


def load(path='data/supply_chain_raw.csv'):
    df = pd.read_csv(path)
    df['order_date'] = pd.to_datetime(df['order_date'])
    return df


def basic_stats(df):
    print("\n--- Shape ---")
    print(df.shape)

    print("\n--- Data Types ---")
    print(df.dtypes)

    print("\n--- Numeric Summary ---")
    print(df.describe().round(2))

    print("\n--- Categorical Distributions ---")
    for col in ['warehouse', 'product_category', 'carrier', 'weather_condition']:
        print(f"\n{col}:")
        print(df[col].value_counts())


def delay_analysis(df):
    df['delay_days'] = df['actual_days'] - df['promised_days']

    print("\n--- Delay Analysis ---")
    print(f"Orders delayed: {(df['delay_days'] > 0).sum()} / {len(df)}")
    print(f"Avg delay: {df['delay_days'].mean():.2f} days")

    print("\nAvg delay by carrier:")
    print(df.groupby('carrier')['delay_days'].mean().sort_values(ascending=False).round(2))

    print("\nAvg delay by weather:")
    print(df.groupby('weather_condition')['delay_days'].mean().sort_values(ascending=False).round(2))


def plot_overview(df):
    df['delay_days'] = df['actual_days'] - df['promised_days']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Supply Chain Overview', fontsize=14)

    # delay distribution
    axes[0, 0].hist(df['delay_days'], bins=30, color='steelblue', edgecolor='white')
    axes[0, 0].set_title('Delay Distribution (days)')
    axes[0, 0].set_xlabel('Days delayed')
    axes[0, 0].axvline(0, color='red', linestyle='--', linewidth=1)

    # delays by category
    cat_delay = df.groupby('product_category')['delay_days'].mean().sort_values()
    axes[0, 1].barh(cat_delay.index, cat_delay.values, color='coral')
    axes[0, 1].set_title('Avg Delay by Product Category')
    axes[0, 1].set_xlabel('Days')

    # order quantity distribution
    axes[1, 0].hist(df['order_quantity'], bins=40, color='mediumseagreen', edgecolor='white')
    axes[1, 0].set_title('Order Quantity Distribution')
    axes[1, 0].set_xlabel('Quantity')

    # weather impact
    weather_delay = df.groupby('weather_condition')['delay_days'].mean().sort_values(ascending=False)
    axes[1, 1].bar(weather_delay.index, weather_delay.values, color='mediumpurple')
    axes[1, 1].set_title('Avg Delay by Weather')
    axes[1, 1].set_xlabel('Weather')
    axes[1, 1].set_ylabel('Days')

    plt.tight_layout()
    plt.savefig('data/eda_overview.png', dpi=150)
    print("Plot saved to data/eda_overview.png")
    plt.show()


if __name__ == "__main__":
    df = load()
    basic_stats(df)
    delay_analysis(df)
    plot_overview(df)
