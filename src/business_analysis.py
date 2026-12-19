import pandas as pd


# Load data

train = pd.read_csv(
    "data/train_imputed.csv"
)

restaurants = pd.read_csv(
    "data/restaurants.csv"
)

customers = pd.read_csv(
    "data/customers.csv"
)


# Remove duplicate city column before merge

customers = customers.drop(
    "city",
    axis=1
)


# Merge restaurants

merged = train.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant"
)


# Merge customers

merged = merged.merge(
    customers,
    on="customer_id",
    how="left",
    indicator="_merge_customer"
)


# Assertions

assert not any(
    merged["_merge_restaurant"] == "left_only"
)

assert not any(
    merged["_merge_customer"] == "left_only"
)


print("Merge successful!")
print("Merged shape:", merged.shape)


# -------------------------
# Table 1:
# City and Weather Analysis
# -------------------------

city_weather_stats = (
    merged
    .groupby(
        ["city", "weather"]
    )
    .agg(
        mean_delivery_time=(
            "delivery_time_min",
            "mean"
        ),
        order_count=(
            "order_id",
            "count"
        ),
        cancellation_rate=(
            "cancelled",
            "mean"
        )
    )
    .reset_index()
)


print("\nCity Weather Statistics")
print(city_weather_stats)


city_weather_stats.to_csv(
    "reports/city_weather_statistics.csv",
    index=False
)


# -------------------------
# Table 2:
# Delivery above 60 minutes
# -------------------------


merged["above_60"] = (
    merged["delivery_time_min"] > 60
)


city_delay = (
    merged
    .groupby("city")
    ["above_60"]
    .mean()
    .reset_index()
)


city_delay["percentage_above_60"] = (
    city_delay["above_60"] * 100
)


city_delay = city_delay.drop(
    "above_60",
    axis=1
)


print("\nCity Delay Percentage")
print(city_delay)


city_delay.to_csv(
    "reports/city_delay_percentage.csv",
    index=False
)


# Save merged file

merged.to_csv(
    "data/train_merged.csv",
    index=False
)


print("\nBusiness analysis completed!")