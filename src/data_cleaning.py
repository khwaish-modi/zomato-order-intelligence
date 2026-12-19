import pandas as pd


# Load raw orders data
orders = pd.read_csv("data/orders.csv")


print("Original shape:")
print(orders.shape)


# Remove duplicate rows
orders = orders.drop_duplicates()

print("\nAfter removing duplicates:")
print(orders.shape)


# Handle missing values

# Fill missing rider load with median value
orders["rider_load"] = orders["rider_load"].fillna(
    orders["rider_load"].median()
)


# Fill missing weather with most common value
orders["weather"] = orders["weather"].fillna(
    orders["weather"].mode()[0]
)

# Fill missing distance with median
orders["distance_km"] = orders["distance_km"].fillna(
    orders["distance_km"].median()
)


# Fill missing preparation time with median
orders["prep_time_min"] = orders["prep_time_min"].fillna(
    orders["prep_time_min"].median()
)
print("\nMissing values after cleaning:")
print(orders.isnull().sum())

# Fix city names

orders["city"] = (
    orders["city"]
    .str.strip()
    .str.title()
)

# Standardize Bangalore name
orders["city"] = orders["city"].replace(
    "Bangalore",
    "Bengaluru"
)


# Fix invalid distance values
orders.loc[
    orders["distance_km"] < 0,
    "distance_km"
] = orders["distance_km"].median()


# Fix zero item orders
orders.loc[
    orders["items"] <= 0,
    "items"
] = 1

# Convert order value to numeric

orders["order_value_inr"] = (
    orders["order_value_inr"]
    .str.replace("INR ", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

# Save cleaned data

orders.to_csv(
    "data/orders_cleaned.csv",
    index=False
)

print("\nCleaned dataset saved!")