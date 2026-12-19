import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


# -------------------------------
# Load raw data
# -------------------------------

orders = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

print("Raw rows:", len(orders))


# -------------------------------
# Cleaning
# -------------------------------

# Step 1: Remove duplicates

orders = orders.drop_duplicates(
    keep="first"
)


# Step 2: Standardize strings

orders["city"] = (
    orders["city"]
    .str.strip()
    .str.title()
)

orders["city"] = orders["city"].replace(
    "Bangalore",
    "Bengaluru"
)


orders["weather"] = orders["weather"].replace(
    "NA",
    np.nan
)


# Step 3: Correct types

orders["order_value_inr"] = (
    orders["order_value_inr"]
    .str.replace("INR ", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)


# Parse dates

orders["order_ts"] = orders["order_ts"].astype(object)

year_first = orders["order_ts"].str.contains("-")


orders.loc[year_first, "order_ts"] = pd.to_datetime(
    orders.loc[year_first, "order_ts"],
    format="%Y-%m-%d %H:%M"
)


orders.loc[~year_first, "order_ts"] = pd.to_datetime(
    orders.loc[~year_first, "order_ts"],
    format="%d/%m/%Y %H:%M"
)


orders["order_ts"] = pd.to_datetime(
    orders["order_ts"]
)


# Step 4: Remove impossible values

orders = orders[
    orders["items"] >= 1
]

orders = orders[
    orders["distance_km"].isna()
    |
    (orders["distance_km"] > 0)
]


print("Cleaned rows:", len(orders))


# -------------------------------
# Train Test Split
# -------------------------------

train, test = train_test_split(
    orders,
    test_size=0.2,
    random_state=42,
    stratify=orders["cancelled"]
)


# -------------------------------
# Outlier Flagging
# -------------------------------

q1 = train["order_value_inr"].quantile(0.25)
q3 = train["order_value_inr"].quantile(0.75)

iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr


def add_outlier_flag(df):

    df = df.copy()

    df["is_value_outlier"] = (
        (df["order_value_inr"] < lower)
        |
        (df["order_value_inr"] > upper)
    ).astype(int)

    return df


train = add_outlier_flag(train)
test = add_outlier_flag(test)


print(
    "Train outliers:",
    train["is_value_outlier"].sum()
)

print(
    "Test outliers:",
    test["is_value_outlier"].sum()
)


# Save non-imputed split

train.to_csv(
    "data/train.csv",
    index=False
)

test.to_csv(
    "data/test.csv",
    index=False
)


# -------------------------------
# Imputation
# -------------------------------


numeric_cols = [
    "distance_km",
    "prep_time_min",
    "rider_load"
]


for col in numeric_cols:

    median = train[col].median()

    train[col] = train[col].fillna(median)

    test[col] = test[col].fillna(median)



weather_mode = train["weather"].mode()[0]


train["weather"] = train["weather"].fillna(
    weather_mode
)

test["weather"] = test["weather"].fillna(
    weather_mode
)



assert train.isna().sum().sum() == 0
assert test.isna().sum().sum() == 0



train.to_csv(
    "data/train_imputed.csv",
    index=False
)

test.to_csv(
    "data/test_imputed.csv",
    index=False
)


print("Imputation completed")
print("Train:", train.shape)
print("Test:", test.shape)