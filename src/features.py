import pandas as pd
import numpy as np


def build_features(df, freq_counts):
    df = df.copy()

    # Merge restaurant information
    restaurants = pd.read_csv("data/restaurants.csv")

    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left"
    )

    # Extract hour from timestamp
    df["order_ts"] = pd.to_datetime(df["order_ts"])

    df["hour"] = df["order_ts"].dt.hour

    # Peak hour flag (19 to 21)
    df["peak_hour"] = df["hour"].between(19, 21).astype(int)

    # Cyclical hour encoding
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # Restaurant frequency encoding
    df["restaurant_frequency"] = (
        df["restaurant_id"]
        .map(freq_counts)
        .fillna(0)
    )

    # Rain indicator
    df["is_rain"] = (
        df["weather"]
        .isin(["rain", "heavy_rain"])
        .astype(int)
    )

    # Interaction feature
    df["distance_rain_interaction"] = (
        df["distance_km"] *
        df["is_rain"]
    )

    # Value outlier feature
    df["is_value_outlier"] = (
        df["order_value_inr"] >
        df["order_value_inr"].quantile(0.95)
    ).astype(int)

    # Binned feature
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[-1, 3, 8, np.inf],
        labels=[
            "short",
            "medium",
            "long"
        ]
    )

    return df