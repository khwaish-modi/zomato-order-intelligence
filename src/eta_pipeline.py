import pandas as pd
import numpy as np

from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


from features import build_features


def create_eta_pipeline(freq_counts, drop_first=True):

    feature_builder = FunctionTransformer(
        build_features,
        kw_args={
            "freq_counts": freq_counts
        }
    )


    numeric_features = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "rating",
        "avg_prep_min",
        "restaurant_frequency",
        "hour",
        "hour_sin",
        "hour_cos",
        "distance_rain_interaction"
    ]


    categorical_features = [
        "city",
        "weather",
        "payment_mode",
        "promo_used",
        "cuisine",
        "price_tier",
        "distance_band"
    ]


    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])


    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                drop="first" if drop_first else None,
                handle_unknown="ignore"
            )
        )
    ])


    preprocessor = ColumnTransformer([
        (
            "num",
            numeric_pipeline,
            numeric_features
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_features
        )
    ])


    pipeline = Pipeline([
        (
            "features",
            feature_builder
        ),
        (
            "preprocessor",
            preprocessor
        )
    ])

    return pipeline