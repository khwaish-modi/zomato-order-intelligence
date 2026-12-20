import pandas as pd
import numpy as np


test = pd.read_csv(
    "data/test.csv"
)


# distance shift
test["distance_km"] = (
    test["distance_km"] + 4
)


# weather shift
np.random.seed(42)

current = (
    test["weather"]
    .fillna("missing")
)


target = 598

heavy_count = (
    current == "heavy_rain"
).sum()


need = target - heavy_count


eligible = test.index[
    current != "heavy_rain"
]


change = np.random.choice(
    eligible,
    size=need,
    replace=False
)


test.loc[
    change,
    "weather"
] = "heavy_rain"


test.to_csv(
    "data/test_shifted.csv",
    index=False
)


print(
    "Heavy rain count:",
    (
        test["weather"]
        =="heavy_rain"
    ).sum()
)