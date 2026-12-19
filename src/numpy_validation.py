import pandas as pd
import numpy as np


# Load same imputed training data used in Task 5

train = pd.read_csv(
    "data/train_merged.csv"
)


# Load pandas results for comparison

pandas_delay = pd.read_csv(
    "reports/city_delay_percentage.csv"
)

pandas_weather = pd.read_csv(
    "reports/city_weather_statistics.csv"
)


# Convert required columns to NumPy arrays

delivery_time = train["delivery_time_min"].to_numpy()

cities = train["city"].to_numpy()

weather = train["weather"].to_numpy()


# -----------------------------
# Part (a)
# Percentage orders above 60 min
# -----------------------------


unique_cities = [
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
]


numpy_delay_results = []


for city in unique_cities:

    mask = cities == city

    percentage = (
        np.mean(
            delivery_time[mask] > 60
        )
        * 100
    )

    numpy_delay_results.append(
        percentage
    )


numpy_delay = pd.DataFrame(
    {
        "city": unique_cities,
        "percentage_above_60": numpy_delay_results
    }
)


print("\nNumPy Delay Percentage")
print(numpy_delay)


# Compare with pandas

pandas_delay_sorted = (
    pandas_delay
    .set_index("city")
    .loc[unique_cities]
    .reset_index()
)


delay_difference = np.max(
    np.abs(
        numpy_delay["percentage_above_60"].values
        -
        pandas_delay_sorted["percentage_above_60"].values
    )
)


print(
    "\nMaximum delay difference:",
    delay_difference
)


assert delay_difference < 1e-6



# -----------------------------
# Part (b)
# 5 x 3 Mean Delivery Matrix
# -----------------------------


unique_weather = [
    "clear",
    "rain",
    "heavy_rain"
]


numpy_matrix = np.zeros(
    (
        len(unique_cities),
        len(unique_weather)
    )
)


for i, city in enumerate(unique_cities):

    for j, condition in enumerate(unique_weather):

        mask = (
            (cities == city)
            &
            (weather == condition)
        )

        numpy_matrix[i, j] = np.mean(
            delivery_time[mask]
        )


print("\nNumPy Delivery Matrix")

print(numpy_matrix)


# Convert pandas table to matrix

pandas_matrix = (
    pandas_weather
    .pivot(
        index="city",
        columns="weather",
        values="mean_delivery_time"
    )
    .reindex(unique_cities)
    [unique_weather]
    .values
)


matrix_difference = np.max(
    np.abs(
        numpy_matrix -
        pandas_matrix
    )
)


print(
    "\nMaximum matrix difference:",
    matrix_difference
)


assert matrix_difference < 1e-6


print(
    "\nNumPy validation completed successfully!"
)