import pandas as pd

# Load cleaned data
orders = pd.read_csv("data/orders_cleaned.csv")

print("Dataset Shape:")
print(orders.shape)


print("\nMissing Values:")
print(orders.isnull().sum())


print("\nDuplicate Rows:")
print(orders.duplicated().sum())


print("\nNegative Values Check:")

print("Negative distance:",
      (orders["distance_km"] < 0).sum())

print("Zero items:",
      (orders["items"] <= 0).sum())


print("\nUnique Cities:")
print(orders["city"].unique())