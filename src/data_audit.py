import pandas as pd

# Loading datasets
orders = pd.read_csv("data/orders.csv")
customers = pd.read_csv("data/customers.csv")
restaurants = pd.read_csv("data/restaurants.csv")


# Dataset size
print("Orders Shape:", orders.shape)
print("Customers Shape:", customers.shape)
print("Restaurants Shape:", restaurants.shape)


# First 5 rows
print("\n----- Orders Preview -----")
print(orders.head())


print("\n----- Customers Preview -----")
print(customers.head())


print("\n----- Restaurants Preview -----")
print(restaurants.head())


# Information about columns
print("\n----- Orders Information -----")
orders.info()


# Missing values
print("\n----- Missing Values in Orders -----")
print(orders.isnull().sum())


# Duplicate rows
print("\n----- Duplicate Rows -----")
print("Orders duplicates:", orders.duplicated().sum())
print("Customers duplicates:", customers.duplicated().sum())
print("Restaurants duplicates:", restaurants.duplicated().sum())