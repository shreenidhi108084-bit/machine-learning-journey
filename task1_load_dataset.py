import pandas as pd

df = pd.read_csv("Titanic-Dataset.csv")

print("First 10 rows:")
print(df.head(10))

print("\nDataset Information:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())
