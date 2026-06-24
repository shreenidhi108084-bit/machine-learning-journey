import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("Titanic-Dataset.csv")

# Fill missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Label Encoding
encoder = LabelEncoder()
df["Sex"] = encoder.fit_transform(df["Sex"])

# One Hot Encoding
df = pd.get_dummies(df, columns=["Embarked"])

print(df.head())
