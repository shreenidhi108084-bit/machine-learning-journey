import pandas as pd
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

df = pd.read_csv("Titanic-Dataset.csv")

# Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Encode Sex column
encoder = LabelEncoder()
df["Sex"] = encoder.fit_transform(df["Sex"])

# One Hot Encoding
df = pd.get_dummies(df, columns=["Embarked"])

# Age distribution
plt.hist(df["Age"], bins=20)
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.title("Age Distribution")
plt.show()

# Save cleaned dataset
df.to_csv("cleaned_titanic.csv", index=False)

print("Cleaned dataset saved successfully!")
