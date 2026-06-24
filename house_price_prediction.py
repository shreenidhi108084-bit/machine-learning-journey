import pandas as pd
from sklearn.linear_model import LinearRegression

# Dataset
data = {
    "Area": [1000, 1500, 2000, 2500, 3000],
    "Price": [200000, 300000, 400000, 500000, 600000]
}

df = pd.DataFrame(data)

X = df[["Area"]]
y = df["Price"]

model = LinearRegression()
model.fit(X, y)

area = float(input("Enter area in sq ft: "))

predicted_price = model.predict([[area]])

print("Predicted Price =", predicted_price[0])
