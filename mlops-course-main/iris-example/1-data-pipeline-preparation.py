import pandas as pd


# load datasets
df = pd.read_csv("iris.csv")

# encode classes
df["variety"] = df["variety"].map({"Setosa": 0, "Versicolor": 1, "Virginica": 2})

df.to_csv("prepared-iris.csv", encoding="utf-8", index=False, header=True)
