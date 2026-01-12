# load library required for this notebook
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# load datasets
df = pd.read_csv("iris.csv")

# encode classes
df["variety"] = df["variety"].map({"Setosa": 0, "Versicolor": 1, "Virginica": 2})

# create X and y
X = df.drop(["variety"], axis=1).values
y = df["variety"].values


# scale the input (based on the train only)
# split train and test datasets for training (with a fixed random_state &for reproducibility)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert from numpy to torch arrays
X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

d = {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}
torch.save(d, "iris-torch-dataset.pt")
