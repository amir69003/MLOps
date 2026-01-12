import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# load datasets
df = pd.read_csv("prepared-iris.csv")

# create X and y
X = df.drop(["variety"], axis=1).values
y = df["variety"].values

# split train and test datasets for training (with a fixed random_state &for reproducibility)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

# save the files
with open("train-iris.npy", "wb") as f:
    np.savez(f, X_train=X_train, y_train=y_train)

with open("test-iris.npy", "wb") as f:
    np.savez(f, X_test=X_test, y_test=y_test)
