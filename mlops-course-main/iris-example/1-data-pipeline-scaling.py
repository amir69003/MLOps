import numpy as np
from sklearn.preprocessing import StandardScaler
import torch


# load datasets
npzfile = np.load("train-iris.npy")
X_train = npzfile["X_train"]
y_train = npzfile["y_train"]

npzfile = np.load("test-iris.npy")
X_test = npzfile["X_test"]
y_test = npzfile["y_test"]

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
