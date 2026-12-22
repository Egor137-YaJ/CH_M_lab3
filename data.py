import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

SEED = 67


def make_synthetic():
    rng = np.random.default_rng(SEED)
    A = rng.normal(0, 1, 1000)
    B = rng.uniform(-3, 3, 1000)
    C1 = rng.normal(-2, 0.5, 500)
    C2 = rng.normal(2, 0.5, 500)
    C = np.concatenate([C1, C2])
    rng.shuffle(C)
    return A, B, C


def save_synthetic(A, B, C):
    os.makedirs("data", exist_ok=True)
    np.savetxt("data/A.csv", A)
    np.savetxt("data/B.csv", B)
    np.savetxt("data/C.csv", C)


def make_iris():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "target"]
    names = []
    for t in df["target"]:
        names.append(iris.target_names[t])
    df["species"] = names
    df = df.drop(columns="target")
    return df


FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
SPECIES = ["setosa", "versicolor", "virginica"]


if __name__ == "__main__":
    A, B, C = make_synthetic()
    save_synthetic(A, B, C)
    df = make_iris()
    print(df.head())
    print("размер:", df.shape)
    print(df.dtypes)
    print("пропуски:")
    print(df.isna().sum())
    print(df["species"].value_counts())
