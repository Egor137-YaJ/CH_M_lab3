import numpy as np
import pandas as pd
from data import make_synthetic, make_iris, FEATURES, SPECIES


def describe(x):
    x = np.asarray(x)
    q1 = np.quantile(x, 0.25)
    q3 = np.quantile(x, 0.75)
    res = {}
    res["n"] = len(x)
    res["min"] = x.min()
    res["max"] = x.max()
    res["mean"] = x.mean()
    res["median"] = np.median(x)
    res["std"] = x.std(ddof=1)
    res["Q0.25"] = q1
    res["Q0.75"] = q3
    res["R"] = x.max() - x.min()
    res["IQR"] = q3 - q1
    return res


def summary_table():
    A, B, C = make_synthetic()
    df = make_iris()
    rows = {}
    rows["A"] = describe(A)
    rows["B"] = describe(B)
    rows["C"] = describe(C)
    for f in FEATURES:
        rows[f] = describe(df[f])
    return pd.DataFrame(rows).T


def petal_by_species():
    df = make_iris()
    rows = {}
    for s in SPECIES:
        x = df[df["species"] == s]["petal_length"].to_numpy()
        rows[s] = {"n": len(x), "mean": x.mean(), "median": np.median(x), "std": x.std(ddof=1)}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    table = summary_table()
    print(table.round(3))
    print()
    print(petal_by_species().round(3))
    print()
    A, B, C = make_synthetic()
    s = np.sort(A)
    print("первые 5:", s[:5].round(3))
    print("последние 5:", s[-5:].round(3))
    print("наибольшее std:", table.loc[["A", "B", "C"], "std"].idxmax())
    print("наибольший IQR у Iris:", table.loc[FEATURES, "IQR"].idxmax())
