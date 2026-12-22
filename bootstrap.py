import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from data import make_iris

df = make_iris()
x = df[df["species"] == "versicolor"]["petal_length"].to_numpy()
n = len(x)
print("n =", n, "среднее =", x.mean(), "медиана =", np.median(x))

rng = np.random.default_rng(67)
means = []
medians = []
for i in range(1000):
    s = rng.choice(x, size=n, replace=True)
    means.append(s.mean())
    medians.append(np.median(s))
res = pd.DataFrame({"mean": means, "median": medians})
res.to_csv("data/bootstrap.csv", index=False)
print(res.describe())
print("разных медиан:", res["median"].nunique())

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
axes[0].hist(means, bins=30, edgecolor="black")
axes[0].axvline(x.mean(), color="red", label="среднее выборки")
axes[0].set_title("Средние 1000 бутстреп-выборок")
axes[1].hist(medians, bins=30, edgecolor="black")
axes[1].axvline(np.median(x), color="red", label="медиана выборки")
axes[1].set_title("Медианы 1000 бутстреп-выборок")
for ax in axes:
    ax.set_xlabel("petal_length, см")
    ax.set_ylabel("число бутстреп-выборок")
    ax.legend()
fig.suptitle("Бутстреп для petal_length, вид versicolor")
fig.tight_layout()
fig.savefig("results/png/9_bootstrap.png")
