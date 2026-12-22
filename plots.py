import os
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from data import make_synthetic, make_iris, FEATURES, SPECIES


def hist_mpl(samples, names, bins):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for i in range(3):
        x = samples[i]
        axes[i].hist(x, bins=bins, edgecolor="black")
        axes[i].axvline(x.mean(), color="red", label="среднее")
        axes[i].axvline(np.median(x), color="black", linestyle="--", label="медиана")
        axes[i].set_title(names[i])
        axes[i].set_xlabel("значение")
        axes[i].legend()
    axes[0].set_ylabel("число наблюдений")
    fig.suptitle("Гистограммы A, B, C (20 общих интервалов)")
    fig.tight_layout()
    fig.savefig("results/png/1_hist_ABC.png")


def hist_plotly(samples, names, bins):
    fig = make_subplots(rows=1, cols=3, subplot_titles=names, shared_yaxes=True)
    for i in range(3):
        x = samples[i]
        fig.add_trace(go.Histogram(x=x, xbins=dict(start=bins[0], end=bins[-1], size=bins[1] - bins[0]), showlegend=False), row=1, col=i + 1)
        fig.add_vline(x=x.mean(), line_color="red", row=1, col=i + 1)
        fig.add_vline(x=np.median(x), line_dash="dash", row=1, col=i + 1)
        fig.update_xaxes(title_text="значение", row=1, col=i + 1)
    fig.update_yaxes(title_text="число наблюдений", row=1, col=1)
    fig.update_layout(title="Гистограммы A, B, C (красная линия - среднее, пунктир - медиана)")
    fig.write_html("results/html/1_hist_ABC.html")


def scatter_mpl(df):
    plt.figure(figsize=(7, 5))
    for s in SPECIES:
        part = df[df["species"] == s]
        plt.scatter(part["petal_length"], part["petal_width"], label=s)
    plt.xlabel("petal_length, см")
    plt.ylabel("petal_width, см")
    plt.title("petal_width от petal_length")
    plt.legend()
    plt.savefig("results/png/5_scatter_petal.png")


def scatter_plotly(df):
    fig = go.Figure()
    for s in SPECIES:
        part = df[df["species"] == s]
        fig.add_trace(go.Scatter(x=part["petal_length"], y=part["petal_width"], mode="markers", name=s))
    fig.update_layout(title="petal_width от petal_length", xaxis_title="petal_length, см", yaxis_title="petal_width, см")
    fig.write_html("results/html/5_scatter_petal.html")


def heatmap_plotly(corr):
    fig = go.Figure(go.Heatmap(z=corr, x=FEATURES, y=FEATURES, zmin=-1, zmax=1, colorscale="RdBu_r", texttemplate="%{z:.2f}"))
    fig.update_layout(title="Корреляции Пирсона между признаками Iris")
    fig.write_html("results/html/6_corr.html")


def heatmap_mpl(corr):
    plt.figure(figsize=(6, 5))
    plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(4):
        for j in range(4):
            plt.text(j, i, "%.2f" % corr[i][j], ha="center")
    plt.xticks(range(4), FEATURES, rotation=20)
    plt.yticks(range(4), FEATURES)
    plt.title("Корреляции Пирсона между признаками Iris")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig("results/png/6_corr.png")


def max_corr_pair(corr):
    best = (0, 1)
    for i in range(4):
        for j in range(i + 1, 4):
            if abs(corr[i][j]) > abs(corr[best[0]][best[1]]):
                best = (i, j)
    return FEATURES[best[0]], FEATURES[best[1]], corr[best[0]][best[1]]


if __name__ == "__main__":
    os.makedirs("results/png", exist_ok=True)
    os.makedirs("results/html", exist_ok=True)
    A, B, C = make_synthetic()
    df = make_iris()
    samples = [A, B, C]
    names = ["A: N(0, 1)", "B: U[-3, 3]", "C: смесь N(-2, 0.5) и N(2, 0.5)"]
    all_x = np.concatenate(samples)
    bins = np.linspace(all_x.min(), all_x.max(), 21)
    hist_mpl(samples, names, bins)
    hist_plotly(samples, names, bins)
    scatter_mpl(df)
    scatter_plotly(df)
    corr = df[FEATURES].corr().to_numpy()
    print(corr.round(2))
    heatmap_mpl(corr)
    heatmap_plotly(corr)
    print("пара с наибольшим |r|:", max_corr_pair(corr))
