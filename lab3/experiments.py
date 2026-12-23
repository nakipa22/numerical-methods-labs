
import os
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from data import prepare_data, task2, FEATURES, mean, median, std

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

for d in (RES, FIG):
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "figure.dpi": 150,
    "savefig.bbox": "tight"
})

SPECIES = ["setosa", "versicolor", "virginica"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]


def save_png(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)


def save_html(fig, name):
    fig.write_html(
        os.path.join(FIG, name + ".html"),
        include_plotlyjs=True
    )


# 3.1. Гистограммы A, B, C

def histograms(samples):
    edges = np.linspace(samples.min().min(), samples.max().max(), 21)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)

    for i, name in enumerate(samples.columns):
        x = samples[name]
        ax = axs[i]

        ax.hist(x, bins=edges, color=COLORS[i], edgecolor="white")
        ax.axvline(mean(x), color="black", label="среднее")
        ax.axvline(median(x), color="red", linestyle="--", label="медиана")

        ax.set_title(name)
        ax.set_xlabel("Значение")
        ax.set_ylabel("Число наблюдений")
        ax.set_xlim(edges[0], edges[-1])
        ax.legend(fontsize=8)

    fig.suptitle("Гистограммы синтетических данных")
    save_png(fig, "task3_1_histograms")


# 3.2. Разное число интервалов

def histogram_bins(samples):
    x = samples["C"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.5))

    for ax, n in zip(axs, [5, 15, 40]):
        ax.hist(x, bins=n, range=(x.min(), x.max()),
                color="C2", edgecolor="white")

        ax.set_title(f"{n} интервалов")
        ax.set_xlabel("Значение")
        ax.set_ylabel("Число наблюдений")
        ax.set_xlim(x.min(), x.max())

    fig.suptitle("Выборка C при разном числе интервалов")
    save_png(fig, "task3_2_bins")


# 3.3. Столбчатая диаграмма
# Matplotlib и Plotly

def bar_chart(iris):
    counts = iris["species"].value_counts().reindex(SPECIES)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(counts.index, counts, color=COLORS)

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count + 1,
            f"{count} ({count / len(iris):.1%})",
            ha="center"
        )

    ax.set_ylim(0, max(counts) * 1.2)
    ax.set_title("Число растений каждого вида Iris")
    ax.set_xlabel("Вид")
    ax.set_ylabel("Число растений")

    save_png(fig, "task3_3_species")

    labels = [f"{count} ({count / len(iris):.1%})" for count in counts]

    pfig = go.Figure(go.Bar(
        x=counts.index,
        y=counts,
        text=labels,
        textposition="outside",
        marker_color=COLORS
    ))

    pfig.update_layout(
        title="Число растений каждого вида Iris",
        xaxis_title="Вид",
        yaxis_title="Число растений",
        yaxis_range=[0, 60],
        template="plotly_white",
        width=700,
        height=400
    )

    save_html(pfig, "task3_3_species")
    return pfig


# 3.4. Ящики с усами

def boxplot(iris):
    groups = [
        iris.loc[iris.species == name, "petal_length"]
        for name in SPECIES
    ]

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.boxplot(groups, whis=1.5)

    ax.set_xticks([1, 2, 3], SPECIES)
    ax.set_title("Длина лепестка по видам Iris")
    ax.set_xlabel("Вид")
    ax.set_ylabel("Длина лепестка, см")

    save_png(fig, "task3_4_boxplot")


# 3.5. Диаграмма рассеяния
# Matplotlib и Plotly

def scatter(iris):
    fig, ax = plt.subplots(figsize=(7, 4))
    pfig = go.Figure()

    for name, color in zip(SPECIES, COLORS):
        group = iris[iris.species == name]

        ax.scatter(
            group["petal_length"],
            group["petal_width"],
            color=color,
            label=name,
            alpha=0.8,
            s=22
        )

        pfig.add_trace(go.Scatter(
            x=group["petal_length"],
            y=group["petal_width"],
            mode="markers",
            name=name,
            marker_color=color,
            marker=dict(size=7, opacity=0.8)
        ))

    ax.set_title("Связь длины и ширины лепестка")
    ax.set_xlabel("Длина лепестка, см")
    ax.set_ylabel("Ширина лепестка, см")
    ax.legend()
    ax.grid(alpha=0.3)
    save_png(fig, "task3_5_scatter")
    pfig.update_layout(
        title="Связь длины и ширины лепестка",
        xaxis_title="Длина лепестка, см",
        yaxis_title="Ширина лепестка, см",
        template="plotly_white",
        width=790,
        height=440
    )
    save_html(pfig, "task3_5_scatter")
    return pfig


# 3.6 и 3.7. Корреляция
def pearson(x, y):
    mx = mean(x)
    my = mean(y)
    dx = [v - mx for v in x]
    dy = [v - my for v in y]
    top = sum(a * b for a, b in zip(dx, dy))
    bottom = math.sqrt(
        sum(a ** 2 for a in dx) *
        sum(b ** 2 for b in dy)
    )
    return top / bottom


def correlations(iris):
    corr = pd.DataFrame(
        index=FEATURES,
        columns=FEATURES,
        dtype=float
    )

    for a in FEATURES:
        for b in FEATURES:
            corr.loc[a, b] = pearson(iris[a], iris[b])

    corr.to_csv(os.path.join(RES, "correlation.csv"))

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=FEATURES,
        y=FEATURES,
        zmin=-1,
        zmax=1,
        colorscale="RdBu_r",
        text=corr.round(2).values,
        texttemplate="%{z:.2f}",
        colorbar=dict(title="r")
    ))

    fig.update_layout(
        title="Корреляции Пирсона между измерениями Iris",
        xaxis_title="Признак",
        yaxis_title="Признак",
        template="plotly_white",
        width=750,
        height=540
    )

    fig.update_yaxes(autorange="reversed")
    save_html(fig, "task3_6_correlation")

    best = 0
    pair = None

    for i in range(len(FEATURES)):
        for j in range(i + 1, len(FEATURES)):
            if abs(corr.iloc[i, j]) > best:
                best = abs(corr.iloc[i, j])
                pair = (FEATURES[i], FEATURES[j])

    print("Самая сильная корреляция:",
          pair, corr.loc[pair[0], pair[1]])

    pd.DataFrame([{
        "feature1": pair[0],
        "feature2": pair[1],
        "r": corr.loc[pair[0], pair[1]]
    }]).to_csv(
        os.path.join(RES, "max_correlation.csv"),
        index=False
    )

    return fig


# 3.8. Эмпирические функции распределения
def ecdf(ax, x, name, color, left, right):
    values, counts = np.unique(x, return_counts=True)
    y = np.cumsum(counts) / len(x)

    ax.step(
        np.r_[left, values, right],
        np.r_[0, y, 1],
        where="post",
        label=name,
        color=color
    )

    ax.axvline(
        median(x),
        color=color,
        linestyle="--",
        linewidth=1
    )


def distributions(samples, iris):
    fig, ax = plt.subplots(figsize=(7, 4))
    left = samples.min().min() - 0.2
    right = samples.max().max() + 0.2

    for name, color in zip(samples.columns, COLORS):
        ecdf(ax, samples[name], name, color, left, right)

    ax.axhline(0.5, color="gray", linestyle=":")
    ax.set_title("Эмпирические функции распределения A, B, C")
    ax.set_xlabel("Значение")
    ax.set_ylabel("Накопленная доля")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)

    save_png(fig, "task3_8_ecdf_samples")

    fig, ax = plt.subplots(figsize=(7, 4))

    for name, color in zip(SPECIES, COLORS):
        x = iris.loc[iris.species == name, "petal_length"]
        ecdf(ax, x, name, color, 0.8, 7.1)

    ax.axhline(0.5, color="gray", linestyle=":")
    ax.axvline(4, color="black", linestyle=":", label="4 см")
    ax.set_title("Эмпирические функции распределения длины лепестка")
    ax.set_xlabel("Длина лепестка, см")
    ax.set_ylabel("Накопленная доля")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)

    save_png(fig, "task3_8_ecdf_iris")

    rows = []

    for name in SPECIES:
        x = iris.loc[iris.species == name, "petal_length"]
        count = (x <= 4).sum()

        rows.append({
            "species": name,
            "count_le_4": count,
            "n": len(x),
            "fraction": count / len(x)
        })

    table = pd.DataFrame(rows)
    table.to_csv(
        os.path.join(RES, "ecdf_iris.csv"),
        index=False
    )
    print(table)


# 5. Бутстреп
def bootstrap(iris):
    x = iris.loc[
        iris.species == "versicolor",
        "petal_length"
    ].to_numpy()

    n = len(x)
    rng = np.random.default_rng(67)
    rows = []

    for i in range(1000):
        sample = rng.choice(x, size=n, replace=True)
        rows.append({
            "mean": mean(sample),
            "median": median(sample)
        })

    table = pd.DataFrame(rows)
    table.to_csv(
        os.path.join(RES, "bootstrap.csv"),
        index=False
    )

    original = {
        "mean": mean(x),
        "median": median(x)
    }

    summary_rows = []

    for col in ["mean", "median"]:
        values = table[col]
        summary_rows.append({
            "original": original[col],
            "bootstrap_std": std(values),
            "min": min(values),
            "max": max(values)
        })

    summary = pd.DataFrame(
        summary_rows,
        index=["mean", "median"]
    )

    summary.to_csv(
        os.path.join(RES, "bootstrap_summary.csv")
    )

    edges = np.linspace(
        table.min().min(),
        table.max().max(),
        21
    )

    fig, axs = plt.subplots(
        1, 2,
        figsize=(9, 3.7),
        sharex=True,
        sharey=True
    )

    for ax, col, name in zip(
            axs,
            ["mean", "median"],
            ["Среднее", "Медиана"]
    ):
        ax.hist(
            table[col],
            bins=edges,
            edgecolor="white",
            color="C0"
        )

        ax.axvline(
            original[col],
            color="red",
            label="Исходное значение"
        )

        ax.set_title(name)
        ax.set_xlabel("Длина лепестка, см")
        ax.set_ylabel("Число выборок")
        ax.legend(fontsize=8)

    fig.suptitle("Бутстреп для versicolor (1000 выборок)")
    save_png(fig, "task5_bootstrap")

    print(summary)


if __name__ == "__main__":
    samples, iris = prepare_data()
    task2(samples, iris)
    histograms(samples)
    histogram_bins(samples)
    bar_chart(iris)
    boxplot(iris)
    scatter(iris)
    correlations(iris)
    distributions(samples, iris)
    bootstrap(iris)