
import os
import math

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def prepare_data():
    rng = np.random.default_rng(67)
    A = rng.normal(0, 1, 1000)
    B = rng.uniform(-3, 3, 1000)
    C = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
    rng.shuffle(C)

    samples = pd.DataFrame({"A": A, "B": B, "C": C})
    samples.to_csv(os.path.join(RES, "samples.csv"), index=False)

    dataset = load_iris(as_frame=True)
    iris = dataset.data.copy()
    iris.columns = FEATURES
    iris["species"] = dataset.target.map(dict(enumerate(dataset.target_names)))
    iris.to_csv(os.path.join(RES, "iris.csv"), index=False)

    info = pd.DataFrame({
        "type": iris.dtypes.astype(str),
        "missing": iris.isna().sum()
    })
    info.to_csv(os.path.join(RES, "iris_info.csv"))

    counts = iris["species"].value_counts(sort=False)
    counts.to_csv(os.path.join(RES, "iris_counts.csv"), header=["count"])
    iris.head().to_csv(os.path.join(RES, "iris_head.csv"), index=False)

    print("Iris:")
    print(iris.head().to_string(index=False))
    print("Размер:", iris.shape)
    print(info)
    print(counts)

    return samples, iris


# Базовые характеристики считаем самостоятельно

def mean(x):
    return sum(x) / len(x)


def median(x):
    x = sorted(x)
    n = len(x)

    if n % 2 == 1:
        return x[n // 2]

    return (x[n // 2 - 1] + x[n // 2]) / 2


def std(x):
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def quantile(x, q):
    x = sorted(x)
    pos = (len(x) - 1) * q
    i = int(pos)

    if i == len(x) - 1:
        return x[i]

    return x[i] + (pos - i) * (x[i + 1] - x[i])


def sample_stats(x):
    x = sorted(float(v) for v in x if not math.isnan(v))

    q1 = quantile(x, 0.25)
    q3 = quantile(x, 0.75)

    return {
        "n": len(x),
        "min": x[0],
        "max": x[-1],
        "mean": mean(x),
        "median": median(x),
        "std": std(x),
        "Q1": q1,
        "Q3": q3,
        "range": x[-1] - x[0],
        "IQR": q3 - q1,
    }


def characteristics(df):
    rows = {}

    for name in df.columns:
        rows[name] = sample_stats(df[name])

    return pd.DataFrame.from_dict(rows, orient="index")


def task2(samples, iris):
    synthetic = characteristics(samples)
    iris_stats = characteristics(iris[FEATURES])

    rows = []

    for name in ["setosa", "versicolor", "virginica"]:
        x = iris.loc[iris.species == name, "petal_length"]
        stats = sample_stats(x)

        rows.append({
            "species": name,
            "count": stats["n"],
            "mean": stats["mean"],
            "median": stats["median"],
            "std": stats["std"],
            "Q1": stats["Q1"],
            "Q3": stats["Q3"],
            "IQR": stats["IQR"]
        })

    by_species = pd.DataFrame(rows).set_index("species")

    synthetic.to_csv(os.path.join(RES, "synthetic_stats.csv"))
    iris_stats.to_csv(os.path.join(RES, "iris_stats.csv"))
    by_species.to_csv(os.path.join(RES, "petal_by_species.csv"))

    sorted_A = sorted(samples["A"])

    pd.DataFrame({
        "first": sorted_A[:5],
        "last": sorted_A[-5:]
    }).to_csv(os.path.join(RES, "sorted_A.csv"), index=False)

    print(synthetic.round(3))
    print(iris_stats.round(3))
    print(by_species.round(3))

    print("Первые пять A:", sorted_A[:5])
    print("Последние пять A:", sorted_A[-5:])

    print("Наибольшее std:",
          max(synthetic.index, key=lambda name: synthetic.loc[name, "std"]))

    print("Наибольший IQR:",
          max(iris_stats.index, key=lambda name: iris_stats.loc[name, "IQR"]))
