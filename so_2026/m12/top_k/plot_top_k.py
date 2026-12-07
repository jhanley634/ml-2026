#! /usr/bin/env python

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

CSV = Path("/tmp/benchmark_results.csv")


def plot() -> None:
    df = pd.read_csv(CSV)
    assert list(df.columns) == ["m", "n", "time_ms"]
    print(df)

    sns.set_style("whitegrid")
    plt.figure(figsize=(10, 6))

    sns.scatterplot(data=df, x="m", y="time_ms", hue="n")
    plt.title("Benchmark Results")
    plt.show()


if __name__ == "__main__":
    plot()
