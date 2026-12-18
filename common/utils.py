import math
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from typing import Sequence


METHODS = ("BB-EDGE",)

SCENARIOS = (
    "Mixed_Close",
)


def aggregate(raw: pd.DataFrame) -> pd.DataFrame:
    return (raw.groupby(["scenario", "method", "replicate"], sort=False)
            .agg(FWER=("anytime_fwer", "mean"), Power=("recall", "mean"))
            .reset_index())


def plot_metric(summary: pd.DataFrame, metric: str, output_path: Path,
                alpha: float, scenarios: Sequence[str] = SCENARIOS) -> None:
    n = len(scenarios)
    ncols = 3 if n > 4 else 2
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.5 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, scenario in zip(axes.flat, scenarios):
        data = summary[summary["scenario"] == scenario]
        for method in METHODS:
            values = data[data["method"] == method]
            ax.plot(values["replicate"], values[metric], label=method, linewidth=1.8)
        if metric == "FWER":
            ax.axhline(alpha, color="black", linestyle="--", linewidth=1.2,
                       label=rf"Target $\alpha={alpha:g}$")
        ax.set_title(scenario.replace("Seperate", "Separate"))
        ax.set_xlabel("Replicate")
        ax.set_ylabel(metric)
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.25)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
