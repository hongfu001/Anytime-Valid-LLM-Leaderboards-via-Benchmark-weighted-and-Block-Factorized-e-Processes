from __future__ import annotations

import argparse
import numpy as np
import pandas as pd



from pathlib import Path
from tqdm.auto import tqdm
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor

from common import plot_metric, aggregate
from dataset import make_probabilities, sample_block_correlated_scores, directed_family, item_difference_tensor
from algorithm import bb_edge_log_evalues_all_runs, e_holm_rejections


METHODS = ("BB-EDGE",)

SCENARIOS = (
    "Mixed_Close",
)


@dataclass(frozen=True)
class Config:
    repetitions: int
    runs: int
    models: int
    items: int
    block_size: int
    within_block_correlation: float
    paired_correlation: float
    heterogeneity: float
    alpha: float
    tau: float
    grid_size: int
    seed: int



# ---------------------------------------------------------------------------
# One Monte Carlo repetition
# ---------------------------------------------------------------------------
def run_one_repetition(task: tuple[str, int, Config]) -> list[dict]:
    scenario, repetition, config = task
    probabilities = make_probabilities(scenario, config.models, config.items,
                                       heterogeneity=config.heterogeneity)
    seed_sequence = np.random.SeedSequence(
        [config.seed, SCENARIOS.index(scenario), repetition,
         config.models, config.items])
    data_seed = seed_sequence.spawn(4)[0]
    scores = sample_block_correlated_scores(
        probabilities, config.runs, block_size=config.block_size,
        within_block_correlation=config.within_block_correlation,
        paired_correlation=config.paired_correlation,
        rng=np.random.default_rng(data_seed))

    directions = directed_family(config.models)
    item_diff = item_difference_tensor(scores, directions)
    log_e = bb_edge_log_evalues_all_runs(item_diff, config.tau,
                                         config.block_size, config.grid_size)

    theta = probabilities.mean(axis=0)
    true_indices = {h for h, (a, b) in enumerate(directions)
                    if theta[a] - theta[b] > config.tau + 1e-12}

    rows, ever_false = [], 0.0
    for replicate in range(1, config.runs + 1):
        selected = e_holm_rejections(log_e[replicate - 1], config.alpha)
        fwer = float(bool(selected - true_indices))
        ever_false = max(ever_false, fwer)
        rows.append({
            "scenario": scenario, "repetition": repetition,
            "replicate": replicate, "method": "BB-EDGE",
            "recall": len(selected & true_indices) / len(true_indices),
            "anytime_fwer": ever_false,
        })
    return rows



def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repetitions", type=int, default=500)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--models", type=int, default=10)
    p.add_argument("--items", type=int, default=100)
    p.add_argument("--block-size", type=int, default=5)
    p.add_argument("--within-block-correlation", type=float, default=0.5)
    p.add_argument("--paired-correlation", type=float, default=0.1)
    p.add_argument("--heterogeneity", type=float, default=0)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--tau", type=float, default=0.0)
    p.add_argument("--grid-size", type=int, default=41)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("simulation_result"))
    p.add_argument("--scenarios", type=str, nargs="+", default=list(SCENARIOS),
                   choices=list(SCENARIOS))
    args = p.parse_args()

    if args.repetitions < 1 or args.workers < 1:
        p.error("--repetitions and --workers must be positive")
    if args.runs < 1 or args.models < 2 or args.items < 2:
        p.error("--runs >= 1, --models and --items >= 2")
    if args.block_size < 1 or args.items % args.block_size != 0:
        p.error("--items must be divisible by a positive --block-size")
    if args.within_block_correlation < 0.0 or args.paired_correlation < 0.0:
        p.error("correlation parameters must be nonnegative")
    if args.within_block_correlation + args.paired_correlation >= 1.0:
        p.error("--within-block-correlation + --paired-correlation must be < 1")
    if args.heterogeneity < 0.0:
        p.error("--heterogeneity must be nonnegative")
    if not (0.0 <= args.tau < 1.0):
        p.error("--tau must lie in [0, 1)")
    if args.grid_size < 1:
        p.error("--grid-size must be positive")

    config = Config(
        repetitions=args.repetitions, runs=args.runs, models=args.models,
        items=args.items, block_size=args.block_size,
        within_block_correlation=args.within_block_correlation,
        paired_correlation=args.paired_correlation,
        heterogeneity=args.heterogeneity, alpha=args.alpha, tau=args.tau,
        grid_size=args.grid_size, seed=args.seed)
    scenarios = tuple(args.scenarios)
    tasks = [(s, r, config) for s in scenarios for r in range(config.repetitions)]

    if args.workers == 1:
        nested = map(run_one_repetition, tasks)
        rows = [row for g in tqdm(nested, total=len(tasks),
                                  desc="Monte Carlo repetitions", unit="task")
                for row in g]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            nested = ex.map(run_one_repetition, tasks, chunksize=4)
            rows = [row for g in tqdm(nested, total=len(tasks),
                                      desc="Monte Carlo repetitions", unit="task")
                    for row in g]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = aggregate(pd.DataFrame(rows))

    def fmt(v: float) -> str:
        return f"{v:g}".replace(".", "p").replace("-", "neg")

    suffix = (f"runs{args.runs}_models{args.models}_items{args.items}"
              f"_block{args.block_size}"
              f"_blockcorr{fmt(args.within_block_correlation)}"
              f"_pairedcorr{fmt(args.paired_correlation)}"
              f"_heterogeneity{fmt(args.heterogeneity)}"
              f"_alpha{fmt(args.alpha)}_tau{fmt(args.tau)}")
    plot_metric(summary, "FWER", args.output_dir / f"bbedge_fwer_{suffix}.png",
                config.alpha, scenarios)
    plot_metric(summary, "Power", args.output_dir / f"bbedge_power_{suffix}.png",
                config.alpha, scenarios)

    final = summary.loc[summary["replicate"] == config.runs]
    print("\nFinal replicate:")
    print(final[["scenario", "FWER", "Power"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()