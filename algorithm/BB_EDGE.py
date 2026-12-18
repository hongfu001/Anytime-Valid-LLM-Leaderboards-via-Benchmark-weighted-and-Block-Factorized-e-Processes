
import math
import numpy as np

from scipy.special import logsumexp

# ---------------------------------------------------------------------------
# BB-EDGE
# ---------------------------------------------------------------------------
def e_holm_rejections(log_evalues: np.ndarray, alpha: float) -> set[int]:
    """Direct e-Holm."""
    logs = np.asarray(log_evalues, dtype=float)
    base = 1.0 / alpha
    small = logs < math.log(base)
    cutoff = base + float(np.sum(base - np.exp(logs[small])))
    return set(np.flatnonzero(logs >= math.log(cutoff)).astype(int))


def block_mean_tensor(differences: np.ndarray, block_size: int) -> np.ndarray:
    """(runs, items, H) -> (runs, blocks, H) averages over consecutive blocks."""
    runs, items, directions = differences.shape
    if items % block_size != 0:
        raise ValueError("items must be divisible by block_size")
    return differences.reshape(runs, items // block_size, block_size,
                               directions).mean(axis=2)


def empirical_bernstein_psi(stakes: np.ndarray) -> np.ndarray:
    return -np.log1p(-stakes) - stakes


def bb_edge_log_evalues_all_runs(differences: np.ndarray, tau: float,
                                 block_size: int, grid_size: int) -> np.ndarray:
    """BB-EDGE log e-values after every replicate, shape (runs, H).

    Row r-1 equals the block-factorized EB grid-mixture log e-value computed
    from the first r replicates. Equal blocks give w_m / w_* = 1, so the
    weight-proportional stakes reduce to the grid values.
    """
    x = (block_mean_tensor(differences, block_size) + 1.0) / 2.0   # (R, M, H)
    mu0 = (1.0 + tau) / 2.0
    runs = x.shape[0]
    past = np.cumsum(x, axis=0) - x                                   # sum over s<r
    predictions = (2.0 * mu0 + past) / (2.0 + np.arange(runs)[:, None, None])
    grid = np.linspace(0.0, 0.95, grid_size)
    centered = (x - mu0).sum(axis=1)                                  # (R, H)
    residuals = np.square(x - predictions).sum(axis=1)                # (R, H)
    per_run = (grid[:, None, None] * centered[None]
               - empirical_bernstein_psi(grid)[:, None, None] * residuals[None])
    cumulative = np.cumsum(per_run, axis=1)                           # (G, R, H)
    return logsumexp(cumulative, axis=0) - math.log(grid_size)
