
import math
import numpy as np

from scipy import stats
from typing import Sequence
# ---------------------------------------------------------------------------
# Data-generating process
# ---------------------------------------------------------------------------
def mixed_model_means(models: int, upper: float, lower: float) -> np.ndarray:
    """Two-model tie groups spanning the prescribed performance range."""
    if models % 2 != 0:
        raise ValueError("Mixed scenarios require an even number of models.")
    levels = np.linspace(upper, lower, models // 2)
    model_means = np.repeat(levels, 2)
    np.random.default_rng(15).shuffle(model_means)
    return model_means


def model_item_effects(model_means: np.ndarray, items: int,
                       magnitude: float) -> np.ndarray:
    """Centered, opposing item effects within each tied pair."""
    if magnitude < 0.0:
        raise ValueError("heterogeneity magnitude must be nonnegative")
    effects = np.zeros((items, model_means.size), dtype=float)
    if magnitude == 0.0:
        return effects
    profile = np.where(np.arange(items) < items // 2, magnitude, -magnitude)
    profile -= profile.mean()
    for level in np.unique(model_means):
        pair = np.flatnonzero(np.isclose(model_means, level, atol=1e-12, rtol=0.0))
        if pair.size != 2:
            raise ValueError("Each benchmark-level mean must occur exactly twice.")
        effects[:, pair[0]] = profile
        effects[:, pair[1]] = -profile
    if not np.allclose(effects.sum(axis=0), 0.0, atol=1e-12):
        raise RuntimeError("model-item effects were not centered correctly")
    return effects


def make_probabilities(scenario: str, models: int, items: int,
                       heterogeneity: float = 0.05) -> np.ndarray:
    if scenario == "Mixed_Close":
        model_means = mixed_model_means(models, upper=0.59, lower=0.41)
        item_offset = np.linspace(-0.08, 0.08, items)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    item_offset -= item_offset.mean()
    probabilities = (model_means[None, :] + item_offset[:, None]
                     + model_item_effects(model_means, items, heterogeneity))
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError(
            "Generated Bernoulli probabilities are outside [0,1]: "
            f"min={probabilities.min():.4f}, max={probabilities.max():.4f}. "
            "Reduce --heterogeneity or the item-difficulty span.")
    if not np.allclose(probabilities.mean(axis=0), model_means, atol=1e-12):
        raise RuntimeError("centered effects failed to preserve benchmark means")
    return probabilities


def sample_block_correlated_scores(probabilities: np.ndarray, runs: int,
                                   block_size: int,
                                   within_block_correlation: float,
                                   paired_correlation: float,
                                   rng: np.random.Generator) -> np.ndarray:
    """Binary scores via a Gaussian copula: a model-specific block factor
    (within-block dependence) and an item factor shared across models
    (paired outcomes); independent across runs and blocks."""
    items, models = probabilities.shape
    if items % block_size != 0:
        raise ValueError("items must be divisible by block_size")
    if within_block_correlation + paired_correlation >= 1.0:
        raise ValueError("within_block_correlation + paired_correlation must be < 1")
    blocks = items // block_size
    block_factor = rng.standard_normal((runs, blocks, 1, models))
    block_factor = np.repeat(block_factor, block_size, axis=2).reshape(runs, items, models)
    item_factor = rng.standard_normal((runs, items, 1))
    idiosyncratic = rng.standard_normal((runs, items, models))
    remaining = 1.0 - within_block_correlation - paired_correlation
    latent = (math.sqrt(within_block_correlation) * block_factor
              + math.sqrt(paired_correlation) * item_factor
              + math.sqrt(remaining) * idiosyncratic)
    thresholds = stats.norm.ppf(probabilities)[None, :, :]
    return (latent <= thresholds).astype(float)


def directed_family(models: int) -> list[tuple[int, int]]:
    return [d for a in range(models) for b in range(a + 1, models)
            for d in ((a, b), (b, a))]


def item_difference_tensor(scores: np.ndarray,
                           directions: Sequence[tuple[int, int]]) -> np.ndarray:
    """(runs, items, H) synchronized differences."""
    return np.stack([scores[:, :, a] - scores[:, :, b] for a, b in directions], axis=2)
