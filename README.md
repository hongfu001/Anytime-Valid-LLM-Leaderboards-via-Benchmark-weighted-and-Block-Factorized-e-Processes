## Anytime-Valid LLM Leaderboards via Benchmark-Weighted and Block-Factorized E-Processes
This repository is the official implementation of Anytime-Valid LLM Leaderboards via Benchmark-Weighted and Block-Factorized E-Processes at ICLR 2027.

BB-EDGE builds one e-process for each ordered pair of models and tests whether one model beats the other by more than a margin `tau`. Scores within a block of benchmark items may be correlated, so each e-process is an empirical-Bernstein mixture over a betting grid, computed on block means. The e-Holm procedure then decides which pairwise comparisons to report. The family-wise error rate stays below `alpha` at every evaluation run, so the leaderboard can be checked after each new run.


## Usage
Install the dependencies:
```
pip install -r requirements.txt
```

Reproduce Figure 1(b):
```
python simulation_main.py
```

This writes an FWER figure and a power figure to `simulation_result/` and prints the final FWER and power.

The main options and their defaults:

| Option | Default | Meaning |
| --- | --- | --- |
| `--repetitions` | 500 | Monte Carlo repetitions |
| `--workers` | 8 | Parallel worker processes |
| `--runs` | 100 | Evaluation runs (sequential replicates) |
| `--models` | 10 | Number of LLMs (must be even) |
| `--items` | 100 | Benchmark items (must be divisible by `--block-size`) |
| `--block-size` | 5 | Items per correlated block |
| `--within-block-correlation` | 0.5 | Correlation of scores within a block |
| `--paired-correlation` | 0.1 | Correlation between models on the same item |
| `--heterogeneity` | 0 | Item-level heterogeneity of model accuracy |
| `--alpha` | 0.05 | FWER level |
| `--tau` | 0.0 | Margin by which one model must beat another |
| `--grid-size` | 41 | Size of the betting grid |
| `--seed` | 42 | Random seed |

Run `python simulation_main.py --help` for the full list.

BB-EDGE and e-Holm are in `algorithm/BB_EDGE.py`. The data generator is in `dataset/dataset.py`.


## Citation
If you find this useful in your research, please consider citing:
```
@inproceedings{gao2027anytime,
  title={Anytime-Valid {LLM} Leaderboards via Benchmark-Weighted and Block-Factorized E-Processes},
  author={Gao, Hongfu and Zhang, Songxin and Xie, Zejian and Jing, Bingyi and Zhou, Wang and Liu, Yiming},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```
