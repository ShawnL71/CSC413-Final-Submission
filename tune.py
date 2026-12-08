import itertools
import json
import os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train import train

RESULTS_DIR = Path("results")
TICKERS = ["SPY", "TSLA"]
GRID = {"hidden_size": [16, 32, 64], "lr": [1e-3, 3e-4], "batch_size": [32, 64], "dropout": [0.0, 0.2]}
INT_PARAMS = ("hidden_size", "batch_size")
TUNE_SEEDS = [0, 1, 2]
FINAL_SEEDS = [0, 1, 2, 3, 4]
MAX_WORKERS = 8
WORKERS = min(MAX_WORKERS, max(1, (os.cpu_count() or 2) - 2))


def run_one(job: tuple) -> dict:
    torch.set_num_threads(1)
    ticker, cfg, seed, save, name = job
    _, config, _ = train(ticker, seed=seed, save=save, run_name=name, **cfg)
    return config


def grid_configs() -> list[dict]:
    grid_keys = list(GRID)
    our_configs = []
    for values in itertools.product(*GRID.values()):
        our_configs.append(dict(zip(grid_keys, values)))
    return our_configs


def tune(ticker: str, pool) -> pd.DataFrame:
    jobs = []
    #grid search
    for config in grid_configs():
        for seed in TUNE_SEEDS:
            jobs.append((ticker, config, seed, False, None))

    runs = pd.DataFrame(pool.map(run_one, jobs))
    #group by grid keys and just agg
    out_table = (runs.groupby(list(GRID))
             .agg(val_mse_mean=("best_val_mse", "mean"), val_mse_std=("best_val_mse", "std"),
                  train_mse_mean=("train_mse_at_best", "mean"), best_epoch_mean=("best_epoch", "mean"),
                  parameters=("parameters", "first"))
             .reset_index().sort_values("val_mse_mean").reset_index(drop=True))
    #sqrt val mse
    out_table["val_rmse_mean_pct"] = np.sqrt(out_table["val_mse_mean"])
    out_table.to_csv(RESULTS_DIR / f"tuning_{ticker}.csv", index=False)
    return out_table


def best_config(table: pd.DataFrame) -> dict:
    best = table.iloc[0]
    out_cfg = {}
    #convert to int or float for json
    for key in GRID:
        if key in INT_PARAMS:
            out_cfg[key] = int(best[key])
        else:
            out_cfg[key] = float(best[key])
    return out_cfg

#final runs
def final(ticker: str, cfg: dict, pool) -> dict:
    jobs = []
    for seed in FINAL_SEEDS:
        jobs.append((ticker, cfg, seed, True, f"{ticker}_final_s{seed}"))
    runs = pd.DataFrame(pool.map(run_one, jobs))

    median_seed = int(runs.sort_values("best_val_mse").iloc[len(runs) // 2]["seed"])
    summary = {
        "config": cfg,
        "final_seeds": FINAL_SEEDS,
        "representative_seed": median_seed,
        "run_dirs": [str(path).replace("\\", "/") for path in runs["run_dir"]],
        "parameters": int(runs["parameters"].iloc[0]),
    }
    with open(RESULTS_DIR / f"final_{ticker}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    with Pool(WORKERS) as pool:
        for ticker in TICKERS:
            cfg = best_config(tune(ticker, pool))
            summary = final(ticker, cfg, pool)
            print(f"{ticker} tuned successfully: {cfg}, representative seed {summary['representative_seed']}")


if __name__ == "__main__":
    main()
