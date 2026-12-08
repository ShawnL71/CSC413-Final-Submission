from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 5
TICKERS = ["SPY", "TSLA"]
TARGET = "target_vol_5d"
PROCESSED_DIR = Path("data/processed")
FEATURES_DIR = Path("data/features")

#calc future volatility
def future_volatility(close: pd.Series, horizon: int = HORIZON) -> pd.Series:
    r = np.log(close / close.shift(1)) # log return
    futures_r = []
    for i in range(1, horizon + 1): # shift by the horizon
        futures_r.append(r.shift(-i) ** 2)
    future_sq = pd.concat(futures_r, axis=1) 
    return np.sqrt(future_sq.mean(axis=1, skipna=False))

#func to build the target
def build_target(our_data: pd.DataFrame) -> pd.DataFrame:
    our_data = our_data.sort_values("Date").reset_index(drop=True)
    our_target = our_data[["Date"]].copy()
    our_target[TARGET] = future_volatility(our_data["Close"])
    return our_target


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        clean_path = PROCESSED_DIR / f"{ticker}_2010_2025_clean.csv"
        feats_path = FEATURES_DIR / f"{ticker}_features.csv"
        clean = pd.read_csv(clean_path, parse_dates=["Date"])
        feats = pd.read_csv(feats_path, parse_dates=["Date"])
        out_target = build_target(clean)
        dataset = feats.merge(out_target, on="Date", how="inner").dropna().reset_index(drop=True) #merge feats and targs
        out_target.dropna().to_csv(FEATURES_DIR / f"{ticker}_target.csv", index=False)
        dataset.to_csv(FEATURES_DIR / f"{ticker}_dataset.csv", index=False)
        print(f"{ticker} target built successfully")


if __name__ == "__main__":
    main()
