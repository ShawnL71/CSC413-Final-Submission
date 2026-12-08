from pathlib import Path
import numpy as np
import pandas as pd
from features import FEATURES
from target import HORIZON, TARGET, TICKERS

WINDOW = 30
SPLITS = {"train": ("2011-01-01", "2019-12-31"), "val": ("2020-01-01", "2022-12-31"), "test": ("2023-01-01", "2025-12-31")}
PROCESSED_DIR = Path("data/processed")
FEATURES_DIR = Path("data/features")
SPLITS_DIR = Path("data/splits")

#func to load the dataset
def load_dataset(ticker: str) -> pd.DataFrame:
    our_data = pd.read_csv(FEATURES_DIR / f"{ticker}_dataset.csv", parse_dates=["Date"])
    return our_data.sort_values("Date").reset_index(drop=True)

#standardize the data
def standardize(our_data: pd.DataFrame) -> np.ndarray:
    start, end = SPLITS["train"]
    train_data = our_data[(our_data["Date"] >= start) & (our_data["Date"] <= end)] #in range
    mean, std = train_data[FEATURES].mean(), train_data[FEATURES].std() #mean and stand dev of data
    return ((our_data[FEATURES] - mean) / std).to_numpy(dtype=np.float32) 

#target window end date
def target_window_end(ticker: str, our_data: pd.DataFrame) -> np.ndarray:
    cleaned_data = pd.read_csv(PROCESSED_DIR / f"{ticker}_2010_2025_clean.csv", parse_dates=["Date"])
    posi = pd.Series(np.arange(len(cleaned_data)), index=cleaned_data["Date"]) #date index
    out_index = posi.loc[our_data["Date"]].to_numpy() + HORIZON #index+ horizon
    return cleaned_data["Date"].iloc[out_index].to_numpy()

#split the indices
def split_indices(our_data: pd.DataFrame, start: str, end: str) -> np.ndarray:
    in_per = (our_data["Date"] >= start) & (our_data["Date"] <= end)
    ins = our_data["target_end"] <= pd.Timestamp(end) #end date
    index = np.where(in_per & ins)[0] 
    return index[index >= WINDOW - 1]

#windows
def build_windows(X: np.ndarray, y: np.ndarray, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    offs = np.arange(-WINDOW + 1, 1) #offset
    return X[index[:, None] + offs], y[index]


def main() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        our_data = load_dataset(ticker)
        our_data["target_end"] = target_window_end(ticker, our_data) #find end
        inpt = standardize(our_data)
        outpt = our_data[TARGET].to_numpy(dtype=np.float32) #targ
        #split the data
        for name, (start, end) in SPLITS.items():
            indxs = split_indices(our_data, start, end) 
            ins, outs = build_windows(inpt, outpt, indxs)
            dates = our_data["Date"].iloc[indxs].dt.strftime("%Y-%m-%d").to_numpy() 
            np.savez_compressed(SPLITS_DIR / f"{ticker}_{name}.npz", X=ins, y=outs, dates=dates) #save the data
        print(f"{ticker} split successfully")


if __name__ == "__main__":
    main()
