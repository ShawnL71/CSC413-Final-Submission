from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TICKERS = ["SPY", "TSLA"]
FEATURES = ["log_return", "hl_range", "volume_change", "vol_5d"]
LABELS = {"log_return": "Daily log return", "hl_range": "Intraday range", "volume_change": "Volume change", "vol_5d": "5-day volatility"}
VOL_WINDOW = 5
PERCENTILES = [0.01, 0.05, 0.5, 0.95, 0.99]
PROCESSED_DIR = Path("data/processed")
FEATURES_DIR = Path("data/features")

#function to compute the features
def build_features(our_data: pd.DataFrame) -> pd.DataFrame:
    our_data = our_data.sort_values("Date").reset_index(drop=True)
    output_dat = our_data[["Date"]].copy()
    output_dat["log_return"] = np.log(our_data["Close"] / our_data["Close"].shift(1)) #ln(P_t / P_{t-1})
    output_dat["hl_range"] = np.log(our_data["High"] / our_data["Low"]) #ln(H_t / L_t)
    output_dat["volume_change"] = np.log(our_data["Volume"] / our_data["Volume"].shift(1)) #ln(V_t / V_{t-1})
    output_dat["vol_5d"] = np.sqrt((output_dat["log_return"] ** 2).rolling(VOL_WINDOW).mean()) #sqrt(mean(r_{t-j}^2), j=0..4)
    return output_dat.dropna().reset_index(drop=True)

#func describe the features
def describe(feats: pd.DataFrame) -> pd.DataFrame:
    describers = feats[FEATURES].describe(percentiles=PERCENTILES).T 
    describers["skew"] = feats[FEATURES].skew() #skewness
    describers["excess_kurtosis"] = feats[FEATURES].kurt() #excess kurtosis
    describers["n_inf"] = np.isinf(feats[FEATURES]).sum()
    describers["n_nan"] = feats[FEATURES].isna().sum()
    return describers


#func plot the distributions
def plot_distributions(feats: pd.DataFrame, ticker: str, path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    for i, col in enumerate(FEATURES):
        axies = axes[0, i]
        axies.hist(feats[col], bins=100)
        axies.set_title(LABELS[col], fontsize=9)
        axies.set_yscale("log")
        axies.set_ylabel("count (log scale)")

        axies = axes[1, i]
        axies.plot(feats["Date"], feats[col], lw=0.5)
        axies.set_title(f"{col} over time", fontsize=9)
    fig.suptitle(f"{ticker} feature distributions "
                 f"({feats['Date'].min().date()} to {feats['Date'].max().date()})")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        clean_path = PROCESSED_DIR / f"{ticker}_2010_2025_clean.csv" 

        our_data = pd.read_csv(clean_path, parse_dates=["Date"])
        feats = build_features(our_data) #build the features
        feats.to_csv(FEATURES_DIR / f"{ticker}_features.csv", index=False)
        describe(feats).to_csv(FEATURES_DIR / f"{ticker}_feature_stats.csv") #describe the features
        plot_distributions(feats, ticker, FEATURES_DIR / f"{ticker}_feature_distributions.png")
        print(f"{ticker} features built successfully")


if __name__ == "__main__":
    main()
