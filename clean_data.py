from pathlib import Path
import pandas as pd

TICKERS = ["SPY", "TSLA"]
START = "2010-01-01"
END = "2025-12-31"
PRICE_COLS = ["Open", "High", "Low", "Close"]
OHLC_TOLERANCE = 1e-6
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# function to clean the data
def clean_data(our_data: pd.DataFrame) -> pd.DataFrame:
    our_data = our_data.sort_values("Date").reset_index(drop=True) #sort date
    our_data = our_data[(our_data["Date"] >= START) & (our_data["Date"] <= END)] #filter date
    our_data = our_data.dropna(subset=["Date"] + PRICE_COLS + ["Volume"]) #drop N/A values
    our_data = our_data[~our_data["Date"].duplicated(keep="first")] #drop duplicates
    our_data = our_data[(our_data[PRICE_COLS] > 0).all(axis=1)] #filter price

    tolerance = OHLC_TOLERANCE * our_data["Close"]
    inconsistent = ( #filter inconsistent data
        (our_data["High"] + tolerance < our_data[["Open", "Close", "Low"]].max(axis=1))
        | (our_data["Low"] - tolerance > our_data[["Open", "Close", "High"]].min(axis=1))
    )
    our_data = our_data[~inconsistent] 
    our_data = our_data[our_data["Volume"] > 0] #filter volume
    return our_data.reset_index(drop=True)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        raw_path = RAW_DIR / f"{ticker}_2010_2025.csv"
        our_data = clean_data(pd.read_csv(raw_path, parse_dates=["Date"]))
        our_data.to_csv(PROCESSED_DIR / f"{ticker}_2010_2025_clean.csv", index=False)
        print(f"{ticker} cleaned successfully")


if __name__ == "__main__":
    main()
