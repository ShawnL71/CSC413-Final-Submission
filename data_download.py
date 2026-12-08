from pathlib import Path
import pandas as pd
import yfinance as yf

TICKERS = ["SPY", "TSLA"]
START = "2010-01-01"
END = "2026-01-01"
INTERVAL = "1d"
RAW_DIR = Path("data/raw")

# function to get data from yfinance
def get_data(ticker: str) -> pd.DataFrame:
    our_data = yf.download( # from yfinance library
        ticker,
        start=START,
        end=END,
        interval=INTERVAL,
        auto_adjust=True,
        multi_level_index=False,
        progress=False,
    )
    our_data = our_data.sort_index() # sort by index
    our_data.index.name = "Date" 
    return our_data


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True) 
    for ticker in TICKERS:
        our_data = get_data(ticker)
        our_data.to_csv(RAW_DIR / f"{ticker}_2010_2025.csv")
        print(f"{ticker} downloaded successfully")


if __name__ == "__main__":
    main()
