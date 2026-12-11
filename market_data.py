"""
Single source of price data for every script.

Prices are downloaded once from yfinance and cached in data/, so every script sees
exactly the same numbers (yfinance's adjusted prices shift slightly between downloads).

    python market_data.py            # download if the cache is missing
    python market_data.py --refresh  # force a fresh download
"""
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
START, END = "2010-01-01", "2026-12-01"   # END is exclusive in yfinance; fixed for reproducibility
MARKET = "^NSEI"                          # NIFTY 50

SECTOR = {
    "HDFCBANK.NS": "Banking", "ICICIBANK.NS": "Banking", "SBIN.NS": "Banking",
    "KOTAKBANK.NS": "Banking", "TCS.NS": "IT", "INFY.NS": "IT", "WIPRO.NS": "IT",
    "HCLTECH.NS": "IT", "RELIANCE.NS": "Energy", "ONGC.NS": "Energy",
    "POWERGRID.NS": "Utilities", "HINDUNILVR.NS": "Consumer staples",
    "ITC.NS": "Consumer staples", "NESTLEIND.NS": "Consumer staples",
    "SUNPHARMA.NS": "Pharma", "DRREDDY.NS": "Pharma", "CIPLA.NS": "Pharma",
    "BHARTIARTL.NS": "Telecom", "MARUTI.NS": "Autos",
}
TICKERS = list(SECTOR)


def download():
    import yfinance as yf

    raw = yf.download(TICKERS + [MARKET], start=START, end=END, auto_adjust=True, progress=False)
    DATA_DIR.mkdir(exist_ok=True)
    raw["Close"].to_csv(DATA_DIR / "close.csv")
    raw["Volume"].to_csv(DATA_DIR / "volume.csv")
    info = {"source": "yfinance (auto_adjust=True)", "start": START, "end_exclusive": END,
            "downloaded": date.today().isoformat(), "tickers": TICKERS + [MARKET]}
    (DATA_DIR / "download_info.json").write_text(json.dumps(info, indent=2))
    print(f"Saved {len(raw)} rows to {DATA_DIR}")


def load(start=None, end=None):
    """Return (close, volume) DataFrames for [start, end], downloading the cache if needed."""
    if not (DATA_DIR / "close.csv").exists():
        download()
    close = pd.read_csv(DATA_DIR / "close.csv", index_col=0, parse_dates=True)
    volume = pd.read_csv(DATA_DIR / "volume.csv", index_col=0, parse_dates=True)
    close, volume = close.loc[start:end], volume.loc[start:end]
    return close[TICKERS + [MARKET]], volume[TICKERS + [MARKET]]


def load_returns(start=None, end=None):
    """Daily simple returns (no forward-fill) and daily traded value, rows with any gap dropped."""
    close, volume = load(start, end)
    returns = close.pct_change(fill_method=None).dropna()
    traded_value = (close[TICKERS] * volume[TICKERS]).reindex(returns.index)
    return returns, traded_value


if __name__ == "__main__":
    if "--refresh" in sys.argv or not (DATA_DIR / "close.csv").exists():
        download()
    else:
        print(f"Cache present in {DATA_DIR} (use --refresh to re-download)")
