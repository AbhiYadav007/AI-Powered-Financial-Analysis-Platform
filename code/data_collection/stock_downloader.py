"""
Stock Data Downloader using Yahoo Finance API

STUDENT TASK (20 points):
Implement functions to download historical stock data from Yahoo Finance

WHAT YOU'LL LEARN:
- API integration with yfinance
- Error handling and data validation
- File I/O operations
- Data quality checks

EXPECTED OUTPUT:
- CSV files in data/stock_data/
- Format: {TICKER}_stock_data.csv
- Columns: Ticker, Date, Open, High, Low, Close, Volume
- ~1254 rows per ticker (5 years daily data)
"""

import yfinance as yf
import pandas as pd
import os
from datetime import datetime
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    STOCK_DATA_DIR,
    DEFAULT_TICKERS,
    DEFAULT_START_DATE
)


class StockDownloader:
    """Downloads historical stock data from Yahoo Finance"""

    def __init__(self, tickers=None, start_date=None, end_date=None):
        """
        Initialize downloader
        """
        self.tickers = tickers or DEFAULT_TICKERS
        self.start_date = start_date or DEFAULT_START_DATE
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')

        os.makedirs(STOCK_DATA_DIR, exist_ok=True)

    def download_stock_data(self, ticker):
        """
        Download data for one ticker

        Returns:
            DataFrame with columns:
            Ticker, Date, Open, High, Low, Close, Volume
        """
        print(f"Downloading {ticker}...")

        try:
            df = yf.download(
                ticker,
                start=self.start_date,
                end=self.end_date,
                progress=False,
                threads=False,
                auto_adjust=False
            )

            if df.empty:
                print(f"Warning: No data found for {ticker}")
                return None

            # Handle MultiIndex columns returned by some yfinance versions
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            # Convert Date index to column
            df.reset_index(inplace=True)

            # Ensure Date is datetime
            df["Date"] = pd.to_datetime(df["Date"])

            # Add ticker column
            df["Ticker"] = ticker

            required_columns = [
                "Ticker",
                "Date",
                "Open",
                "High",
                "Low",
                "Close",
                "Volume"
            ]

            df = df[required_columns]

            print(f"Downloaded {len(df)} rows for {ticker}")

            return df

        except Exception as e:
            print(f"Error downloading {ticker}: {e}")
            return None

    def download_all(self):
        """
        Download data for all tickers

        Returns:
            dict {ticker: dataframe}
        """
        stock_data = {}

        for ticker in self.tickers:
            try:
                df = self.download_stock_data(ticker)

                if df is not None:
                    stock_data[ticker] = df
                    print(f"Successfully stored data for {ticker}")
                else:
                    print(f"Skipping {ticker}")

            except Exception as e:
                print(f"Error processing {ticker}: {e}")

        return stock_data

    def save_to_csv(self, stock_data):
        """
        Save downloaded data to CSV files
        """
        print("\nSaving CSV files...")

        for ticker, df in stock_data.items():
            filename = f"{ticker}_stock_data.csv"
            filepath = os.path.join(STOCK_DATA_DIR, filename)

            try:
                df.to_csv(filepath, index=False)
                print(f"Saved: {filepath}")

            except Exception as e:
                print(f"Error saving {ticker}: {e}")

    def validate_data(self, stock_data):
        """
        Validate stock data quality

        Checks:
        - Minimum 200 rows
        - Missing values
        - Duplicate dates
        - Positive prices
        - Extreme daily changes (>50%)
        """
        print("\nValidating data quality...")

        all_valid = True

        for ticker, df in stock_data.items():

            # Minimum rows
            if len(df) < 200:
                print(f"{ticker}: Insufficient rows ({len(df)})")
                all_valid = False

            # Missing values
            critical_columns = [
                "Open",
                "High",
                "Low",
                "Close",
                "Volume"
            ]

            missing_values = (
                df[critical_columns]
                .isnull()
                .sum()
                .sum()
            )

            if missing_values > 0:
                print(f"{ticker}: Found {missing_values} missing values")
                all_valid = False

            # Duplicate dates
            duplicate_dates = df["Date"].duplicated().sum()

            if duplicate_dates > 0:
                print(f"{ticker}: Found {duplicate_dates} duplicate dates")
                all_valid = False

            # Positive prices
            price_columns = ["Open", "High", "Low", "Close"]

            for col in price_columns:
                if (df[col] <= 0).any():
                    print(f"{ticker}: Non-positive values found in {col}")
                    all_valid = False

            # Extreme daily changes (>50%)
            daily_change = df["Close"].pct_change().abs()

            if (daily_change > 0.50).any():
                print(f"{ticker}: Extreme daily price changes found (>50%)")
                all_valid = False

        if all_valid:
            print("✓ All validation checks passed")
        else:
            print("✗ Validation failed")

        return all_valid


def run_data_collection():
    """
    Main orchestration function
    """
    print("=" * 60)
    print("STOCK DATA COLLECTION")
    print("=" * 60)

    # Create downloader
    downloader = StockDownloader()

    # Download data
    stock_data = downloader.download_all()

    if not stock_data:
        print("No stock data downloaded.")
        return

    # Validate data
    if downloader.validate_data(stock_data):
        print("\nData validation passed.")
        downloader.save_to_csv(stock_data)
    else:
        print("\nData validation failed.")
        print("Please review the issues above.")

    # Summary
    print("\n" + "=" * 60)
    print("DATA COLLECTION COMPLETE")
    print("=" * 60)

    total_rows = 0

    for ticker, df in stock_data.items():
        rows = len(df)
        total_rows += rows
        print(f"{ticker}: {rows} rows")

    print(f"\nTotal Tickers: {len(stock_data)}")
    print(f"Total Rows: {total_rows}")


if __name__ == "__main__":
    run_data_collection()