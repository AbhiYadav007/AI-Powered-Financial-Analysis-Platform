"""
PySpark Data Preprocessing and Feature Engineering

STUDENT TASK (30 points):
Implement PySpark-based data preprocessing and feature engineering for stock data

LEARNING OBJECTIVES:
- Load data into Spark DataFrames
- Use Window functions for time series features
- Calculate technical indicators (MA, RSI, Volatility)
- Handle missing values
- Save processed data as Parquet

EXPECTED OUTPUT:
- Parquet file: data/processed_stocks.parquet
- Columns: Ticker, Date, Open, High, Low, Close, Volume,
           MA_7, MA_30, MA_90, RSI, Volatility, Daily_Return, Sharpe_Ratio
- ~6270 rows (1254 per ticker × 5 tickers)
"""

import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.functions import col


# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    STOCK_DATA_DIR, PROCESSED_DATA_DIR,
    MA_WINDOWS, RSI_WINDOW, VOLATILITY_WINDOW
)


class SparkPreprocessor:
    """PySpark-based data preprocessing and feature engineering"""

    def __init__(self, spark=None):
        """
        Initialize preprocessor with Spark session

        Args:
            spark: SparkSession (creates new one if None)

        TODO: Students - Complete initialization
        """
        if spark is None:
            self.spark = SparkSession.builder \
                .appName("StockPreprocessing") \
                .config("spark.driver.memory", "4g") \
                .getOrCreate()
        else:
            self.spark = spark
    def load_csv_files(self):
            """Load CSV files into Spark DataFrame"""

            print(f"\nLoading CSV files from {STOCK_DATA_DIR}...")

            csv_files = [
                os.path.join(STOCK_DATA_DIR, file).replace("\\", "/")
                for file in os.listdir(STOCK_DATA_DIR)
                if file.endswith(".csv")
            ]

            print("CSV Files Found:")
            for file in csv_files:
                print(file)

            # Read CSV files safely
            df = self.spark.read \
                .option("header", True) \
                .option("inferSchema", False) \
                .option("mode", "DROPMALFORMED") \
                .csv(csv_files)

            # Print schema for debugging
            print("\nInitial Schema:")
            df.printSchema()

            # Clean column names
            df = df.toDF(*[c.strip() for c in df.columns])

            # Convert numeric columns safely
            numeric_columns = [
                "Open",
                "High",
                "Low",
                "Close",
                "Adj Close",
                "Volume"
            ]

            for col_name in numeric_columns:
                if col_name in df.columns:
                    df = df.withColumn(
                        col_name,
                        F.when(
                            F.col(col_name).rlike("^[0-9.]+$"),
                            F.col(col_name).cast("double")
                        ).otherwise(None)
                    )

            # Convert Date
            df = df.withColumn("Date", F.to_date(F.col("Date")))

            print(f"\nLoaded {df.count()} rows")

            return df
            

    def calculate_moving_averages(self, df, windows=[7, 30, 90]):
        """
        Calculate moving averages using PySpark Window functions

        Args:
            df: Spark DataFrame
            windows: List of window sizes (e.g., [7, 30, 90])

        Returns:
            DataFrame with MA columns added

        TODO: Students - Implement this function (8 points)

        HINTS:
        1. Window specification: Window.partitionBy('Ticker').orderBy('Date').rowsBetween(-N+1, 0)
        2. For 7-day MA: rowsBetween(-6, 0) means current row + previous 6 rows = 7 total
        3. Use F.avg('Close').over(window) to calculate average
        4. Create columns: MA_7, MA_30, MA_90
        5. Loop through window sizes to avoid code duplication

        FORMULA:
            MA_N = Average of last N closing prices
        """
        print(f"\nCalculating moving averages: {windows}")

        # YOUR CODE HERE
        for w in windows:
            ma_window = Window.partitionBy("Ticker").orderBy("Date").rowsBetween(-(w-1),0)
            df = df.withColumn(f"MA_{w}", F.avg("Close").over(ma_window))
            print(f"Moving average Calculated)")
        return df

    def calculate_rsi(self, df, window=14):
        """
        Calculate RSI (Relative Strength Index)

        Args:
            df: Spark DataFrame
            window: RSI window size (default: 14)

        Returns:
            DataFrame with RSI column added

        TODO: Students - Implement this function (10 points)

        RSI FORMULA (5 steps):
        1. Calculate price changes: Change = Close - Previous Close
        2. Separate gains and losses:
           - Gain = Change if Change > 0 else 0
           - Loss = -Change if Change < 0 else 0
        3. Calculate average gain and loss over window (14 days)
           - Avg Gain = Average of Gains over window
           - Avg Loss = Average of Losses over window
        4. Calculate RS = Avg Gain / Avg Loss
        5. Calculate RSI = 100 - (100 / (1 + RS))

        HINTS:
        1. Use F.lag('Close', 1) to get previous day's close
        2. Use F.when() for conditional logic (separate gains/losses)
        3. Use Window.partitionBy('Ticker').orderBy('Date') for each stock
        4. Use rolling window: rowsBetween(-(window-1), 0) for averages
        5. Drop intermediate columns at the end to keep DataFrame clean

        RSI INTERPRETATION:
        - RSI > 70: Overbought (potential sell signal)
        - RSI < 30: Oversold (potential buy signal)
        - RSI = 50: Neutral
        """
        print(f"\nCalculating RSI (window={window})...")

        # YOUR CODE HERE
        base_window = Window.partitionBy("Ticker").orderBy("Date")
        rolling_window = base_window.rowsBetween(-(window-1),0)
        df = df.withColumn('Prev_Close' ,F.lag('Close',1).over(base_window))
        #pricing change
        df = df.withColumn("Change",F.col("Close")-F.col("Prev_Close"))
        #gains
        df = df.withColumn('Gain',F.when(F.col('Change')>0,F.col('Change')).otherwise(0))
        #losses
        df = df.withColumn('Loss',F.when(F.col('Change')<0,-F.col('Change')).otherwise(0))
        #AVG GAIN
        df = df.withColumn('Avg_Gain',F.avg("Gain").over(rolling_window))
        #AVG LOSS
        df = df.withColumn('Avg_Loss',F.avg("Loss").over(rolling_window))
        #RS
        df =  df.withColumn('RS',F.when(F.col("Avg_Loss")!=0,F.col("Avg_Gain") / F.col("Avg_Loss")))
    #RSI
        df = df.withColumn("RSI",100-(100/(1+F.col("RS"))))
    #dropping intermediate columns
        df = df.drop("Prev_Close","Change","Gain","Loss","Avg_Gain","Avg_Loss","RS")
        return df

    def calculate_volatility(self, df, window=30):
        """
        Calculate rolling volatility (standard deviation of close prices)

        Args:
            df: Spark DataFrame
            window: Volatility window size (default: 30)

        Returns:
            DataFrame with Volatility column added

        TODO: Students - Implement this function (3 points)

        FORMULA:
            Volatility = Standard Deviation of Close price over rolling window

        HINTS:
        1. Use Window.partitionBy('Ticker').orderBy('Date').rowsBetween(-(window-1), 0)
        2. Use F.stddev('Close').over(window) to calculate rolling std dev
        3. Higher volatility = more risky stock
        """
        print(f"\nCalculating volatility (window={window})...")

        # YOUR CODE HERE
        vol_window = Window.partitionBy("Ticker").orderBy("Date").rowsBetween(-(window-1),0)
        df = df.withColumn("Volatility",F.stddev("Close").over(vol_window))
        print(f"  Created Volatility column")
        return df

    def calculate_returns(self, df):
        """
        Calculate daily returns and Sharpe ratio

        Args:
            df: Spark DataFrame

        Returns:
            DataFrame with Daily_Return and Sharpe_Ratio columns

        TODO: Students - Implement this function (4 points)

        DAILY RETURN FORMULA:
            Daily_Return = (Close - Previous Close) / Previous Close

        SHARPE RATIO FORMULA:
            Sharpe_Ratio = Mean(Daily_Return) / Std_Dev(Daily_Return)

        HINTS:
        1. Use lag() to get previous close
        2. Use Window functions for mean and stddev
        """
        print(f"\nCalculating returns and Sharpe ratio...")
        base_window = Window.partitionBy("Ticker").orderBy("Date")
        sharpe_window =Window.partitionBy('Ticker').orderBy('Date').rowsBetween(Window.unboundedPreceding,0)
        #previous close
        df=df.withColumn("Prev_Close",F.lag("Close",1).over(base_window))
        #daily return
        df=df.withColumn("Daily_Return",(F.col("Close")-F.col('Prev_Close'))/F.col("Prev_Close"))
        #rolling mean and rturns
        df=df.withColumn("Mean_Return",F.avg("Daily_Return").over(sharpe_window))
        #rolling stddev of returns
        df=df.withColumn("Std_Return",F.stddev("Daily_Return").over(sharpe_window))
        #sharpe ratio
        df=df.withColumn("Sharpe_Ratio",F.when(F.col("Std_Return")!=0,F.col("Mean_Return")/F.col("Std_Return")))
        #cleanup intermediate columns
        df= df.drop("Prev_Close","Mean_Return","Std_Return")
        print(f"created daily return and sharpe ratio columns")
        return df


    def handle_missing_values(self, df):
        """
        Handle missing values in the dataset

        Args:
            df: Spark DataFrame

        Returns:
            DataFrame with missing values handled

        TODO: Students - Implement missing value handling

        STRATEGIES:
        1. Drop rows with missing critical values (Open, High, Low, Close, Volume)
        2. Forward fill missing indicator values (MA, RSI, etc.)
        3. Or drop rows with any missing values

        HINTS:
        - Use df.dropna() to drop rows with null values
        - Or use df.na.fill() to fill with specific values
        """
        print(f"\nHandling missing values...")
        #drop rows with missing values
        critical_columns = ["Open", "High", "Low", "Close", "Volume"]
        df = df.dropna(subset=critical_columns)
        df= df.dropna()
        print(f"missng values rows dropped)")
        return df

    def save_to_parquet(self, df, output_path):
        """
        Save processed data to Parquet format

        Args:
            df: Processed Spark DataFrame
            output_path: Path to save Parquet file

        TODO: Students - Save DataFrame as Parquet (2 points)

        HINTS:
        - Use df.write.parquet()
        - Use mode='overwrite' to replace existing files
        - Parquet is columnar format, faster than CSV
        """
        print(f"\nSaving to Parquet: {output_path}")

        df.write.mode('overwrite').parquet(output_path)




        print(f"✅ Saved processed data to {output_path}")


def run_preprocessing(spark=None):
    """
    Main function to run preprocessing pipeline

    TODO: Students - Complete this function

    STEPS:
    1. Create SparkPreprocessor instance
    2. Load CSV files
    3. Run preprocessing
    4. Save to Parquet
    5. Show sample data
    """
    print("="*60)
    print("PYSPARK DATA PREPROCESSING")
    print("="*60)

    preprocessor = SparkPreprocessor(spark)
    #loading data
    df = preprocessor.load_csv_files()
    #feature engineering
    df = preprocessor.calculate_moving_averages(df, MA_WINDOWS)
    df = preprocessor.calculate_rsi(df, RSI_WINDOW)
    df = preprocessor.calculate_volatility(df, VOLATILITY_WINDOW)
    df = preprocessor.calculate_returns(df)
    #handling missing values
    processed_df = preprocessor.handle_missing_values(df)
    #saving to parquet
    output_path = os.path.join(PROCESSED_DATA_DIR, "processed_stocks.parquet")
    preprocessor.save_to_parquet(processed_df, output_path)
    print("\nFinal Schema:")
    processed_df.printSchema()
    print("\nSample Data:")
    processed_df.show(5)


    return processed_df


if __name__ == "__main__":
    """
    Run this file to test your preprocessing

    Usage: python preprocessing/spark_preprocessor.py
    """
    spark = SparkSession.builder \
        .appName("StockPreprocessing") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()

    run_preprocessing(spark)

    spark.stop()
