"""
sql_interface/database_manager.py
Required version for assignment
"""

import sqlite3
import pandas as pd


class DatabaseManager:

    def __init__(self, db_path=None):

        if db_path is None:
            db_path = r"C:\Capstone Project\Project\project_template\financial_analysis.db"
        self.db_path = db_path
        self.conn = sqlite3.connect(
        db_path,
        check_same_thread=False)
        print("Database path:", self.db_path)

    def create_table(self):

        create_query = """
        CREATE TABLE IF NOT EXISTS stock_data (
            ticker TEXT NOT NULL,
            date DATETIME NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            ma_7 REAL,
            ma_30 REAL,
            ma_90 REAL,
            rsi REAL,
            volatility REAL,
            daily_return REAL,
            sharpe_ratio REAL,
            PRIMARY KEY (ticker, date)
        );
        """

        cursor = self.conn.cursor()
        cursor.execute(create_query)

        self.conn.commit()

        print("Table created successfully.")


    def load_parquet_to_sqlite(
    self,
    spark,
    parquet_path="Project/project_template/data/processed_data/processed_stocks.parquet"):
        # Read parquet using Spark
        pdf = spark.read.parquet(parquet_path).toPandas()

        # Convert columns to lowercase
        pdf.columns = [col.lower() for col in pdf.columns]

        # Insert into SQLite
        pdf.to_sql(
            "stock_data",
            self.conn,
            if_exists="replace",
            index=False
        )

        print("Data inserted into SQLite successfully.")

    def create_indexes(self):

        index_query = """
        CREATE INDEX IF NOT EXISTS idx_ticker_date
        ON stock_data(ticker, date);
        """

        cursor = self.conn.cursor()
        cursor.execute(index_query)

        self.conn.commit()

        print("Indexes created successfully.")

    def get_stock_data(self, ticker):

        query = """
        SELECT *
        FROM stock_data
        WHERE ticker = ?
        ORDER BY date DESC
        """

        df = pd.read_sql_query(
            query,
            self.conn,
            params=(ticker,)
        )

        return df

    def get_latest_prices(self):

        query = """
        SELECT s1.*
        FROM stock_data s1
        INNER JOIN (
            SELECT ticker,
                   MAX(date) AS latest_date
            FROM stock_data
            GROUP BY ticker
        ) s2
        ON s1.ticker = s2.ticker
        AND s1.date = s2.latest_date
        """

        df = pd.read_sql_query(query, self.conn)

        return df


    def close_connection(self):
        self.conn.close()



if __name__ == "__main__":

    from pyspark.sql import SparkSession

    # Create Spark session
    spark = SparkSession.builder \
        .appName("Financial Database") \
        .getOrCreate()

    # Create database manager
    db = DatabaseManager()

    # Create table
    db.create_table()

    # Load parquet data
    db.load_parquet_to_sqlite(
        spark,
        "Project/project_template/data/processed_data/processed_stocks.parquet"
    )

    # Create indexes
    db.create_indexes()

    # Example query
    print("\nAAPL DATA:")
    print(db.get_stock_data("AAPL").head())

    # Latest prices
    print("\nLATEST PRICES:")
    print(db.get_latest_prices())

    # Close connection
    db.close_connection()

    # Stop Spark
    spark.stop()