import os
import re
import sys
import pandas as pd
import ollama

from pyspark.sql import SparkSession

# Project imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sql_interface.database_manager import DatabaseManager
from ml_models.spark_gbt_forecaster import SparkGBTForecaster
from config.config import (
    DATABASE_PATH,
    MODEL_DIR,
    FORECAST_DAYS,
    PROCESSED_DATA_DIR,
)

class AIPredictionChatbot:

    def __init__(self):

        print("Initializing AI Financial Assistant...")

        # Database
        self.db = DatabaseManager(
        r"C:\Capstone Project\Project\project_template\financial_analysis.db"
        )

        # Spark
        self.spark = SparkSession.builder \
            .appName("FinancialChatbot") \
            .master("local[*]") \
            .getOrCreate()

        self.spark.sparkContext.setLogLevel("ERROR")
        print("Chatbot DB:", self.db.db_path)
        # Forecaster
        self.forecaster = SparkGBTForecaster(
            spark=self.spark
        )

        model_path = os.path.join(
            MODEL_DIR,
            "spark_gbt_forecaster"
        )

        try:
            self.forecaster.load_model(model_path)
            print("Forecast model loaded.")
        except Exception as e:
            print(f"Warning: Could not load model: {e}")

        print("Chatbot ready.\n")

    # =====================================================
    # INTENT DETECTION
    # =====================================================

    def detect_intent(self, query):

        q = query.lower()

        if "predict" in q or "forecast" in q:
            return "forecast"

        if "latest" in q and "price" in q:
            return "latest_prices"

        if "show" in q or "data" in q:
            return "stock_data"

        return "general"

    # =====================================================
    # TICKER EXTRACTION
    # =====================================================

    def extract_ticker(self, text):

        tickers = [
            "AAPL",
            "MSFT",
            "GOOGL",
            "AMZN",
            "TSLA",
            "META",
            "NVDA"
        ]

        text = text.upper()

        for ticker in tickers:
            if ticker in text:
                return ticker

        return None

    # =====================================================
    # DAYS EXTRACTION
    # =====================================================

    def extract_days(self, text):

        match = re.search(r"(\d+)\s*day", text.lower())

        if match:
            return int(match.group(1))

        return FORECAST_DAYS

    # =====================================================
    # STOCK DATA
    # =====================================================

    def get_stock_data(self, ticker):

        try:

            df = self.db.get_stock_data(ticker)

            if len(df) == 0:
                return f"No data found for {ticker}"

            return df.head(10).to_string(index=False)

        except Exception as e:
            return f"Error: {e}"

    # =====================================================
    # LATEST PRICES
    # =====================================================

    def get_latest_prices(self):

        try:

            df = self.db.get_latest_prices()

            return df[
                ["ticker", "date", "close"]
            ].to_string(index=False)

        except Exception as e:
            return f"Error: {e}"

    # =====================================================
    # FORECAST
    # =====================================================

    def predict_stock(self, ticker, days):

        try:


            parquet_path = os.path.join(
            PROCESSED_DATA_DIR,
            "processed_stocks.parquet"
)

            spark_df = self.spark.read.parquet(parquet_path)

            predictions = self.forecaster.predict_future(
                spark_df,
                ticker=ticker,
                num_days=days
            )

            return predictions.to_string(index=False)

        except Exception as e:
            return f"Prediction error: {e}"

    # =====================================================
    # OLLAMA
    # =====================================================

    def ask_llama(self, query):

        try:

            response = ollama.chat(
                model="llama3.2",
                messages=[
                    {
                        "role": "system",
                        "content":
                        """
                        You are a financial assistant.
                        Explain finance concepts clearly.
                        Keep answers concise.
                        """
                    },
                    {
                        "role": "user",
                        "content": query
                    }
                ]
            )

            return response["message"]["content"]

        except Exception as e:
            return f"Ollama Error: {e}"

    # =====================================================
    # MAIN CHAT ROUTER
    # =====================================================

    def chat(self, query):

        intent = self.detect_intent(query)

        if intent == "forecast":

            ticker = self.extract_ticker(query)

            if not ticker:
                return "Please specify a ticker."

            days = self.extract_days(query)

            return self.predict_stock(
                ticker,
                days
            )

        elif intent == "stock_data":

            ticker = self.extract_ticker(query)

            if not ticker:
                return "Please specify a ticker."

            return self.get_stock_data(ticker)

        elif intent == "latest_prices":

            return self.get_latest_prices()

        else:

            return self.ask_llama(query)

    # =====================================================
    # SHUTDOWN
    # =====================================================

    def close(self):

        self.db.close_connection()
        self.spark.stop()


# =========================================================
# MAIN LOOP
# =========================================================

if __name__ == "__main__":

    bot = AIPredictionChatbot()

    print("=" * 60)
    print("AI FINANCIAL ASSISTANT")
    print("=" * 60)

    print("\nExamples:")
    print("Predict AAPL next 7 days")
    print("Show TSLA data")
    print("Show latest prices")
    print("What is RSI?")
    print("Type 'exit' to quit\n")

    while True:

        query = input("\nYou: ")

        if query.lower() in ["exit", "quit"]:
            break

        try:

            response = bot.chat(query)

            print("\nBot:")
            print(response)

        except Exception as e:

            print(f"\nError: {e}")

    bot.close()

    print("\nGoodbye!")