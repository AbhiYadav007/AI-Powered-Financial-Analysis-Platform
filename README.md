## 📂 Project Structure

```text
AI-Powered-Financial-Analysis/
│
├── code/
│   │
│   ├── chatbot/
│   │   ├── ai_prediction_chatbot.py
│   │   ├── visuals.py
│   │   └── __init__.py
│   │
│   ├── config/
│   │   ├── config.py
│   │   └── __init__.py
│   │
│   ├── dashboard/
│   │   └── dashboard_app.py
│   │
│   ├── data/
│   │   ├── stock_data/
│   │   │   ├── AAPL_stock_data.csv
│   │   │   ├── AMZN_stock_data.csv
│   │   │   ├── GOOGL_stock_data.csv
│   │   │   ├── META_stock_data.csv
│   │   │   ├── MSFT_stock_data.csv
│   │   │   ├── NVDA_stock_data.csv
│   │   │   └── TSLA_stock_data.csv
│   │   │
│   │   └── processed_data/
│   │       └── processed_stocks.parquet
│   │
│   ├── data_collection/
│   │   └── stock_downloader.py
│   │
│   ├── preprocessing/
│   │   └── spark_preprocessor.py
│   │
│   ├── ml_models/
│   │   └── spark_gbt_forecaster.py
│   │
│   ├── sql_interface/
│   │   └── database_manager.py
│   │
│   └── logs/
│
├── models/
│   ├── spark_gbt_forecaster/
│   └── investment_classifier/
│
└── screenshots/
    ├── Dashboard.png
    ├── Closing Price Trend.png
    ├── Predictions.png
    ├── RSI.png
    ├── C Moving Average.png
    ├── C Moving Average Crossover.png
    └── Chatbot.png
```
## Overview

The AI-Powered Financial Analysis Platform is an end-to-end financial analytics solution that combines Big Data processing, Machine Learning, Artificial Intelligence, and Data Visualization to analyze stock market data and generate future stock price predictions.

The platform collects historical stock market data from Yahoo Finance, processes the data using PySpark, generates technical indicators, stores processed information in SQLite, predicts stock prices using a Gradient Boosted Trees (GBT) model, and provides an AI-powered chatbot using Llama 3.2 through Ollama.

The entire system is integrated into an interactive Streamlit dashboard for visualization and user interaction.

## Features

- Historical stock data collection from Yahoo Finance
- Data preprocessing using PySpark
- Technical indicator generation
- SQLite database integration
- Stock price forecasting using GBTRegressor
- AI-powered financial chatbot
- Interactive Streamlit dashboard
- Forecast visualization
- Financial concept explanations
## Technology Stack

| Category | Technology |
|-----------|------------|
| Language | Python |
| Data Collection | yfinance |
| Big Data | PySpark |
| Machine Learning | Spark MLlib |
| Database | SQLite |
| Dashboard | Streamlit |
| Visualization | Plotly |
| AI Chatbot | Ollama + Llama 3.2 |
## Workflow

1. Download stock data from Yahoo Finance
2. Validate and clean data
3. Generate technical indicators
4. Store processed data in SQLite
5. Train GBT forecasting model
6. Generate future stock predictions
7. Interact through chatbot and dashboard
## Stocks Used

- AAPL (Apple)
- MSFT (Microsoft)
- GOOGL (Google)
- AMZN (Amazon)
- TSLA (Tesla)
- META (Meta)
- NVDA (NVIDIA)
