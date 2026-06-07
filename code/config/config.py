"""
Configuration settings for the AI-Powered Financial Analysis Platform

STUDENT TASK:
- Review all configuration settings
- Modify paths if needed for your system
- Add any additional configuration you need
- DO NOT hardcode sensitive information (API keys, passwords)
"""

import os

# ============================================================================
# PROJECT PATHS
# ============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#DATA_DIR
DATA_DIR = os.path.join(BASE_DIR,'data')
STOCK_DATA_DIR = os.path.join(DATA_DIR,'stock_data')
PROCESSED_DATA_DIR =os.path.join(DATA_DIR,'processed_data')
# Model and log directories
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# Dashboard directory
DASHBOARD_DIR = os.path.join(BASE_DIR, "dashboard")

# ============================================================================
# AUTO-CREATE REQUIRED DIRECTORIES
# ============================================================================

REQUIRED_DIRECTORIES = [
    DATA_DIR,
    STOCK_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    LOG_DIR
]

for directory in REQUIRED_DIRECTORIES:
    os.makedirs(directory, exist_ok=True)

# ============================================================================
# STOCK DATA SETTINGS
# ============================================================================

# Default stock tickers
DEFAULT_TICKERS = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "TSLA",
    "META",
    "NVDA"
]

# Historical stock data start date
DEFAULT_START_DATE = "2020-01-01"

# ============================================================================
# MACHINE LEARNING SETTINGS
# ============================================================================

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ============================================================================
# FEATURE ENGINEERING SETTINGS
# ============================================================================

MA_WINDOWS = [7,30,90]
RSI_WINDOW = 14
VOLATILITY_WINDOW = 30
# ============================================================================
# MODEL TRAINING SETTINGS
# ============================================================================

EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# ============================================================================
# DATABASE SETTINGS
# ============================================================================

DATABASE_NAME = "financial_analysis.db"
DATABASE_PATH = os.path.join(BASE_DIR, DATABASE_NAME)

# ============================================================================
# LOGGING SETTINGS
# ============================================================================

LOG_LEVEL = "INFO"

# ============================================================================
# API SETTINGS
# ============================================================================

# Store API keys using environment variables only
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")

# ============================================================================
# FILE SETTINGS
# ============================================================================

CSV_ENCODING = "utf-8"

# ============================================================================
# DASHBOARD SETTINGS
# ============================================================================

STREAMLIT_PORT = 8501

# ============================================================================
# DISPLAY SETTINGS
# ============================================================================

# ============================================================================
# FORECASTING SETTINGS
# ============================================================================

LOOKBACK_DAYS = 15
FORECAST_DAYS = 7

# ============================================================================
# MODEL STORAGE SETTINGS
# ============================================================================

MODEL_DIR = os.path.join(BASE_DIR, "models")

# ============================================================================
# SPARK GBT MODEL SETTINGS
# ============================================================================

GBT_MAX_ITER = 50
GBT_MAX_DEPTH = 5
GBT_LEARNING_RATE = 0.05
PANDAS_DISPLAY_ROWS = 10
PANDAS_DISPLAY_COLUMNS = 20

MODEL_DIR = "models"
PROCESSED_DATA_DIR = "data/processed_data"
print(__file__, "configuration loaded successfully")