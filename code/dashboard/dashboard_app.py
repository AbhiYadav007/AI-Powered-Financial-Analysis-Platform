import os
import sys
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sql_interface.database_manager import DatabaseManager
from chatbot.ai_prediction_chatbot import AIPredictionChatbot
from ml_models.investment_classifier import InvestmentClassifier
from config.config import MODEL_DIR
from pyspark.sql import SparkSession
st.set_page_config(
    page_title="AI Financial Analysis Platform",
    layout="wide"
)

st.title("📈 AI-Powered Financial Analysis Platform")

# --------------------------------------------------
# Load Database
# --------------------------------------------------

@st.cache_resource
def load_db():
    return DatabaseManager()

db = load_db()

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

ticker = st.sidebar.selectbox(
    "Select Stock",
    ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA"]
)

# --------------------------------------------------
# Tabs
# --------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Historical Data",
    "Technical Indicators",
    "Forecasting",
    "AI Chatbot",
    "Concepts & Models"])

# ==================================================
# TAB 1
# ==================================================

with tab1:

    st.header("📊 Historical Stock Analysis")

    df = db.get_stock_data(ticker)

    if len(df) > 0:

        # ----------------------------------
        # Data Preparation
        # ----------------------------------

        df["date"] = pd.to_datetime(df["date"])

        latest = df.iloc[-1]

        current_price = latest["close"]

        latest_volatility = (
            latest["volatility"]
            if "volatility" in df.columns
            else 0
        )

        avg_volume = df["volume"].mean()

        # ----------------------------------
        # KPI Cards
        # ----------------------------------

        st.subheader("Key Metrics")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                label="Current Price",
                value=f"${current_price:.2f}"
            )

        with col2:
            st.metric(
                label="Volatility",
                value=f"{latest_volatility:.2f}"
            )

        with col3:
            st.metric(
                label="Average Volume",
                value=f"{avg_volume:,.0f}"
            )

        st.divider()

        # ----------------------------------
        # Historical Data Table
        # ----------------------------------

        st.subheader("Historical Stock Data")

        st.dataframe(
            df.tail(50),
            use_container_width=True
        )

        st.divider()

        # ----------------------------------
        # Closing Price Chart
        # ----------------------------------

        st.subheader("Closing Price Trend")

        fig_price = px.line(
            df,
            x="date",
            y="close",
            title=f"{ticker} Historical Closing Prices"
        )

        fig_price.update_layout(
            height=500,
            xaxis_title="Date",
            yaxis_title="Price ($)"
        )

        st.plotly_chart(
            fig_price,
            use_container_width=True
        )

        st.divider()

        # ----------------------------------
        # Moving Averages
        # ----------------------------------

        st.subheader("Moving Average Analysis")

        fig_ma = go.Figure()

        fig_ma.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["close"],
                name="Close Price"
            )
        )

        fig_ma.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["ma_7"],
                name="MA 7"
            )
        )

        fig_ma.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["ma_30"],
                name="MA 30"
            )
        )

        fig_ma.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["ma_90"],
                name="MA 90"
            )
        )

        fig_ma.update_layout(
            title="Moving Average Trends",
            xaxis_title="Date",
            yaxis_title="Price",
            height=550
        )

        st.plotly_chart(
            fig_ma,
            use_container_width=True
        )

        st.info(
            """
            MA7 = Short-Term Trend

            MA30 = Medium-Term Trend

            MA90 = Long-Term Trend
            """
        )

        st.divider()

        # ----------------------------------
        # RSI
        # ----------------------------------

        st.subheader("Relative Strength Index (RSI)")

        fig_rsi = go.Figure()

        fig_rsi.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["rsi"],
                name="RSI"
            )
        )

        fig_rsi.add_hline(
            y=70,
            line_dash="dash",
            annotation_text="Overbought"
        )

        fig_rsi.add_hline(
            y=30,
            line_dash="dash",
            annotation_text="Oversold"
        )

        fig_rsi.update_layout(
            title="RSI Indicator",
            xaxis_title="Date",
            yaxis_title="RSI Value",
            height=450
        )

        st.plotly_chart(
            fig_rsi,
            use_container_width=True
        )

        latest_rsi = df["rsi"].iloc[-1]

        if latest_rsi > 70:

            st.warning(
                f"RSI = {latest_rsi:.2f} → Stock may be OVERBOUGHT"
            )

        elif latest_rsi < 30:

            st.success(
                f"RSI = {latest_rsi:.2f} → Stock may be OVERSOLD"
            )

        else:

            st.info(
                f"RSI = {latest_rsi:.2f} → Neutral Zone"
            )

        st.divider()

        # ----------------------------------
        # Volatility Chart
        # ----------------------------------

        if "volatility" in df.columns:

            st.subheader("Volatility Trend")

            fig_vol = px.line(
                df,
                x="date",
                y="volatility",
                title="Historical Volatility"
            )

            fig_vol.update_layout(
                height=450,
                xaxis_title="Date",
                yaxis_title="Volatility"
            )

            st.plotly_chart(
                fig_vol,
                use_container_width=True
            )

            st.info(
                """
                Volatility measures how much
                stock prices fluctuate.

                Higher volatility generally
                indicates higher risk.
                """
            )

    else:

        st.warning("No data available for selected stock.")
# ==================================================
# TAB 2
# ==================================================

with tab2:

    st.header("📉 Technical Indicators Dashboard")

    df = db.get_stock_data(ticker)

    if len(df) > 0:

        df["date"] = pd.to_datetime(df["date"])

        latest = df.iloc[-1]

        st.subheader("Indicator Summary")

        col1, col2, col3 = st.columns(3)

        latest_rsi = latest["rsi"]

        latest_ma7 = latest["ma_7"]
        latest_ma30 = latest["ma_30"]

        trend_signal = (
            "Bullish"
            if latest_ma7 > latest_ma30
            else "Bearish"
        )

        col1.metric(
            "Latest RSI",
            f"{latest_rsi:.2f}"
        )

        col2.metric(
            "Trend Signal",
            trend_signal
        )

        col3.metric(
            "Latest Volatility",
            f"{latest['volatility']:.2f}"
        )

        st.divider()

        # ==================================
        # Moving Average Crossover Analysis
        # ==================================

        st.subheader("Moving Average Crossover Analysis")

        fig_ma = go.Figure()

        fig_ma.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["ma_7"],
                name="MA7"
            )
        )

        fig_ma.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["ma_30"],
                name="MA30"
            )
        )

        fig_ma.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["ma_90"],
                name="MA90"
            )
        )

        fig_ma.update_layout(
            title="Moving Average Comparison",
            xaxis_title="Date",
            yaxis_title="Price",
            height=500
        )

        st.plotly_chart(
            fig_ma,
            use_container_width=True
        )

        if latest_ma7 > latest_ma30:

            st.success(
                """
                Bullish Signal Detected

                MA7 is above MA30,
                indicating upward momentum.
                """
            )

        else:

            st.warning(
                """
                Bearish Signal Detected

                MA7 is below MA30,
                indicating weaker momentum.
                """
            )

        st.divider()

        # ==================================
        # RSI Dashboard
        # ==================================

        st.subheader("RSI Momentum Analysis")

        fig_rsi = go.Figure()

        fig_rsi.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["rsi"],
                name="RSI"
            )
        )

        fig_rsi.add_hline(
            y=70,
            line_dash="dash",
            annotation_text="Overbought"
        )

        fig_rsi.add_hline(
            y=30,
            line_dash="dash",
            annotation_text="Oversold"
        )

        fig_rsi.update_layout(
            height=450,
            title="RSI Trend"
        )

        st.plotly_chart(
            fig_rsi,
            use_container_width=True
        )

        if latest_rsi > 70:

            st.error(
                """
                RSI indicates OVERBOUGHT conditions.

                The stock may be due
                for a short-term correction.
                """
            )

        elif latest_rsi < 30:

            st.success(
                """
                RSI indicates OVERSOLD conditions.

                The stock may present
                a buying opportunity.
                """
            )

        else:

            st.info(
                """
                RSI is currently neutral.

                No strong momentum signal detected.
                """
            )

        st.divider()

        # ==================================
        # Volatility Analysis
        # ==================================

        st.subheader("Volatility Analysis")

        fig_vol = px.line(
            df,
            x="date",
            y="volatility",
            title="Historical Volatility"
        )

        fig_vol.update_layout(
            height=450
        )

        st.plotly_chart(
            fig_vol,
            use_container_width=True
        )

        avg_volatility = df["volatility"].mean()

        st.metric(
            "Average Historical Volatility",
            f"{avg_volatility:.2f}"
        )

        st.divider()

        # ==================================
        # Volume Analysis
        # ==================================

        st.subheader("Trading Volume Analysis")

        fig_volume = px.bar(
            df.tail(60),
            x="date",
            y="volume",
            title="Recent Trading Volume"
        )

        fig_volume.update_layout(
            height=450
        )

        st.plotly_chart(
            fig_volume,
            use_container_width=True
        )

        avg_volume = df["volume"].mean()

        st.metric(
            "Average Volume",
            f"{avg_volume:,.0f}"
        )

        st.divider()

        # ==================================
        # Indicator Interpretation
        # ==================================

        st.subheader("Indicator Interpretation")

        st.markdown("""
        ### RSI

        - Above 70 → Overbought
        - Below 30 → Oversold
        - 30–70 → Neutral

        ### Moving Averages

        - MA7 > MA30 → Bullish Trend
        - MA7 < MA30 → Bearish Trend

        ### Volatility

        - High Volatility = Higher Risk
        - Low Volatility = More Stable Price Action

        ### Volume

        - Increasing Volume confirms trends
        - Falling Volume may indicate weakening momentum
        """)

    else:

        st.warning(
            "No technical indicator data available."
        )

# ==================================================
# TAB 3
# ==================================================

with tab3:

    st.header("Forecast Future Prices")

    days = st.slider(
        "Days to Forecast",
        1,
        30,
        7
    )

    if st.button("Generate Forecast"):

        bot = AIPredictionChatbot()

        result = bot.predict_stock(
            ticker,
            days
        )

        st.text(result)

# ==================================================
# TAB 4
# ==================================================

with tab4:

    st.header("Financial AI Assistant")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    user_input = st.chat_input(
        "Ask about stocks..."
    )

    if user_input:

        bot = AIPredictionChatbot()

        response = bot.chat(user_input)

        st.session_state.messages.append(
            ("You", user_input)
        )

        st.session_state.messages.append(
            ("Bot", response)
        )

    for role, msg in st.session_state.messages:

        st.write(f"**{role}:** {msg}")
with tab5:

    st.header("Financial Concepts & ML Models")

    st.subheader("Model Summary")




    with st.expander("What is RSI?"):

        st.write("""
        RSI (Relative Strength Index) measures
        momentum in stock prices.

        Range: 0 - 100

        Above 70:
        Overbought

        Below 30:
        Oversold
        """)

    with st.expander("What is Volatility?"):

        st.write("""
        Volatility measures how much a stock
        price fluctuates.

        High volatility means higher risk
        and larger price movements.
        """)

    with st.expander("What are Moving Averages?"):

        st.write("""
        Moving averages smooth stock prices.

        MA7  : Short term trend

        MA30 : Medium term trend

        MA90 : Long term trend

        Traders use moving average crossovers
        to identify buy/sell signals.
        """)

    with st.expander("What is Sharpe Ratio?"):

        st.write("""
        Sharpe Ratio measures return relative
        to risk.

        Higher Sharpe Ratio indicates
        better risk-adjusted performance.
        """)

    with st.expander(
        "Gradient Boosted Trees (Forecasting Model)"
    ):

        st.write("""
        Our forecasting model uses
        Gradient Boosted Trees.

        It learns patterns from historical
        stock data and predicts future prices.

        Features include:

        • Open
        • High
        • Low
        • Close
        • Volume

        with multiple lag periods.
        """)



    with st.expander(
        "Project Workflow"
    ):

        st.write("""
        1. Download stock data

        2. PySpark feature engineering

        3. SQLite storage

        4. GBT Forecasting

        5. Random Forest Classification

        6. AI Chatbot using Ollama

        7. Streamlit Dashboard
        """)

# ==================================================
# TAB 6
# ==================================================

