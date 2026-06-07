"""
Spark MLlib Gradient Boosted Trees for Time Series Forecasting

STUDENT TASK (35 points):
Implement time series forecasting using Spark MLlib GBT Regressor

LEARNING OBJECTIVES:
- Create lagged features for time series
- Train Gradient Boosted Trees model
- Make multi-step predictions
- Evaluate model performance

EXPECTED OUTPUT:
- Trained model saved to data/models/spark_gbt_forecaster/
- Test R² Score: 0.90+ (90%+ accuracy)
- Test RMSE: $25-40
- Mean % Error: < 10%
"""
import pandas as pd
import random
from pyspark.sql import SparkSession
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline
from pyspark.sql.functions import col, lag
import pyspark.sql.functions as F
from pyspark.sql.window import Window
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import MODEL_DIR, LOOKBACK_DAYS, FORECAST_DAYS, \
    GBT_MAX_ITER, GBT_MAX_DEPTH, GBT_LEARNING_RATE


class SparkGBTForecaster:
    """
    Time Series Forecasting using Spark MLlib Gradient Boosted Trees

    TODO: Students - Complete all methods marked with TODO
    """

    def __init__(self, spark=None, lookback_days=30, forecast_days=7):
        """
        Initialize forecaster

        Args:
            spark: SparkSession
            lookback_days: Number of historical days to use as features
            forecast_days: Number of days to forecast

        TODO: Complete initialization
        """
        self.spark = spark
        self.lookback_days = lookback_days
        self.forecast_days = forecast_days
        self.model = None
        self.pipeline_model = None
        self.feature_columns = []

    def create_lagged_features(self, df):

        print(f"\nCreating {self.lookback_days}-day lagged features...")

        self.feature_columns = []

        window = Window.partitionBy("Ticker").orderBy("Date")

        base_features = [
            "Close",
            "Open",
            "High",
            "Low",
            "Volume"
        ]

        batches = [
            (1, 10),
            (11, 20),
            (21, 30)
        ]

        for start_lag, end_lag in batches:

            print(f"Creating lag features {start_lag}-{end_lag}")

            for feature in base_features:

                for lag_day in range(start_lag, end_lag + 1):

                    feature_name = f"{feature}_lag_{lag_day}"

                    df = df.withColumn(
                        feature_name,
                        lag(col(feature), lag_day).over(window)
                    )

                    self.feature_columns.append(feature_name)

            df = df.cache()
            df.count()

        technical_features = [
            "MA_7",
            "MA_30",
            "MA_90",
            "RSI",
            "Volatility",
            "Daily_Return",
            "Sharpe_Ratio"
        ]

        for feature in technical_features:

            if feature in df.columns:
                self.feature_columns.append(feature)

        df = df.withColumn(
            "target",
            lag(col("Close"), -1).over(window)
        )

        df = df.dropna()

        print(f"Total Features Created: {len(self.feature_columns)}")

        return df

    def train(self, spark_df):
        """
        Train the GBT model

        Args:
            spark_df: Spark DataFrame with features

        Returns:
            dict: Training metrics

        TODO: Students - Implement training (10 points)

        STEPS:
        1. Create lagged features
        2. Rename 'target' to 'label'
        3. Split data: 80% train, 10% val, 10% test
        4. Create VectorAssembler
        5. Create GBTRegressor
        6. Create Pipeline
        7. Train model
        8. Evaluate on train/val/test sets

        HINTS:
        - Use VectorAssembler to combine features into single vector
        - Use GBTRegressor with hyperparameters from config
        - Use RegressionEvaluator for metrics (RMSE, R², MAE)

        """


        print("Training Gradient Boosted Trees model...")
        feature_df = self.create_lagged_features(spark_df)
        feature_df = feature_df.withColumnRenamed('target', 'label')
        feature_df = feature_df.orderBy("Date")

        row_window = Window.orderBy("Date")

        feature_df = feature_df.withColumn(
            "row_num",
        F.row_number().over(row_window)
        )

        total_rows = feature_df.count()

        train_end = int(total_rows * 0.80)
        val_end = int(total_rows * 0.90)

        train_df = feature_df.filter(
            col("row_num") <= train_end
        )

        val_df = feature_df.filter(
            (col("row_num") > train_end) &
            (col("row_num") <= val_end)
        )

        test_df = feature_df.filter(
            col("row_num") > val_end
        )

        train_df = train_df.drop("row_num")
        val_df = val_df.drop("row_num")
        test_df = test_df.drop("row_num")
        print(f"Train rows: {train_df.count()}")
        print(f"Validation rows: {val_df.count()}")
        print(f"Test rows: {test_df.count()}")
        print(f"Feature count: {len(self.feature_columns)}")
        assembler = VectorAssembler(inputCols=self.feature_columns,outputCol='features')
        gbt = GBTRegressor(featuresCol='features',labelCol='label',predictionCol='prediction',maxIter=GBT_MAX_ITER,maxDepth=GBT_MAX_DEPTH,stepSize=GBT_LEARNING_RATE,seed =42)
        pipeline = Pipeline(stages=[assembler,gbt])
        print('Fitting model...')
        self.pipeline_model = pipeline.fit(train_df)
        print('trained model')
        train_predictions = self.pipeline_model.transform(train_df)
        val_predictions = self.pipeline_model.transform(val_df)
        test_predictions = self.pipeline_model.transform(test_df)
        rmse_evaluator = RegressionEvaluator(labelCol='label',predictionCol='prediction',metricName='rmse')
        r2_evaluator = RegressionEvaluator(labelCol='label',predictionCol='prediction',metricName='r2')
        mae_evaluator = RegressionEvaluator(labelCol='label',predictionCol='prediction',metricName='mae')
        metrics = {
            'train_rmse': rmse_evaluator.evaluate(train_predictions),
            'val_rmse': rmse_evaluator.evaluate(val_predictions),
            'test_rmse': rmse_evaluator.evaluate(test_predictions),

            'train_r2': r2_evaluator.evaluate(train_predictions),
            'val_r2': r2_evaluator.evaluate(val_predictions),
            'test_r2': r2_evaluator.evaluate(test_predictions),

            'train_mae': mae_evaluator.evaluate(train_predictions),
            'val_mae': mae_evaluator.evaluate(val_predictions),
            'test_mae': mae_evaluator.evaluate(test_predictions)
        }
        test_pdf = test_predictions.select('label', 'prediction').toPandas()
        test_pdf['pc_error'] = (test_pdf['label'] - test_pdf['prediction'])/test_pdf['label'].abs()

        metrics['test_mean_pc_error'] = test_pdf['pc_error'].mean()
        print("\n========== MODEL PERFORMANCE ==========")
        print(f"Train R²: {metrics['train_r2']:.4f}")
        print(f"Validation R²: {metrics['val_r2']:.4f}")
        print(f"Test R²: {metrics['test_r2']:.4f}")
        print(f"Train RMSE: ${metrics['train_rmse']:.2f}")
        print(f"Validation RMSE: ${metrics['val_rmse']:.2f}")
        print(f"Test RMSE: ${metrics['test_rmse']:.2f}")
        print(f"Train MAE: ${metrics['train_mae']:.2f}")
        print(f"Validation MAE: ${metrics['val_mae']:.2f}")
        print(f"Test MAE: ${metrics['test_mae']:.2f}")
        print(f"Test Mean % Error: {metrics['test_mean_pc_error']*100:.2f}%")       

        return metrics

    def predict_future(self, df, ticker, num_days=7):

        print(f"Predicting future prices for {ticker}...")

        ticker_df = df.filter(col("Ticker") == ticker)

        feature_df = self.create_lagged_features(ticker_df)

        feature_df = feature_df.withColumnRenamed(
            "target",
            "label"
        )

        current_df = feature_df.orderBy(
            col("Date").desc()
        ).limit(1)

        predictions = []

        for day in range(num_days):

            pred_df = self.pipeline_model.transform(
                current_df
            )

            prediction = pred_df.select(
                "prediction"
            ).collect()[0]["prediction"]

            prediction = pred_df.select("prediction").first()["prediction"]

            predictions.append({
                "Day": day + 1,
                "Ticker": ticker,
                "Predicted_Close": round(
                    prediction,
                    2
                )
            })

        return pd.DataFrame(predictions)


    def save_model(self, filepath):
        """Save trained model"""
        self.pipeline_model.write().overwrite().save(filepath)
        print(f"Model saved: {filepath}")

    def load_model(self, filepath):
        """Load trained model"""
        from pyspark.ml import PipelineModel
        self.pipeline_model = PipelineModel.load(filepath)
        print(f"Model loaded: {filepath}")


if __name__ == "__main__":
    """
    Test your forecaster

    Usage: python ml_models/spark_gbt_forecaster.py
    """
    "TODO: Implement and test Spark GBT Forecaster"
    spark = SparkSession.builder.appName("Spark GBT Forecaster").master("local[*]").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    data_path = os.path.join(
        BASE_DIR,
        "data",
        "processed_data",
        "processed_stocks.parquet"
    )

    if not os.path.exists(data_path):
        print(f"Dataset not found: {data_path}")
        sys.exit(1)

    print(f"Loading dataset from: {data_path}")

    df = spark.read.parquet(data_path)

    print(f"Dataset rows: {df.count()}")

    # Initialize forecaster
    forecaster = SparkGBTForecaster(
        spark=spark,
        lookback_days=LOOKBACK_DAYS,
        forecast_days=FORECAST_DAYS
    )

    # Train model
    metrics = forecaster.train(df)

    # Save model
    model_path = os.path.join(
        MODEL_DIR,
        "spark_gbt_forecaster"
    )

    forecaster.save_model(model_path)

    # Predict future prices
    sample_ticker = df.select("Ticker").first()["Ticker"]

    predictions = forecaster.predict_future(
        df,
        ticker=sample_ticker,
        num_days=FORECAST_DAYS
    )

    print("\nTraining and forecasting complete!")

    spark.stop()