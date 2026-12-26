import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from src.exception import CustomException
from src.logger import logging
from src.utils import get_db_engine, save_object


@dataclass
class DataTransformationConfig:
    """
    Configuration for processed dataset output paths.
    """
    processed_train_path: str = os.path.join("data", "processed", "train.csv")
    processed_test_path: str = os.path.join("data", "processed", "test.csv")
    preprocessor_obj_file_path: str = os.path.join("artifacts", "preprocessor.pkl")


class DataTransformation:
    """
    Load raw klines from MySQL, compute technical and orderflow indicators,
    create the next-hour binary target, and split chronologically into train/test sets.
    """
    def __init__(self):
        self.transformation_config = DataTransformationConfig()

    def load_data_from_db(self, table_name: str = "btc_hourly_klines") -> pd.DataFrame:
        """
        Load raw klines from MySQL ordered chronologically by open_time.
        """
        try:
            logging.info(f"Loading raw data from MySQL table: {table_name}")
            engine = get_db_engine()

            query = f"SELECT * FROM {table_name} ORDER BY open_time ASC"
            df = pd.read_sql(query, con=engine)

            logging.info(f"Successfully loaded {len(df)} rows from MySQL table: {table_name}")
            return df

        except Exception as e:
            logging.error(f"Error loading data from MySQL: {str(e)}")
            raise CustomException(e, sys)

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute technical and orderflow features using Pandas and NumPy.
        """
        try:
            logging.info("Calculating technical indicators and features...")
            data = df.copy()

            # Ensure open_time is datetime
            if not pd.api.types.is_datetime64_any_dtype(data["open_time"]):
                data["open_time"] = pd.to_datetime(data["open_time"])

            # 1. Lagged price returns (1h, 3h, 6h, 24h)
            data["return_1h"] = data["close"].pct_change(1)
            data["return_3h"] = data["close"].pct_change(3)
            data["return_6h"] = data["close"].pct_change(6)
            data["return_24h"] = data["close"].pct_change(24)

            # 2. Exponential Moving Averages (EMA 9, 21, 50) and price spreads
            data["ema_9"] = data["close"].ewm(span=9, adjust=False).mean()
            data["ema_21"] = data["close"].ewm(span=21, adjust=False).mean()
            data["ema_50"] = data["close"].ewm(span=50, adjust=False).mean()

            data["close_vs_ema9"] = (data["close"] - data["ema_9"]) / data["ema_9"]
            data["close_vs_ema21"] = (data["close"] - data["ema_21"]) / data["ema_21"]
            data["close_vs_ema50"] = (data["close"] - data["ema_50"]) / data["ema_50"]

            # 3. Relative Strength Index (RSI 14)
            delta = data["close"].diff()
            gain = delta.clip(lower=0)
            loss = -1 * delta.clip(upper=0)
            avg_gain = gain.rolling(window=14, min_periods=14).mean()
            avg_loss = loss.rolling(window=14, min_periods=14).mean()
            rs = avg_gain / (avg_loss + 1e-9)
            data["rsi_14"] = 100 - (100 / (1 + rs))

            # 4. MACD (12, 26, 9)
            ema_fast = data["close"].ewm(span=12, adjust=False).mean()
            ema_slow = data["close"].ewm(span=26, adjust=False).mean()
            data["macd_line"] = ema_fast - ema_slow
            data["macd_signal"] = data["macd_line"].ewm(span=9, adjust=False).mean()
            data["macd_hist"] = data["macd_line"] - data["macd_signal"]

            # 5. Bollinger Bands (20 periods, 2 std) and %B position
            bb_mid = data["close"].rolling(window=20).mean()
            bb_std = data["close"].rolling(window=20).std()
            data["bb_upper"] = bb_mid + (bb_std * 2)
            data["bb_lower"] = bb_mid - (bb_std * 2)
            data["bb_pct_b"] = (data["close"] - data["bb_lower"]) / ((data["bb_upper"] - data["bb_lower"]) + 1e-9)

            # 6. Volume and orderflow dynamics
            # Taker buy ratio measures aggressive market buy share of total volume
            data["taker_buy_ratio"] = data["taker_buy_base_volume"] / (data["volume"] + 1e-9)
            vol_ma_20 = data["volume"].rolling(window=20).mean()
            data["volume_ratio_20"] = data["volume"] / (vol_ma_20 + 1e-9)

            # 7. Candlestick price action ratios
            data["body_size"] = (data["close"] - data["open"]) / data["open"]
            data["high_low_range"] = (data["high"] - data["low"]) / data["low"]

            logging.info("Technical indicators calculation completed.")
            return data

        except Exception as e:
            logging.error(f"Error calculating technical indicators: {str(e)}")
            raise CustomException(e, sys)

    def create_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create the binary classification target for next-hour price direction:
        1 if next_close > close, else 0.
        """
        try:
            logging.info("Creating target variable: next-hour price direction (1=Up, 0=Down)")
            data = df.copy()

            # Shift next hour's close price onto the current row
            data["next_close"] = data["close"].shift(-1)
            data["target"] = (data["next_close"] > data["close"]).astype(int)

            # Drop the last row (future close is unknown) and initial NaN rows from rolling windows
            data = data.iloc[:-1].copy()
            data.dropna(inplace=True)
            data.reset_index(drop=True, inplace=True)

            logging.info(f"Target created successfully. Final usable rows: {len(data)}")
            return data

        except Exception as e:
            logging.error(f"Error creating target variable: {str(e)}")
            raise CustomException(e, sys)

    def split_data_by_time(self, df: pd.DataFrame, test_ratio: float = 0.2):
        """
        Split data chronologically without shuffling to prevent future data leakage.
        """
        try:
            total_rows = len(df)
            split_idx = int(total_rows * (1 - test_ratio))

            train_df = df.iloc[:split_idx].copy()
            test_df = df.iloc[split_idx:].copy()

            logging.info(f"Time-based split: Train rows = {len(train_df)}, Test rows = {len(test_df)}")
            return train_df, test_df

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, table_name: str = "btc_hourly_klines") -> tuple:
        """
        Run the full transformation workflow:
        1. Load raw klines from MySQL
        2. Compute technical indicators
        3. Create next-hour target variable
        4. Split chronologically into train/test sets
        5. Save processed CSVs to data/processed/
        """
        try:
            raw_df = self.load_data_from_db(table_name=table_name)
            df_with_features = self.add_technical_indicators(raw_df)
            df_final = self.create_target_variable(df_with_features)
            train_df, test_df = self.split_data_by_time(df_final, test_ratio=0.2)

            os.makedirs(os.path.dirname(self.transformation_config.processed_train_path), exist_ok=True)
            train_df.to_csv(self.transformation_config.processed_train_path, index=False, header=True)
            test_df.to_csv(self.transformation_config.processed_test_path, index=False, header=True)

            logging.info("Data Transformation completed successfully.")
            return (
                self.transformation_config.processed_train_path,
                self.transformation_config.processed_test_path,
            )

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    transformation = DataTransformation()
    train_path, test_path = transformation.initiate_data_transformation()
    print("Data transformation completed successfully.")
    print(f"Train dataset: {train_path}")
    print(f"Test dataset : {test_path}")
