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
    คลาส Configuration สำหรับเก็บ Path ของไฟล์ที่ผ่านการ Transform แล้ว
    """
    processed_train_path: str = os.path.join("data", "processed", "train.csv")
    processed_test_path: str = os.path.join("data", "processed", "test.csv")
    preprocessor_obj_file_path: str = os.path.join("artifacts", "preprocessor.pkl")


class DataTransformation:
    """
    คลาสสำหรับ:
    1. อ่านข้อมูลดิบ (Raw Klines) จากตารางใน MySQL
    2. ทำ Feature Engineering (สร้างตัวชี้วัดทางเทคนิค: RSI, MACD, EMA, Taker Ratio)
    3. สร้างตัวแปรเป้าหมาย Target (1 = ราคาขึ้นใน 1 ชม. ถัดไป, 0 = ราคาลง)
    4. แบ่งชุดข้อมูลตามลำดับเวลา (Time-series Split: Train / Test) โดยไม่สลับลำดับ
    """
    def __init__(self):
        self.transformation_config = DataTransformationConfig()

    def load_data_from_db(self, table_name: str = "btc_hourly_klines") -> pd.DataFrame:
        """
        ขั้นตอนที่ 1: ดึงข้อมูลดิบจาก MySQL เข้าสู่ Pandas DataFrame
        โดยเรียงลำดับตาม open_time จากอดีตไปปัจจุบัน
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
        ขั้นตอนที่ 2: สร้าง Features ทางเทคนิค (Technical Indicators)
        คำนวณด้วย Pandas และ NumPy โดยตรง (ไม่พึ่งพา External Library ที่ติดตั้งยาก)
        """
        try:
            logging.info("Calculating technical indicators and features...")
            data = df.copy()

            # ตรวจสอบและแปลง open_time เป็น Datetime
            if not pd.api.types.is_datetime64_any_dtype(data["open_time"]):
                data["open_time"] = pd.to_datetime(data["open_time"])

            # -------------------------------------------------------------
            # 1. Price Returns (ผลตอบแทนย้อนหลังในกรอบเวลาต่างๆ)
            # -------------------------------------------------------------
            # ผลตอบแทน 1 ชม., 3 ชม., 6 ชม., 24 ชม.
            data["return_1h"] = data["close"].pct_change(1)
            data["return_3h"] = data["close"].pct_change(3)
            data["return_6h"] = data["close"].pct_change(6)
            data["return_24h"] = data["close"].pct_change(24)

            # -------------------------------------------------------------
            # 2. Moving Averages (EMA 9, 21, 50 เพื่อจับแนวโน้มสั้น-กลาง)
            # -------------------------------------------------------------
            data["ema_9"] = data["close"].ewm(span=9, adjust=False).mean()
            data["ema_21"] = data["close"].ewm(span=21, adjust=False).mean()
            data["ema_50"] = data["close"].ewm(span=50, adjust=False).mean()

            # ระยะห่างของราคาเทียบกับเส้น EMA (Price vs EMA Spread %)
            data["close_vs_ema9"] = (data["close"] - data["ema_9"]) / data["ema_9"]
            data["close_vs_ema21"] = (data["close"] - data["ema_21"]) / data["ema_21"]
            data["close_vs_ema50"] = (data["close"] - data["ema_50"]) / data["ema_50"]

            # -------------------------------------------------------------
            # 3. RSI (Relative Strength Index 14) วัดภาวะซื้อมาก/ขายมากเกินไป
            # -------------------------------------------------------------
            delta = data["close"].diff()
            gain = delta.clip(lower=0)
            loss = -1 * delta.clip(upper=0)
            avg_gain = gain.rolling(window=14, min_periods=14).mean()
            avg_loss = loss.rolling(window=14, min_periods=14).mean()
            rs = avg_gain / (avg_loss + 1e-9)
            data["rsi_14"] = 100 - (100 / (1 + rs))

            # -------------------------------------------------------------
            # 4. MACD (Moving Average Convergence Divergence)
            # -------------------------------------------------------------
            ema_fast = data["close"].ewm(span=12, adjust=False).mean()
            ema_slow = data["close"].ewm(span=26, adjust=False).mean()
            data["macd_line"] = ema_fast - ema_slow
            data["macd_signal"] = data["macd_line"].ewm(span=9, adjust=False).mean()
            data["macd_hist"] = data["macd_line"] - data["macd_signal"]

            # -------------------------------------------------------------
            # 5. Bollinger Bands (20 periods, 2 std) วัดความผันผวนของราคา
            # -------------------------------------------------------------
            bb_mid = data["close"].rolling(window=20).mean()
            bb_std = data["close"].rolling(window=20).std()
            data["bb_upper"] = bb_mid + (bb_std * 2)
            data["bb_lower"] = bb_mid - (bb_std * 2)
            # Bollinger %B: ตำแหน่งราคาเทียบกับกรอบบน-ล่าง
            data["bb_pct_b"] = (data["close"] - data["bb_lower"]) / ((data["bb_upper"] - data["bb_lower"]) + 1e-9)

            # -------------------------------------------------------------
            # 6. Volume & Order Flow Dynamics (เฉพาะตลาดคริปโต)
            # -------------------------------------------------------------
            # Taker Buy Ratio = สัดส่วนการเคาะซื้อ (Aggressive Buy) เทียบกับ Volume รวม
            data["taker_buy_ratio"] = data["taker_buy_base_volume"] / (data["volume"] + 1e-9)
            # การเปลี่ยนแปลงของ Volume เทียบกับค่าเฉลี่ย 20 ชม.
            vol_ma_20 = data["volume"].rolling(window=20).mean()
            data["volume_ratio_20"] = data["volume"] / (vol_ma_20 + 1e-9)

            # -------------------------------------------------------------
            # 7. Price Action (ความยาวไส้เทียนและขนาดของแท่งเทียน)
            # -------------------------------------------------------------
            data["body_size"] = (data["close"] - data["open"]) / data["open"]
            data["high_low_range"] = (data["high"] - data["low"]) / data["low"]

            logging.info("Technical indicators calculation completed.")
            return data

        except Exception as e:
            logging.error(f"Error calculating technical indicators: {str(e)}")
            raise CustomException(e, sys)

    def create_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ขั้นตอนที่ 3: สร้างตัวแปร Target สำหรับการทำนายทิศทางราคาใน 1 ชม. ถัดไป
        
        สูตร:
        next_close = ราคาปิดของแท่งถัดไป (t+1)
        ถ้า next_close > close (t) -> target = 1 (ราคาขึ้น)
        ถ้า next_close <= close (t) -> target = 0 (ราคาลงหรือเท่าเดิม)
        """
        try:
            logging.info("Creating target variable: next-hour price direction (1=Up, 0=Down)")
            data = df.copy()

            # ดึงราคาปิดของชั่วโมงถัดไป (t+1) มาไว้ที่แท่งปัจจุบัน
            data["next_close"] = data["close"].shift(-1)

            # สร้าง Target แบบ Binary Classification
            data["target"] = (data["next_close"] > data["close"]).astype(int)

            # แท่งเทียนล่าสุดจะยังไม่รู้ราคาในอนาคต (next_close เป็น NaN) จึงต้องตัดแถวสุดท้ายออก
            data = data.iloc[:-1].copy()

            # ตัดแถวแรกๆ ที่เกิด NaN จากการคำนวณ Rolling Indicator (เช่น EMA 50, Return 24)
            data.dropna(inplace=True)
            data.reset_index(drop=True, inplace=True)

            logging.info(f"Target created successfully. Final usable rows: {len(data)}")
            return data

        except Exception as e:
            logging.error(f"Error creating target variable: {str(e)}")
            raise CustomException(e, sys)

    def split_data_by_time(self, df: pd.DataFrame, test_ratio: float = 0.2):
        """
        ขั้นตอนที่ 4: การแบ่งข้อมูลตามลำดับเวลา (Time-based Train/Test Split)
        *** สำคัญมาก: ห้ามสลับลำดับข้อมูล (Shuffle = False) เด็ดขาด เพื่อป้องกัน Data Leakage ***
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
        ฟังก์ชันหลักในการรันกระบวนการ Data Transformation ทั้งหมด:
        1. ดึงข้อมูลดิบจาก MySQL table_name โดยตรง
        2. คำนวณ Technical Indicators
        3. สร้างตัวแปรเป้าหมาย Target (1=ขึ้น, 0=ลง)
        4. ทำ Time-based Train-Test Split
        5. บันทึกไฟล์ผลลัพธ์ลง data/processed/
        """
        try:
            # 1. ดึงข้อมูลจาก MySQL table_name โดยตรง
            raw_df = self.load_data_from_db(table_name=table_name)

            # 2. คำนวณ Features
            df_with_features = self.add_technical_indicators(raw_df)

            # 3. สร้าง Target
            df_final = self.create_target_variable(df_with_features)

            # 4. แบ่งข้อมูล Train / Test
            train_df, test_df = self.split_data_by_time(df_final, test_ratio=0.2)

            # 5. บันทึกลงโฟลเดอร์ data/processed/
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
    print(f"Data transformation completed successfully.")
    print(f"Train dataset: {train_path}")
    print(f"Test dataset : {test_path}")
