import os
import sys
import time
import requests
import pandas as pd
from dataclasses import dataclass
from sqlalchemy import text
from src.exception import CustomException
from src.logger import logging
from src.utils import get_db_engine


@dataclass
class DataIngestionConfig:
    """
    คลาส Configuration สำหรับกำหนดค่าเริ่มต้นของการดึงข้อมูล
    """
    raw_data_path: str = os.path.join("data", "raw", "btc_hourly_raw.csv")
    table_name: str = "btc_hourly_klines"
    symbol: str = "BTCUSDT"
    interval: str = "1h"
    limit: int = 1000         # Binance ให้ดึงได้สูงสุด 1,000 แท่งต่อ 1 Request
    total_candles: int = 10000  # จำนวนแท่งเทียนรวมที่ต้องการดึงเมื่อรัน Ingestion (Pagination)


class DataIngestion:
    """
    คลาสสำหรับดึงข้อมูลแท่งเทียน BTC รายชั่วโมงจาก Binance API
    และนำไปจัดเก็บลงใน MySQL Database พร้อมสำรองเป็นไฟล์ CSV
    """
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def fetch_binance_klines(self, symbol: str = None, interval: str = None, limit: int = None) -> pd.DataFrame:
        """
        ฟังก์ชันดึงข้อมูลแท่งเทียน (Klines / Candlesticks) จาก Binance Public REST API
        Endpoint: https://api.binance.com/api/v3/klines

        รองรับการดึงมากกว่า 1,000 แท่งอัตโนมัติ (Pagination ด้วย endTime)
        เช่น limit=10000 จะวนดึงทีละ 1,000 แท่งย้อนหลัง 10 รอบแล้วนำมาต่อกัน
        """
        symbol = symbol or self.ingestion_config.symbol
        interval = interval or self.ingestion_config.interval
        target_total = limit or self.ingestion_config.limit
        batch_limit = self.ingestion_config.limit

        url = "https://api.binance.com/api/v3/klines"
        all_rows = []
        end_time = None

        try:
            logging.info(f"Starting to fetch {target_total} Binance Klines for {symbol} ({interval})")

            while len(all_rows) < target_total:
                remaining = target_total - len(all_rows)
                params = {
                    "symbol": symbol,
                    "interval": interval,
                    "limit": min(batch_limit, remaining),
                }
                if end_time is not None:
                    params["endTime"] = end_time

                response = requests.get(url, params=params, timeout=10)
                response.raise_for_status()
                batch = response.json()

                if not batch:
                    break

                # นำข้อมูลรอบเก่ากว่ามาต่อด้านหน้า เพื่อรักษาลำดับเวลา
                all_rows = batch + all_rows
                # เลื่อน endTime ถอยหลังไป 1 ms ก่อนแท่งแรกของ batch นี้
                end_time = int(batch[0][0]) - 1

                if len(batch) < params["limit"]:
                    break

                # หน่วงเวลาเล็กน้อยป้องกัน Rate Limit
                if len(all_rows) < target_total:
                    time.sleep(0.1)

            data = all_rows[-target_total:]
            logging.info(f"Successfully retrieved {len(data)} records from Binance API")

            columns = [
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_asset_volume", "number_of_trades",
                "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"
            ]

            df = pd.DataFrame(data, columns=columns)
            df.drop(columns=["ignore"], inplace=True)

            df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
            df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")

            numeric_cols = [
                "open", "high", "low", "close", "volume",
                "quote_asset_volume", "taker_buy_base_volume", "taker_buy_quote_volume"
            ]
            for col in numeric_cols:
                df[col] = df[col].astype(float)

            df["number_of_trades"] = df["number_of_trades"].astype(int)

            df.drop_duplicates(subset=["open_time"], inplace=True)
            df.sort_values("open_time", ascending=True, inplace=True)
            df.reset_index(drop=True, inplace=True)

            return df

        except Exception as e:
            logging.error(f"Error fetching data from Binance: {str(e)}")
            raise CustomException(e, sys)

    def ensure_klines_table(self, engine, table_name: str) -> None:
        """
        สร้างตารางเก็บแท่งเทียนใน MySQL โดยตั้ง open_time เป็น PRIMARY KEY
        เพื่อป้องกันข้อมูลเวลาเดียวกันซ้ำในระดับ Database Constraint
        """
        create_sql = text(f"""
            CREATE TABLE IF NOT EXISTS `{table_name}` (
                open_time DATETIME NOT NULL PRIMARY KEY,
                open DOUBLE NOT NULL,
                high DOUBLE NOT NULL,
                low DOUBLE NOT NULL,
                close DOUBLE NOT NULL,
                volume DOUBLE NOT NULL,
                close_time DATETIME NOT NULL,
                quote_asset_volume DOUBLE NOT NULL,
                number_of_trades INT NOT NULL,
                taker_buy_base_volume DOUBLE NOT NULL,
                taker_buy_quote_volume DOUBLE NOT NULL
            )
        """)
        with engine.begin() as conn:
            conn.execute(create_sql)

    def save_to_mysql(self, df: pd.DataFrame, table_name: str = None) -> None:
        """
        ฟังก์ชันบันทึก DataFrame ลงฐานข้อมูล MySQL แบบ Upsert
        - ใช้ open_time เป็น PRIMARY KEY
        - ถ้า open_time ยังไม่มี -> INSERT แถวใหม่
        - ถ้า open_time มีอยู่แล้ว -> UPDATE ค่าล่าสุด (ไม่เกิด Duplicate และอัปเดตแท่งที่ปิดแล้วได้)
        """
        table_name = table_name or self.ingestion_config.table_name

        try:
            if df.empty:
                logging.info("No rows to save to MySQL.")
                return

            logging.info(f"Connecting to MySQL to upsert data into table: {table_name}")
            engine = get_db_engine()
            self.ensure_klines_table(engine, table_name)

            upsert_sql = text(f"""
                INSERT INTO `{table_name}` (
                    open_time, open, high, low, close, volume,
                    close_time, quote_asset_volume, number_of_trades,
                    taker_buy_base_volume, taker_buy_quote_volume
                ) VALUES (
                    :open_time, :open, :high, :low, :close, :volume,
                    :close_time, :quote_asset_volume, :number_of_trades,
                    :taker_buy_base_volume, :taker_buy_quote_volume
                )
                ON DUPLICATE KEY UPDATE
                    open = VALUES(open),
                    high = VALUES(high),
                    low = VALUES(low),
                    close = VALUES(close),
                    volume = VALUES(volume),
                    close_time = VALUES(close_time),
                    quote_asset_volume = VALUES(quote_asset_volume),
                    number_of_trades = VALUES(number_of_trades),
                    taker_buy_base_volume = VALUES(taker_buy_base_volume),
                    taker_buy_quote_volume = VALUES(taker_buy_quote_volume)
            """)

            df_to_save = df.copy()
            df_to_save["open_time"] = pd.to_datetime(df_to_save["open_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
            df_to_save["close_time"] = pd.to_datetime(df_to_save["close_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
            records = df_to_save.to_dict(orient="records")

            with engine.begin() as conn:
                conn.execute(upsert_sql, records)

            logging.info(f"Successfully upserted {len(records)} rows to MySQL table [{table_name}]")

        except Exception as e:
            logging.error(f"Error saving data to MySQL: {str(e)}")
            raise CustomException(e, sys)

    def initiate_data_ingestion(self) -> str:
        """
        ฟังก์ชันหลักในการรันกระบวนการ Ingestion ทั้งหมด (Database-First):
        1. ดึงข้อมูลแท่งเทียนจาก Binance API
        2. บันทึกลง MySQL Database ทันที (เพื่อให้ข้อมูลปลอดภัย ไม่ต้องยิง API ซ้ำ)
        3. สำรองข้อมูลเป็นไฟล์ CSV ที่ data/raw/
        4. คืนค่าชื่อ table_name ใน MySQL
        """
        try:
            # ขั้นตอนที่ 1: ดึงข้อมูลจาก Binance (ตามจำนวน total_candles เช่น 10,000 แท่ง)
            df = self.fetch_binance_klines(limit=self.ingestion_config.total_candles)

            # ขั้นตอนที่ 2: บันทึกลง MySQL ทันที! (DB First เพื่อความปลอดภัยของข้อมูล)
            self.save_to_mysql(df)

            # ขั้นตอนที่ 3: สำรองข้อมูลเป็น CSV ไว้ในโฟลเดอร์ data/raw/
            os.makedirs(os.path.dirname(self.ingestion_config.raw_data_path), exist_ok=True)
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)
            logging.info(f"Raw data backup exported to CSV at: {self.ingestion_config.raw_data_path}")

            return self.ingestion_config.table_name

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    ingestion = DataIngestion()
    table = ingestion.initiate_data_ingestion()
    print(f"Data ingestion completed successfully. Data saved to MySQL table: [{table}]")
    