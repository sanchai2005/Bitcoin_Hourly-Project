import os
import sys
import json
from datetime import datetime, timezone, timedelta
import pandas as pd
from sqlalchemy import text
from src.exception import CustomException
from src.logger import logging
from src.utils import get_db_engine, load_object
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation


class PredictPipeline:
    """
    ท่อการทำนายผลสด (Predict Pipeline / Inference Pipeline):
    ทำหน้าที่สำหรับรันทุกๆ 1 ชั่วโมง เมื่อแท่งเทียนล่าสุดปิด:
    1. ดึงข้อมูล 60 แท่งล่าสุด (เพื่อให้พอคำนวณ EMA 50 และ RSI 14)
    2. คำนวณ Features ทางเทคนิคของแท่งล่าสุด
    3. โหลดสมองโมเดลที่เทรนเสร็จแล้วจาก artifacts/model.pkl
    4. ทำนายทิศทางราคาใน 1 ชม. ถัดไป (1 = ขึ้น, 0 = ลง) พร้อมความน่าจะเป็น (%)
    """
    def __init__(self):
        self.model_path = os.path.join("artifacts", "model.pkl")
        self.report_path = os.path.join("artifacts", "model_evaluation_report.json")

    def save_prediction_log(self, candle_time: str, current_close: float, pred_class: int, prob_up: float, prob_down: float) -> None:
        """
        บันทึกผลคำทำนายลงตาราง prediction_logs ใน MySQL
        ใช้ UNIQUE KEY ที่ candle_time เพื่อไม่ให้บันทึกซ้ำในชั่วโมงเดียวกัน
        """
        engine = get_db_engine()
        create_sql = text("""
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INT AUTO_INCREMENT PRIMARY KEY,
                candle_time DATETIME NOT NULL UNIQUE,
                current_close DOUBLE NOT NULL,
                predicted_signal TINYINT NOT NULL,
                confidence_up DOUBLE NOT NULL,
                confidence_down DOUBLE NOT NULL,
                predicted_at DATETIME NOT NULL
            )
        """)
        upsert_sql = text("""
            INSERT INTO prediction_logs (
                candle_time, current_close, predicted_signal,
                confidence_up, confidence_down, predicted_at
            ) VALUES (
                :candle_time, :current_close, :predicted_signal,
                :confidence_up, :confidence_down, :predicted_at
            )
            ON DUPLICATE KEY UPDATE
                current_close = VALUES(current_close),
                predicted_signal = VALUES(predicted_signal),
                confidence_up = VALUES(confidence_up),
                confidence_down = VALUES(confidence_down),
                predicted_at = VALUES(predicted_at)
        """)
        predicted_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        with engine.begin() as conn:
            conn.execute(create_sql)
            conn.execute(upsert_sql, {
                "candle_time": candle_time,
                "current_close": current_close,
                "predicted_signal": pred_class,
                "confidence_up": prob_up,
                "confidence_down": prob_down,
                "predicted_at": predicted_at,
            })
        logging.info(f"Prediction log saved to MySQL for candle_time={candle_time}")

    def get_cached_from_mysql(self, expected_candle_time: str) -> tuple:
        """
        Read-Through Cache:
        ตรวจสอบใน MySQL ก่อนว่ามีข้อมูลแท่งปิดล่าสุด (expected_candle_time) ครบ 60 แท่ง
        และมีผลทำนายใน prediction_logs แล้วหรือยัง เพื่อลดการยิง Binance API ซ้ำ
        """
        try:
            engine = get_db_engine()
            klines_query = text("""
                SELECT * FROM (
                    SELECT * FROM btc_hourly_klines
                    WHERE open_time <= :expected_time
                    ORDER BY open_time DESC
                    LIMIT 60
                ) AS recent_60
                ORDER BY open_time ASC
            """)
            with engine.connect() as conn:
                df_cached = pd.read_sql(klines_query, con=conn, params={"expected_time": expected_candle_time})

            if len(df_cached) < 60:
                return None, None

            df_cached["open_time"] = pd.to_datetime(df_cached["open_time"])
            df_cached["close_time"] = pd.to_datetime(df_cached["close_time"])
            latest_db_time = df_cached["open_time"].iloc[-1].strftime("%Y-%m-%d %H:%M:%S")

            if latest_db_time != expected_candle_time:
                return None, None

            # เช็คว่ามีผลทำนายของ candle_time นี้ใน prediction_logs แล้วหรือยัง
            pred_query = text("""
                SELECT candle_time, current_close, predicted_signal, confidence_up, confidence_down
                FROM prediction_logs
                WHERE candle_time = :expected_time
                LIMIT 1
            """)
            with engine.connect() as conn:
                row = conn.execute(pred_query, {"expected_time": expected_candle_time}).mappings().first()

            if row:
                pred_class = int(row["predicted_signal"])
                cached_result = {
                    "latest_candle_time": pd.Timestamp(row["candle_time"]).strftime("%Y-%m-%d %H:%M:%S"),
                    "latest_close_price": float(row["current_close"]),
                    "predicted_direction": "UP (ราคาขึ้น)" if pred_class == 1 else "DOWN (ราคาลง)",
                    "target_signal": pred_class,
                    "confidence_up_percent": float(row["confidence_up"]),
                    "confidence_down_percent": float(row["confidence_down"]),
                    "source": "mysql_cache",
                }
                logging.info(f"Cache HIT: Loaded prediction & 60 klines from MySQL for {expected_candle_time}")
                return df_cached, cached_result

            logging.info(f"Partial Cache HIT: Loaded 60 klines from MySQL for {expected_candle_time}")
            return df_cached, None

        except Exception as cache_err:
            logging.warning(f"MySQL cache check skipped: {cache_err}")
            return None, None

    def predict_with_klines(self, df_recent: pd.DataFrame = None, save_to_db: bool = True) -> tuple:
        """
        ทำนายทิศทางชั่วโมงถัดไป พร้อมคืนค่า (result_dict, df_klines_60)
        1. ถ้าไม่ได้ส่ง df_recent เข้ามา และ save_to_db=True -> เช็ค MySQL Cache ก่อน
        2. ถ้า Cache Miss -> ดึงจาก Binance API และบันทึกแท่งที่ปิดแล้วลง MySQL
        3. คำนวณ Indicators และทำนายผลจากโมเดล + บันทึกลง prediction_logs
        """
        try:
            logging.info("Starting Next-Hour Prediction Pipeline...")
            ingestion = DataIngestion()
            now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
            latest_closed_open = (now_utc.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
            source = "provided_df"

            # ขั้นตอนที่ 1: เช็ค MySQL Cache ก่อน (เมื่อไม่ได้ส่ง DataFrame เข้ามาเอง)
            if df_recent is None:
                if save_to_db:
                    df_cached, cached_result = self.get_cached_from_mysql(latest_closed_open)
                    if df_cached is not None and cached_result is not None:
                        return cached_result, df_cached
                    if df_cached is not None:
                        df_recent = df_cached
                        source = "mysql_klines_cache"

                if df_recent is None:
                    logging.info("Cache MISS: Fetching latest 61 candles from Binance API...")
                    df_fetched = ingestion.fetch_binance_klines(limit=61)
                    closed_df = df_fetched[df_fetched["close_time"] < now_utc].tail(60).copy()
                    df_recent = closed_df if len(closed_df) >= 60 else df_fetched.tail(60).copy()
                    source = "binance_api"

                    if save_to_db and not closed_df.empty:
                        try:
                            ingestion.save_to_mysql(closed_df)
                        except Exception as db_err:
                            logging.warning(f"Could not save klines to MySQL (continuing prediction): {db_err}")

            # ขั้นตอนที่ 2: คำนวณ Technical Indicators
            transformation = DataTransformation()
            df_features = transformation.add_technical_indicators(df_recent)

            # เลือกเฉพาะแท่งเทียนล่าสุด (แถวสุดท้าย) มาทำนาย
            latest_row = df_features.iloc[[-1]].copy()
            latest_time = pd.Timestamp(latest_row["open_time"].iloc[0]).strftime("%Y-%m-%d %H:%M:%S")
            latest_close = float(latest_row["close"].iloc[0])

            # จัดเรียงคอลัมน์ให้ตรงกับ feature_names ที่ใช้ตอนเทรนโมเดล
            if os.path.exists(self.report_path):
                with open(self.report_path, "r", encoding="utf-8") as f:
                    report = json.load(f)
                expected_cols = report.get("feature_names")
                if expected_cols:
                    features_for_pred = latest_row[expected_cols]
                else:
                    drop_cols = ["open_time", "close_time", "next_close", "target"]
                    features_for_pred = latest_row.drop(columns=[col for col in drop_cols if col in latest_row.columns])
            else:
                drop_cols = ["open_time", "close_time", "next_close", "target"]
                features_for_pred = latest_row.drop(columns=[col for col in drop_cols if col in latest_row.columns])

            # ขั้นตอนที่ 3: โหลดโมเดลจาก artifacts/model.pkl
            logging.info(f"Loading trained model from {self.model_path}")
            model = load_object(self.model_path)

            # ขั้นตอนที่ 4: ทำนายผล (Direction & Probabilities)
            pred_class = int(model.predict(features_for_pred)[0])

            if hasattr(model, "predict_proba"):
                prob = model.predict_proba(features_for_pred)[0]
                prob_down = round(float(prob[0]) * 100, 2)
                prob_up = round(float(prob[1]) * 100, 2)
            else:
                prob_down = 0.0 if pred_class == 1 else 100.0
                prob_up = 100.0 if pred_class == 1 else 0.0

            # บันทึกผลคำทำนายลง prediction_logs เพื่อใช้ทำ Backtest ย้อนหลัง
            if save_to_db:
                try:
                    self.save_prediction_log(latest_time, latest_close, pred_class, prob_up, prob_down)
                except Exception as db_err:
                    logging.warning(f"Could not save prediction_logs to MySQL: {db_err}")

            result = {
                "latest_candle_time": latest_time,
                "latest_close_price": latest_close,
                "predicted_direction": "UP (ราคาขึ้น)" if pred_class == 1 else "DOWN (ราคาลง)",
                "target_signal": pred_class,
                "confidence_up_percent": prob_up,
                "confidence_down_percent": prob_down,
                "source": source,
            }

            logging.info(f"Prediction result: {result}")
            return result, df_recent

        except Exception as e:
            logging.error(f"Error occurred in Predict Pipeline: {str(e)}")
            raise CustomException(e, sys)

    def get_recent_5h_evaluation(self, df_recent: pd.DataFrame, save_to_db: bool = True) -> dict:
        """
        ประเมินผลงานย้อนหลัง 5 ชั่วโมงล่าสุดที่มีราคาปิดแท่งถัดไปให้ตรวจคำตอบแล้ว:
        - ถ้าชั่วโมงนั้นมีบันทึกใน MySQL (prediction_logs) จะดึงค่าที่เคยทำนายจริงมาแสดง
        - ถ้ายังไม่ครบ 5 ชม. จะใช้โมเดลปัจจุบันคำนวณย้อนหลัง (Model Replay) เติมให้ครบ
        """
        if df_recent is None or len(df_recent) < 6:
            return {"items": [], "correct_count": 0, "total_count": 0, "hit_rate_percent": 0.0}

        transformation = DataTransformation()
        df_features = transformation.add_technical_indicators(df_recent)

        # ดึง feature_names ที่ใช้ตอนเทรน
        expected_cols = None
        if os.path.exists(self.report_path):
            with open(self.report_path, "r", encoding="utf-8") as f:
                expected_cols = json.load(f).get("feature_names")

        drop_cols = ["open_time", "close_time", "next_close", "target"]
        model = load_object(self.model_path)

        # เช็คประวัติที่มีใน prediction_logs
        logged_map = {}
        if save_to_db:
            try:
                engine = get_db_engine()
                target_times = [
                    pd.Timestamp(df_features.iloc[idx]["open_time"]).strftime("%Y-%m-%d %H:%M:%S")
                    for idx in range(max(0, len(df_features) - 6), len(df_features) - 1)
                ]
                if target_times:
                    placeholders = ", ".join([f":t{i}" for i in range(len(target_times))])
                    params = {f"t{i}": t for i, t in enumerate(target_times)}
                    query = text(f"""
                        SELECT candle_time, predicted_signal, confidence_up, confidence_down
                        FROM prediction_logs
                        WHERE candle_time IN ({placeholders})
                    """)
                    with engine.connect() as conn:
                        rows = conn.execute(query, params).mappings().all()
                    for r in rows:
                        key = pd.Timestamp(r["candle_time"]).strftime("%Y-%m-%d %H:%M:%S")
                        logged_map[key] = r
            except Exception as err:
                logging.warning(f"Could not read prediction_logs for 5h check: {err}")

        items = []
        start_idx = max(0, len(df_features) - 6)
        for idx in range(start_idx, len(df_features) - 1):
            row_df = df_features.iloc[[idx]]
            next_row = df_features.iloc[idx + 1]

            c_time = pd.Timestamp(row_df["open_time"].iloc[0]).strftime("%Y-%m-%d %H:%M:%S")
            c_close = float(row_df["close"].iloc[0])
            next_close = float(next_row["close"])
            actual_signal = 1 if next_close > c_close else 0

            if c_time in logged_map:
                r = logged_map[c_time]
                pred_signal = int(r["predicted_signal"])
                prob_up = float(r["confidence_up"])
                prob_down = float(r["confidence_down"])
                record_source = "MySQL Log"
            else:
                if expected_cols:
                    feat = row_df[expected_cols]
                else:
                    feat = row_df.drop(columns=[c for c in drop_cols if c in row_df.columns])
                pred_signal = int(model.predict(feat)[0])
                if hasattr(model, "predict_proba"):
                    prob = model.predict_proba(feat)[0]
                    prob_down = round(float(prob[0]) * 100, 2)
                    prob_up = round(float(prob[1]) * 100, 2)
                else:
                    prob_down = 0.0 if pred_signal == 1 else 100.0
                    prob_up = 100.0 if pred_signal == 1 else 0.0
                record_source = "Model Replay"

            pred_prob = prob_up if pred_signal == 1 else prob_down
            is_correct = pred_signal == actual_signal

            items.append({
                "candle_time": c_time,
                "close_price": c_close,
                "next_close_price": next_close,
                "predicted_direction": "UP" if pred_signal == 1 else "DOWN",
                "predicted_prob": round(pred_prob, 2),
                "actual_direction": "UP" if actual_signal == 1 else "DOWN",
                "is_correct": is_correct,
                "source": record_source,
            })

        # เรียงจากชั่วโมงล่าสุดไปเก่าสุด
        items.reverse()
        correct_count = sum(1 for x in items if x["is_correct"])
        total_count = len(items)
        hit_rate = round((correct_count / total_count) * 100, 1) if total_count > 0 else 0.0

        return {
            "items": items,
            "correct_count": correct_count,
            "total_count": total_count,
            "hit_rate_percent": hit_rate,
        }

    def get_prediction_log_count(self) -> int:
        """นับจำนวนผลทำนายที่บันทึกไว้จริงในตาราง prediction_logs เพื่อติดตามเกณฑ์ N=300"""
        try:
            engine = get_db_engine()
            with engine.connect() as conn:
                count = conn.execute(text("SELECT COUNT(*) FROM prediction_logs")).scalar()
            return int(count or 0)
        except Exception:
            return 0

    def predict_next_hour(self, df_recent: pd.DataFrame = None, save_to_db: bool = True) -> dict:
        """
        ฟังก์ชันทำนายทิศทางราคาชั่วโมงถัดไป (คืนค่าเฉพาะ dict ผลคำนาย)
        """
        result, _ = self.predict_with_klines(df_recent=df_recent, save_to_db=save_to_db)
        return result


if __name__ == "__main__":
    pipeline = PredictPipeline()
    result = pipeline.predict_next_hour()
    print("\n================ BTC Next-Hour Prediction ================")
    print(f"Latest Candle Time  : {result['latest_candle_time']}")
    print(f"Latest Close Price  : ${result['latest_close_price']:,.2f}")
    print(f"Predicted Direction : {result['predicted_direction']}")
    print(f"Confidence (UP)     : {result['confidence_up_percent']}%")
    print(f"Confidence (DOWN)   : {result['confidence_down_percent']}%")
    print("==========================================================\n")
