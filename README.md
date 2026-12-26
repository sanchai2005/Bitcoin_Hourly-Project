# 🚀 Bitcoin (BTC) Next-Hour Price Direction Prediction

> 🌐 **Language:** [ภาษาไทย](README.md) | [English](README.en.md)

ระบบ Machine Learning สำหรับพยากรณ์ทิศทางราคา Bitcoin (BTCUSDT) รายชั่วโมง ว่าใน **1 ชั่วโมงถัดไปราคาจะปิด "ขึ้น (1)" หรือ "ลง (0)"** ออกแบบเป็นโมดูลแยกส่วน (Modular Pipeline) พร้อมฐานข้อมูล MySQL และหน้าเว็บ FastAPI

---

## 📌 สถาปัตยกรรมระบบ (System Architecture)

``` 
[Binance Public API]
         │ (ดึงแท่งเทียน 1 ชม.)
         ▼
[Data Ingestion (src/components/data_ingestion.py)]
         │
         ▼
[MySQL Database]  <── Single Source of Truth
         │
         ▼
[Data Transformation (src/components/data_transformation.py)]
         │ 1. คำนวณ Features (RSI 14, MACD, EMA 9/21/50, Taker Buy Ratio)
         │ 2. สร้าง Target = 1 (ขึ้น) หรือ 0 (ลง) ด้วย shift(-1)
         │ 3. Time-based Train / Test Split
         ▼
[Model Trainer (src/components/model_trainer.py)]
         │ 1. คัดกรองเหลือ 21 Stationary Relative Features
         │ 2. TimeSeriesSplit Walk-Forward Cross Validation (5 Folds)
         │ 3. แข่งขันโมเดล (XGBoost, CatBoost, RandomForest, LogisticRegression + StandardScaler)
         │ 4. คัดเลือกโมเดลที่ดีที่สุดจาก Mean CV Accuracy และ Brier Score Tie-breaker
         │ 5. สอบไล่บน Out-of-Sample Holdout Test Data
         ▼
[artifacts/model.pkl]  <── โมเดลที่พร้อมใช้งานทำนายสด
```

---

## 📂 โครงสร้างโฟลเดอร์โปรเจกต์ (Project Layout)

```text
BTCproject/
├── .env                           # ไฟล์ตั้งค่า Database MySQL & API Keys
├── .env.example                   # ตัวอย่างรูปแบบการตั้งค่า .env
├── requirements.txt               # รายการ Dependencies สำหรับโปรเจกต์
├── setup.py                       # สคริปต์ติดตั้งโปรเจกต์เป็น Python Package
├── README.md                      # คู่มือการใช้งานระบบ
│
├── artifacts/                     # ที่เก็บไฟล์ผลลัพธ์ของโมเดล (model.pkl, report.json)
├── data/
│   ├── raw/                       # ที่เก็บไฟล์ข้อมูลดิบสำรอง (CSV)
│   └── processed/                 # ที่เก็บ train.csv และ test.csv
├── logs/                          # ที่เก็บไฟล์ Log ประวัติการทำงานระบบ
├── notebooks/                     # สำหรับการทดลอง (EDA.ipynb, model_experiment.ipynb)
├── static/index.html              # หน้าเว็บ Dashboard (HTML/CSS/JS + EV Simulator)
├── app.py                         # FastAPI Server (REST API + เสิร์ฟหน้าเว็บ)
│
└── src/
    ├── __init__.py
    ├── logger.py                  # ระบบบันทึก Log อัตโนมัติตามวันเวลา
    ├── exception.py               # ระบบแจ้งเตือน Error ระบุชื่อไฟล์และบรรทัด
    ├── utils.py                   # ตัวเชื่อมต่อ MySQL และบันทึก/โหลดไฟล์ .pkl
    ├── components/
    │   ├── data_ingestion.py      # ดึงข้อมูล 10,000 ชม. จาก Binance -> Upsert ลง MySQL (open_time PK)
    │   ├── data_transformation.py # ดึงจาก MySQL -> คำนวณ Features & Target
    │   └── model_trainer.py       # เทรนโมเดลด้วย TimeSeriesSplit + StandardScaler Pipeline
    └── pipeline/
        ├── train_pipeline.py      # ท่อรันการฝึกสอนโมเดลตั้งแต่ต้นจนจบ
        └── predict_pipeline.py    # ท่อโหลด model.pkl มาทำนายผลสด + บันทึกลง prediction_logs
```

---

## ⚙️ ขั้นตอนการตั้งค่าก่อนเริ่มใช้งาน (Setup)

### 1. เปิดใช้งาน Conda Environment
เปิด Terminal หรือ Anaconda Prompt แล้วพิมพ์:
```bash
conda activate BTCproject
```

### 2. กำหนดค่าฐานข้อมูล MySQL ในไฟล์ `.env`
เปิดไฟล์ `.env` แล้วแก้ไขการตั้งค่าให้ตรงกับฐานข้อมูล MySQL ของคุณ:
```env
DB_HOST=localhost
DB_PORT=3306
DB_USER=root
DB_PASSWORD=รหัสผ่านจริงของคุณ
DB_NAME=btc_prediction_db
```

---

## 🏃 วิธีการรันระบบ (Execution)

### 1. การฝึกสอนโมเดล (Training Phase)
เมื่อคุณต้องการฝึกสอนโมเดลใหม่ ให้รันคำสั่งเดียว:
```bash
python -m src.pipeline.train_pipeline
```
*ระบบจะดึงข้อมูลจาก Binance $\rightarrow$ เก็บลง MySQL $\rightarrow$ คำนวณ Indicator $\rightarrow$ แข่งขันโมเดลด้วย `TimeSeriesSplit` $\rightarrow$ บันทึกโมเดลผู้ชนะลงใน `artifacts/model.pkl` โดยอัตโนมัติ*

### 2. การทำนายผลราคาชั่วโมงถัดไป (Live Prediction Phase)
เมื่อแท่งเทียนชั่วโมงล่าสุดปิดลง และคุณต้องการทำนายทิศทาง 1 ชม. ถัดไป ให้รันคำสั่ง:
```bash
python -m src.pipeline.predict_pipeline
```
*ผลลัพธ์ที่ได้จะแสดงทิศทางและความน่าจะเป็น (%) เช่น:*
```json
{
    "latest_close_price": 93250.0,
    "predicted_direction": "UP (ราคาขึ้น)",
    "target_signal": 1,
    "confidence_up_percent": 68.45,
    "confidence_down_percent": 31.55
}
```

### 3. เปิดหน้าเว็บ Demo ด้วย FastAPI
```bash
python -m uvicorn app:app --reload
```
จากนั้นเปิดเบราว์เซอร์ไปที่ `http://127.0.0.1:8000`
*หน้าเว็บแสดงผลทำนายทิศทาง, % ความมั่นใจ, Expected Value (EV) Simulator พร้อมตัวนับ `Live Predictions Logged (X / 300)`, กราฟ 60 ชม. ล่าสุด (เวลาไทย UTC+7) และผลประเมินโมเดล*

---

## 💡 จุดเด่นทางเทคนิค
- **No Data Leakage:** ใช้ `TimeSeriesSplit` (Walk-Forward CV) และห่อ `StandardScaler` ใน `Pipeline` เพื่อป้องกันข้อมูลอนาคตรั่วไหล
- **Probability Calibration Check:** ใช้ **Brier Score** เป็น Tie-breaker ร่วมกับ Accuracy เพื่อคัดเลือกโมเดล (`CatBoost`) ที่ให้ความน่าจะเป็นเที่ยงตรงสำหรับนำไปคำนวณ EV
- **Decoupled & Cached Architecture:** ข้อมูลดิบ 10,000 ชม. ถูกเก็บใน MySQL ด้วย `open_time` Primary Key (Upsert) พร้อมระบบ **MySQL Read-Through Cache** ลดการยิง Binance API ซ้ำ และเก็บ `prediction_logs` สำหรับ Backtest ระยะยาว
- **Orderflow & Stationary Features:** ตัดระดับราคาดิบออกเพื่อลด Multicollinearity และใช้ `taker_buy_ratio` ช่วยวัดแรงซื้อเชิงรุกในตลาดคริปโต
