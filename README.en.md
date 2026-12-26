# 🚀 Bitcoin (BTC) Next-Hour Price Direction Prediction

> 🌐 **Language:** [ภาษาไทย](README.md) | [English](README.en.md)

A Machine Learning project that predicts whether the **next-hour Bitcoin (`BTCUSDT`) closing price will move UP (`1`) or DOWN/FLAT (`0`)**, built with a modular Python pipeline, MySQL persistence, and a FastAPI web dashboard.

---

## 📌 System Architecture

```text
[Binance Public API]
         │ (Fetch 10,000 hourly candles via pagination)
         ▼
[Data Ingestion (src/components/data_ingestion.py)]
         │ (Database-First: Upsert with open_time PRIMARY KEY)
         ▼
[MySQL Database]  <── Single Source of Truth
         │
         ▼
[Data Transformation (src/components/data_transformation.py)]
         │ 1. Engineer technical & orderflow features (RSI 14, MACD, EMA 9/21/50, BB %B, Taker Buy Ratio)
         │ 2. Create binary target (1 = Up, 0 = Down/Flat) using shift(-1)
         │ 3. Chronological 80/20 Train/Test split (no shuffling)
         ▼
[Model Trainer (src/components/model_trainer.py)]
         │ 1. Select 21 stationary relative features (drop raw price levels)
         │ 2. 5-fold TimeSeriesSplit Walk-Forward Cross-Validation
         │ 3. Benchmark XGBoost, CatBoost, RandomForest, LogisticRegression (+ StandardScaler Pipeline)
         │ 4. Select best model by Mean CV Accuracy with Brier Score tie-breaker
         │ 5. Evaluate on out-of-sample Holdout Test Set
         ▼
[artifacts/model.pkl]  <── Winning CatBoost model ready for inference
```

---

## 📂 Project Layout

```text
BTCproject/
├── .env                           # Local MySQL & API credentials (gitignored)
├── .env.example                   # Environment variable template
├── requirements.txt               # Python dependencies
├── setup.py                       # Editable package setup
├── README.md                      # Thai documentation
├── README.en.md                   # English documentation
│
├── artifacts/                     # Trained model.pkl & model_evaluation_report.json
├── data/
│   ├── raw/                       # Raw CSV backup from Binance
│   └── processed/                 # Processed train.csv & test.csv
├── logs/                          # Execution logs (gitignored)
├── notebooks/                     # EDA.ipynb & model_experiment.ipynb
├── static/index.html              # Web dashboard (HTML/CSS/JS + EV Simulator + SVG chart)
├── app.py                         # FastAPI server (REST API + static UI)
│
└── src/
    ├── __init__.py
    ├── logger.py                  # Timestamped file logging
    ├── exception.py               # CustomException with script name & line number
    ├── utils.py                   # MySQL SQLAlchemy engine & pickle helpers
    ├── components/
    │   ├── data_ingestion.py      # Fetch 10,000h Binance Klines -> MySQL Upsert (open_time PK)
    │   ├── data_transformation.py # Load from MySQL -> Feature Engineering & Time Split
    │   └── model_trainer.py       # TimeSeriesSplit + StandardScaler Pipeline + Brier Score
    └── pipeline/
        ├── train_pipeline.py      # Training pipeline runner (ingestion -> transform -> train)
        └── predict_pipeline.py    # Live inference + MySQL Read-Through Cache + prediction_logs
```

---

## ⚙️ Setup

### 1. Activate the Conda Environment
```bash
conda activate BTCproject
pip install -r requirements.txt
```

### 2. Configure MySQL in `.env`
Copy `.env.example` to `.env` and fill in your MySQL credentials:
```env
DB_HOST=localhost
DB_PORT=3306
DB_USER=root
DB_PASSWORD=your_mysql_password_here
DB_NAME=btc_prediction_db
```

---

## 🏃 Execution

### 1. Training Pipeline
Fetch 10,000 hourly candles into MySQL, engineer features, run 5-fold `TimeSeriesSplit`, and save the winning model (`CatBoost`):
```bash
python -m src.pipeline.train_pipeline
```

### 2. Live Next-Hour Prediction (CLI)
```bash
python -m src.pipeline.predict_pipeline
```
Example output:
```json
{
    "latest_candle_time": "2026-12-18 15:00:00",
    "latest_close_price": 93250.0,
    "predicted_direction": "UP (ราคาขึ้น)",
    "target_signal": 1,
    "confidence_up_percent": 54.68,
    "confidence_down_percent": 45.32
}
```

### 3. FastAPI Web Dashboard
```bash
python -m uvicorn app:app --reload
```
Open `http://127.0.0.1:8000` in your browser to view live predictions, model confidence, the **Expected Value (EV) Simulator** with `Live Predictions Logged (X / 300)` progress, the latest 60-hour BTC price chart (Thailand time `UTC+7` & `UTC`), and model evaluation metrics.

---

## 💡 Technical Highlights
- **No Data Leakage:** Uses chronological `TimeSeriesSplit` (Walk-Forward CV) and wraps `StandardScaler` inside a scikit-learn `Pipeline`.
- **Probability Calibration Check:** Uses **Brier Score** as a tie-breaker alongside Accuracy to select well-calibrated probabilities (`CatBoost`) for Expected Value (EV) calculations.
- **Database-First & Read-Through Cache:** Persists 10,000h candles in MySQL with an `open_time` primary key (`ON DUPLICATE KEY UPDATE`), caches hourly inference to avoid redundant Binance API calls, and logs predictions into `prediction_logs` for live backtesting.
- **Stationary & Orderflow Features:** Drops correlated raw price levels to reduce multicollinearity and includes `taker_buy_ratio` to capture aggressive market buy pressure.
