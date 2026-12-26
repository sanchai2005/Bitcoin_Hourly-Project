import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.pipeline.predict_pipeline import PredictPipeline

app = FastAPI(
    title="BTCUSDT Next-Hour Direction Predictor",
    description="FastAPI backend serving live BTC 1h predictions, confidence, EV metrics, and model evaluation.",
    version="1.0.0",
)

REPORT_PATH = os.path.join("artifacts", "model_evaluation_report.json")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class PredictRequest(BaseModel):
    save_to_db: bool = True


@app.get("/")
def serve_home():
    """Serve the main web dashboard."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(index_path)


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/api/report")
def get_model_report():
    """Load model evaluation metrics from artifacts/model_evaluation_report.json."""
    if not os.path.exists(REPORT_PATH):
        raise HTTPException(
            status_code=404,
            detail="Model evaluation report not found. Run `python -m src.pipeline.train_pipeline` first.",
        )
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        report = json.load(f)
    report["logged_predictions_count"] = PredictPipeline().get_prediction_log_count()
    return report


@app.post("/api/predict")
def predict_next_hour(req: PredictRequest):
    """Check MySQL cache first; if missing, fetch from Binance API and run prediction."""
    try:
        pipeline = PredictPipeline()
        prediction, df_recent = pipeline.predict_with_klines(save_to_db=req.save_to_db)
        logged_count = pipeline.get_prediction_log_count()

        klines = [
            {
                "open_time": row["open_time"].strftime("%Y-%m-%d %H:%M:%S"),
                "close": float(row["close"]),
            }
            for _, row in df_recent.iterrows()
        ]

        return {
            "prediction": prediction,
            "klines": klines,
            "logged_predictions_count": logged_count,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
