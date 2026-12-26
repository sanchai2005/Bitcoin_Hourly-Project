import sys
from src.exception import CustomException
from src.logger import logging
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class TrainPipeline:
    """
    Training pipeline orchestrator:
    1. Data Ingestion: Fetch Binance klines and upsert into MySQL
    2. Data Transformation: Load from MySQL, engineer features, and split chronologically
    3. Model Trainer: Benchmark models with TimeSeriesSplit and save artifacts/model.pkl
    """
    def __init__(self):
        pass

    def run_pipeline(self) -> dict:
        try:
            logging.info("========== Starting Training Pipeline ==========")

            # Step 1: Data Ingestion (Database-first)
            logging.info(">>> Step 1: Initiating Data Ingestion (DB-First)...")
            ingestion = DataIngestion()
            table_name = ingestion.initiate_data_ingestion()
            logging.info(f">>> Step 1 Completed. Data persisted to MySQL table: [{table_name}]")

            # Step 2: Data Transformation (Load from MySQL)
            logging.info(f">>> Step 2: Initiating Data Transformation from MySQL table [{table_name}]...")
            transformation = DataTransformation()
            train_path, test_path = transformation.initiate_data_transformation(table_name=table_name)
            logging.info(f">>> Step 2 Completed. Train: {train_path}, Test: {test_path}")

            # Step 3: Model Training
            logging.info(">>> Step 3: Initiating Model Training with TimeSeriesSplit...")
            trainer = ModelTrainer()
            evaluation_report = trainer.initiate_model_trainer(train_path, test_path)
            logging.info(f">>> Step 3 Completed. Best Model: {evaluation_report['best_model_name']}")

            logging.info("========== Training Pipeline Completed Successfully ==========")
            return evaluation_report

        except Exception as e:
            logging.error(f"Error occurred in Train Pipeline: {str(e)}")
            raise CustomException(e, sys)


if __name__ == "__main__":
    pipeline = TrainPipeline()
    results = pipeline.run_pipeline()
    print("\n================ Training Finished Successfully ================")
    print(f"Best Model Selected : {results['best_model_name']}")
    print(f"Test Set Accuracy   : {results['test_set_results']['accuracy'] * 100:.2f}%")
    print(f"Test Set Precision  : {results['test_set_results']['precision'] * 100:.2f}%")
    print(f"Test Set F1-Score   : {results['test_set_results']['f1_score'] * 100:.2f}%")
    print(f"Test Set Brier Score: {results['test_set_results']['brier_score']:.4f}")
    print("Model saved to      : artifacts/model.pkl")
    print("================================================================\n")
