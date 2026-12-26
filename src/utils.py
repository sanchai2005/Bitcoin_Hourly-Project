import os
import sys
import pickle
from dotenv import load_dotenv
from sqlalchemy import create_engine
from src.exception import CustomException
from src.logger import logging

# Load environment variables from .env
load_dotenv()


def get_db_engine():
    """
    Create and return a SQLAlchemy engine for MySQL using credentials from .env.
    Connection string format:
    mysql+pymysql://<user>:<password>@<host>:<port>/<dbname>
    """
    try:
        user = os.getenv("DB_USER", "root")
        password = os.getenv("DB_PASSWORD", "mock_password_1234")
        host = os.getenv("DB_HOST", "localhost")
        port = os.getenv("DB_PORT", "3306")
        dbname = os.getenv("DB_NAME", "btc_db")

        # Build the MySQL connection URL
        db_url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{dbname}"

        logging.info(f"Connecting to database at {host}:{port}/{dbname}")
        engine = create_engine(db_url)
        return engine

    except Exception as e:
        raise CustomException(e, sys)


def save_object(file_path: str, obj: object) -> None:
    """
    Save a Python object (e.g., trained model or preprocessor) to a pickle (.pkl) file.
    """
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)

        logging.info(f"Object successfully saved to {file_path}")

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path: str) -> object:
    """
    Load a Python object from a pickle (.pkl) file.
    """
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, "rb") as file_obj:
            obj = pickle.load(file_obj)

        logging.info(f"Object successfully loaded from {file_path}")
        return obj

    except Exception as e:
        raise CustomException(e, sys)
