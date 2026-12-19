import os
import sys
import pickle
from dotenv import load_dotenv
from sqlalchemy import create_engine
from src.exception import CustomException
from src.logger import logging

# โหลดตัวแปรสภาพแวดล้อมจากไฟล์ .env
load_dotenv()


def get_db_engine():
    """
    สร้างและคืนค่า SQLAlchemy Database Engine สำหรับเชื่อมต่อ MySQL
    โดยอ่านค่าคอนฟิกจากไฟล์ .env
    รูปแบบ Connection String:
    mysql+pymysql://<user>:<password>@<host>:<port>/<dbname>
    """
    try:
        user = os.getenv("DB_USER", "root")
        password = os.getenv("DB_PASSWORD", "mock_password_1234")
        host = os.getenv("DB_HOST", "localhost")
        port = os.getenv("DB_PORT", "3306")
        dbname = os.getenv("DB_NAME", "btc_db")

        # สร้าง URL สำหรับเชื่อมต่อฐานข้อมูล
        db_url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{dbname}"
        
        logging.info(f"Connecting to database at {host}:{port}/{dbname}")
        engine = create_engine(db_url)
        return engine

    except Exception as e:
        raise CustomException(e, sys)


def save_object(file_path: str, obj: object) -> None:
    """
    ฟังก์ชันสำหรับบันทึก Python Object (เช่น โมเดล ML, Preprocessor)
    ลงเป็นไฟล์ไบนารี (.pkl)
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
    ฟังก์ชันสำหรับโหลด Python Object จากไฟล์ไบนารี (.pkl)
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
