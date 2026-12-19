import logging
import os
from datetime import datetime

# กำหนดชื่อไฟล์ Log ตามวันเวลาปัจจุบัน เช่น 11_06_2026_02_15_00.log
LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"

# กำหนดโฟลเดอร์สำหรับเก็บไฟล์ Log ที่โฟลเดอร์ logs/ ใน root directory
logs_path = os.path.join(os.getcwd(), "logs")
os.makedirs(logs_path, exist_ok=True)

LOG_FILE_PATH = os.path.join(logs_path, LOG_FILE)

# ตั้งค่า Logging Configuration
logging.basicConfig(
    filename=LOG_FILE_PATH,
    format="[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

if __name__ == "__main__":
    logging.info("Logging system has been initialized successfully.")
    print(f"Log file created at: {LOG_FILE_PATH}")
