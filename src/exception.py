import sys
from src.logger import logging

def error_message_detail(error, error_detail: sys):
    """
    ฟังก์ชันช่วยดึงข้อมูลข้อผิดพลาด:
    - หาชื่อไฟล์ที่เกิด Error
    - หาเลขบรรทัดที่เกิด Error
    - นำข้อความ error มารวมกันเพื่อให้อ่านและแก้ปัญหาได้ง่าย
    """
    _, _, exc_tb = error_detail.exc_info()
    
    if exc_tb is None:
        return str(error)

    file_name = exc_tb.tb_frame.f_code.co_filename
    line_number = exc_tb.tb_lineno
    error_message = (
        f"Error occurred in python script: [{file_name}] "
        f"line number: [{line_number}] "
        f"error message: [{str(error)}]"
    )
    return error_message


class CustomException(Exception):
    """
    Custom Exception คลาสสำหรับโปรเจกต์
    เมื่อเกิดข้อผิดพลาด จะส่งข้อความที่มีรายละเอียดทั้งชื่อไฟล์และเลขบรรทัด
    """
    def __init__(self, error_message, error_detail: sys):
        super().__init__(error_message)
        self.error_message = error_message_detail(error_message, error_detail=error_detail)

    def __str__(self):
        return self.error_message


if __name__ == "__main__":
    try:
        # ทดสอบการทำงานด้วยการหารด้วยศูนย์
        a = 1 / 0
    except Exception as e:
        logging.info("Divide by zero test error")
        custom_error = CustomException(e, sys)
        print(custom_error)
