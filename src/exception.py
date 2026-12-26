import sys
from src.logger import logging


def error_message_detail(error, error_detail: sys):
    """
    Build a detailed error message including the script filename and line number.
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
    Project-wide custom exception that formats traceback file and line details.
    """
    def __init__(self, error_message, error_detail: sys):
        super().__init__(error_message)
        self.error_message = error_message_detail(error_message, error_detail=error_detail)

    def __str__(self):
        return self.error_message


if __name__ == "__main__":
    try:
        # Test exception handling with division by zero
        a = 1 / 0
    except Exception as e:
        logging.info("Divide by zero test error")
        custom_error = CustomException(e, sys)
        print(custom_error)
