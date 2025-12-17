# src/utils.py
import time
import logging
import os
from typing import Optional

def setup_logger():
    logger = logging.getLogger("llm_bench")
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = "%(asctime)s | %(levelname)s | %(message)s"
        handler.setFormatter(logging.Formatter(fmt))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

logger = setup_logger()

class Timer:
    def __init__(self):
        self._start = None
    def start(self):
        self._start = time.perf_counter()
    def stop(self):
        if self._start is None:
            return None
        return time.perf_counter() - self._start

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
