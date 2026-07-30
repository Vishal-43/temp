import functools
import logging
import time
from typing import Any, Callable


def setup_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("pdf_translator")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
    return logger


def retry(max_attempts: int = 3, delay: float = 1.0, backoff: float = 2.0):
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            last_exception = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_attempts - 1:
                        time.sleep(delay * (backoff**attempt))
            raise last_exception
        return wrapper
    return decorator


class ProgressTracker:
    def __init__(self, total: int, desc: str = "Processing"):
        self.total = total
        self.current = 0
        self.start_time = time.time()
        self.desc = desc

    def update(self, n: int = 1):
        self.current += n

    @property
    def elapsed(self) -> float:
        return time.time() - self.start_time

    @property
    def eta(self) -> float:
        if self.current == 0:
            return 0.0
        remaining = self.total - self.current
        rate = self.current / self.elapsed
        return remaining / rate if rate > 0 else 0.0
