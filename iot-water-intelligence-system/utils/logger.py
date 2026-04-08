"""
utils/logger.py

Centralised logging configuration for the SewTreat platform.
All modules import get_logger() from here — one place to change format,
level, or handlers for the entire system.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger with consistent format across all modules.
    Uses a RotatingFileHandler so the log file doesn't grow unbounded
    on a 24/7 process.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if get_logger is called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    # Rotating file — 10 MB per file, keep 5 backups
    file_handler = RotatingFileHandler(
        "sewtreat.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    # Don't propagate to root logger (prevents duplicate output)
    logger.propagate = False

    return logger
