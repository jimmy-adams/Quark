# Copyright (C) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import logging.config

import colorlog

from . import matcher
from .typing import ReplaceParams

with contextlib.suppress(ImportError):
    from . import builder


def configure_logging() -> None:
    config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "simple": {
                "format": "%(asctime)s [%(levelname)s] %(relativepath)s(%(lineno)d): %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
            "colored": {
                "()": colorlog.ColoredFormatter,
                "format": "%(log_color)s[%(levelname)s]%(reset)s %(filename)s(%(lineno)d): %(message)s",
                "log_colors": {
                    "DEBUG": "blue",
                    "INFO": "green",
                    "WARNING": "yellow",
                    "ERROR": "red",
                    "CRITICAL": "bold_red",
                },
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": "DEBUG",
                "formatter": "colored",
            },
            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "level": "DEBUG",
                "formatter": "simple",
                "filename": "onnx_utils.log",
                "maxBytes": 1048576,  # 1 MB
                "backupCount": 5,
                "delay": True,
            },
        },
        "loggers": {
            "ryzenai_onnx_utils": {
                "level": "DEBUG",
                "handlers": ["console", "file"],
                "propagate": False,
            },
        },
        "root": {
            # set to DEBUG to capture all logs; individual handlers can filter as needed
            "level": "WARNING",
            # console should be first
            "handlers": ["console", "file"],
        },
    }
    logging.config.dictConfig(config)


configure_logging()

__all__ = [
    "ReplaceParams",
]
