"""Logging setup. One function, called once at startup."""

import logging
import os

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def configure_logging(level: str | None = None) -> None:
    """Configure the root logger. Level comes from the argument or WISPR_LOG_LEVEL."""
    name = (level or os.environ.get("WISPR_LOG_LEVEL", "INFO")).upper()
    logging.basicConfig(level=getattr(logging, name, logging.INFO), format=_FORMAT, force=True)
