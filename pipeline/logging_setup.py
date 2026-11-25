"""Shared logging setup for the pipeline scripts.

Each module gets its own logger with `logger = logging.getLogger(__name__)` and
calls logger.info / logger.warning / logger.error. Nothing is printed until a
script's main() calls configure_logging() once, which decides:
  - how much to show (the level),
  - what each line looks like (timestamp, level, which module wrote it).

Levels, from least to most severe: DEBUG < INFO < WARNING < ERROR.
Setting the level to WARNING hides DEBUG and INFO lines, so a long run shows
only the problems.
"""

import argparse
import logging

LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR"]
DEFAULT_LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def add_log_level_argument(ap: argparse.ArgumentParser) -> None:
    """Add the shared --log-level flag to a script's argument parser."""
    ap.add_argument(
        "--log-level",
        choices=LOG_LEVELS,
        default=DEFAULT_LOG_LEVEL,
        help=f"how much to log (default: {DEFAULT_LOG_LEVEL}; WARNING shows only problems)",
    )


def configure_logging(level: str = DEFAULT_LOG_LEVEL) -> None:
    """Set up logging once for the whole process. Call from main(), not at import time.

    Output goes to stderr (logging's default), keeping it separate from anything
    a script might print to stdout.
    """
    logging.basicConfig(level=getattr(logging, level), format=LOG_FORMAT)
