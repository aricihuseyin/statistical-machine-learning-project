"""
Logging and timing utilities.
"""

import time
import logging
from contextlib import contextmanager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sml_project")


@contextmanager
def log_step(step_name: str):
    """Logs the start, end and duration of a step."""
    logger.info(f"==> Starting: {step_name}")
    t0 = time.time()
    try:
        yield
        elapsed = time.time() - t0
        logger.info(f"==> Completed: {step_name} in {elapsed:.2f}s\n")
    except Exception as e:
        elapsed = time.time() - t0
        logger.error(f"==> FAILED: {step_name} after {elapsed:.2f}s with error: {e}\n")
        raise
