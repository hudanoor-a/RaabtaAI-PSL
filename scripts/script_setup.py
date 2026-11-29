"""Shared start-up for the command-line scripts: put src/ on the import path and configure logging."""

import logging
import sys
from pathlib import Path

REPOSITORY_ROOT_FOLDER = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT_FOLDER / "src") not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT_FOLDER / "src"))


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
