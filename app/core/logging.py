import logging
from typing import Any


def configure_logging(level: Any = logging.INFO) -> None:
    logging.basicConfig(
        level=level or logging.DEBUG,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
