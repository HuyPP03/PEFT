import logging
import sys
from rich.logging import RichHandler
from rich.console import Console


# Global console
console = Console()


def setup_logging(level: int = logging.INFO):
    """Setup rich logging"""

    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(
                console=console, rich_tracebacks=True, tracebacks_show_locals=True
            )
        ],
    )


def get_logger(name: str) -> logging.Logger:
    """Get logger instance"""
    return logging.getLogger(name)
