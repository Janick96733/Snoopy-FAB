"""
Logging for the core (replaces print statements, K11).

Toggle below: VERBOSE = True shows DEBUG details (every conflict, option and
resolution), False shows warnings only. Modules get their logger with
get_logger(__name__).
"""

import logging

# ---------------- toggles ----------------
VERBOSE = False
# -----------------------------------------

_FORMAT = "%(levelname)s %(name)s: %(message)s"
_configured = False


def get_logger(name: str) -> logging.Logger:
    global _configured
    if not _configured:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT))
        root = logging.getLogger("snoopy")
        root.addHandler(handler)
        root.setLevel(logging.DEBUG if VERBOSE else logging.WARNING)
        root.propagate = False
        _configured = True
    short = name.split(".")[-1]
    return logging.getLogger(f"snoopy.{short}")


def set_verbose(verbose: bool):
    """Switch verbosity at runtime (e.g. from a debugging session)."""
    get_logger("log")
    logging.getLogger("snoopy").setLevel(logging.DEBUG if verbose else logging.WARNING)
