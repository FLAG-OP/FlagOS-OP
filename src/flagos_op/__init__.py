"""Packaged FlagOS operators integrated with the existing FlagGems lifecycle."""


def status():
    """Return JSON serializable process-local integration diagnostics."""
    from .runtime import status as _status
    return _status()


def diagnose():
    """Return the same diagnostics without activating or importing any backend."""
    return status()
