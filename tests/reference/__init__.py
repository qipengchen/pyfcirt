"""Independent mathematical references used by deterministic tests."""

import json
from pathlib import Path


def load_reference_json(name: str) -> dict:
    """Read a fresh frozen reference relative to this package."""
    return json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
