"""Configure project-local directories for temporary and compiled data."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = PROJECT_ROOT / "cache"


def configure_cache_paths() -> dict[str, Path]:
    """Set cache and temporary directories before heavy dependencies load."""

    paths = {
        "root": CACHE_ROOT,
        "tmp": CACHE_ROOT / "tmp",
        "huggingface": CACHE_ROOT / "huggingface",
        "torchinductor": CACHE_ROOT / "torchinductor",
    }

    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    os.environ["TMPDIR"] = str(paths["tmp"])
    os.environ["TEMP"] = str(paths["tmp"])
    os.environ["TMP"] = str(paths["tmp"])
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(paths["torchinductor"]))

    return paths
