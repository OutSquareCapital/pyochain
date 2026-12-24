"""Paths constants."""

from __future__ import annotations

from pathlib import Path
from typing import Final

ROOT: Final[Path] = Path()
REPO: Final = "pyochain"
STUBS: Final[Path] = ROOT.joinpath(REPO)
SCRIPTS: Final[Path] = ROOT.joinpath("scripts")
CACHE: Final[Path] = Path(".cache", f"{REPO}-check")
