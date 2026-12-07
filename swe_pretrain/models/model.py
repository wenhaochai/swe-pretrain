"""Submission-compatible `model.py` entry point for `python -m swe_pretrain.score --submission swe_pretrain/models`."""
from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from swe_pretrain.models import load  # noqa: E402,F401
