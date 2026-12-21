"""Gemeinsame Pfade und BLAS auf einem Thread (vor dem ersten numpy-Import)."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pof_rechnung as R  # noqa: E402


@pytest.fixture(scope="session")
def inst908():
    """Die Beispielwelt der Demo."""
    return R.instanz()
