"""ctypes binding for csrc/dtw.c (compiled with gcc on first use)."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SOURCE = _HERE / "csrc" / "dtw.c"
_LIBRARY = _HERE / "csrc" / "libdtw.so"
_lib = None


def lib():
    global _lib
    if _lib is None:
        if not _LIBRARY.exists() or _LIBRARY.stat().st_mtime < _SOURCE.stat().st_mtime:
            subprocess.check_call(["gcc", "-O3", "-std=c11", "-shared", "-fPIC", "-o", str(_LIBRARY), str(_SOURCE), "-lm"])
        _lib = ctypes.CDLL(str(_LIBRARY))
        v, i32 = ctypes.c_void_p, ctypes.c_int
        _lib.es_dtw_align.argtypes = [v, i32, v, i32, i32, v]
        _lib.es_dtw_align.restype = ctypes.c_double
    return _lib


def dtw_align(reference: np.ndarray, series: np.ndarray) -> tuple[np.ndarray, float]:
    """Align `series` onto the time indices of `reference` (both N x d float32)."""
    a = np.ascontiguousarray(reference, dtype=np.float32)
    b = np.ascontiguousarray(series, dtype=np.float32)
    assert a.ndim == b.ndim == 2 and a.shape[1] == b.shape[1]
    out = np.empty_like(a)
    dist = lib().es_dtw_align(a.ctypes.data, a.shape[0], b.ctypes.data, b.shape[0], a.shape[1], out.ctypes.data)
    if dist < 0:
        raise MemoryError("DTW allocation failed")
    return out, float(dist)
