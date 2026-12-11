"""Trajectory input and the 9-D feature sequences of EventSign Eq. (6)-(9).

Input: an already reconstructed air-writing trajectory with columns x, y, t (any spatial and time
units; time is normalized to a 10 s span, as the encoders were trained). No smoothing or other
front-end processing is applied here: the trajectory files are used as they are.

Feature columns: x, y, relative time, v_x, v_y, phi(|v|), phi(|a|), phi(|j|), phi(kappa),
with phi(r) = clip(log(1+r), 0, 8); velocity components are stored as clip(sign*log(1+|v|), -8, 8).
Each encoder receives the spatial normalization and resampling it was trained with:
  behavior: first-point origin, P95 scale, index resampling (Sec. 5.3 as written), 96 points;
  password: median origin, half P5-P95 extent scale, arc-length resampling, 96 points.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config as C


# ---------------------------------------------------------------- input
def rescale_time(trajectory: np.ndarray) -> np.ndarray:
    """(M,3) [x, y, t] in any time unit -> same with time from 0 to TIME_SPAN_S (no smoothing)."""
    out = np.array(trajectory, np.float64, copy=True)
    out = out[np.isfinite(out).all(axis=1)]
    t = np.maximum.accumulate(out[:, 2] - out[0, 2])
    out[:, 2] = (np.linspace(0.0, 1.0, len(t)) if t[-1] <= 1e-9 else t / t[-1]) * C.TIME_SPAN_S
    return out


def load(path: str | Path) -> np.ndarray:
    """Read one trajectory: .csv with header x,y,t (other columns ignored), .npy (N,3),
    or .npz with key `trajectory`. Returns (M,3) with time normalized to TIME_SPAN_S."""
    path = Path(path)
    if path.suffix == ".csv":
        with path.open() as handle:
            header = [h.strip().lower() for h in handle.readline().split(",")]
        if not all(c in header for c in ("x", "y", "t")):
            raise ValueError(f"{path}: CSV header must contain x, y, t (got {header})")
        raw = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        data = raw[:, [header.index(c) for c in ("x", "y", "t")]]
    elif path.suffix == ".npy":
        data = np.asarray(np.load(path), np.float64)
    elif path.suffix == ".npz":
        with np.load(path) as f:
            data = np.asarray(f["trajectory"], np.float64)
    else:
        raise ValueError(f"unsupported input {path}; expected .csv, .npy or .npz")
    if data.ndim != 2 or data.shape[1] != 3 or len(data) < 3:
        raise ValueError(f"{path}: expected an (N >= 3, 3) trajectory with columns x, y, t")
    return rescale_time(data)




# ---------------------------------------------------------------- shared derivative features
def _motion_features(x, y, elapsed, n):
    """Eq. (7)-(9) on resampled float32 arrays; returns the (n, 9) sequence."""
    duration = max(float(elapsed[-1]), 1e-6)
    t_rel = elapsed / duration
    steps = np.diff(elapsed)
    steps = steps[steps > 1e-8]
    typical = float(np.median(steps)) if steps.size else duration / max(n - 1, 1)
    dt = np.maximum(np.gradient(elapsed).astype(np.float32), max(typical * 0.1, 1e-5))
    vx = np.gradient(x) / dt; vy = np.gradient(y) / dt
    ax = np.gradient(vx) / dt; ay = np.gradient(vy) / dt
    jx = np.gradient(ax) / dt; jy = np.gradient(ay) / dt
    speed = np.sqrt(vx * vx + vy * vy); accel = np.sqrt(ax * ax + ay * ay); jerk = np.sqrt(jx * jx + jy * jy)
    curvature = np.abs(vx * ay - vy * ax) / np.maximum(np.power(vx * vx + vy * vy, 1.5), 1e-5)
    slog = lambda v: np.clip(np.sign(v) * np.log1p(np.abs(v)), -8.0, 8.0)
    phi = lambda r: np.clip(np.log1p(r), 0.0, 8.0)
    f = np.stack([x, y, t_rel, slog(vx), slog(vy), phi(speed), phi(accel), phi(jerk), phi(curvature)], axis=-1)
    return np.nan_to_num(f, nan=0.0, posinf=8.0, neginf=-8.0).astype(np.float32)


def _clean_time(t: np.ndarray) -> np.ndarray:
    t = np.maximum.accumulate(t - t[0])
    if t[-1] <= 1e-9:
        return np.linspace(0.0, 1.0, t.size, dtype=np.float32)
    return t.astype(np.float32)


# ---------------------------------------------------------------- behavior branch input
def behavior_features(trajectory: np.ndarray, n: int = C.SEQ_LEN) -> np.ndarray:
    """Sec. 5.3 as written: origin at the first point, divide by the P95 of absolute relative
    coordinates, clip, interpolate x, y and t separately by point index to n samples."""
    x = trajectory[:, 0].astype(np.float32); y = trajectory[:, 1].astype(np.float32)
    t = _clean_time(trajectory[:, 2].astype(np.float32))
    x = x - x[0]; y = y - y[0]
    scale = max(float(np.percentile(np.abs(x), 95)), float(np.percentile(np.abs(y), 95)), 1e-5)
    x = np.clip(x / scale, -C.COORD_CLIP, C.COORD_CLIP); y = np.clip(y / scale, -C.COORD_CLIP, C.COORD_CLIP)
    source = np.linspace(0.0, 1.0, x.size, dtype=np.float32); target = np.linspace(0.0, 1.0, n, dtype=np.float32)
    xi = np.interp(target, source, x.astype(np.float32)).astype(np.float32)
    yi = np.interp(target, source, y.astype(np.float32)).astype(np.float32)
    ti = np.interp(target, source, t).astype(np.float32)
    return _motion_features(xi, yi, ti, n)


# ---------------------------------------------------------------- password branch input
def password_features(trajectory: np.ndarray, n: int = C.SEQ_LEN) -> np.ndarray:
    """Normalization the password encoder was trained with: median origin, half of the larger
    P5-P95 extent as scale, clip, then resampling uniformly in arc length to n samples."""
    v = np.array(trajectory, dtype=np.float32, copy=True)
    x, y, t = (a.astype(np.float32) for a in v.T)
    x = x - np.median(x); y = y - np.median(y)
    scale = float(max(np.percentile(x, 95) - np.percentile(x, 5), np.percentile(y, 95) - np.percentile(y, 5), 1e-5) / 2)
    x = np.clip(x / scale, -C.COORD_CLIP, C.COORD_CLIP).astype(np.float32)
    y = np.clip(y / scale, -C.COORD_CLIP, C.COORD_CLIP).astype(np.float32)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    s = s / max(float(s[-1]), 1e-6)
    unique, where = np.unique(s, return_index=True)
    target = np.linspace(0, 1, n, dtype=np.float32)
    xi = np.interp(target, unique, x[where]).astype(np.float32)
    yi = np.interp(target, unique, y[where]).astype(np.float32)
    ti = np.interp(target, unique, t[where]).astype(np.float32)
    return _motion_features(xi, yi, ti, n)


