"""Sec. 6.4: floored score fusion.

  accept  iff  s_c >= tau_pwd  and  s_b >= tau_b  and  S_f = w_c * s~_c + (1 - w_c) * s~_b >= tau_f

s~ are the factor scores standardized with statistics of the training users. The floors,
the weight w_c and tau_f are global (no per-user tuning) and come from weights/calibration.json,
produced by tools/calibrate.py under the rules of Sec. 8.1.
"""
from __future__ import annotations

import json

from . import config as C


def load_calibration(path=C.CALIBRATION) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run tools/calibrate.py (see README)")
    return json.loads(path.read_text())


def fused(s_c: float, s_b: float, cal: dict, w_c: float | None = None) -> float:
    st = cal["standardization"]
    w = cal["w_c"] if w_c is None else w_c
    zc = (s_c - st["password"]["mean"]) / st["password"]["std"]
    zb = (s_b - st["behavior"]["mean"]) / st["behavior"]["std"]
    return w * zc + (1 - w) * zb


def decide(scores: dict, cal: dict) -> dict:
    s_c, s_b = scores["password"], scores["behavior"]
    s_f = fused(s_c, s_b, cal)
    checks = dict(password_floor=s_c >= cal["tau_pwd"], behavior_floor=s_b >= cal["tau_b"], fused_threshold=s_f >= cal["tau_f"])
    return dict(fused=s_f, checks=checks, accept=all(checks.values()))
