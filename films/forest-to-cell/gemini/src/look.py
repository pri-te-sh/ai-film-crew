"""Smooth monotone log-distance look overrides (`src/look.json`) for cloud GPU tuning.

File schema (optional JSON list of dicts; neutral when file is missing):
    [
        {"d": 900, "ev": 0.0, "sun": 1.0, "sky": 1.0, "fog": 1.0, "glow": 1.0, "fill": 1.0},
        {"d": 5.0, "ev": 0.3, "sun": 1.1, "sky": 1.0, "fog": 0.9, "glow": 0.85, "fill": 1.2}
    ]

Interpolation uses Fritsch-Carlson monotone cubic Hermite (PCHIP) in L = ln(d),
clamped flat outside [min(d), max(d)], guaranteeing C1 smoothness and zero
overshoot or jump between frames without rebuilding the Blender scene.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

CHANNELS: Tuple[str, ...] = ("ev", "sun", "sky", "fog", "glow", "fill")
DEFAULTS: Dict[str, float] = {
    "ev": 0.0,
    "sun": 1.0,
    "sky": 1.0,
    "fog": 1.0,
    "glow": 1.0,
    "fill": 1.0,
}

DEFAULT_LOOK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "look.json")


@dataclass(frozen=True)
class LookEval:
    ev: float = 0.0
    sun: float = 1.0
    sky: float = 1.0
    fog: float = 1.0
    glow: float = 1.0
    fill: float = 1.0


NEUTRAL_LOOK = LookEval()


def _pchip_slopes(xs: Sequence[float], ys: Sequence[float]) -> List[float]:
    """Compute Fritsch-Carlson monotone piecewise cubic Hermite tangents."""
    n = len(xs)
    if n <= 1:
        return [0.0] * n
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return [d[0], d[0]]

    m = [0.0] * n
    for i in range(1, n - 1):
        if d[i - 1] * d[i] > 0.0:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
        else:
            m[i] = 0.0

    # Endpoint tangents (non-centered 3-point shape-preserving formula)
    m0 = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1])
    if m0 * d[0] <= 0.0:
        m0 = 0.0
    elif d[0] * d[1] <= 0.0 and abs(m0) > 3.0 * abs(d[0]):
        m0 = 3.0 * d[0]
    m[0] = m0

    mn = ((2.0 * h[-1] + h[-2]) * d[-1] - h[-1] * d[-2]) / (h[-1] + h[-2])
    if mn * d[-1] <= 0.0:
        mn = 0.0
    elif d[-1] * d[-2] <= 0.0 and abs(mn) > 3.0 * abs(d[-1]):
        mn = 3.0 * d[-1]
    m[-1] = mn
    return m


def _pchip_eval(xs: Sequence[float], ys: Sequence[float], ms: Sequence[float], x: float) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    if n == 1 or x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]

    # Binary search for interval [xs[i], xs[i+1]]
    lo, hi = 0, n - 2
    while lo < hi:
        mid = (lo + hi) // 2
        if x < xs[mid + 1]:
            hi = mid
        else:
            lo = mid + 1
    i = lo
    h = xs[i + 1] - xs[i]
    t = (x - xs[i]) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * ys[i] + h10 * h * ms[i] + h01 * ys[i + 1] + h11 * h * ms[i + 1]


class LookCurve:
    """Smooth monotone log-distance curve for per-frame look overrides."""

    def __init__(self, keys: Sequence[Dict[str, float]], source: str = "<neutral>") -> None:
        self.source = source
        self.is_neutral = len(keys) == 0
        if self.is_neutral:
            self._xs: List[float] = []
            self._ys: Dict[str, List[float]] = {c: [] for c in CHANNELS}
            self._ms: Dict[str, List[float]] = {c: [] for c in CHANNELS}
            return

        # Sort ascending by L = ln(d) and deduplicate identical distances (last wins)
        dedup: Dict[float, Dict[str, float]] = {}
        for item in keys:
            d_val = float(item["d"])
            if d_val <= 0.0:
                raise ValueError(f"Look key distance 'd' must be > 0, got {d_val}")
            L_val = math.log(d_val)
            entry = {c: float(item.get(c, DEFAULTS[c])) for c in CHANNELS}
            dedup[L_val] = entry

        self._xs = sorted(dedup.keys())
        self._ys = {c: [dedup[x][c] for x in self._xs] for c in CHANNELS}
        self._ms = {c: _pchip_slopes(self._xs, self._ys[c]) for c in CHANNELS}

    def eval_at_L(self, L: float) -> LookEval:
        if self.is_neutral:
            return NEUTRAL_LOOK
        return LookEval(
            ev=_pchip_eval(self._xs, self._ys["ev"], self._ms["ev"], L),
            sun=max(0.0, _pchip_eval(self._xs, self._ys["sun"], self._ms["sun"], L)),
            sky=max(0.0, _pchip_eval(self._xs, self._ys["sky"], self._ms["sky"], L)),
            fog=max(0.0, _pchip_eval(self._xs, self._ys["fog"], self._ms["fog"], L)),
            glow=max(0.0, _pchip_eval(self._xs, self._ys["glow"], self._ms["glow"], L)),
            fill=max(0.0, _pchip_eval(self._xs, self._ys["fill"], self._ms["fill"], L)),
        )

    def eval_at_distance(self, d_m: float) -> LookEval:
        return self.eval_at_L(math.log(max(1.0e-9, d_m)))


def load_look(path: Optional[str] = None) -> LookCurve:
    """Load a look JSON file. If `path` is None, loads `src/look.json` when present;
    returns neutral LookCurve when missing.
    """
    target = path if path else DEFAULT_LOOK_PATH
    if not os.path.exists(target):
        if path:
            raise FileNotFoundError(f"Look file not found: {path}")
        return LookCurve([], source="<neutral>")
    with open(target, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Look file {target} must contain a JSON list of key objects")
    return LookCurve(data, source=target)
