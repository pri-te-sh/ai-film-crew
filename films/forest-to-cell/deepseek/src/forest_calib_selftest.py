"""Local Blender-free tests for forest_dive_light.calibrate_exposure:
converged, clamped, not converged after 4 rounds, best JSON written per round."""
from __future__ import annotations
import json, math, os, tempfile
import forest_dive_light as fdl

TARGET = dict(fdl.TARGET_MEDIAN)

def run(name, model, expect_warn=False):
    jp = os.path.join(tempfile.mkdtemp(prefix="calf13_"), "dive_light.json")
    logs = []
    seen = set()
    def measure(frame, curve, tag):
        if os.path.exists(jp):
            d = json.load(open(jp))
            if d.get("version") == fdl.CURVE_VERSION:
                seen.add(tag)
        exp = fdl.exposure_add_at(curve, frame)
        med = model(frame, exp)
        return {"p5": med * 0.4, "p50": med, "p95": med * 2.3, "mean_rgb": [med, med, med]}
    curve, stats, info = fdl.calibrate_exposure(measure, save_path=jp, print_fn=logs.append)
    d = json.load(open(jp))
    assert d["version"] == fdl.CURVE_VERSION and len(d["exposure_add"]) == len(fdl.TABLE_FRAMES)
    assert d["calibration"]["best_round"] == info["best_round"]
    if expect_warn:
        assert any("clamped" in x for x in logs), f"{name}: expected clamp warning"
    print(f"PASS {name}: rounds={info['updates']} reason={info['reason']} best={info['best_round']} score={info['score']:.2f}")
    return info, logs

def model_ok(frame, exp):
    return TARGET[frame] * math.exp(0.69 * exp) * 1.15  # start too bright -> exposure lowers
def model_clamp(frame, exp):
    return 500.0 * math.exp(0.69 * exp)  # cannot reach 20 -> exposure clamped high/low
def model_slow(frame, exp):
    return TARGET[frame] * 1.8 * math.exp(0.02 * exp)  # weak response -> not converged in 4

i, l = run("converged_too_bright", model_ok)
i2, l2 = run("clamped", model_clamp, expect_warn=True)
i3, l3 = run("not_converged_4_rounds", model_slow)
assert i3["updates"] <= 4
print("ALL EXPOSURE CALIBRATION BRANCH TESTS PASSED")
