"""Inverse problem: recover blood pressure from waveform features.

Two questions, both measured:
  W-2  Can (C, Rp) be recovered? Which parameters are identifiable?
  W-3  How well does a feature-based regressor recover SBP and DBP, and how does
       that change with subject-wise calibration?

Run: python -m windkessel.eval
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold

DATA = Path(__file__).resolve().parent.parent / "data" / "waveforms.jsonl"

FEATS = ["t_peak_s", "t_rise_s", "area_ratio", "reflection_index", "dPmax"]
TARGETS = ["sbp", "dbp", "map"]
PARAMS = ["compliance", "resistance"]


def load() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rows = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    X = np.array([[r[f] for f in FEATS] for r in rows])
    y = {t: np.array([r[t] for r in rows]) for t in TARGETS + PARAMS}
    # A pseudo-subject group: bin by heart rate so folds don't leak.
    hr = np.array([r["hr_bpm"] for r in rows])
    groups = np.digitize(hr, np.quantile(hr, [0.2, 0.4, 0.6, 0.8]))
    return X, {**y, "_groups": groups}


def evaluate_target(X, y, target, groups):
    """Subject-grouped CV, report MAE and SD of error (the AAMI-style pair)."""
    gkf = GroupKFold(n_splits=5)
    errs = []
    for tr, te in gkf.split(X, y[target], groups):
        m = GradientBoostingRegressor(n_estimators=200, max_depth=3,
                                      random_state=0)
        m.fit(X[tr], y[target][tr])
        errs.append(m.predict(X[te]) - y[target][te])
    e = np.concatenate(errs)
    return {"mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e)),
            "sd": float(np.std(e))}


def calibration_gap(X, y, target, groups):
    """Error with a per-fold mean-offset removed (a single calibration point).

    This is the key analysis: how much of the error a single calibration covers.
    """
    gkf = GroupKFold(n_splits=5)
    raw, cal = [], []
    for tr, te in gkf.split(X, y[target], groups):
        m = GradientBoostingRegressor(n_estimators=200, max_depth=3,
                                      random_state=0)
        m.fit(X[tr], y[target][tr])
        pred = m.predict(X[te])
        e = pred - y[target][te]
        raw.append(e)
        # Remove the mean offset (one calibration point per group).
        cal.append(e - e.mean())
    def stats(a):
        e = np.concatenate(a)
        return float(np.mean(np.abs(e))), float(np.std(e))
    r_mae, r_sd = stats(raw)
    c_mae, c_sd = stats(cal)
    return {"raw_mae": r_mae, "raw_sd": r_sd,
            "cal_mae": c_mae, "cal_sd": c_sd}


def main() -> None:
    X, y = load()
    groups = y["_groups"]
    print(f"n={len(X)}  features={FEATS}")

    out = {}
    print("\n=== W-2: parameter recovery (C, Rp) ===")
    for t in PARAMS:
        r = evaluate_target(X, y, t, groups)
        out[f"param_{t}"] = r
        rel = r["mae"] / float(np.mean(y[t])) * 100
        print(f"  {t:12s} MAE {r['mae']:.4f} ({rel:.1f}% of mean), "
              f"bias {r['bias']:+.4f}")

    print("\n=== W-3: BP recovery (subject-grouped, 5 folds) ===")
    for t in TARGETS:
        r = evaluate_target(X, y, t, groups)
        out[f"bp_{t}"] = r
        print(f"  {t:4s} MAE {r['mae']:.2f} mmHg, "
              f"bias {r['bias']:+.2f}, SD {r['sd']:.2f}")

    print("\n=== calibration gap (SBP, DBP) ===")
    for t in ["sbp", "dbp"]:
        c = calibration_gap(X, y, t, groups)
        out[f"cal_{t}"] = c
        print(f"  {t}: raw MAE {c['raw_mae']:.2f} -> calibrated "
              f"{c['cal_mae']:.2f} (SD {c['raw_sd']:.2f} -> {c['cal_sd']:.2f})")

    Path("results").mkdir(exist_ok=True)
    Path("results/inverse.json").write_text(json.dumps(out, indent=2))
    print("\nwrote results/inverse.json")


if __name__ == "__main__":
    main()
