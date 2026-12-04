"""Parameter sweep: generate a dataset of Windkessel waveforms with known
ground-truth parameters.

Each sample stores the parameters that generated it and a compact set of derived
features plus a downsampled waveform. This is the "open ground truth" a
cuffless-BP method can be evaluated against.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from windkessel.sim import Params, simulate

OUT = Path(__file__).resolve().parent.parent / "data"
N_SAMPLES = 5000  # keep the committed dataset small; raise for a full sweep


def features_from_waveform(r: dict) -> dict:
    """Interpretable pulse-shape features derived from the steady-state cycle."""
    P = r["P"]
    period = r["period_s"]
    n = len(P)
    t = np.linspace(0, period, n, endpoint=False)

    sbp, dbp = r["sbp"], r["dbp"]
    pp = max(sbp - dbp, 1e-9)
    # Time to systolic peak and the reflected-wave (augmentation) index.
    t_peak = float(t[int(np.argmax(P))])

    # First difference features (a crude second-derivative proxy).
    dP = np.gradient(P)
    t_rise = t_peak
    # Area under the pressure curve (normalised).
    area_ratio = float(np.trapezoid(P - dbp, dx=period / n) / (pp * period))
    # Reflection index: height of the diastolic shoulder relative to pulse.
    post = P[n // 3:]
    if len(post) > 4:
        d2 = np.gradient(np.gradient(post))
        idx = int(np.argmax(d2))
        refl_idx = float((post[idx] - dbp) / pp)
    else:
        refl_idx = 0.0

    return {
        "sbp": sbp,
        "dbp": dbp,
        "map": r["map"],
        "pulse_pressure": pp,
        "t_peak_s": t_peak,
        "t_rise_s": t_rise,
        "area_ratio": area_ratio,
        "reflection_index": refl_idx,
        "dPmax": float(np.max(dP)),
    }


def random_params(rng: np.random.RandomState) -> Params:
    """Sample around a physiological operating point.

    A wide uniform sweep produces non-physiological pressures (MAP 60-140,
    SBP up to 340). Sampling near normotension and rejecting implausible cycles
    keeps the dataset defensible. See results.md for the accepted BP range.
    """
    return Params(
        hr_bpm=rng.uniform(55, 95),
        stroke_volume_ml=rng.uniform(55, 95),
        compliance=rng.uniform(1.0, 2.4),
        resistance=rng.uniform(0.75, 1.25),
        impedance=rng.uniform(0.04, 0.09),
        venous_pressure=rng.uniform(3, 7),
        cycles=30,
        fs=250.0,
    )


def physiological(r: dict) -> bool:
    """Accept only cycles in a plausible resting BP range (mmHg)."""
    return (
        80.0 <= r["sbp"] <= 180.0
        and 50.0 <= r["dbp"] <= 110.0
        and 60.0 <= r["map"] <= 120.0
        and 25.0 <= r["pulse_pressure"] <= 80.0
        and r["sbp"] > r["dbp"]
    )


def build(n: int = N_SAMPLES, seed: int = 20261204) -> list[dict]:
    rng = np.random.RandomState(seed)
    rows = []
    accepted = 0
    attempts = 0
    max_attempts = n * 50
    while accepted < n and attempts < max_attempts:
        attempts += 1
        p = random_params(rng)
        r = simulate(p)
        if not physiological(r):
            continue  # reject non-physiological cycles
        feats = features_from_waveform(r)
        # Downsample the waveform to 125 points for a compact dataset.
        P = r["P"]
        idx = np.linspace(0, len(P) - 1, 125).astype(int)
        feats.update({
            "sample_id": accepted,
            "hr_bpm": p.hr_bpm,
            "stroke_volume_ml": p.stroke_volume_ml,
            "compliance": p.compliance,
            "resistance": p.resistance,
            "impedance": p.impedance,
            "venous_pressure": p.venous_pressure,
            "waveform": [round(float(x), 3) for x in P[idx]],
        })
        rows.append(feats)
        accepted += 1
        if accepted % 500 == 0:
            print(f"  accepted {accepted}/{n} (attempts {attempts})")
    print(f"acceptance rate {accepted}/{attempts} = {accepted/attempts:.2%}")
    return rows


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_SAMPLES)
    ap.add_argument("--out", default=str(OUT / "waveforms.jsonl"))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows = build(args.n)
    out = Path(args.out)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    sbp = np.array([r["sbp"] for r in rows])
    dbp = np.array([r["dbp"] for r in rows])
    print(f"wrote {len(rows)} samples to {out}")
    print(f"SBP range {sbp.min():.1f}..{sbp.max():.1f} (mean {sbp.mean():.1f})")
    print(f"DBP range {dbp.min():.1f}..{dbp.max():.1f} (mean {dbp.mean():.1f})")


if __name__ == "__main__":
    main()
