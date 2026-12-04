"""Tests: the solver must match the analytic steady state and conservation laws."""

import numpy as np

from windkessel.sim import (
    Params,
    analytic_mean_pressure,
    inflow_waveform,
    simulate,
    steady_state_error,
)


def test_inflow_integrates_to_stroke_volume():
    p = Params(cycles=4)
    period = 60.0 / p.hr_bpm
    dt = 1.0 / p.fs
    n = int(round(period / dt))
    t = np.arange(n) * dt
    Q = inflow_waveform(p, t)
    sv = np.trapezoid(Q, dx=dt)
    # One cycle of inflow must integrate to the stroke volume.
    assert abs(sv - p.stroke_volume_ml) < 1.0


def test_mean_pressure_matches_analytic():
    # Several parameter sets; the solver's cycle-mean must equal the closed form.
    for p in [
        Params(),
        Params(hr_bpm=60, compliance=1.0, resistance=1.2),
        Params(hr_bpm=90, compliance=2.0, resistance=0.8, impedance=0.08),
    ]:
        err = steady_state_error(p)
        assert err < 0.5, f"mean pressure off by {err:.3f} mmHg for {p}"


def test_pressure_bounds_sane():
    r = simulate(Params())
    # Systolic > diastolic > venous pressure, all physiologically plausible.
    assert r["sbp"] > r["dbp"]
    assert r["dbp"] > r["params"].venous_pressure
    assert 60 < r["map"] < 160
    assert 20 < r["pulse_pressure"] < 100


def test_higher_resistance_raises_pressure():
    low = simulate(Params(resistance=0.8))["map"]
    high = simulate(Params(resistance=1.5))["map"]
    assert high > low


def test_lower_compliance_raises_pulse_pressure():
    stiff = simulate(Params(compliance=0.8))["pulse_pressure"]
    elastic = simulate(Params(compliance=2.5))["pulse_pressure"]
    assert stiff > elastic


def test_conservation_steady_state():
    # At steady state the net change in Pc over one cycle is ~0, so mean inflow
    # equals mean outflow (mass conservation).
    r = simulate(Params(cycles=15))
    p = r["params"]
    inflow = r["mean_flow_ml_s"]
    # Outflow = mean((Pc - Pv)/Rp); mean(Pc) = mean(P) - Zc*mean(Q).
    mean_pc = r["map"] - p.impedance * inflow
    outflow = (mean_pc - p.venous_pressure) / p.resistance
    assert abs(inflow - outflow) < 0.5
