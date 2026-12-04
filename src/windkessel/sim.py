"""Three-element Windkessel model of the arterial tree.

The Windkessel ("air chamber") model treats the arterial bed as a compliance
vessel that smooths pulsatile flow into a smoother pressure wave. The three
elements are the characteristic impedance of the proximal aorta (Zc), the
arterial compliance (C), and the peripheral resistance (Rp).

Governing equations (Westerhof formulation):

    P(t) = Zc * Q(t) + Pc(t)
    dPc/dt = ( Q(t) - (Pc(t) - Pv) / Rp ) / C

with Q the aortic inflow, Pc the pressure across the compliance, Pv the venous
(or downstream) pressure. Solving the ODE with a prescribed inflow yields the
arterial pressure waveform P(t) and, from it, systolic / diastolic / mean
pressure.

At steady state the cycle-mean of the compliance derivative is zero, so:

    mean(Pc) = Pv + Rp * mean(Q)
    mean(P)  = Zc * mean(Q) + Pv + Rp * mean(Q)

which is the analytic check the solver is validated against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Params:
    hr_bpm: float = 72.0          # heart rate
    stroke_volume_ml: float = 70.0
    compliance: float = 1.5       # C, ml/mmHg (arterial compliance)
    resistance: float = 1.0       # Rp, mmHg*s/ml (peripheral resistance)
    impedance: float = 0.05       # Zc, mmHg*s/ml (characteristic impedance)
    venous_pressure: float = 5.0  # Pv, mmHg
    systole_fraction: float = 0.35
    fs: float = 500.0             # samples per second
    cycles: int = 30              # simulated cycles; warm-up must exceed ~5 tau

    # Warm-up note: the compliance fills with time constant tau = Rp * C. For
    # Rp=0.8, C=2.0 that is 1.6 s, and 12 cardiac cycles (8 s, ~5 tau) still
    # leaves ~0.6 mmHg of transient error in mean pressure. 30 cycles converge to
    # <0.02 mmHg. See tests/test_sim.py and results.md.


def inflow_waveform(p: Params, t: np.ndarray) -> np.ndarray:
    """Physiological aortic inflow Q(t) in ml/s.

    A half-sine ejection during systole and zero inflow during diastole. The
    amplitude is set so that the integral over one cardiac cycle equals the
    stroke volume.
    """
    period = 60.0 / p.hr_bpm
    ts = p.systole_fraction * period
    phase = np.mod(t, period)

    # Integral of sin(pi * t / ts) over [0, ts] is 2*ts/pi. Scale the half-sine
    # so its integral equals the stroke volume.
    q = np.zeros_like(t, dtype=float)
    in_sys = phase < ts
    q[in_sys] = np.sin(np.pi * phase[in_sys] / ts)
    area = 2.0 * ts / np.pi
    q *= p.stroke_volume_ml / area
    return q


def simulate(p: Params) -> dict:
    """Solve the Windkessel ODE and return the steady-state cycle.

    Returns a dict with arrays and scalar summaries. The last cycle is returned
    (the solver runs ``cycles`` cycles so the initial transient has decayed).
    """
    period = 60.0 / p.hr_bpm
    dt = 1.0 / p.fs
    n_total = int(round(p.cycles * period / dt))
    t = np.arange(n_total) * dt

    Q = inflow_waveform(p, t)
    Pc = np.zeros_like(t)
    Pc[0] = p.venous_pressure  # start relaxed

    def dPc(u, q):
        return (q - (u - p.venous_pressure) / p.resistance) / p.compliance

    # RK4 integration.
    for i in range(len(t) - 1):
        q0 = Q[i]
        q1 = Q[i + 1]
        u = Pc[i]
        k1 = dPc(u, q0)
        k2 = dPc(u + 0.5 * dt * k1, 0.5 * (q0 + q1))
        k3 = dPc(u + 0.5 * dt * k2, 0.5 * (q0 + q1))
        k4 = dPc(u + dt * k3, q1)
        Pc[i + 1] = u + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    P = p.impedance * Q + Pc

    # Slice the final cardiac cycle as the steady-state representative.
    n_period = int(round(period / dt))
    sl = slice(len(t) - n_period, len(t))
    t_c = t[sl] - t[sl][0]
    Q_c = Q[sl]
    P_c = P[sl]

    sbp = float(P_c.max())
    dbp = float(P_c.min())
    map_ = float(np.mean(P_c))
    pp = sbp - dbp
    mean_q = float(np.mean(Q_c))

    return {
        "t": t_c,
        "P": P_c,
        "Q": Q_c,
        "sbp": sbp,
        "dbp": dbp,
        "map": map_,
        "pulse_pressure": pp,
        "mean_flow_ml_s": mean_q,
        "period_s": period,
        "params": p,
    }


def analytic_mean_pressure(p: Params) -> float:
    """Closed-form mean arterial pressure at steady state.

    mean(Q) is stroke volume over the cycle period.
    """
    period = 60.0 / p.hr_bpm
    mean_q = p.stroke_volume_ml / period
    return (p.impedance + p.resistance) * mean_q + p.venous_pressure


def steady_state_error(p: Params) -> float:
    """Absolute difference between simulated and analytic mean pressure."""
    return abs(simulate(p)["map"] - analytic_mean_pressure(p))
