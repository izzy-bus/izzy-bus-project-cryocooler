"""
missions.py - Mission-mode objectives, scored on ENGINEERING criteria.

Each mission = (what the player may choose) + (a simulation scenario) +
(pass/fail criteria with physical limits) + (one figure of merit to minimise,
e.g. electrical energy).  No arbitrary game points: the report card lists
measured quantities, their limits, and the conservation-balance error.

Usage:
    out = run_mission("cooldown", {"u": 0.6})
    out["passed"], out["criteria"], out["merit"], out["warnings"], out["result"]
"""
from dataclasses import dataclass, field
import numpy as np
from .transient import (SystemParams, Scenario, simulate, time_to_reach, _trapz)
from .balances import summary, warnings_for


PEAK_POWER_CAP_W = 12.0
QUIET_WINDOW_S = 240.0


@dataclass
class Mission:
    key: str
    title: str
    brief: str
    inputs: dict                 # name -> (default, min, max, description)
    build: object                # (inputs, p) -> (Scenario, t_end, breakpoints)
    evaluate: object             # (p, res, inputs) -> (criteria list, merit dict)
    T_det_limit: float = 125.0


def _crit(name, value, limit, ok, unit=""): # makes the pass/fail record
    return dict(name=name, value=None if value is None else float(value), limit=limit, ok=bool(ok), unit=unit)


# ------------------------------------------------------------------ 1. Cooldown
def _build_cooldown(x, p):
    return Scenario(u=x["u"], T_set=120.0), 2 * 3600.0, ()

def _eval_cooldown(p, res, x):
    t_reach = time_to_reach(res["t"], res["T_det"], 125.0)
    peak = summary(p, res, 0.0, t_reach if t_reach else None)["P_peak_W"]
    crit = [_crit("time to reach 125 K", None if t_reach is None else t_reach / 60, 60.0,
                  t_reach is not None and t_reach <= 3600.0, "min"),
            _crit("peak electrical power (spacecraft bus cap)", peak, PEAK_POWER_CAP_W, peak <= PEAK_POWER_CAP_W, "W")]
    merit = dict(name="electrical energy until target", unit="kJ", lower_is_better=True,
                 value=None if t_reach is None else summary(p, res, 0.0, t_reach)["E_electric_kJ"])
    return crit, merit


# ------------------------------------------------------------------ 2. Efficient hold
def _build_hold(x, p):
    # start from a cold, near-settled state so the hold phase is what is scored
    return Scenario(u=x["u"], T_set=120.0, T0=(125.0, 120.0, 250.0)), 8 * 3600.0, ()

def _eval_hold(p, res, x):
    m = res["t"] >= 6 * 3600.0
    dev = np.max(np.abs(res["T_det"][m] - 120.0))
    s = summary(p, res, 6 * 3600.0, None)
    crit = [_crit("max |T_det - 120 K| over last 2 h (sun + eclipse)", dev, 1.0, dev <= 1.0, "K")]
    merit = dict(name="mean electrical power (last 2 h)", unit="W", lower_is_better=True, value=s["P_mean_W"])
    return crit, merit


# ------------------------------------------------------------------ 3. Observation burst
def _build_burst(x, p): # instrument load insreases for 600 s at t = 3600 s, score based on peak detector temperature below 125 K
    t0 = 3600.0
    Qi = lambda t: 0.5 + (x["Q_burst"] - 0.5) * (t0 <= t < t0 + 600.0)
    return (Scenario(u=x["u"], T_set=120.0, Q_instr=Qi, T0=(120.0, 112.0, 250.0)),
            t0 + 2400.0, (t0, t0 + 600.0))

def _eval_burst(p, res, x):
    m = res["t"] >= 3600.0
    peak = float(np.max(res["T_det"][m]))
    crit = [_crit("peak detector temperature during/after burst", peak, 125.0, peak <= 125.0, "K")]
    s = summary(p, res, 3600.0, None)
    merit = dict(name="mean electrical power (burst + recovery)", unit="W", lower_is_better=True, value=s["P_mean_W"])
    return crit, merit


# ------------------------------------------------------------------ 4. Quiet window
def _build_quiet(x, p): # Stirling stops at 1800s, scores low long temp below 125 K
    t_off = 1800.0
    Tset = x["T_pre"]
    pel_win = x["pelt_in_window"] >= 0.5
    sc = Scenario(u=x["u"], T_set=Tset, stirling_on=lambda t: t < t_off,
                  pelt_on=lambda t: (t < t_off) or pel_win, T0=(Tset, Tset - 6.0, 250.0))
    return sc, t_off + 900.0, (t_off,)

def _eval_quiet(p, res, x):
    t_off = 1800.0
    after = res["t"] >= t_off
    idx = np.where(after & (res["T_det"] > 125.0))[0]
    hold = (res["t"][idx[0]] - t_off) if idx.size else (res["t"][-1] - t_off)
    crit = [_crit("quiet time with Stirling OFF before T_det > 125 K", hold, QUIET_WINDOW_S, hold >= QUIET_WINDOW_S, "s")]
    s = summary(p, res, 0.0, t_off)
    merit = dict(name="mean electrical power during pre-chill", unit="W", lower_is_better=True, value=s["P_mean_W"])
    return crit, merit


MISSIONS = { # names the options for the player to choose, also has slider ranges for each mission
    "cooldown": Mission("cooldown", "Cooldown",
        "Cool the detector from 300 K to 125 K within 60 minutes without exceeding the 12 W bus power cap. "
        "A faster drive meets the deadline (and wastes less energy on parasitic heat) but raises peak power.",
        {"u": (0.6, 0.1, 1.0, "Stirling drive fraction (frequency / nominal)")}, _build_cooldown, _eval_cooldown),
    "hold": Mission("hold", "Efficient 120 K hold",
        "Hold the detector at 120 K through sun and eclipse (+-1 K) at minimum electrical power. "
        "Too little drive and the tip cannot reach temperature; too much wastes power in the Peltier.",
        {"u": (0.5, 0.1, 1.0, "Stirling drive fraction")}, _build_hold, _eval_hold),
    "burst": Mission("burst", "Observation burst",
        "A 10-minute high-dissipation burst heats the detector. Keep the peak below 125 K.",
        {"u": (0.5, 0.1, 1.0, "Stirling drive fraction"),
         "Q_burst": (2.0, 0.5, 4.0, "Instrument dissipation during burst [W]")}, _build_burst, _eval_burst),
    "quiet": Mission("quiet", "Quiet (vibration-free) window",
        "Stop the Stirling for 4 minutes of vibration-free observation. Pre-chill the detector so it stays below 125 K "
        "for the whole window. Decide whether the Peltier helps or just dumps Joule heat into the warming tip.",
        {"u": (1.0, 0.1, 1.0, "Stirling drive fraction during pre-chill"),
         "T_pre": (100.0, 80.0, 120.0, "Pre-chill detector setpoint [K]"),
         "pelt_in_window": (1.0, 0.0, 1.0, "Keep Peltier trim active during the window (1) or switch it off (0)")}, _build_quiet, _eval_quiet),
}


def run_mission(key, inputs=None, p=None, **solver): # places all information from running mission together as a "report card"
    """Simulate and score one mission.  Returns a dict report card."""
    m = MISSIONS[key]
    x = {k: v[0] for k, v in m.inputs.items()}
    x.update(inputs or {})
    for k, (d, lo, hi, _) in m.inputs.items():
        x[k] = float(np.clip(x[k], lo, hi))
    p = p or SystemParams()
    sc, t_end, bps = m.build(x, p)
    res = simulate(p, sc, t_end, n_out=solver.pop("n_out", 800), breakpoints=bps, **solver)
    crit, merit = m.evaluate(p, res, x)
    w = warnings_for(p, res, m.T_det_limit if key != "cooldown" else None)
    s = summary(p, res)
    return dict(mission=key, title=m.title, inputs=x, passed=all(c["ok"] for c in crit),
                criteria=crit, merit=merit, warnings=w,
                conservation_error=s["energy_balance_rel_error"], result=res, summary=s)
