"""
thermo - Hybrid Peltier + reverse-Stirling cryocooler virtual-lab engine.

Importing this package is cheap and has no side effects: it only exposes the
public API below.  Simulations run when you CALL a function (never at import),
so a Streamlit app can `import thermo` on every rerun without re-simulating.

Three ways to run a simulation
------------------------------
1. One-liner (defaults):
       import thermo
       out = thermo.quick_run(u=0.4, T_set=120, hours=3)
       print(out["summary"])

2. Full control:
       from thermo import SystemParams, Scenario, simulate
       p  = SystemParams()                                # all physical parameters
       sc = Scenario(u=0.6, T_set=120, Q_instr=0.5)       # operating schedule
       res = simulate(p, sc, t_end=3*3600)                # dict of numpy arrays

3. Command line demo (runs + saves figures):
       python -m thermo
"""
from .gas_props import R_HE, CP_HE, CV_HE, GAMMA_HE, SIGMA_SB
from .stirling import StirlingParams
from .peltier import PeltierParams
from .transient import (SystemParams, Scenario, simulate, energy_balance,
                        node_balances, timescale_check, time_to_reach, rms_error)
from .balances import summary, warnings_for
from .missions import MISSIONS, run_mission
from . import stirling, peltier, transient, balances, missions

__all__ = ["StirlingParams", "PeltierParams", "SystemParams", "Scenario",
           "simulate", "energy_balance", "node_balances", "timescale_check",
           "time_to_reach", "rms_error", "summary", "warnings_for",
           "MISSIONS", "run_mission", "quick_run",
           "stirling", "peltier", "transient", "balances", "missions"]


def quick_run(u=0.4, T_set=120.0, hours=3.0, params=None, **scenario_kwargs):
    """Run one simulation with sensible defaults and return
    {"result", "summary", "energy_balance", "warnings", "params", "scenario"}.
    Extra keyword arguments go to Scenario (e.g. Q_instr=1.0, Kp=0.3)."""
    p = params or SystemParams()
    sc = Scenario(u=u, T_set=T_set, **scenario_kwargs)
    res = simulate(p, sc, hours * 3600.0, n_out=600)
    return dict(result=res, summary=summary(p, res), energy_balance=energy_balance(p, res),
                warnings=warnings_for(p, res), params=p, scenario=sc)
