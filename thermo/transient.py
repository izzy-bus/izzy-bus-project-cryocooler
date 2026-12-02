"""
transient.py - Transient control volumes + steady-flow devices, integrated.

Thermal nodes (lumped, each a transient control volume):
    detector / cold plate  T_det   C_det dT/dt = Q_par,det + Q_instr - Q_c,peltier
    Stirling cold tip      T_tip   C_tip dT/dt = Q_par,tip + Q_h,peltier - Q_c,stirling (+ Q_off)
    radiator               T_rad   C_rad dT/dt = Q_rej,stirling + Q_env - Q_space (- Q_off)

Steady-flow devices (cycle-averaged / algebraic, no storage):
    Peltier module (peltier.py) between tip (hot side) and detector (cold side)
    Stirling cooler (stirling.py) between tip (cold) and radiator (hot)
    Radiator emission  Q_space = eps sigma A (T_rad^4 - T_sink^4)

Controller: PI on detector temperature -> Peltier current (bidirectional,
clipped at +-I_max, back-calculation anti-windup, so the RHS is continuous).

Energy accumulators are integrated as extra ODE states so the first-law
residual is a genuine test of model closure and solver accuracy:
    sum(C dT) = E_in - E_space,
    E_in = int (Q_par,det + Q_par,tip + Q_instr + Q_env + P_stirling + P_peltier) dt
"""
from dataclasses import dataclass, field
from types import SimpleNamespace
import numpy as np
from scipy.integrate import solve_ivp
from .gas_props import SIGMA_SB
from .stirling import StirlingParams, cooler_performance
from .peltier import PeltierParams, performance as pelt_perf

_trapz = getattr(np, 'trapezoid', None) or np.trapz   # NumPy 1.x / 2.x compatibility


@dataclass
class SystemParams:
    stirling: StirlingParams = field(default_factory=StirlingParams)
    peltier: PeltierParams = field(default_factory=PeltierParams)
    # thermal masses [J/K]
    C_det: float = 20.0
    C_tip: float = 40.0
    C_rad: float = 1500.0
    # parasitics to the warm instrument enclosure (radiation eps*A [m2], conduction G [W/K])
    T_enc: float = 290.0
    eA_det: float = 5.0e-4
    G_det: float = 3.0e-4
    eA_tip: float = 1.0e-3
    G_tip: float = 5.0e-4
    G_off: float = 0.05        # W/K  tip<->radiator conduction when Stirling is stopped
    # radiator + orbit environment
    rad_eps: float = 0.85
    rad_area: float = 0.12     # m2
    T_sink: float = 100.0      # K  effective radiative sink (deep space + Earth IR)
    Q_sun: float = 25.0        # W  absorbed environmental load on radiator in sunlight
    orbit_period: float = 5400.0
    eclipse_frac: float = 0.37
    edge_width: float = 20.0   # s  smoothing of sun/eclipse edges


@dataclass
class Scenario:
    """Operating schedule.  Any of u, stirling_on, I_cmd, Q_instr may be a
    constant or a function of time t [s] (u, stirling_on, I_cmd, Q_instr, T_set)."""
    u: object = 1.0            # Stirling drive fraction (frequency / f_nom)
    stirling_on: object = True
    mode: str = "pi"           # "pi" (detector regulation) or "fixed" (I_cmd)
    I_cmd: object = 0.0        # A, used in "fixed" mode
    T_set: object = 120.0      # K, PI setpoint (constant or function of t)
    Kp: float = 0.2            # A/K
    Ki: float = 0.002          # A/(K s)
    Tt: float = 30.0           # s, anti-windup tracking time
    pelt_on: object = True     # Peltier trim enabled (constant or function of t)
    pelt_enable_margin: float = 3.0    # K: PI trim only acts when T_det < T_set + margin
    Q_instr: object = 0.5      # W, instrument dissipation at the detector
    T0: tuple = (300.0, 300.0, 300.0)   # initial T_det, T_tip, T_rad [K]


# fn and compile turn the schedule into a function that can be used by the solver
def _fn(x):
    return x if callable(x) else (lambda t, _x=x: _x)


def _compile(sc):
    return SimpleNamespace(u=_fn(sc.u), on=_fn(sc.stirling_on),
                           I=_fn(sc.I_cmd), Qi=_fn(sc.Q_instr), Tset=_fn(sc.T_set),
                           pon=_fn(sc.pelt_on))


def sun_fraction(t, p: SystemParams):
    """Smooth 0..1 sunlight indicator over the orbit (1 = full sun).
    The eclipse is centred in the orbit, so the signal is continuous across
    the orbit wrap and the orbit starts in full sunlight."""
    tp = np.mod(t, p.orbit_period)
    w = p.edge_width
    t0 = 0.5 * p.orbit_period * (1 - p.eclipse_frac)      # eclipse entry
    t1 = t0 + p.eclipse_frac * p.orbit_period             # eclipse exit
    s = lambda x: 0.5 * (1 + np.tanh(x))
    return 1.0 - (s((tp - t0) / w) - s((tp - t1) / w))


# --------------------------------------------------------------------------
def flows(t, Tdet, Ttip, Trad, z, p: SystemParams, sc, sch):
    """All instantaneous heat/power flows [W] and the controller derivative."""
    sp, pp = p.stirling, p.peltier
    on = bool(sch.on(t))
    u = float(np.clip(sch.u(t), 0.0, 1.0))

    # --- Peltier current command
    g = 1.0
    if sc.mode == "pi":
        Tset = float(sch.Tset(t))
        e = Tdet - Tset
        # smooth enable gate: Peltier is a fine-trim stage, off during bulk cooldown
        g = 0.5 * (1 - np.tanh((Tdet - Tset - sc.pelt_enable_margin) / 0.5))
        g *= 1.0 if sch.pon(t) else 0.0
        I_raw = g * (sc.Kp * e + sc.Ki * z)
    else:
        e, I_raw = 0.0, float(sch.I(t))
    I = float(np.clip(I_raw, -pp.I_max, pp.I_max))
    dz = 0.0
    if sc.mode == "pi" and sc.Ki > 0:
        # back-calculation anti-windup + bleed of the integrator while gated off
        dz = g * e + (I - I_raw) / (sc.Ki * sc.Tt) - (1 - g) * z / sc.Tt

    pel = pelt_perf(pp, I, T_cold=Tdet, T_hot=Ttip)

    # --- Stirling (cycle-averaged) or stopped
    if on and u > 0:
        st = cooler_performance(sp, Ttip, Trad, u)
        Qc_s, P_s, Q_off = st["Q_cold"], st["P_elec"], 0.0
    else:
        Qc_s, P_s, Q_off = 0.0, 0.0, p.G_off * (Trad - Ttip)
    Qrej_s = Qc_s + P_s

    # --- parasitics, instrument, environment, radiator
    Qpar_det = p.eA_det * SIGMA_SB * (p.T_enc**4 - Tdet**4) + p.G_det * (p.T_enc - Tdet)
    Qpar_tip = p.eA_tip * SIGMA_SB * (p.T_enc**4 - Ttip**4) + p.G_tip * (p.T_enc - Ttip)
    Qi = float(sch.Qi(t))
    Qenv = p.Q_sun * sun_fraction(t, p)
    Qspace = p.rad_eps * SIGMA_SB * p.rad_area * (Trad**4 - p.T_sink**4)

    return dict(u=(u if (on and u > 0) else 0.0), I=I, dz=dz, Qc_p=pel["Q_c"], Qh_p=pel["Q_h"], P_p=pel["P"],
                Qc_s=Qc_s, P_s=P_s, Qrej_s=Qrej_s, Q_off=Q_off,
                Qpar_det=Qpar_det, Qpar_tip=Qpar_tip, Qi=Qi, Qenv=Qenv, Qspace=Qspace)


def _rhs(t, y, p, sc, sch):
    Tdet, Ttip, Trad, z = y[:4]
    f = flows(t, Tdet, Ttip, Trad, z, p, sc, sch)
    dTdet = (f["Qpar_det"] + f["Qi"] - f["Qc_p"]) / p.C_det
    dTtip = (f["Qpar_tip"] + f["Qh_p"] - f["Qc_s"] + f["Q_off"]) / p.C_tip
    dTrad = (f["Qrej_s"] + f["Qenv"] - f["Qspace"] - f["Q_off"]) / p.C_rad
    dE_in = (f["Qpar_det"] + f["Qpar_tip"] + f["Qi"] + f["Qenv"] + f["P_s"] + f["P_p"])
    return [dTdet, dTtip, dTrad, f["dz"], dE_in, f["Qspace"], f["P_s"], f["P_p"]]


def _jac(t, y, p, sc, sch):
    """Finite-difference Jacobian over the 4 dynamic states only.  The 4 energy
    accumulators never feed back into the dynamics (their columns are exactly 0),
    so they are not perturbed - this avoids SciPy's step-factor overflow on zero
    columns."""
    J = np.zeros((8, 8))
    f0 = np.array(_rhs(t, y, p, sc, sch))
    for j in range(4):
        h = 1e-6 * max(abs(y[j]), 1.0)
        yp = y.copy(); yp[j] += h
        J[:, j] = (np.array(_rhs(t, yp, p, sc, sch)) - f0) / h
    return J


def simulate(p: SystemParams, sc: Scenario, t_end, n_out=400, method="Radau",
             rtol=1e-8, atol=None, breakpoints=(), max_step=np.inf):
    """Integrate 0..t_end.  `breakpoints` = times where a schedule switches
    discontinuously (e.g. Stirling on/off): the solver restarts there."""
    sch = _compile(sc)
    if atol is None:   # K for temperatures/integrator, 1e-4 J for the energy accumulators
        atol = [1e-9] * 4 + [1e-4] * 4
    t_out = np.unique(np.concatenate([np.linspace(0, t_end, n_out), [0.0, t_end],
                                      [b for b in breakpoints if 0 < b < t_end]]))
    edges = [0.0] + sorted(b for b in breakpoints if 0 < b < t_end) + [t_end]
    y = np.array([*sc.T0, 0.0, 0.0, 0.0, 0.0, 0.0])
    T_all, Y_all = [0.0], [y.copy()]
    for a, b in zip(edges[:-1], edges[1:]):
        te = t_out[(t_out > a) & (t_out <= b)]
        kw = {}
        if method in ("Radau", "BDF", "LSODA"):
            kw["jac"] = _jac          # receives args=(p, sc, sch) from solve_ivp
        sol = solve_ivp(_rhs, (a, b), y, method=method, t_eval=te, rtol=rtol,
                        atol=atol, args=(p, sc, sch), max_step=max_step, **kw)
        if not sol.success:
            raise RuntimeError(sol.message)
        T_all.extend(sol.t); Y_all.extend(sol.y.T)
        y = sol.y[:, -1]
    t = np.array(T_all); Y = np.array(Y_all)
    res = dict(t=t, T_det=Y[:, 0], T_tip=Y[:, 1], T_rad=Y[:, 2], z=Y[:, 3],
               E_in=Y[:, 4], E_space=Y[:, 5], E_stirling=Y[:, 6], E_peltier=Y[:, 7])
    # post-process instantaneous flows for plots / scoring
    keys = None
    rows = []
    for k in range(len(t)):
        f = flows(t[k], Y[k, 0], Y[k, 1], Y[k, 2], Y[k, 3], p, sc, sch)
        keys = keys or list(f)
        rows.append([f[q] for q in keys])
    for i, q in enumerate(keys):
        res[q] = np.array(rows)[:, i]
    return res


# --------------------------------------------------------------------------
# Validation / scoring helpers
# --------------------------------------------------------------------------
def energy_balance(p: SystemParams, res):
    """First-law check for the whole system over the run."""
    stored = (p.C_det * (res["T_det"][-1] - res["T_det"][0])
              + p.C_tip * (res["T_tip"][-1] - res["T_tip"][0])
              + p.C_rad * (res["T_rad"][-1] - res["T_rad"][0]))
    net_in = res["E_in"][-1] - res["E_space"][-1]
    resid = stored - net_in
    scale = res["E_in"][-1] + res["E_space"][-1]
    return dict(stored=stored, net_in=net_in, residual=resid,
                rel_error=abs(resid) / scale if scale > 0 else 0.0)


def node_balances(p: SystemParams, res):
    """Detector-node check: C dT = int (Q_par + Q_instr - Q_c,peltier) dt (trapezoid)."""
    t = res["t"]
    q = res["Qpar_det"] + res["Qi"] - res["Qc_p"]
    integ = _trapz(q, t)
    stored = p.C_det * (res["T_det"][-1] - res["T_det"][0])
    return dict(stored=stored, integrated=integ,
                rel_error=abs(stored - integ) / max(abs(stored), 1e-12))


def timescale_check(p: SystemParams, T_det=120.0, T_tip=110.0):
    """Cycle period vs. fastest thermal time constant (cycle-averaging validity)."""
    from .peltier import props
    K = props(p.peltier, 0.5 * (T_det + T_tip))[2]
    G_det = K + 4 * p.eA_det * SIGMA_SB * T_det**3 + p.G_det
    tau_det = p.C_det / G_det
    period = 1.0 / p.stirling.f_nom
    return dict(cycle_period=period, tau_det=tau_det, ratio=period / tau_det)


def time_to_reach(t, T, target):
    """First time T <= target (linear interpolation); None if never."""
    idx = np.where(T <= target)[0]
    if idx.size == 0:
        return None
    k = idx[0]
    if k == 0:
        return float(t[0])
    return float(t[k - 1] + (T[k - 1] - target) / (T[k - 1] - T[k]) * (t[k] - t[k - 1]))


def rms_error(t, T, target, t_from=0.0):
    m = t >= t_from
    return float(np.sqrt(_trapz((T[m] - target) ** 2, t[m]) / (t[m][-1] - t[m][0])))
