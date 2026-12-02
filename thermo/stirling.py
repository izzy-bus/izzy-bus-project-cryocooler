"""
stirling.py - Ideal reverse-Stirling (refrigeration) cycle, helium working gas.

Cycle (per cycle, fixed helium mass m, closed system):
    1 -> 2  isothermal expansion   at Tc  (V_min -> V_max)  heat IN  from cold tip
    2 -> 3  isochoric heating      Tc -> Th at V_max        regenerator gives heat
    3 -> 4  isothermal compression at Th  (V_max -> V_min)  heat OUT to radiator
    4 -> 1  isochoric cooling      Th -> Tc at V_min        regenerator takes heat

Losses (specified, lumped):
    * regenerator effectiveness eps_reg  ->  net cooling reduced by
          L = (1 - eps_reg) m cv (Th - Tc)       per cycle
    * mechanical / motor efficiency eta_mech  ->  W_elec = W_gas / eta_mech
    * fixed electronics overhead P_overhead while running

Steady-flow treatment: the cycle is periodic, so it is modelled as a
CYCLE-AVERAGED steady device: average rates = (energy per cycle) x frequency.
This is valid when the cycle period << thermal time constants of the
loads (checked in transient.timescale_check).

Degenerate case: if Th < Tc the ideal cycle would reverse; the model uses
Th_eff = max(Th, Tc) (zero work, no refrigeration lift).
"""
from dataclasses import dataclass
import numpy as np
from .gas_props import R_HE, CV_HE, entropy_ideal


@dataclass(frozen=True)
class StirlingParams: 
    m: float = 6.0e-7        # kg    helium charge
    r: float = 2.0           # -     volume ratio V_max / V_min
    V_max: float = 3.0e-7    # m3    maximum gas volume
    f_nom: float = 50.0      # Hz    nominal operating frequency
    eps_reg: float = 0.97    # -     regenerator effectiveness (0..1)
    eta_mech: float = 0.5    # -     mechanical/motor efficiency (0..1]
    P_overhead: float = 1.0  # W     drive-electronics power while running
    R: float = R_HE
    cv: float = CV_HE

    def validate(self): # lists invalid parameters
        """Return a list of physical-validity problems (empty = OK)."""
        bad = []
        if self.m <= 0:
            bad.append("helium mass must be > 0")
        if self.r <= 1:
            bad.append("volume ratio must be > 1")
        if self.V_max <= 0:
            bad.append("V_max must be > 0")
        if not 0 <= self.eps_reg <= 1:
            bad.append("regenerator effectiveness outside [0, 1]")
        if not 0 < self.eta_mech <= 1:
            bad.append("mechanical efficiency outside (0, 1]")
        if self.f_nom <= 0:
            bad.append("frequency must be > 0")
        return bad


# --------------------------------------------------------------------------
# Energy per cycle
# --------------------------------------------------------------------------
def cycle_energies(p: StirlingParams, Tc, Th): # returns per-cycle energy, broken down by state
    """Energies per cycle [J] (scalars or numpy arrays)."""
    Th_g = np.maximum(Th, Tc)
    dT = Th_g - Tc
    lnr = np.log(p.r)
    Q_gross = p.m * p.R * Tc * lnr                  # isothermal expansion heat
    L_reg = (1.0 - p.eps_reg) * p.m * p.cv * dT     # regenerator loss
    Q_cold = Q_gross - L_reg                        # net cooling delivered
    W_gas = p.m * p.R * dT * lnr                    # net work on the gas
    Q_hot = p.m * p.R * Th_g * lnr - L_reg          # net heat rejected (gas side)
    W_elec = W_gas / p.eta_mech
    return dict(Q_gross=Q_gross, L_reg=L_reg, Q_cold=Q_cold, Q_hot=Q_hot,
                W_gas=W_gas, W_elec=W_elec, Th_eff=Th_g)


def cooler_performance(p: StirlingParams, Tc, Th, drive=1.0): # multiplies by frequency and adds the overhead
    """Cycle-averaged rates [W].  drive in [0, 1] scales frequency
    (f = drive * f_nom), the usual way a cryocooler is throttled."""
    e = cycle_energies(p, Tc, Th)
    f = drive * p.f_nom
    run = 1.0 if drive > 0 else 0.0
    Q_dot = e["Q_cold"] * f                          # cooling at the cold tip
    P_el = e["W_elec"] * f + p.P_overhead * run      # electrical input
    Q_rej = Q_dot + P_el                             # heat to the radiator
    COP = Q_dot / P_el if P_el > 0 else 0.0
    dT = e["Th_eff"] - Tc
    COP_carnot = np.where(dT > 0, Tc / np.where(dT > 0, dT, 1.0), np.inf)
    return dict(Q_cold=Q_dot, P_elec=P_el, Q_rej=Q_rej, COP=COP,
                COP_carnot=COP_carnot, frac_carnot=COP / COP_carnot,
                f=f, **{"per_cycle_" + k: v for k, v in e.items()})


# --------------------------------------------------------------------------
# State points, process table, plotting paths
# --------------------------------------------------------------------------
def states(p: StirlingParams, Tc, Th): # returns the parameters (T,V,P,S) at each of the states, 1-4
    """State points 1..4: T [K], V [m3], P [Pa], S [J/K] (S1 = 0)."""
    V_min = p.V_max / p.r
    T = {1: Tc, 2: Tc, 3: Th, 4: Th}
    V = {1: V_min, 2: p.V_max, 3: p.V_max, 4: V_min}
    out = {}
    for k in (1, 2, 3, 4):
        out[k] = dict(T=T[k], V=V[k], P=p.m * p.R * T[k] / V[k],
                      S=entropy_ideal(p.m, T[k], V[k], Tc, V_min, p.cv, p.R))
    return out


def process_table(p: StirlingParams, Tc, Th): # returns the table with all of the processed information
    """Per-process Q (into gas, includes regenerator exchange), W (done BY gas),
    dU, dS [J, J/K].  Sum(Q) = Sum(W) and Sum(dU) = Sum(dS) = 0 over the cycle."""
    lnr = np.log(p.r)
    dUv = p.m * p.cv * (Th - Tc)
    rows = [
        ("1-2 isothermal expansion @Tc", p.m * p.R * Tc * lnr, p.m * p.R * Tc * lnr,
         0.0, p.m * p.R * lnr),
        ("2-3 isochoric heating",         dUv, 0.0, dUv, p.m * p.cv * np.log(Th / Tc)),
        ("3-4 isothermal compression @Th", -p.m * p.R * Th * lnr, -p.m * p.R * Th * lnr,
         0.0, -p.m * p.R * lnr),
        ("4-1 isochoric cooling",         -dUv, 0.0, -dUv, -p.m * p.cv * np.log(Th / Tc)),
    ]
    return [dict(process=n, Q=q, W=w, dU=du, dS=ds) for n, q, w, du, ds in rows]


def cycle_path(p: StirlingParams, Tc, Th, n=60): # plots the P-V and T-S curves
    """Dense closed path for P-V and T-S diagrams / piston animation.
    Returns arrays V, P, T, S, and the process index (1..4) of each point."""
    V_min = p.V_max / p.r
    legs = [
        (np.linspace(V_min, p.V_max, n), np.full(n, Tc)),             # 1-2
        (np.full(n, p.V_max), np.linspace(Tc, Th, n)),                # 2-3
        (np.linspace(p.V_max, V_min, n), np.full(n, Th)),             # 3-4
        (np.full(n, V_min), np.linspace(Th, Tc, n)),                  # 4-1
    ]
    V = np.concatenate([a for a, _ in legs])
    T = np.concatenate([b for _, b in legs])
    P = p.m * p.R * T / V
    S = entropy_ideal(p.m, T, V, Tc, V_min, p.cv, p.R)
    proc = np.repeat([1, 2, 3, 4], n)
    return dict(V=V, P=P, T=T, S=S, process=proc)
