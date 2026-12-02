"""
peltier.py - Lumped thermoelectric (Peltier) module, steady-flow device.

Standard single-module equations (current I > 0 pumps heat cold -> hot):
    alpha = Seebeck coefficient, V/K, R = electrical resistance, K = thermal conductance
    Q_c = alpha I T_c - 1/2 I^2 R - K (T_h - T_c)
    Q_h = alpha I T_h + 1/2 I^2 R - K (T_h - T_c)      (computed independently)
    P   = alpha I (T_h - T_c) + I^2 R                   (electrical input)
so that  Q_h - Q_c = P  holds identically (energy balance, tested).

I < 0 is allowed (reverse polarity = heating the cold side), giving the fast,
bidirectional "trim" behaviour.  With I = 0, Q_c = -K (T_h - T_c): pure
conduction through the module.

Temperature-dependent properties (evaluated at the mean module temperature):
    alpha(T) = alpha0 (T/T_ref)^n_alpha
    R(T)     = R0 (0.25 + 0.75 T/T_ref)
    K(T)     = K0 (T/T_ref)^n_K
These are ASSUMED engineering fits (Bi2Te3-like) so that ZT falls strongly
at cryogenic temperature; replace with datasheet curves if available.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class PeltierParams:
    alpha0: float = 0.020    # V/K   Seebeck coefficient of the module at T_ref
    R0: float = 0.55         # ohm   electrical resistance at T_ref
    K0: float = 0.25         # W/K   thermal conductance at T_ref
    T_ref: float = 300.0     # K
    n_alpha: float = 0.8
    n_K: float = -0.2
    I_max: float = 4.0       # A     rated current limit

    def validate(self):
        bad = []
        if min(self.alpha0, self.R0, self.K0, self.T_ref, self.I_max) <= 0:
            bad.append("Peltier parameters must be positive")
        return bad


def props(p: PeltierParams, T): # returns alpha, R, and K at a given temp
    """alpha [V/K], R [ohm], K [W/K] at temperature T."""
    x = T / p.T_ref
    return p.alpha0 * x ** p.n_alpha, p.R0 * (0.25 + 0.75 * x), p.K0 * x ** p.n_K


def performance(p: PeltierParams, I, T_cold, T_hot): # returns dict with Q_c, Q_h, P [W], COP and Z*T_mean
    a, R, K = props(p, 0.5 * (T_cold + T_hot))
    dT = T_hot - T_cold
    Q_c = a * I * T_cold - 0.5 * I**2 * R - K * dT
    Q_h = a * I * T_hot + 0.5 * I**2 * R - K * dT
    P = a * I * dT + I**2 * R
    COP = Q_c / P if abs(P) > 1e-12 else 0.0
    ZT = a**2 / (R * K) * 0.5 * (T_cold + T_hot)
    return dict(Q_c=Q_c, Q_h=Q_h, P=P, COP=COP, ZT=ZT)


def optimal_current(p: PeltierParams, T_cold, T_hot): # returns current that maximises Q_c:  I = alpha T_c / R
    a, R, _ = props(p, 0.5 * (T_cold + T_hot))
    return a * T_cold / R


def max_delta_T(p: PeltierParams, T_hot):
    """Largest temperature difference (Q_c = 0 at optimal current) for a given
    hot-side temperature, with properties evaluated self-consistently."""
    def f(dT):
        Tc = T_hot - dT
        a, R, K = props(p, 0.5 * (T_hot + Tc))
        return (a * Tc) ** 2 / (2 * R) - K * dT       # Q_c,max(dT)
    return brentq(f, 0.0, T_hot - 1.0)


def check_limits(p: PeltierParams, I, T_cold, T_hot): # makes warnings for the UI / mission scoring
    w = []
    if abs(I) > p.I_max + 1e-12:
        w.append(f"Peltier current {I:.2f} A exceeds rated {p.I_max:.2f} A")
    dT = T_hot - T_cold
    if dT > 0 and dT > max_delta_T(p, T_hot):
        w.append(f"Peltier dT = {dT:.1f} K exceeds dT_max")
    return w
