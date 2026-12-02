"""
piston.py - Kinematic (quasi-static) piston and displacer motion.

The cycle phase phi in [0, 2 pi) is divided into the four ideal-cycle legs
(each pi/2 of crank angle).  Motion inside each leg is eased with
    e(s) = s - sin(2 pi s) / (2 pi)
(monotonic, zero velocity at both ends, so the mechanism starts and stops smoothly):

    leg 1  isothermal expansion  : piston out  (V_min -> V_max), displacer at cold end, T = Tc
    leg 2  isochoric heating     : piston still, displacer moves cold -> warm end, T: Tc -> Th
    leg 3  isothermal compression: piston in   (V_max -> V_min), displacer at warm end, T = Th
    leg 4  isochoric cooling     : piston still, displacer moves warm -> cold end, T: Th -> Tc

The gas state follows the SAME path as thermo.stirling.cycle_path (only the time
parametrisation is eased), so the animated piston is tied to the P-V diagram:
    * P V = m R T at every phase,
    * the closed integral of P dV equals the cycle work m R (Th - Tc) ln r  (tested).

ASSUMPTION (state in the report): quasi-static motion with the kinematics above;
full piston dynamics (mass, friction, gas-spring forces) are not modelled, so
no piston-force balance is claimed.  The temperature in the isochoric legs is the
lumped mean-gas temperature used by the ideal-cycle model.
"""
import numpy as np
from .gas_props import entropy_ideal


def _ease(s): # creates a smooth 0-to-1 ramp with no slope at either end
    return s - np.sin(2.0 * np.pi * s) / (2.0 * np.pi)


def kinematics(p, Tc, Th, phi): # splits crank phase into 4 parts, using eased fraction e to set the positions and gas temp
    """Gas and mechanism state at crank phase phi [rad] (scalar or array).
    Returns dict: phase, leg (1..4), V [m3], P [Pa], T [K], S [J/K] (S1=0),
    x_piston and x_displacer (0..1 position fractions)."""
    phi = np.asarray(phi, dtype=float)
    scalar = phi.ndim == 0
    ph = np.mod(np.atleast_1d(phi), 2.0 * np.pi)
    leg = np.minimum((ph // (np.pi / 2.0)).astype(int), 3)
    e = _ease((ph - leg * np.pi / 2.0) / (np.pi / 2.0))
    Th_g = np.maximum(Th, Tc)
    one, zero = np.ones_like(e), np.zeros_like(e)

    x_p = np.select([leg == 0, leg == 1, leg == 2, leg == 3], [e, one, 1.0 - e, zero])
    x_d = np.select([leg == 0, leg == 1, leg == 2, leg == 3], [zero, e, one, 1.0 - e])
    T = np.select([leg == 0, leg == 1, leg == 2, leg == 3],
                  [Tc * one, Tc + e * (Th_g - Tc), Th_g * one, Th_g - e * (Th_g - Tc)])
    V_min = p.V_max / p.r
    V = V_min + x_p * (p.V_max - V_min)
    P = p.m * p.R * T / V
    S = entropy_ideal(p.m, T, V, Tc, V_min, p.cv, p.R)
    out = dict(phase=ph, leg=leg + 1, V=V, P=P, T=T, S=S, x_piston=x_p, x_displacer=x_d)
    if scalar:
        return {k: (int(v[0]) if k == "leg" else float(v[0])) for k, v in out.items()}
    return out


def cycle_work_from_motion(p, Tc, Th, n=40000): # integrates PdV around closed path, comparing this value with mathematical work
    """Work done BY the gas over one animated cycle, W = closed integral of P dV  [J].
    For a refrigerator this is negative and must equal -m R (Th - Tc) ln r."""
    k = kinematics(p, Tc, Th, np.linspace(0.0, 2.0 * np.pi, n + 1))
    V, P = k["V"], k["P"]
    return float(np.sum(0.5 * (P[1:] + P[:-1]) * np.diff(V)))
