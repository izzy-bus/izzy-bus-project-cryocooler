"""
gas_props.py - Helium ideal-gas properties and physical constants.

Assumption: helium is an ideal gas with constant specific heats.  Real-gas
deviation is roughly 1-2 % at the worst state reached in the default system
(about 2.5 MPa at the warm end, estimated from helium's second virial
coefficient; not computed here) and grows toward 20 K, so the model should not
be trusted below about 50 K without a real-gas property correction.
Pure model code: no UI imports.
"""
import numpy as np

# listed constants for helium

R_HE = 2077.1                    # J/(kg K)  specific gas constant, helium
CP_HE = 5193.0                   # J/(kg K)  constant-pressure specific heat
CV_HE = CP_HE - R_HE             # J/(kg K)  Mayer relation: cp - cv = R
GAMMA_HE = CP_HE / CV_HE         # -         ~1.667 (monatomic)
SIGMA_SB = 5.670374419e-8        # W/(m2 K4) Stefan-Boltzmann constant


def pressure(m, T, V, R=R_HE):
    """Ideal-gas law P = m R T / V  [Pa]."""
    return m * R * T / V


def entropy_ideal(m, T, V, T_ref, V_ref, cv=CV_HE, R=R_HE):
    """Total entropy [J/K] relative to the reference state (T_ref, V_ref):
    S - S_ref = m [ cv ln(T/T_ref) + R ln(V/V_ref) ]."""
    return m * (cv * np.log(T / T_ref) + R * np.log(V / V_ref))
