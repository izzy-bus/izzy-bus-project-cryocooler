"""
balances.py - Conservation checks, performance summary and warning flags.
Everything here reads a result dict from transient.simulate(); no UI code.
"""
import numpy as np
from .transient import energy_balance, node_balances, _trapz
from . import peltier as _pel


def summary(p, res, t_from=None, t_to=None):
    """Engineering performance indicators over [t_from, t_to] (default: whole run).
    Energies in kJ, powers in W."""
    t = res["t"]
    lo = t[0] if t_from is None else t_from
    hi = t[-1] if t_to is None else t_to
    m = (t >= lo) & (t <= hi)
    tt = t[m]
    dur = max(tt[-1] - tt[0], 1e-12)
    P_tot = res["P_s"] + res["P_p"]
    E_el = _trapz(P_tot[m], tt)
    load = res["Qpar_det"] + res["Qi"]               # heat the detector stage must reject
    mean_load = _trapz(load[m], tt) / dur
    mean_P = E_el / dur
    eb = energy_balance(p, res)
    return dict(
        duration_s=dur,
        E_electric_kJ=E_el / 1e3,
        E_stirling_kJ=_trapz(res["P_s"][m], tt) / 1e3,
        E_peltier_kJ=_trapz(res["P_p"][m], tt) / 1e3,
        P_mean_W=mean_P,
        P_peak_W=float(np.max(P_tot[m])),
        detector_load_W=mean_load,
        overall_COP=mean_load / mean_P if mean_P > 0 else 0.0,   # detector-stage load per W electric
        T_det_min=float(res["T_det"][m].min()),
        T_det_max=float(res["T_det"][m].max()),
        energy_balance_rel_error=eb["rel_error"],
    )


def gas_histories(p, res):
    """Helium pressure range and mass versus time (cycle-averaged model).
    P_max is state 4 (T_h, V_min), P_min is state 2 (T_c, V_max).  The mass is
    recomputed from the gas law at those two states; it is constant because the
    working gas is a closed system (a consistency check, not an independent measurement)."""
    sp = p.stirling
    Tc = res["T_tip"]
    Th = np.maximum(res["T_rad"], Tc)
    V_min = sp.V_max / sp.r
    P_max = sp.m * sp.R * Th / V_min
    P_min = sp.m * sp.R * Tc / sp.V_max
    m4 = P_max * V_min / (sp.R * Th)
    m2 = P_min * sp.V_max / (sp.R * Tc)
    return dict(t=res["t"], P_max=P_max, P_min=P_min, m_state4=m4, m_state2=m2,
                m_rel_dev=np.maximum(np.abs(m4 / sp.m - 1), np.abs(m2 / sp.m - 1)))


def stored_energy(p, res):
    """Change in stored thermal energy of each transient control volume [J]."""
    return dict(t=res["t"],
                detector=p.C_det * (res["T_det"] - res["T_det"][0]),
                cold_tip=p.C_tip * (res["T_tip"] - res["T_tip"][0]),
                radiator=p.C_rad * (res["T_rad"] - res["T_rad"][0]))


def warnings_for(p, res, T_det_limit=None, T_set=None):
    """Warning strings for the UI (operating limits / physically invalid states).
    T_set: detector setpoint [K] if one is being regulated (adds a 'not holding setpoint' check)."""
    w = []
    n = len(res["t"])
    I = res["I"]
    sat = np.mean(np.abs(I) >= p.peltier.I_max - 1e-9)
    if sat > 0.02:
        w.append(f"Peltier current saturated {100*sat:.0f}% of the run (controller cannot reach setpoint)")
    # Peltier temperature-difference limit while it is pumping heat (I > 0)
    idx = np.unique(np.linspace(0, n - 1, min(n, 250)).astype(int))
    cooling = [k for k in idx if I[k] > 0.05]
    if cooling:
        over = sum(1 for k in cooling
                   if 0 < res["T_tip"][k] - res["T_det"][k] > _pel.max_delta_T(p.peltier, res["T_tip"][k]))
        if over / len(cooling) > 0.02:
            w.append(f"Peltier temperature difference exceeds its maximum dT_max for {100*over/len(cooling):.0f}% "
                     "of its cooling operation (it cannot pump heat against this difference)")
    if T_set is not None:
        tail = res["t"] >= res["t"][0] + 0.9 * (res["t"][-1] - res["t"][0])      # last 10 % of the run
        mean_tail = float(np.mean(res["T_det"][tail]))
        if abs(mean_tail - T_set) > 1.0:
            w.append(f"Detector is not holding its {T_set:.0f} K setpoint (mean {mean_tail:.1f} K over the last 10% of the run): "
                     "the Stirling drive is too " + ("low" if mean_tail > T_set else "high") + " or the run is too short")
    if T_det_limit is not None and np.max(res["T_det"]) > T_det_limit:
        w.append(f"Detector exceeded its {T_det_limit:.0f} K limit (peak {np.max(res['T_det']):.1f} K)")
    on = res["P_s"] > 0
    if on.any():
        neg = np.mean(res["Qc_s"][on] < 0)
        if neg > 0.02:
            w.append(f"Stirling net cooling is negative for {100*neg:.0f}% of its running time "
                     "(regenerator loss exceeds gross cooling at this temperature lift)")
        warm = np.mean(res["T_tip"][on] > res["T_rad"][on] + 1e-9)
        if warm > 0.02:
            w.append("Cold tip warmer than the radiator while running: the ideal cycle degenerates (no refrigeration lift)")
        Th = res["T_rad"][on]; Tc = res["T_tip"][on]
        ok = (Th > Tc) & (res["P_s"][on] > 0)
        if ok.any():
            cop = res["Qc_s"][on][ok] / res["P_s"][on][ok]
            carnot = Tc[ok] / (Th[ok] - Tc[ok])
            if np.any(cop > carnot * (1 + 1e-9)):
                w.append("MODEL ERROR: COP exceeds the Carnot limit (second-law violation)")
    if np.any(~np.isfinite(res["T_det"])) or np.min(res["T_det"]) <= 0:
        w.append("Non-physical temperature (model invalid)")
    for msg in p.stirling.validate() + p.peltier.validate():
        w.append("Parameter error: " + msg)
    eb = energy_balance(p, res)["rel_error"]
    if eb > 1e-6:
        w.append(f"Energy-balance error {eb:.1e} exceeds 1e-6 (check solver tolerance)")
    return w
