"""
plots.py - Matplotlib figures (return Figure objects: usable by scripts and by
Streamlit via st.pyplot(fig)).  Reads model output only; never computes physics.
"""
import matplotlib
matplotlib.use("Agg")          # headless-safe; Streamlit/Jupyter work with Figure objects
import matplotlib.pyplot as plt
import numpy as np
from . import stirling as S
from . import piston as PK
from .balances import gas_histories, stored_energy


def history_figure(res, title="Hybrid cooler: time histories", T_set=None, T_limit=None, t_cursor_min=None): # defines a 2x2 grid (temps, power, heat flows, Peltier current)
    t = res["t"] / 60.0
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    a = ax[0, 0]
    a.plot(t, res["T_det"], label="detector"); a.plot(t, res["T_tip"], label="cold tip")
    a.plot(t, res["T_rad"], label="radiator")
    if isinstance(T_set, (int, float)):
        a.axhline(T_set, ls="--", c="k", lw=0.8, label="setpoint")
    if T_limit:
        a.axhline(T_limit, ls=":", c="r", lw=0.8, label="limit")
    a.set_ylabel("T [K]"); a.legend(fontsize=8); a.set_title("Temperatures")
    a = ax[0, 1]
    a.plot(t, res["P_s"], label="Stirling"); a.plot(t, res["P_p"], label="Peltier")
    a.plot(t, res["P_s"] + res["P_p"], "k", lw=0.8, label="total")
    a.set_ylabel("Electrical power [W]"); a.legend(fontsize=8); a.set_title("Power")
    a = ax[1, 0]
    a.plot(t, res["Qc_s"], label="Stirling cooling at tip")
    a.plot(t, res["Qc_p"], label="Peltier path heat flow (conduction + pumping)")
    a.plot(t, res["Qpar_det"] + res["Qi"], label="detector load")
    a.set_ylabel("Heat flow [W]"); a.set_xlabel("time [min]"); a.legend(fontsize=8)
    a.set_title("Steady-flow devices vs. load")
    a = ax[1, 1]
    a.plot(t, res["I"]); a.axhline(0, c="k", lw=0.5)
    a.set_ylabel("Peltier current [A]"); a.set_xlabel("time [min]"); a.set_title("Peltier trim")
    if t_cursor_min is not None:                       # moving cursor synchronised with the animation
        for a in ax.ravel():
            a.axvline(t_cursor_min, color="k", lw=1.0, alpha=0.6)
    fig.suptitle(title); fig.tight_layout()
    return fig


def cycle_figure(p, Tc, Th, phase=None):
    """P-V and T-S diagrams of the reverse Stirling cycle."""
    path = S.cycle_path(p, Tc, Th, 80)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(path["V"] * 1e6, path["P"] / 1e6, "b")
    ax[0].set(xlabel="V [cm$^3$]", ylabel="P [MPa]", title=f"P-V  (Tc={Tc:.0f} K, Th={Th:.0f} K)")
    ax[1].plot(path["S"] * 1e3, path["T"], "r")
    ax[1].set(xlabel="S - S$_1$ [mJ/K]", ylabel="T [K]", title="T-S")
    st = S.states(p, Tc, Th)
    for k, d in st.items():
        ax[0].annotate(str(k), (d["V"] * 1e6, d["P"] / 1e6), textcoords="offset points", xytext=(4, 4))
        ax[1].annotate(str(k), (d["S"] * 1e3, d["T"]), textcoords="offset points", xytext=(4, 4))
    if phase is not None:                              # animated operating point from the piston kinematics
        k = PK.kinematics(p, Tc, Th, phase)
        ax[0].plot(k["V"] * 1e6, k["P"] / 1e6, "ko", ms=9, zorder=5)
        ax[1].plot(k["S"] * 1e3, k["T"], "ko", ms=9, zorder=5)
    fig.tight_layout()
    return fig


def gas_state_figure(p, res, t_cursor_min=None):
    """Helium pressure range, helium mass, and stored energy in each transient control volume."""
    g, e = gas_histories(p, res), stored_energy(p, res)
    t = res["t"] / 60.0
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(t, g["P_max"] / 1e6, label="P max (state 4: Th, Vmin)")
    ax[0].plot(t, g["P_min"] / 1e6, label="P min (state 2: Tc, Vmax)")
    ax[0].set(xlabel="time [min]", ylabel="gas pressure [MPa]", title="Helium pressure range"); ax[0].legend(fontsize=8)
    m_mg = p.stirling.m * 1e6
    ax[1].plot(t, np.full_like(t, m_mg), label="closed-system mass")
    ax[1].plot(t, g["m_state4"] * 1e6, "--", label="from gas law, state 4")
    ax[1].plot(t, g["m_state2"] * 1e6, ":", label="from gas law, state 2")
    ax[1].set_ylim(m_mg * 0.9, m_mg * 1.1)
    ax[1].set(xlabel="time [min]", ylabel="helium mass [mg]",
              title=f"Helium mass (max deviation {g['m_rel_dev'].max():.1e})"); ax[1].legend(fontsize=8)
    for key, lab in (("detector", "detector"), ("cold_tip", "cold tip"), ("radiator", "radiator")):
        ax[2].plot(t, e[key] / 1e3, label=lab)
    ax[2].set(xlabel="time [min]", ylabel="stored energy change [kJ]", title="Transient control volumes"); ax[2].legend(fontsize=8)
    if t_cursor_min is not None:
        for a in ax:
            a.axvline(t_cursor_min, color="k", lw=1.0, alpha=0.6)
    fig.tight_layout()
    return fig


def compare_figure(results, labels, key="T_det", ylabel="Detector T [K]"):
    """Overlay one variable from several runs (comparison mode)."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for r, lab in zip(results, labels):
        ax.plot(r["t"] / 60, r[key], label=lab)
    ax.set(xlabel="time [min]", ylabel=ylabel); ax.legend()
    fig.tight_layout()
    return fig
