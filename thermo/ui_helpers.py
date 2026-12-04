"""
ui_helpers.py - Glue between widget values and the physics engine.

NO Streamlit imports here, so everything is unit-testable.  The UI (app.py)
collects plain numbers into a `settings` dict; this module turns them into
SystemParams/Scenario, runs the model, draws the animated system diagram and
builds comparison tables.  Figures only DISPLAY model output (they never
compute physics), so animation cannot trade accuracy for visual effect.
"""
from dataclasses import replace
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib import cm, colors

from .stirling import StirlingParams, cycle_energies
from . import piston as PK
from .peltier import PeltierParams
from .transient import SystemParams, Scenario, simulate, time_to_reach, _trapz
from .balances import summary, warnings_for, gas_histories

# ---------------------------------------------------------------- settings
DEFAULTS = dict(
    # Stirling
    u=0.4, r=2.0, eps_reg=0.97, eta_mech=0.5,
    stirling_stop=False, t_stop_min=60.0, t_restart_min=75.0,
    # Peltier
    pelt_mode="PI trim", T_set=120.0, I_fixed=0.0, Kp=0.2, Ki=0.002,
    pelt_off_when_stopped=False,
    # loads / environment
    Q_instr=0.5, burst=False, burst_start_min=60.0, burst_min=10.0, burst_W=2.0,
    Q_sun=25.0, eclipse_frac=0.37, rad_area=0.12,
    # thermal masses
    C_det=20.0, C_tip=40.0,
    # run
    duration_h=4.0, start="Warm start (300 K)",
)


def build_case(s):
    """settings dict -> (SystemParams, Scenario, t_end [s], breakpoints)."""
    s = {**DEFAULTS, **s}
    p = SystemParams(stirling=StirlingParams(r=s["r"], eps_reg=s["eps_reg"], eta_mech=s["eta_mech"]),
                     C_det=s["C_det"], C_tip=s["C_tip"], rad_area=s["rad_area"],
                     Q_sun=s["Q_sun"], eclipse_frac=s["eclipse_frac"])
    bps = []
    on = True
    pel_on = True
    if s["stirling_stop"]:
        a, b = s["t_stop_min"] * 60.0, s["t_restart_min"] * 60.0
        on = lambda t, a=a, b=b: not (a <= t < b)
        bps += [a, b]
        if s["pelt_off_when_stopped"]:
            pel_on = lambda t, a=a, b=b: not (a <= t < b)
    Qi = s["Q_instr"]
    if s["burst"]:
        t0 = s["burst_start_min"] * 60.0
        t1 = t0 + s["burst_min"] * 60.0
        Qi = lambda t, t0=t0, t1=t1, q0=s["Q_instr"], qb=s["burst_W"]: qb if t0 <= t < t1 else q0
        bps += [t0, t1]
    mode = {"PI trim": "pi", "Fixed current": "fixed", "Off": "fixed"}[s["pelt_mode"]]
    I_cmd = s["I_fixed"] if s["pelt_mode"] == "Fixed current" else 0.0
    T0 = (300.0, 300.0, 300.0) if s["start"].startswith("Warm") else (s["T_set"] + 3.0, s["T_set"] - 5.0, 250.0)
    sc = Scenario(u=s["u"], stirling_on=on, mode=mode, I_cmd=I_cmd, T_set=s["T_set"], Kp=s["Kp"],
                  Ki=s["Ki"], Q_instr=Qi, pelt_on=pel_on, T0=T0)
    return p, sc, s["duration_h"] * 3600.0, tuple(sorted(set(bps)))


def run_case(settings, n_out=500):
    """Simulate one case.  Returns picklable data only (no lambdas) so it can be cached."""
    s = {**DEFAULTS, **settings}
    p, sc, t_end, bps = build_case(s)
    res = simulate(p, sc, t_end, n_out=n_out, breakpoints=bps)
    t_set = s["T_set"] if s["pelt_mode"] == "PI trim" else None
    return dict(settings=s, result=res, summary=summary(p, res), warnings=warnings_for(p, res, T_set=t_set))


def metrics_row(case):
    """Flat dict of headline metrics for a case (used by tables and comparison mode)."""
    r, s = case["result"], case["summary"]
    p = build_case(case["settings"])[0]
    sp = p.stirling
    g = gas_histories(p, r)
    t = r["t"]
    on = r["P_s"] > 0
    W_gas = np.where(on, (r["P_s"] - sp.P_overhead) * sp.eta_mech, 0.0)     # gas work input rate [W]
    E_s = _trapz(r["P_s"], t)
    t125 = None if r["T_det"][0] <= 125.0 else time_to_reach(t, r["T_det"], 125.0)   # n/a if already below
    return {
        "Final detector T [K]": r["T_det"][-1], "Final cold-tip T [K]": r["T_tip"][-1],
        "Final radiator T [K]": r["T_rad"][-1], "Min detector T [K]": s["T_det_min"],
        "Time to 125 K [min]": np.nan if t125 is None else t125 / 60.0,
        "Helium mass [mg]": sp.m * 1e6,
        "Peak gas pressure [MPa]": float(g["P_max"].max() / 1e6),
        "Min gas pressure [MPa]": float(g["P_min"].min() / 1e6),
        "Gas volume swing [cm3]": (sp.V_max - sp.V_max / sp.r) * 1e6,
        "Mean gas work input [W]": float(_trapz(W_gas, t) / (t[-1] - t[0])),
        "Cooling delivered at tip [kJ]": float(_trapz(r["Qc_s"], t) / 1e3),
        "Heat rejected to radiator [kJ]": float(_trapz(r["Qrej_s"], t) / 1e3),
        "Mean electrical power [W]": s["P_mean_W"], "Peak electrical power [W]": s["P_peak_W"],
        "Electrical energy [kJ]": s["E_electric_kJ"], "Stirling energy [kJ]": s["E_stirling_kJ"],
        "Peltier energy [kJ]": s["E_peltier_kJ"],
        "Stirling COP (cooling / electrical)": float(_trapz(r["Qc_s"], t) / E_s) if E_s > 0 else 0.0,
        "Detector-stage COP": s["overall_COP"],
        "Energy-balance error": s["energy_balance_rel_error"],
    }


def compare_table(a, b, name_a="Case A", name_b="Case B"):
    ra, rb = metrics_row(a), metrics_row(b)
    df = pd.DataFrame({name_a: ra, name_b: rb})
    df["B - A"] = df[name_b] - df[name_a]
    return df


# ---------------------------------------------------------------- diagram
_CMAP = matplotlib.colormaps["coolwarm"]
_TRANSIENT, _STEADY = "-", "--"      # border style: transient control volume vs steady-flow device


def _node(ax, x, y, w, h, label, T, norm, fs=9, ls=_TRANSIENT, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                fc=_CMAP(norm(T)), ec="k", lw=2.0, ls=ls, zorder=2))
    ax.text(x + w / 2, y + h / 2 + 0.17, label, ha="center", va="center", fontsize=fs, weight="bold", zorder=3)
    ax.text(x + w / 2, y + h / 2 - 0.22, f"{T:.1f} K", ha="center", va="center", fontsize=fs, zorder=3)
    if sub:
        ax.text(x + w / 2, y - 0.12, sub, ha="center", va="top", fontsize=7, color="#333")


def _arrow(ax, p0, p1, Q, qref, label, color="k", off=(0, 0.12)):
    """Heat-flow arrow from p0 to p1 (drawn reversed if Q < 0); width scales with |Q|."""
    if abs(Q) < 1e-3:
        return
    a, b = (p0, p1) if Q >= 0 else (p1, p0)
    lw = 0.8 + 7.0 * min(abs(Q) / max(qref, 1e-9), 1.0)
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10 + 2 * lw, lw=lw,
                                 color=color, zorder=1, shrinkA=0, shrinkB=0))
    txt = f"{label} {abs(Q):.2f} W" if label else f"{abs(Q):.2f} W"
    ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], txt,
            ha="center", va="bottom", fontsize=7.5, color=color)


def draw_system(ax, p, res, k, phase=0.0, T_lo=None, T_hi=None):
    """Draw the integrated system at sample k into `ax`.  Colour = temperature, arrow width =
    heat/power flow, dashed border = steady-flow device, solid border = transient control volume.
    Piston/displacer positions and the gas state come from thermo.piston (tied to the cycle P-V path).
    Returns the colour normalisation."""
    T_lo = T_lo if T_lo is not None else min(res["T_det"].min(), res["T_tip"].min(), 100.0) - 5
    T_hi = T_hi if T_hi is not None else max(res["T_rad"].max(), 300.0)
    norm = colors.Normalize(T_lo, T_hi)
    g = lambda key: float(res[key][k])
    ax.set_xlim(0, 12.5); ax.set_ylim(-0.9, 4.4); ax.axis("off")
    qref = max(max(abs(g(q)) for q in ("Qc_s", "Qrej_s", "Qc_p", "Qenv", "Qspace", "Qi", "Qpar_tip", "Qpar_det")), 1.0)

    _node(ax, 0.3, 1.4, 2.0, 1.2, "Radiator", g("T_rad"), norm, sub="transient mass + steady emission")
    _node(ax, 6.7, 1.4, 1.5, 1.2, "Cold tip", g("T_tip"), norm, sub="transient")
    _node(ax, 10.4, 1.4, 1.8, 1.2, "Detector", g("T_det"), norm, sub="transient")
    ax.add_patch(FancyBboxPatch((8.75, 1.65), 1.0, 0.7, boxstyle="round,pad=0.02", fc="#f4e3b2",
                                ec="k", lw=2.0, ls=_STEADY))
    ax.text(9.25, 2.0, f"Peltier\nI = {g('I'):+.2f} A", ha="center", va="center", fontsize=8)
    ax.text(9.25, 1.5, "steady-flow", ha="center", va="top", fontsize=7, color="#333")

    # Stirling cooler: steady-flow (cycle-averaged); piston/displacer from the kinematic model
    on = g("P_s") > 0
    ax.add_patch(Rectangle((3.1, 1.3), 3.0, 1.4, fc="#eef3f8" if on else "#dddddd", ec="k", lw=2.0, ls=_STEADY, zorder=2))
    ax.text(4.6, 2.95, "Stirling cryocooler (He, steady-flow)" + ("" if on else "  - OFF"), ha="center", fontsize=9, weight="bold")
    if on:
        kin = PK.kinematics(p.stirling, g("T_tip"), g("T_rad"), phase)
        ax.add_patch(Rectangle((3.1 + 0.15 + 0.55 * kin["x_piston"], 1.3), 0.12, 1.4, fc="#444", zorder=3))      # piston
        ax.add_patch(Rectangle((3.9 + 1.1 * kin["x_displacer"], 1.45), 0.75, 1.1, fc="#8aa8c8", ec="k", zorder=3))  # displacer
        ax.text(4.6, 1.05, f"P_el = {g('P_s'):.2f} W   |   gas: {kin['P']/1e6:.2f} MPa, {kin['V']*1e6:.3f} cm$^3$, "
                           f"{kin['T']:.0f} K (leg {kin['leg']})", ha="center", fontsize=7.5)
    else:
        ax.text(4.6, 1.05, "P_el = 0.00 W", ha="center", fontsize=8)

    # Regenerator: a fixed hatched matrix at the cold end of the Stirling box (just beyond the displacer's
    # travel).  Colour = mean of cold-tip and radiator temperature.  Its effect in the model is the
    # eps_reg loss term L = (1 - eps_reg) m c_v (T_h - T_c) per cycle, converted to watts below.
    sp = p.stirling
    Tm = 0.5 * (g("T_tip") + g("T_rad"))
    ax.add_patch(Rectangle((5.8, 1.3), 0.3, 1.4, fc=_CMAP(norm(Tm)) if on else "#cccccc",
                           ec="k", lw=1.2, hatch="////", zorder=4))
    ax.text(5.95, 2.78, "regenerator", ha="center", va="bottom", fontsize=7, color="#333")
    e = cycle_energies(sp, g("T_tip"), g("T_rad"))
    L_W = 0.0
    if on and float(e["W_gas"]) > 0:
        f_run = max(g("P_s") - sp.P_overhead, 0.0) * sp.eta_mech / float(e["W_gas"])   # cycles per second
        L_W = float(e["L_reg"]) * f_run
    ax.text(3.3, 0.8, f"regenerator: effectiveness = {sp.eps_reg:.3f}, internal loss L = {L_W:.2f} W "
                      "(subtracted from the cooling at the tip)", ha="left", fontsize=7.5, color="#333")

    _arrow(ax, (3.1, 2.1), (2.3, 2.1), g("Qrej_s"), qref, "rej", "#b22222", (0, 0.1))
    _arrow(ax, (6.7, 1.75), (6.1, 1.75), g("Qc_s"), qref, "", "#1f5fa8", (0, -0.4))
    _arrow(ax, (10.4, 2.0), (9.75, 2.0), g("Qc_p"), qref, "", "#1f5fa8", (0, 0.1))
    _arrow(ax, (8.75, 2.0), (8.2, 2.0), g("Qh_p"), qref, "", "#b22222", (0, 0.1))
    _arrow(ax, (1.3, 3.6), (1.3, 2.65), g("Qenv"), qref, "sun", "#e08a00", (0.55, -0.15))
    _arrow(ax, (1.8, 1.35), (1.8, 0.35), g("Qspace"), qref, "to space", "#555555", (0.7, 0.0))
    _arrow(ax, (7.45, 3.6), (7.45, 2.65), g("Qpar_tip"), qref, "parasitic", "#7a4", (0.0, -0.05))
    _arrow(ax, (11.3, 3.6), (11.3, 2.65), g("Qpar_det"), qref, "parasitic", "#7a4", (0.0, -0.05))
    _arrow(ax, (11.3, 0.3), (11.3, 1.35), g("Qi"), qref, "instrument", "#e08a00", (0.0, 0.0))
    ax.text(0.2, -0.75, "Dashed border = steady-flow device;  solid border = transient control volume.  Arrow width ~ flow.  "
                        "Short arrows: tip->Stirling = cooling at tip; Peltier->tip = Q_h; detector->Peltier = Q_c "
                        "(reversed = heat into detector).", fontsize=7, color="#444")
    ax.set_title(f"t = {res['t'][k]/60:.1f} min", fontsize=10)
    return norm


def system_diagram(p, res, k, phase=0.0, T_lo=None, T_hi=None):
    """Stand-alone system diagram figure (see draw_system)."""
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    norm = draw_system(ax, p, res, k, phase, T_lo, T_hi)
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=_CMAP), ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("temperature [K]")
    fig.tight_layout()
    return fig


def live_figure(p, res, k, phase=0.0, T_lo=None, T_hi=None):
    """Animation frame: system diagram on top, three history strips below with a moving cursor
    and current-value markers (so plots update in step with the animation)."""
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(12.5, 8.2))
    gs = GridSpec(2, 3, height_ratios=[1.55, 1.0], figure=fig)
    axd = fig.add_subplot(gs[0, :])
    norm = draw_system(axd, p, res, k, phase, T_lo, T_hi)
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=_CMAP), ax=axd, fraction=0.02, pad=0.01)
    cb.set_label("temperature [K]")
    t = res["t"] / 60.0
    tc = t[k]
    a1, a2, a3 = (fig.add_subplot(gs[1, i]) for i in range(3))
    for key, lab in (("T_det", "detector"), ("T_tip", "cold tip"), ("T_rad", "radiator")):
        a1.plot(t, res[key], label=lab); a1.plot(tc, res[key][k], "ko", ms=5)
    a1.set(xlabel="time [min]", ylabel="T [K]", title="Temperatures"); a1.legend(fontsize=7)
    Ptot = res["P_s"] + res["P_p"]
    a2.plot(t, res["P_s"], label="Stirling"); a2.plot(t, res["P_p"], label="Peltier")
    a2.plot(t, Ptot, "k", lw=0.8, label="total"); a2.plot(tc, Ptot[k], "ko", ms=5)
    a2.set(xlabel="time [min]", ylabel="electrical power [W]", title="Power"); a2.legend(fontsize=7)
    a3.plot(t, res["Qc_s"], label="Stirling cooling at tip")
    a3.plot(t, res["Qpar_det"] + res["Qi"], label="detector load"); a3.plot(tc, res["Qc_s"][k], "ko", ms=5)
    a3.set(xlabel="time [min]", ylabel="heat flow [W]", title="Steady-flow cooling vs load"); a3.legend(fontsize=7)
    for a in (a1, a2, a3):
        a.axvline(tc, color="k", lw=1.0, alpha=0.6)
    fig.tight_layout()
    return fig


def frame_indices(n, max_frames=40):
    """Evenly spaced sample indices for playback."""
    if n <= max_frames:
        return list(range(n))
    return [int(round(i)) for i in np.linspace(0, n - 1, max_frames)]


# ---------------------------------------------------------------- reports
def criteria_df(report):
    rows = []
    for c in report["criteria"]:
        rows.append({"Criterion": c["name"],
                     "Result": "n/a (never reached)" if c["value"] is None else f"{c['value']:.2f} {c['unit']}",
                     "Limit": f"{c['limit']} {c['unit']}", "Status": "PASS" if c["ok"] else "FAIL"})
    return pd.DataFrame(rows)


def preset_stirling_only_vs_hybrid(base=None):
    """Two cases at the same 120 K setpoint: Stirling alone (drive found by the steady-state solver)
    vs. hybrid with PI Peltier trim at a higher drive.  Returns (case_only, case_hybrid)."""
    from .investigations import drive_to_hold
    base = {**DEFAULTS, **(base or {}), "start": "Cold, settled", "duration_h": 5.0, "burst": True,
            "burst_start_min": 150.0, "burst_min": 10.0, "burst_W": 2.0}
    p, _, _, _ = build_case(base)
    u_only = drive_to_hold(p, base["T_set"])
    a = run_case({**base, "u": round(u_only, 3), "pelt_mode": "Off"})
    b = run_case({**base, "u": 0.5, "pelt_mode": "PI trim"})
    return a, b
