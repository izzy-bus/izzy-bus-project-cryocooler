"""
investigations.py - The five parameter-variation studies for the report.

Run:   python -m thermo.investigations [output_dir]
Each study returns {"title", "fig", "table" (pandas DataFrame), "notes", "max_cons_err"}
and run_all() saves PNG + CSV files and a results.md summary.

Every simulation records its first-law (energy-balance) residual, so the
report can quote the worst-case conservation error over ALL investigation runs.
"""
import os, sys, warnings
from dataclasses import replace
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, brentq

from . import stirling as S
from .transient import (SystemParams, Scenario, simulate, energy_balance, time_to_reach,
                        _rhs, _compile, _trapz)
from .balances import summary

_CONS = []          # list of worst-case energy-balance errors collected over all runs


def _run(p, sc, t_end, **kw):
    res = simulate(p, sc, t_end, **kw)
    _CONS.append(energy_balance(p, res)["rel_error"]) # records the error
    return res


def steady_state(p, sc, guess=(125.0, 120.0, 250.0)):
    """Algebraic steady state (dT/dt = 0) of the three nodes for a constant,
    non-PI scenario with constant environment.  Solved in ln T (iterates stay
    physical); several starting guesses, then a long ODE run as a fallback."""
    sch = _compile(sc)
    f = lambda x: _rhs(0.0, np.array([*np.exp(x), 0, 0, 0, 0, 0]), p, sc, sch)[:3]

    def polish(g):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)    # 'slow progress' near machine precision
            x = fsolve(f, np.log(g), xtol=1e-10)
        return x, np.max(np.abs(f(x)))                          # residual in watts

    for g in (guess, (125, 120, 180), (125, 120, 300), (125, 120, 150), (300, 300, 300)):
        x, resid = polish(g)
        if resid < 1e-6:
            return np.exp(x)
    r = simulate(p, replace(sc, T0=(300.0, 300.0, 300.0)), 2.0e6, n_out=20)   # relax, then polish
    x, resid = polish((r["T_det"][-1], r["T_tip"][-1], r["T_rad"][-1]))
    if resid > 1e-6:
        raise RuntimeError(f"steady-state solve did not converge (residual {resid:.2e} W)")
    return np.exp(x)


def drive_to_hold(p, T_target=120.0):
    """Stirling-only: drive fraction u so the detector holds T_target at
    steady state (orbit-averaged environment, Peltier off)."""
    pc = replace(p, eclipse_frac=0.0, Q_sun=p.Q_sun * (1 - p.eclipse_frac))
    def g(u):
        sc = Scenario(u=u, mode="fixed", I_cmd=0.0)
        return steady_state(pc, sc)[0] - T_target
    return brentq(g, 0.12, 1.0, xtol=1e-9)


# =============================================================== Investigation 1: Cooldown time vs. Stirling drive and Peltier current 
def inv1_cooldown(): # 8 drives against 4 Peltier settings 3 hours each, with time and energy to 125 K
    p = SystemParams()
    us = np.round(np.linspace(0.3, 1.0, 8), 3)
    cases = [("Peltier off", 0.0), ("Peltier +1 A", 1.0), ("Peltier +2 A", 2.0), ("Peltier +4 A (max)", 4.0)]
    rows = []
    for label, I in cases:
        for u in us:
            r = _run(p, Scenario(u=u, mode="fixed", I_cmd=I), 3 * 3600.0, n_out=500)
            tr = time_to_reach(r["t"], r["T_det"], 125.0)
            rows.append(dict(case=label, I_A=I, u=u,
                             t_to_125K_min=np.nan if tr is None else tr / 60,
                             E_to_125K_kJ=np.nan if tr is None else summary(p, r, 0, tr)["E_electric_kJ"],
                             T_det_end_K=r["T_det"][-1]))
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, _ in cases: # graphing/plotting
        d = df[df.case == label]
        ax[0].plot(d.u, d.t_to_125K_min, "o-", label=label)
        ax[1].plot(d.u, d.E_to_125K_kJ, "o-", label=label)
    ax[0].axhline(60, ls=":", c="k"); ax[0].set(xlabel="Stirling drive u", ylabel="time to 125 K [min]",
                                                title="Cooldown time")
    ax[1].set(xlabel="Stirling drive u", ylabel="electrical energy to 125 K [kJ]", title="Cooldown energy")
    ax[0].legend(fontsize=8); fig.tight_layout()
    off = df[df.case == "Peltier off"].set_index("u")
    on1 = df[df.case == "Peltier +1 A"].set_index("u")
    hi = df[df.I_A >= 2.0]
    n_never = int(hi.t_to_125K_min.isna().sum())
    slow = float((on1.t_to_125K_min / off.t_to_125K_min).dropna().min())
    notes = (f"Holding a fixed Peltier current during cooldown never shortens it: even +1 A is at best {100*(slow-1):.0f}% slower "
             f"than Peltier off, and in {n_never} of {len(hi)} runs at +2 A / +4 A the detector never reaches 125 K within 3 h. "
             "At warm temperatures the Peltier's Joule heat (I^2 R) and poor COP load the cold tip more than the heat "
             "it lifts from the detector. A faster Stirling drive both shortens the cooldown and lowers total energy "
             f"({off.E_to_125K_kJ.iloc[0]:.0f} kJ at u = {off.index[0]:.1f} vs {off.E_to_125K_kJ.iloc[-1]:.0f} kJ at u = {off.index[-1]:.1f}), "
             "because parasitic loads act for less time; the price is peak electrical power.")
    return dict(title="Investigation 1: cooldown time vs Stirling drive and Peltier current",
                fig=fig, table=df, notes=notes)


# =============================================================== Investigation 2: Stirling COP vs. cold tip temperature (T_c) and regenerator effectiveness (epsilon), if you remove every non-thermodynamic loss 
def inv2_cop():
    base = S.StirlingParams(P_overhead=0.0, eta_mech=1.0)     # isolate the thermodynamic cycle
    Th = 280.0
    Tcs = np.linspace(40, 200, 33)
    eps_list = [0.90, 0.95, 0.97, 0.99, 1.0]
    rows = []
    for eps in eps_list:
        q = replace(base, eps_reg=eps)
        for Tc in Tcs:
            o = S.cooler_performance(q, Tc, Th, 1.0) # records net cooling (W), COP, Carnot COP, and COP as fraction of Carnot
            rows.append(dict(eps_reg=eps, Tc_K=Tc, Q_cold_W=o["Q_cold"], COP=o["COP"],
                             COP_carnot=float(o["COP_carnot"]), frac_carnot=o["frac_carnot"]))
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for eps in eps_list: # plotting graphical data
        d = df[df.eps_reg == eps]
        ax[0].plot(d.Tc_K, d.COP, label=f"eps={eps}")
        ax[1].plot(d.Tc_K, 100 * d.frac_carnot, label=f"eps={eps}")
        ax[2].plot(d.Tc_K, d.Q_cold_W, label=f"eps={eps}")
    ax[0].plot(Tcs, Tcs / (Th - Tcs), "k--", label="Carnot")
    ax[0].set(xlabel="cold-tip T [K]", ylabel="COP", title=f"COP (Th = {Th:.0f} K)", yscale="log")
    ax[1].set(xlabel="cold-tip T [K]", ylabel="% of Carnot", title="Second-law efficiency")
    ax[2].set(xlabel="cold-tip T [K]", ylabel="net cooling [W]", title="Net cooling capacity")
    ax[2].axhline(0, c="k", lw=0.6); ax[0].legend(fontsize=8); fig.tight_layout()
    z = df[(df.eps_reg == 0.9)].sort_values("Tc_K")
    cut = z[z.Q_cold_W > 0].Tc_K.min()
    notes = (f"With eps = 1 the cycle equals Carnot exactly. Regenerator ineffectiveness steals cooling in proportion "
             f"to (Th - Tc), so the penalty grows at low temperature; with eps = 0.90 the cooler gives no net "
             f"cooling below about {cut:.0f} K. (Mechanical efficiency and electronics overhead excluded here.)")
    return dict(title="Investigation 2: Stirling COP vs cold-tip temperature and regenerator effectiveness",
                fig=fig, table=df, notes=notes)


# =============================================================== Investigation 3: Hybrid vs. Stirling-only power at a fixed load and temperature
def inv3_hybrid():
    p = SystemParams()
    u_only = drive_to_hold(p, 120.0)
    t_burst, d_burst, Qb = 0.0, 600.0, 2.0
    orbit = p.orbit_period
    results = {}
    cfgs = [("Stirling only (Peltier off)", Scenario(u=u_only, mode="fixed", I_cmd=0.0)),
            ("Hybrid, same u (PI trim)", Scenario(u=u_only, T_set=120.0)),
            ("Hybrid, u = 0.40 (PI trim)", Scenario(u=0.40, T_set=120.0)),
            ("Hybrid, u = 0.60 (PI trim)", Scenario(u=0.60, T_set=120.0))]
    rows = []
    for label, sc in cfgs:
        ss = steady_state(replace(p, eclipse_frac=0.0, Q_sun=p.Q_sun * (1 - p.eclipse_frac)),
                          replace(sc, mode="fixed", I_cmd=0.0) if sc.mode == "pi" else sc)
        sc = replace(sc, T0=tuple(ss))
        t_warm = 3 * orbit
        r = _run(p, sc, t_warm + orbit, n_out=800)                    # orbit disturbance only
        m = r["t"] >= t_warm
        s = summary(p, r, t_warm, None)
        # observation burst after settling
        t0 = 2 * orbit
        Qi = lambda t, t0=t0: 0.5 + (Qb - 0.5) * (t0 <= t < t0 + d_burst)
        rb = _run(p, replace(sc, Q_instr=Qi), t0 + d_burst + 1800.0, n_out=800, breakpoints=(t0, t0 + d_burst))
        mb = rb["t"] >= t0
        rows.append(dict(configuration=label, u=round(sc.u, 3), P_mean_W=s["P_mean_W"],
                         T_det_orbit_pk_pk_K=float(r["T_det"][m].max() - r["T_det"][m].min()),
                         T_det_mean_K=float(r["T_det"][m].mean()),
                         burst_peak_K=float(rb["T_det"][mb].max()), COP_detector_stage=s["overall_COP"]))
        results[label] = (r, rb)
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for label, (r, rb) in results.items():
        m = r["t"] >= 3 * orbit
        ax[0].plot((r["t"][m] - 3 * orbit) / 60, r["T_det"][m], label=label)
        mb = rb["t"] >= 2 * orbit
        ax[1].plot((rb["t"][mb] - 2 * orbit) / 60, rb["T_det"][mb], label=label)
    ax[0].set(xlabel="time over one orbit [min]", ylabel="detector T [K]", title="Sun/eclipse disturbance")
    ax[1].set(xlabel="time from burst start [min]", ylabel="detector T [K]", title=f"{Qb:.0f} W burst for {d_burst/60:.0f} min")
    ax[0].legend(fontsize=7); fig.tight_layout()
    r0, r1, r2, r3 = (df.iloc[i] for i in range(4))
    notes = (f"Holding 120 K with the Stirling alone needs u = {u_only:.3f} ({r0.P_mean_W:.1f} W). The orbit swing is small "
             f"({r0.T_det_orbit_pk_pk_K:.2f} K peak-to-peak) and the Peltier trim at the same drive cuts it to "
             f"{r1.T_det_orbit_pk_pk_K:.2f} K, but it does nothing for the {Qb:.0f} W burst (peak {r0.burst_peak_K:.1f} K vs "
             f"{r1.burst_peak_K:.1f} K): at this drive the tip is already at its limit. Raising the Stirling drive is what buys "
             f"burst margin (peak {r2.burst_peak_K:.1f} K at u = 0.4, {r3.burst_peak_K:.1f} K at u = 0.6) and tightens the orbit "
             f"swing to {r2.T_det_orbit_pk_pk_K:.3f} K, at {r2.P_mean_W:.1f} W and {r3.P_mean_W:.1f} W. "
             "The Peltier is a precision-regulation device; the Stirling's capacity sets efficiency and disturbance headroom.")
    return dict(title="Investigation 3: hybrid vs Stirling-only at fixed temperature", fig=fig, table=df, notes=notes)


# =============================================================== Investigation 4: Radiator temperature (sun/eclipse) vs. required power
def inv4_environment():
    p = SystemParams()
    Qs = np.array([0, 5, 10, 15, 20, 25, 30, 40, 50, 60.0])
    rows = []
    for area in (0.08, 0.12, 0.20):
        for Qsun in Qs:
            pc = replace(p, rad_area=area, eclipse_frac=0.0, Q_sun=Qsun)
            u = drive_to_hold(pc, 120.0)
            sc = Scenario(u=u, mode="fixed", I_cmd=0.0)
            Tdet, Ttip, Trad = steady_state(pc, sc)
            perf = S.cooler_performance(pc.stirling, Ttip, Trad, u)
            rows.append(dict(radiator_area_m2=area, Q_env_W=Qsun, u_required=u, T_rad_K=Trad,
                             T_tip_K=Ttip, P_elec_W=perf["P_elec"], Q_cold_W=perf["Q_cold"],
                             COP=perf["COP"], frac_carnot=perf["frac_carnot"]))
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for area in (0.08, 0.12, 0.20):
        d = df[df.radiator_area_m2 == area]
        ax[0].plot(d.Q_env_W, d.T_rad_K, "o-", label=f"A = {area} m$^2$")
        ax[1].plot(d.Q_env_W, d.P_elec_W, "o-", label=f"A = {area} m$^2$")
        ax[2].plot(d.Q_env_W, d.COP, "o-", label=f"A = {area} m$^2$")
    ax[0].set(xlabel="environmental load on radiator [W]  (0 = eclipse)", ylabel="radiator T [K]", title="Rejection temperature")
    ax[1].set(xlabel="environmental load on radiator [W]", ylabel="electrical power to hold 120 K [W]", title="Required power")
    ax[2].set(xlabel="environmental load on radiator [W]", ylabel="COP", title="Cooler COP")
    ax[0].legend(fontsize=8); fig.tight_layout()
    d = df[df.radiator_area_m2 == 0.12]
    pe, ps = d[d.Q_env_W == 0].P_elec_W.iloc[0], d[d.Q_env_W == 60].P_elec_W.iloc[0]
    notes = (f"Holding 120 K needs {pe:.1f} W in eclipse and {ps:.1f} W with a 60 W environmental load "
             f"(A = 0.12 m^2): a hotter radiator raises the temperature lift Th - Tc, increasing work per unit cooling. "
             "A larger radiator lowers Th and the power penalty.")
    return dict(title="Investigation 4: radiator environment (sun/eclipse) vs required power", fig=fig, table=df, notes=notes)


# =============================================================== Investigation 5: Controller gains vs. stability and quiet-window duration
def inv5_controller():
    p = SystemParams()
    Kps = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
    Kis = [0.0005, 0.002, 0.008]
    orbit0, d_burst = 3600.0, 600.0
    rows = []
    for Kp in Kps:
        for Ki in Kis:
            Qi = lambda t: 0.5 + 1.5 * (orbit0 <= t < orbit0 + d_burst)
            sc = Scenario(u=0.5, T_set=120.0, Kp=Kp, Ki=Ki, Q_instr=Qi, T0=(120.0, 112.0, 250.0))
            r = _run(p, sc, orbit0 + 3600.0, n_out=1500, breakpoints=(orbit0, orbit0 + d_burst))
            m = r["t"] >= orbit0
            dev = r["T_det"][m] - 120.0
            tt = r["t"][m]
            after = tt > orbit0 + d_burst
            bad = np.where(np.abs(dev[after]) > 0.2)[0]
            t_settle = (tt[after][bad[-1]] - (orbit0 + d_burst)) / 60 if bad.size else 0.0
            rows.append(dict(Kp_A_per_K=Kp, Ki_A_per_Ks=Ki, peak_dev_K=float(dev.max()),
                             undershoot_K=float(-dev.min()), settle_0p2K_min=t_settle,
                             rms_dev_K=float(np.sqrt(_trapz(dev**2, tt) / (tt[-1] - tt[0]))),
                             I_saturated_pct=100 * float(np.mean(np.abs(r["I"][m]) >= p.peltier.I_max - 1e-9))))
    dfc = pd.DataFrame(rows)

    # quiet-window duration vs pre-chill temperature, Peltier on/off
    t_off = 1800.0
    qrows = []
    for pel in (True, False):
        for Tpre in (80, 85, 90, 95, 100, 105, 110, 115, 120):
            sc = Scenario(u=1.0, T_set=float(Tpre), stirling_on=lambda t: t < t_off,
                          pelt_on=lambda t, pel=pel: (t < t_off) or pel, T0=(Tpre, Tpre - 6.0, 250.0))
            r = _run(p, sc, t_off + 1200.0, n_out=900, breakpoints=(t_off,))
            idx = np.where((r["t"] >= t_off) & (r["T_det"] > 125.0))[0]
            hold = r["t"][idx[0]] - t_off if idx.size else 1200.0
            qrows.append(dict(peltier_active_in_window=pel, T_pre_K=Tpre, quiet_time_s=hold))
    dfq = pd.DataFrame(qrows)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    piv = dfc.pivot(index="Kp_A_per_K", columns="Ki_A_per_Ks", values="peak_dev_K")
    for Ki in Kis:
        ax[0].plot(piv.index, piv[Ki], "o-", label=f"Ki = {Ki}")
    ax[0].set(xscale="log", xlabel="Kp [A/K]", ylabel="peak deviation in burst [K]", title="Burst rejection")
    ax[0].legend(fontsize=8)
    piv2 = dfc.pivot(index="Kp_A_per_K", columns="Ki_A_per_Ks", values="settle_0p2K_min")
    for Ki in Kis:
        ax[1].plot(piv2.index, piv2[Ki], "o-", label=f"Ki = {Ki}")
    ax[1].set(xscale="log", xlabel="Kp [A/K]", ylabel="settling to 0.2 K after burst [min]", title="Recovery time")
    for pel, lab in ((True, "Peltier active"), (False, "Peltier off")):
        d = dfq[dfq.peltier_active_in_window == pel]
        ax[2].plot(d.T_pre_K, d.quiet_time_s, "o-", label=lab)
    ax[2].axhline(240, ls=":", c="k"); ax[2].set(xlabel="pre-chill setpoint [K]", ylabel="quiet time below 125 K [s]",
                                                 title="Vibration-free window (Stirling off)")
    ax[2].legend(fontsize=8); fig.tight_layout()
    best = dfc.sort_values("peak_dev_K").iloc[0]
    worst = dfc.sort_values("peak_dev_K").iloc[-1]
    hiKi, loKi = dfc[dfc.Ki_A_per_Ks == max(Kis)], dfc[dfc.Ki_A_per_Ks == 0.002]
    qp = dfq[dfq.peltier_active_in_window].set_index("T_pre_K").quiet_time_s
    qo = dfq[~dfq.peltier_active_in_window].set_index("T_pre_K").quiet_time_s
    gain = (qo - qp)
    slope = (qp[80] - qp[120]) / 40.0
    notes = (f"Peak burst deviation falls with both gains, from {worst.peak_dev_K:.2f} K (Kp = {worst.Kp_A_per_K}, "
             f"Ki = {worst.Ki_A_per_Ks}) to {best.peak_dev_K:.2f} K (Kp = {best.Kp_A_per_K}, Ki = {best.Ki_A_per_Ks}); "
             f"the Peltier current never saturated in the tested range (max {dfc.I_saturated_pct.max():.0f}% of time). "
             f"Recovery time is set mainly by Ki: about {hiKi.settle_0p2K_min.median():.0f} min at Ki = {max(Kis)} versus "
             f"{loKi.settle_0p2K_min.median():.0f} min at Ki = 0.002 (runs that had not settled are capped at the window length). "
             f"In the vibration-free window the quiet time rises about {slope:.1f} s per kelvin of pre-chill. Switching the Peltier "
             f"off during the window lengthens it by {gain.min():.0f} to {gain.max():.0f} s because its Joule heat warms the tip.")
    table = pd.concat([dfc.assign(study="controller"), dfq.assign(study="quiet_window")], ignore_index=True)
    return dict(title="Investigation 5: controller gains and vibration-free window", fig=fig, table=table, notes=notes)


# =============================================================== driver
def run_all(out="investigation_results"):
    os.makedirs(out, exist_ok=True)
    studies = [inv1_cooldown, inv2_cop, inv3_hybrid, inv4_environment, inv5_controller]
    lines = ["# Investigation results\n"]
    for i, fn in enumerate(studies, 1):
        before = len(_CONS)
        res = fn()
        res["max_cons_err"] = max(_CONS[before:], default=0.0)
        res["fig"].savefig(os.path.join(out, f"investigation_{i}.png"), dpi=140)
        plt.close(res["fig"])
        res["table"].to_csv(os.path.join(out, f"investigation_{i}.csv"), index=False)
        lines += [f"## {res['title']}\n", res["notes"] + "\n",
                  f"Worst energy-balance error over this study's runs: {res['max_cons_err']:.1e}\n",
                  f"![fig](investigation_{i}.png)\n"]
        print(f"[{i}/5] {res['title']}  (max conservation error {res['max_cons_err']:.1e})")
        print("   ", res["notes"])
    lines.append(f"\n**Worst-case energy-balance error over all investigation runs: {max(_CONS):.1e}** "
                 f"({len(_CONS)} simulations)\n")
    open(os.path.join(out, "results.md"), "w").write("\n".join(lines))
    print(f"\n{len(_CONS)} simulations, worst energy-balance error {max(_CONS):.1e}. Saved to ./{out}/")


if __name__ == "__main__":
    run_all(sys.argv[1] if len(sys.argv) > 1 else "investigation_results")
