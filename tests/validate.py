"""
validate.py - Quantitative validation of the thermodynamic engine.
Run from the project root:   python tests/validate.py
Prints a results table (use it directly in the report) and exits non-zero on failure.
"""
import os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")) # adds project folder to Python's search path
import numpy as np
from scipy.optimize import fsolve # used for one steady-state check
from dataclasses import replace

from thermo import stirling as S, peltier as P, piston as PK # imports model modules
from thermo.balances import gas_histories, warnings_for
import thermo
from thermo.gas_props import R_HE
from thermo.transient import (SystemParams, Scenario, simulate, energy_balance,
                              node_balances, timescale_check, sun_fraction, _rhs, _compile)

rows = [] # variable collecting the results all together
def check(group, name, value, tol, note=""): # adds rows to row and decudes pass/fail (ok)
    ok = bool(abs(value) <= tol)
    rows.append((group, name, value, tol, ok, note))

rng = np.random.default_rng(1)
sp, pp, sysp = S.StirlingParams(), P.PeltierParams(), SystemParams() # creates default objects

# ---------------------------------------------------------------- Stirling checks (8)

worst = dict(Q=0, U=0, Sg=0, bal=0, ideal=0, pv=0)
for _ in range(200): # this draws 200 random cases (T_c 30-250 K, T_h>T_c) and checks these 8 cases
    Tc = rng.uniform(30, 250); Th = Tc + rng.uniform(10, 150)
    q = replace(sp, eps_reg=rng.uniform(0.5, 1.0), r=rng.uniform(1.2, 4))
    tab = S.process_table(q, Tc, Th)
    SQ = sum(r["Q"] for r in tab); SW = sum(r["W"] for r in tab)
    worst["Q"] = max(worst["Q"], abs(SQ - SW) / max(abs(SW), 1e-30) * 0 + abs(SQ - SW) / (abs(SQ) + abs(SW) + 1e-30))
    worst["U"] = max(worst["U"], abs(sum(r["dU"] for r in tab)))
    worst["Sg"] = max(worst["Sg"], abs(sum(r["dS"] for r in tab)))
    e = S.cycle_energies(q, Tc, Th)
    worst["bal"] = max(worst["bal"], abs(e["Q_cold"] + e["W_gas"] - e["Q_hot"]) / e["W_gas"])
    path = S.cycle_path(q, Tc, Th, 40)
    mchk = path["P"] * path["V"] / (R_HE * path["T"])
    worst["pv"] = max(worst["pv"], np.max(np.abs(mchk / q.m - 1)))
check("Stirling", "cycle closure  |sum Q - sum W| / (|sum Q|+|sum W|)", worst["Q"], 1e-12, "200 random cases") # summing heat over the four processes = summing work. proves first law
check("Stirling", "cycle internal-energy change  sum dU  [J]", worst["U"], 1e-18) # internal-energy change over cycle = 0
check("Stirling", "cycle entropy change  sum dS  [J/K]", worst["Sg"], 1e-18) # entropy change over cycle = 0
check("Stirling", "per-cycle balance  Q_cold + W = Q_hot  (rel.)", worst["bal"], 1e-12, "with regenerator loss") # energy balance with regenerator loss
check("Stirling", "helium mass from P V /(R T) along path (rel. dev.)", worst["pv"], 1e-12, "mass constant, gas law holds") # ideal gas law PV/RT = m 

viol = 0.0
for _ in range(3000): # generates 3000 random cases, random losses and drive
    Tc = rng.uniform(20, 280); Th = Tc + rng.uniform(1, 200)
    q = replace(sp, eps_reg=rng.uniform(0, 1), eta_mech=rng.uniform(0.05, 1), r=rng.uniform(1.1, 5))
    out = S.cooler_performance(q, Tc, Th, rng.uniform(0.05, 1))
    viol = max(viol, out["COP"] - out["COP_carnot"])
check("Stirling", "max (COP - COP_Carnot) over 3000 cases  (must be <= 0)", max(viol, 0.0), 0.0, "second-law bound") # checks that COP is less than or equal to Carnot

ideal = replace(sp, eps_reg=1.0, eta_mech=1.0, P_overhead=0.0)
o = S.cooler_performance(ideal, 90.0, 300.0, 1.0)
check("Stirling", "eps=1, eta=1: |COP - Carnot|", abs(o["COP"] - o["COP_carnot"]), 1e-12, "limiting case") # COP = T_c/(T_h-T_c)
e = S.cycle_energies(replace(sp, r=1 + 1e-12), 90.0, 300.0)
check("Stirling", "r -> 1: per-cycle cooling [J]", abs(e["Q_gross"]), 1e-12, "limiting case: no cooling") # no volume swing = no cooling

# ---------------------------------------------------------------- Peltier checks (5)

worst_b = 0.0
for _ in range(2000): # generates 2000
    Tc = rng.uniform(40, 300); Th = Tc + rng.uniform(-30, 80); I = rng.uniform(-4, 4)
    r = P.performance(pp, I, Tc, Th)
    worst_b = max(worst_b, abs(r["Q_h"] - r["Q_c"] - r["P"]) / (abs(r["Q_h"]) + abs(r["Q_c"]) + abs(r["P"])))
check("Peltier", "|Q_h - Q_c - P| / (|Q_h|+|Q_c|+|P|)  (2000 random cases)", worst_b, 1e-12, "first law") # checks that change in heat = P, watches any formula typos since Q_h and Q_c are found independently
r0 = P.performance(pp, 0.0, 100.0, 140.0); K = P.props(pp, 120.0)[2]
check("Peltier", "I = 0: |Q_c + K dT|  [W]", abs(r0["Q_c"] + K * 40.0), 1e-12, "pure conduction") # checks Q_c = -K * change in T
Tc, Th = 200.0, 260.0
Iopt = P.optimal_current(pp, Tc, Th)
Qs = [P.performance(pp, Iopt + d, Tc, Th)["Q_c"] for d in (-0.05, 0.0, 0.05)]
check("Peltier", "Q_c(I_opt) is the maximum (violation, W)", max(0.0, max(Qs[0], Qs[2]) - Qs[1]), 0.0) # checks calc behind I_opt
dTm = P.max_delta_T(pp, 300.0); Tcm = 300.0 - dTm
a, R, Kk = P.props(pp, 0.5 * (300.0 + Tcm))
check("Peltier", "dT_max vs closed form 1/2 Z Tc^2  [K]", abs(dTm - 0.5 * a**2 / (R * Kk) * Tcm**2), 1e-8, 
      f"dT_max(300 K) = {dTm:.1f} K") # cross check of 2 methods findng greatest change in temperature
zt300 = P.performance(pp, 0, 300, 300)["ZT"]; zt120 = P.performance(pp, 0, 115, 125)["ZT"]
check("Peltier", "ZT(120 K)/ZT(300 K)  (must be < 0.3: cryogenic collapse)", zt120 / zt300, 0.3,
      f"ZT {zt300:.2f} -> {zt120:.2f}; dT_max(120 K) = {P.max_delta_T(pp, 120.0):.1f} K") # checks ZT at 120 K is below 0.3 of ZT at 300 K

# ---------------------------------------------------------------- Transient checks (10)

def ecl_quiet(t): return t < 3000.0
cases = { # 4 specific cases that are being checked
    "PI trim, 3 orbits":       (Scenario(u=0.4, T_set=120.0), 16200.0, ()),
    "Quiet window (Stirling off)": (Scenario(u=0.4, T_set=120.0, stirling_on=ecl_quiet), 5000.0, (3000.0,)),
    "Fixed Peltier current":    (Scenario(u=0.7, mode="fixed", I_cmd=1.5), 6000.0, ()),
    "Saturated PI (u=1)":       (Scenario(u=1.0, T_set=120.0), 8000.0, ()),
}
for name, (sc, tend, bp) in cases.items():
    r = simulate(sysp, sc, tend, n_out=3000, breakpoints=bp)
    eb = energy_balance(sysp, r); nb = node_balances(sysp, r)
    check("Transient", f"system energy balance rel. error - {name}", eb["rel_error"], 1e-9,
          f"stored {eb['stored']/1e3:.1f} kJ vs net in {eb['net_in']/1e3:.1f} kJ") # entire system energy balance (checks all 4 scenarios)
    if name.startswith("PI"):
        check("Transient", f"detector node  C dT = int(Q)dt  rel. error - {name}", nb["rel_error"], 1e-3, "trapezoid on 3000 pts") # detector node balance, compares C delta T with trapezoid integral from output

# solver independence (tolerance and method sweep) - these checks use a tight Radau run as reference
sc = Scenario(u=0.4, T_set=120.0)
ref = simulate(sysp, sc, 10800, n_out=50, method="Radau", rtol=1e-11, atol=1e-13)["T_det"][-1]
dev = {}
for m in ("Radau", "BDF", "LSODA", "RK45"):
    for rt in (1e-4, 1e-6, 1e-8):
        v = simulate(sysp, sc, 10800, n_out=50, method=m, rtol=rt, atol=rt * 1e-2)["T_det"][-1]
        dev[(m, rt)] = abs(v - ref)
check("Numerics", "max |T_det(3 h) - ref| for rtol=1e-8, all 4 methods  [K]",
      max(v for (m, rt), v in dev.items() if rt == 1e-8), 1e-4, f"ref = {ref:.5f} K (Radau, rtol 1e-11)")
check("Numerics", "max |T_det(3 h) - ref| for rtol=1e-4, all 4 methods  [K]",
      max(v for (m, rt), v in dev.items() if rt == 1e-4), 5e-2, "loosest tolerance still stable")
d_out = abs(simulate(sysp, sc, 10800, n_out=20)["T_det"][-1] - simulate(sysp, sc, 10800, n_out=3000)["T_det"][-1])
check("Numerics", "output-sampling independence  [K]", d_out, 1e-6, "20 vs 3000 output points")

# steady-state consistency (no orbit load, Stirling off/on, Peltier fixed)
for label, sc2 in (("Stirling on", Scenario(u=0.4, mode="fixed", I_cmd=1.0, Q_instr=0.5)),
                   ("Stirling off", Scenario(stirling_on=False, mode="fixed", I_cmd=0.5, Q_instr=0.5))):
    ps = replace(sysp, Q_sun=0.0)
    r = simulate(ps, sc2, 2.0e6, n_out=40)
    sch = _compile(sc2)
    f = lambda T: _rhs(0.0, np.array([*T, 0, 0, 0, 0, 0]), ps, sc2, sch)[:3]
    root = fsolve(f, r["T_det"][-1:].tolist() + [r["T_tip"][-1], r["T_rad"][-1]], xtol=1e-12) # ODE run compared with algebraic for dT/dt=0, confirming equilibrium is being reached
    dss = max(abs(root[0] - r["T_det"][-1]), abs(root[1] - r["T_tip"][-1]), abs(root[2] - r["T_rad"][-1]))
    check("Transient", f"long-run ODE vs algebraic steady state ({label})  [K]", dss, 1e-3, "dT/dt = 0 solved with fsolve")

# SSSF vs transient separation of scales
ts = timescale_check(sysp)
check("Assumption", "cycle period / detector time constant", ts["ratio"], 1e-2,
      f"{ts['cycle_period']*1e3:.0f} ms vs {ts['tau_det']:.0f} s  -> cycle-averaging valid") # evidence behind why we can treat the Stirling engine as a cycle-averaged steady device
tt = np.linspace(0, 5400 * 4, 200001)
check("Assumption", "mean sunlit fraction vs 1 - eclipse fraction", abs(np.mean(sun_fraction(tt, sysp)) - (1 - sysp.eclipse_frac)), 0.01)

# controller regulation
r = simulate(replace(sysp, Q_sun=0.0), Scenario(u=0.4, T_set=120.0), 40000, n_out=400)
check("Controller", "PI steady-state offset |T_det - T_set| (u=0.4)  [K]", abs(r["T_det"][-1] - 120.0), 0.05, "integral action removes offset")

# ---------------------------------------------------------------- Piston checks and animation consistency
Tc_, Th_ = 95.0, 270.0
W_motion = -PK.cycle_work_from_motion(sp, Tc_, Th_)
W_form = float(S.cycle_energies(sp, Tc_, Th_)["W_gas"])
check("Piston", "closed integral of P dV over the animated motion vs m R (Th-Tc) ln r  (rel.)",
      abs(W_motion - W_form) / W_form, 1e-6, f"{W_motion*1e3:.4f} vs {W_form*1e3:.4f} mJ/cycle")
phis = np.linspace(0, 2 * np.pi, 3601)
kin = PK.kinematics(sp, Tc_, Th_, phis)
check("Piston", "gas law P V = m R T at 3601 phases (max rel. deviation)",
      float(np.max(np.abs(kin["P"] * kin["V"] / (sp.m * R_HE * kin["T"]) - 1))), 1e-12)
Vmin_ = sp.V_max / sp.r
check("Piston", "volume stays within [V_min, V_max]  (violation, m3)",
      float(max(0.0, Vmin_ - kin["V"].min(), kin["V"].max() - sp.V_max)), 1e-15)
check("Piston", "motion is continuous: max volume step per 0.1 deg / swept volume",
      float(np.max(np.abs(np.diff(kin["V"]))) / (sp.V_max - Vmin_)), 0.01, "no jumps")
st4 = S.states(sp, Tc_, Th_)
dev = 0.0
for i, ph in zip((1, 2, 3, 4), (0.0, np.pi / 2, np.pi, 1.5 * np.pi)):
    k1 = PK.kinematics(sp, Tc_, Th_, ph)
    for key, sk in (("T", "T"), ("V", "V"), ("P", "P")):
        dev = max(dev, abs(k1[key] / st4[i][sk] - 1))
    dev = max(dev, abs(k1["S"] - st4[i]["S"]) / (sp.m * R_HE))
check("Piston", "kinematics hit cycle state points 1-4 (T, V, P, S)  (max rel. deviation)", dev, 1e-12,
      "animation tied to P-V / T-S diagram")
check("Piston", "entropy returns to start after one cycle  [J/K]", abs(kin["S"][-1] - kin["S"][0]), 1e-15)

# ---------------------------------------------------------------- Gas histories and warnings
base = thermo.quick_run(u=0.4, T_set=120.0, hours=3.0)
bp_, br_ = base["params"], base["result"]
gh = gas_histories(bp_, br_)
s4 = S.states(sp, float(br_["T_tip"][-1]), float(br_["T_rad"][-1]))
check("Gas", "P_max(t) equals state-4 pressure from the cycle model (rel.)",
      abs(gh["P_max"][-1] / s4[4]["P"] - 1), 1e-12)
check("Gas", "helium mass recomputed from gas law over the whole run (max rel. deviation)",
      float(gh["m_rel_dev"].max()), 1e-12, "closed system: constant by construction")
check("Warnings", "healthy run raises no warnings (count)", len(base["warnings"]), 0)

def trig(name, mutate, needle):
    r = {k: np.array(v, copy=True) for k, v in br_.items()}
    mutate(r)
    hit = any(needle in w for w in warnings_for(bp_, r))
    check("Warnings", f"detects: {name}  (0 = detected)", 0 if hit else 1, 0)

def m_neg(r): r["Qc_s"] = np.where(r["P_s"] > 0, -1.0, r["Qc_s"])
def m_cop(r): r["Qc_s"] = r["Qc_s"] * 100.0
def m_dt(r): r["I"] = np.full_like(r["I"], 2.0); r["T_tip"] = r["T_det"] + 50.0
def m_warm(r): r["T_tip"] = r["T_rad"] + 20.0
def m_sat(r): r["I"] = np.full_like(r["I"], bp_.peltier.I_max)
trig("negative Stirling net cooling", m_neg, "net cooling is negative")
trig("COP above Carnot (model error)", m_cop, "Carnot")
trig("Peltier dT above dT_max", m_dt, "dT_max")
trig("cold tip warmer than radiator", m_warm, "warmer than the radiator")
trig("Peltier current saturation", m_sat, "saturated")
from thermo import ui_helpers as _U
w_low = _U.run_case({"u": 0.2, "duration_h": 4.0})["warnings"]
check("Warnings", "detects: detector not holding setpoint at u = 0.2  (0 = detected)",
      0 if any("not holding" in x for x in w_low) else 1, 0)
check("Warnings", "default free-play run raises no warnings (count)", len(_U.run_case({})["warnings"]), 0)

# ---------------------------------------------------------------- ending summation
print(f"\n{'Group':<11}{'Check':<78}{'Value':>12}{'Limit':>10}  Result")
print("-" * 120)
for g, n, v, t, ok, note in rows:
    print(f"{g:<11}{n:<78}{v:>12.3e}{t:>10.1e}  {'PASS' if ok else 'FAIL'}  {note}") # formats the final table of results
nfail = sum(not r[4] for r in rows)
print("-" * 120)
print(f"{len(rows) - nfail}/{len(rows)} checks passed")
sys.exit(1 if nfail else 0)
