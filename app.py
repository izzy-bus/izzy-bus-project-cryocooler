"""
app.py - Streamlit front end for the Hybrid Peltier + Stirling Cryocooler Virtual Lab.

Run:   streamlit run app.py

Design principle (from the project spec):
    the thermodynamic simulation is the ENGINE (thermo/),
    this interface is the LABORATORY,
    and the missions are the GAME.
This file contains widgets and layout only; every number comes from the validated model.
"""
import json, os, subprocess, sys, time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from thermo import ui_helpers as U
from thermo import stirling as S
from thermo.balances import summary
from thermo.missions import MISSIONS, run_mission
from thermo import piston as PK
from thermo.balances import gas_histories
from thermo.plots import history_figure, cycle_figure, compare_figure, gas_state_figure
from thermo.stirling import StirlingParams
from thermo.transient import SystemParams, energy_balance, timescale_check

HERE = os.path.dirname(os.path.abspath(__file__))
PAGES = ["Main Menu", "Free Play", "Mission Mode", "Comparison Mode", "Theory & Validation"]

st.set_page_config(page_title="Cryocooler Virtual Lab", page_icon=None, layout="wide")


# ------------------------------------------------------------------ cached model calls
@st.cache_data(show_spinner=False)
def cached_case(settings_json):
    return U.run_case(json.loads(settings_json))


@st.cache_data(show_spinner=False)
def cached_mission(key, inputs_json):
    return run_mission(key, json.loads(inputs_json))


# ------------------------------------------------------------------ session state
if "page" not in st.session_state:
    st.session_state["page"] = "Main Menu"
st.session_state.setdefault("cases", {})        # saved cases for comparison
st.session_state.setdefault("attempts", [])     # mission attempt log


def go(page):
    st.session_state["page"] = page


# ------------------------------------------------------------------ shared widgets
def time_controls(res, key):
    """Time scrubber + Play button.  Returns (sample index, play pressed)."""
    t_max = float(res["t"][-1] / 60.0)
    c1, c2 = st.columns([4, 1])
    t_sel = c1.slider("Time [min]", 0.0, t_max, t_max, key=f"{key}_t")
    play = c2.button("Play animation", key=f"{key}_play")
    k = int(min(max(np.searchsorted(res["t"], t_sel * 60.0), 0), len(res["t"]) - 1))
    return k, play


def live_view(p, res, k, play, key):
    """Integrated system diagram + synchronised history strips; animated when Play is pressed."""
    n = len(res["t"])
    T_lo = float(min(res["T_det"].min(), res["T_tip"].min(), 100.0) - 5)
    T_hi = float(max(res["T_rad"].max(), 300.0))
    holder = st.empty()
    if play:
        for i, kk in enumerate(U.frame_indices(n, 40)):
            fig = U.live_figure(p, res, kk, phase=0.9 * i, T_lo=T_lo, T_hi=T_hi)
            holder.pyplot(fig)
            plt.close(fig)
            time.sleep(0.05)
    else:
        fig = U.live_figure(p, res, k, phase=0.9 * k, T_lo=T_lo, T_hi=T_hi)
        holder.pyplot(fig)
        plt.close(fig)


def show_warnings(ws):
    for w in ws:
        st.warning(w)


def energy_figure(p, res):
    t = res["t"] / 60.0
    stored = (p.C_det * (res["T_det"] - res["T_det"][0]) + p.C_tip * (res["T_tip"] - res["T_tip"][0])
              + p.C_rad * (res["T_rad"] - res["T_rad"][0]))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(t, res["E_in"] / 1e3, label="energy in (heat + electrical)")
    ax.plot(t, res["E_space"] / 1e3, label="energy radiated to space")
    ax.plot(t, stored / 1e3, label="change in stored thermal energy")
    ax.plot(t, (res["E_in"] - res["E_space"]) / 1e3, "k:", label="net in (must equal stored)")
    ax.set(xlabel="time [min]", ylabel="energy [kJ]", title="Cumulative energy balance")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ pages
def page_menu():
    st.title("Hybrid Peltier + Stirling Cryocooler: Virtual Thermodynamics Laboratory")
    st.markdown(
        "Cool a spacecraft infrared detector with a **reverse-Stirling cryocooler** (helium) and a "
        "**Peltier trim stage**, rejecting heat to a space radiator through sun and eclipse. "
        "Operate the equipment, watch the thermodynamics respond, and complete engineering missions "
        "that are scored on measured physics, not points.")
    c = st.columns(4)
    cards = [("Free Play", "Change every parameter, add events (burst, Stirling shutdown), watch the system diagram, "
                           "plots, cycle diagrams and the energy balance."),
             ("Mission Mode", "Cooldown, efficient hold, observation burst, vibration-free window. "
                              "Pass/fail on engineering limits."),
             ("Comparison Mode", "Overlay two cases (e.g. Stirling-only vs. hybrid) and see differences in "
                                 "temperature, power, energy and COP."),
             ("Theory & Validation", "Governing equations, modeling assumptions and the quantitative "
                                     "conservation/validation tests.")]
    for col, (name, text) in zip(c, cards):
        col.subheader(name)
        col.caption(text)
        col.button(f"Open {name}", key=f"open_{name}", on_click=go, args=(name,))
    st.divider()
    st.markdown("**Spec mapping:** Part D (reverse-Stirling refrigeration cycle, approved as an 'other cycle') + "
                "Part F (steady-flow devices coupled to transient control volumes). "
                "*Engine = `thermo/`, laboratory = this app, game = missions.*")


def free_play_controls():
    sb = st.sidebar
    d = U.DEFAULTS
    s = {}
    with sb.expander("Stirling cryocooler", expanded=True):
        s["u"] = st.slider("Drive (frequency / nominal)", 0.1, 1.0, d["u"], 0.01, key="fp_u")
        s["r"] = st.slider("Volume ratio Vmax/Vmin", 1.2, 4.0, d["r"], 0.05, key="fp_r")
        s["eps_reg"] = st.slider("Regenerator effectiveness", 0.80, 1.0, d["eps_reg"], 0.005, key="fp_eps")
        s["eta_mech"] = st.slider("Mechanical efficiency", 0.2, 1.0, d["eta_mech"], 0.01, key="fp_eta")
        s["stirling_stop"] = st.checkbox("Stop Stirling for a window", d["stirling_stop"], key="fp_stop")
        if s["stirling_stop"]:
            s["t_stop_min"] = st.number_input("Stop at [min]", 0.0, 600.0, d["t_stop_min"], key="fp_ts")
            s["t_restart_min"] = st.number_input("Restart at [min]", 0.0, 600.0, d["t_restart_min"], key="fp_tr")
            s["pelt_off_when_stopped"] = st.checkbox("Switch Peltier off during the window",
                                                     d["pelt_off_when_stopped"], key="fp_poff")
    with sb.expander("Peltier trim stage", expanded=True):
        s["pelt_mode"] = st.radio("Mode", ["PI trim", "Fixed current", "Off"], index=0, key="fp_pm")
        s["T_set"] = st.slider("Detector setpoint [K]", 60.0, 200.0, d["T_set"], 1.0, key="fp_Tset")
        if s["pelt_mode"] == "Fixed current":
            s["I_fixed"] = st.slider("Current [A] (limit +-4 A)", -4.0, 4.0, d["I_fixed"], 0.1, key="fp_I")
        if s["pelt_mode"] == "PI trim":
            s["Kp"] = st.slider("Kp [A/K]", 0.05, 2.0, d["Kp"], 0.05, key="fp_Kp")
            s["Ki"] = st.slider("Ki [A/(K s)]", 0.0005, 0.01, d["Ki"], 0.0005, format="%.4f", key="fp_Ki")
    with sb.expander("Loads and environment"):
        s["Q_instr"] = st.slider("Instrument dissipation [W]", 0.0, 3.0, d["Q_instr"], 0.05, key="fp_Qi")
        s["burst"] = st.checkbox("Add observation burst", d["burst"], key="fp_burst")
        if s["burst"]:
            s["burst_start_min"] = st.number_input("Burst start [min]", 0.0, 600.0, d["burst_start_min"], key="fp_bs")
            s["burst_min"] = st.number_input("Burst length [min]", 1.0, 120.0, d["burst_min"], key="fp_bl")
            s["burst_W"] = st.slider("Burst dissipation [W]", 0.5, 4.0, d["burst_W"], 0.1, key="fp_bw")
        s["Q_sun"] = st.slider("Sunlit environmental load on radiator [W]", 0.0, 80.0, d["Q_sun"], 1.0, key="fp_sun")
        s["eclipse_frac"] = st.slider("Eclipse fraction of orbit", 0.0, 0.6, d["eclipse_frac"], 0.01, key="fp_ecl")
        s["rad_area"] = st.slider("Radiator area [m2]", 0.05, 0.30, d["rad_area"], 0.01, key="fp_area")
    with sb.expander("Thermal masses and run"):
        s["C_det"] = st.slider("Detector heat capacity [J/K]", 5.0, 100.0, d["C_det"], 1.0, key="fp_Cd")
        s["C_tip"] = st.slider("Cold-tip heat capacity [J/K]", 10.0, 200.0, d["C_tip"], 1.0, key="fp_Ct")
        s["duration_h"] = st.slider("Duration [h]", 0.5, 12.0, d["duration_h"], 0.5, key="fp_dur")
        s["start"] = st.radio("Initial state", ["Warm start (300 K)", "Cold, settled"], index=0, key="fp_start")
    return s


def page_free_play():
    st.title("Free Play")
    s = free_play_controls()
    run = st.sidebar.button("Run simulation", type="primary", key="fp_run")
    if run or "free" not in st.session_state:
        with st.spinner("Integrating the thermal model..."):
            st.session_state["free"] = cached_case(json.dumps({**U.DEFAULTS, **s}, sort_keys=True))
    case = st.session_state["free"]
    res, sm = case["result"], case["summary"]
    p = U.build_case(case["settings"])[0]

    c = st.columns(5)
    c[0].metric("Final detector T", f"{res['T_det'][-1]:.1f} K")
    c[1].metric("Final cold-tip T", f"{res['T_tip'][-1]:.1f} K")
    c[2].metric("Mean electrical power", f"{sm['P_mean_W']:.2f} W")
    c[3].metric("Electrical energy", f"{sm['E_electric_kJ']:.0f} kJ")
    c[4].metric("Energy-balance error", f"{sm['energy_balance_rel_error']:.1e}")
    show_warnings(case["warnings"])
    if case["settings"] != {**U.DEFAULTS, **s}:
        st.info("Controls have changed since this run: press 'Run simulation' in the sidebar to update the results.")

    k, play = time_controls(res, "fp")
    tabs = st.tabs(["Live view", "Time histories", "Stirling cycle", "Gas and energy"])
    with tabs[0]:
        live_view(p, res, k, play, "fp")
    with tabs[1]:
        st.pyplot(history_figure(res, "Free-play run", T_set=case["settings"]["T_set"],
                                 t_cursor_min=float(res["t"][k] / 60.0)))
        st.dataframe(pd.DataFrame(U.metrics_row(case), index=["value"]).T)
    with tabs[2]:
        Tc, Th, uk = float(res["T_tip"][k]), float(res["T_rad"][k]), float(res["u"][k])
        sp = p.stirling
        st.caption(f"State at t = {res['t'][k]/60:.1f} min: cold tip {Tc:.1f} K, radiator {Th:.1f} K "
                   "(the cycle is a cycle-averaged steady-flow device; use the phase slider to walk around one cycle).")
        deg = st.slider("Cycle phase [deg]", 0, 359, 0, key="fp_phase")
        kin = PK.kinematics(sp, Tc, Th, np.deg2rad(deg))
        m = st.columns(5)
        m[0].metric("Leg", f"{kin['leg']}"); m[1].metric("Gas pressure", f"{kin['P']/1e6:.3f} MPa")
        m[2].metric("Gas volume", f"{kin['V']*1e6:.3f} cm3"); m[3].metric("Gas T", f"{kin['T']:.0f} K")
        m[4].metric("Piston / displacer", f"{kin['x_piston']:.2f} / {kin['x_displacer']:.2f}")
        st.pyplot(cycle_figure(sp, Tc, Th, phase=np.deg2rad(deg)))
        W_motion = -PK.cycle_work_from_motion(sp, Tc, Th)
        W_formula = float(S.cycle_energies(sp, Tc, Th)["W_gas"])
        st.caption(f"Check: work from the animated piston motion (closed integral of P dV) = {W_motion*1e3:.4f} mJ per cycle; "
                   f"formula m R (Th - Tc) ln r = {W_formula*1e3:.4f} mJ per cycle.")
        if uk > 0:
            perf = S.cooler_performance(sp, Tc, Th, uk)
            a, b = st.columns(2)
            a.dataframe(pd.DataFrame([{"State": i, **d} for i, d in S.states(sp, Tc, Th).items()]))
            b.dataframe(pd.DataFrame({"value": {
                "Net cooling at tip [W]": perf["Q_cold"], "Electrical input [W]": perf["P_elec"],
                "Heat rejected [W]": perf["Q_rej"], "COP": perf["COP"], "Carnot COP": float(perf["COP_carnot"]),
                "Fraction of Carnot": perf["frac_carnot"]}}))
            st.dataframe(pd.DataFrame(S.process_table(sp, Tc, Th)))
        else:
            st.info("The Stirling cooler is stopped at this time, so there is no cycle to show performance for.")
    with tabs[3]:
        eb = energy_balance(p, res)
        st.pyplot(gas_state_figure(p, res, t_cursor_min=float(res["t"][k] / 60.0)))
        st.pyplot(energy_figure(p, res))
        st.table(pd.DataFrame({"kJ": {
            "Stored thermal energy change": eb["stored"] / 1e3, "Net energy in (in - to space)": eb["net_in"] / 1e3,
            "Residual": eb["residual"] / 1e3, "Stirling electrical": res["E_stirling"][-1] / 1e3,
            "Peltier electrical": res["E_peltier"][-1] / 1e3}}))
        st.caption(f"Relative first-law error = {eb['rel_error']:.2e}.  Cycle period / detector time constant = "
                   f"{timescale_check(p)['ratio']:.1e} (cycle-averaging valid when << 1).  "
                   f"Helium mass is constant (closed system): max deviation {gas_histories(p, res)['m_rel_dev'].max():.1e}.")

    st.divider()
    name = st.text_input("Save this run for Comparison Mode as", f"Case {len(st.session_state['cases']) + 1}", key="fp_name")
    if st.button("Save case", key="fp_save"):
        st.session_state["cases"][name] = case
        st.success(f"Saved '{name}'.")


def page_missions():
    st.title("Mission Mode")
    key = st.selectbox("Mission", list(MISSIONS), format_func=lambda k: MISSIONS[k].title, key="m_sel")
    m = MISSIONS[key]
    st.info(m.brief)
    inputs = {}
    for name, (default, lo, hi, helptext) in m.inputs.items():
        if name.startswith("pelt_"):
            inputs[name] = 1.0 if st.checkbox(helptext, bool(default), key=f"m_{key}_{name}") else 0.0
        else:
            inputs[name] = st.slider(helptext, float(lo), float(hi), float(default), (hi - lo) / 100, key=f"m_{key}_{name}")
    if st.button("Run mission", type="primary", key="m_run"):
        with st.spinner("Simulating mission..."):
            rep = cached_mission(key, json.dumps(inputs, sort_keys=True))
        st.session_state["mission_report"] = rep
        st.session_state["attempts"].append(dict(
            mission=m.title, passed=rep["passed"], merit=rep["merit"]["value"], unit=rep["merit"]["unit"],
            **{k: round(v, 3) for k, v in rep["inputs"].items()}))
    rep = st.session_state.get("mission_report")
    if rep and rep["mission"] == key:
        (st.success if rep["passed"] else st.error)(f"{rep['title']}: {'MISSION COMPLETE' if rep['passed'] else 'NOT MET'}")
        st.dataframe(U.criteria_df(rep))
        mv = rep["merit"]["value"]
        c = st.columns(3)
        c[0].metric(rep["merit"]["name"], "n/a" if mv is None else f"{mv:.2f} {rep['merit']['unit']}")
        c[1].metric("Mean electrical power", f"{rep['summary']['P_mean_W']:.2f} W")
        c[2].metric("Energy-balance error", f"{rep['conservation_error']:.1e}")
        show_warnings(rep["warnings"])
        st.pyplot(history_figure(rep["result"], rep["title"]))
        with st.expander("Live view and playback"):
            km, pm = time_controls(rep["result"], "ms")
            live_view(SystemParams(), rep["result"], km, pm, "ms")
    if st.session_state["attempts"]:
        st.subheader("Your attempts")
        st.dataframe(pd.DataFrame(st.session_state["attempts"]))


def page_compare():
    st.title("Comparison Mode")
    if st.button("Load preset: Stirling-only vs. hybrid (same 120 K setpoint, with a 2 W burst)", key="cmp_preset"):
        with st.spinner("Running both cases..."):
            a, b = U.preset_stirling_only_vs_hybrid()
        st.session_state["cases"]["Stirling only"] = a
        st.session_state["cases"]["Hybrid (PI trim)"] = b
    names = list(st.session_state["cases"])
    if len(names) < 2:
        st.info("Save at least two runs from Free Play, or load the preset above.")
        return
    c1, c2 = st.columns(2)
    na = c1.selectbox("Case A", names, index=0, key="cmp_a")
    nb = c2.selectbox("Case B", names, index=min(1, len(names) - 1), key="cmp_b")
    A, B = st.session_state["cases"][na], st.session_state["cases"][nb]
    st.dataframe(U.compare_table(A, B, na, nb))
    ra, rb = dict(A["result"]), dict(B["result"])
    ra["P_tot"], rb["P_tot"] = ra["P_s"] + ra["P_p"], rb["P_s"] + rb["P_p"]
    pa, pb = U.build_case(A["settings"])[0], U.build_case(B["settings"])[0]
    ra["P_max"], rb["P_max"] = gas_histories(pa, ra)["P_max"] / 1e6, gas_histories(pb, rb)["P_max"] / 1e6
    t1, t2, t3, t4 = st.tabs(["Detector temperature", "Cold-tip temperature", "Electrical power", "Peak gas pressure"])
    t1.pyplot(compare_figure([ra, rb], [na, nb], "T_det", "Detector T [K]"))
    t2.pyplot(compare_figure([ra, rb], [na, nb], "T_tip", "Cold-tip T [K]"))
    t3.pyplot(compare_figure([ra, rb], [na, nb], "P_tot", "Electrical power [W]"))
    t4.pyplot(compare_figure([ra, rb], [na, nb], "P_max", "Peak helium pressure [MPa]"))


def page_theory():
    st.title("Theory, Assumptions and Validation")
    st.markdown(r"""
**System.** Radiator (T_h) <- **reverse-Stirling cooler (He)** <- cold tip <- **Peltier** <- detector.
Steady-flow devices: Stirling (cycle-averaged), Peltier, radiator. Transient control volumes: detector, cold tip, radiator mass.

**Reverse Stirling (per cycle, closed He mass m).**  Q_c,gross = m R T_c ln r;  W = m R (T_h - T_c) ln r;
regenerator loss L = (1 - eps) m c_v (T_h - T_c);  Q_c,net = Q_c,gross - L;  Q_h = m R T_h ln r - L;
COP = Q_c,net / (W / eta_mech) <= Carnot = T_c / (T_h - T_c).  Rates = per-cycle energy x frequency.

**Peltier.**  Q_c = alpha I T_c - I^2 R / 2 - K dT;  Q_h = alpha I T_h + I^2 R / 2 - K dT;  P = alpha I dT + I^2 R;  Q_h - Q_c = P.
alpha, R, K depend on temperature, so ZT collapses at cryogenic temperature (the reason it is a trim stage).

**Transient nodes.**  C_det dT/dt = Q_par + Q_instr - Q_c,p;  C_tip dT/dt = Q_par + Q_h,p - Q_c,stirling;
C_rad dT/dt = Q_rej + Q_env - eps sigma A (T^4 - T_sink^4).  Solved with an implicit stiff solver (Radau); PI controller with anti-windup.

**Assumptions.**  Helium ideal gas, constant c_p; uniform T and P in each chamber; ideal isothermal/isochoric cycle with
specified regenerator and mechanical losses; no leakage; kinetic/potential energy negligible; lumped thermal nodes;
linearised/radiative parasitics with specified coefficients; kinematic (quasi-static) piston motion in the animation;
cycle-averaged steady-flow approximation valid because the cycle period << thermal time constants (checked quantitatively).
""")
    st.subheader("Quantitative validation suite")
    if st.button("Run validation suite (about 10-20 seconds)", key="val_run"):
        with st.spinner("Running tests/validate.py ..."):
            out = subprocess.run([sys.executable, os.path.join(HERE, "tests", "validate.py")],
                                 capture_output=True, text=True, cwd=HERE)
        st.code(out.stdout[-6000:] or out.stderr[-3000:])
        (st.success if out.returncode == 0 else st.error)("All checks passed" if out.returncode == 0 else "Some checks failed")
    res_dir = os.path.join(HERE, "investigation_results")
    if os.path.isdir(res_dir):
        st.subheader("Investigation results")
        for i in range(1, 6):
            f = os.path.join(res_dir, f"investigation_{i}.png")
            if os.path.exists(f):
                st.image(f)


# ------------------------------------------------------------------ router
st.sidebar.title("Cryocooler Lab")
st.sidebar.radio("Go to", PAGES, key="page")
{"Main Menu": page_menu, "Free Play": page_free_play, "Mission Mode": page_missions,
 "Comparison Mode": page_compare, "Theory & Validation": page_theory}[st.session_state["page"]]()
