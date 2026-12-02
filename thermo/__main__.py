"""python -m thermo [output_dir]  -  run the demo: one hold simulation, the cycle
diagrams, and all four missions; saves PNG figures and prints report cards."""
import os, sys
from . import quick_run, run_mission, MISSIONS, StirlingParams
from .plots import history_figure, cycle_figure


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "demo_output"
    os.makedirs(out, exist_ok=True)

    q = quick_run(u=0.4, T_set=120.0, hours=4.0)
    s = q["summary"]
    print("Free-play run (u=0.4, setpoint 120 K, 4 h)")
    print(f"  mean power {s['P_mean_W']:.2f} W | energy {s['E_electric_kJ']:.0f} kJ | "
          f"energy-balance error {s['energy_balance_rel_error']:.1e}")
    history_figure(q["result"], "Free play: u = 0.4, setpoint 120 K", T_set=120.0).savefig(
        os.path.join(out, "free_play_history.png"), dpi=130)
    st = q["result"]
    cycle_figure(StirlingParams(), Tc=float(st["T_tip"][-1]), Th=float(st["T_rad"][-1])).savefig(
        os.path.join(out, "stirling_cycle.png"), dpi=130)

    print("\nMissions (default inputs)")
    for key in MISSIONS:
        r = run_mission(key)
        mark = "PASS" if r["passed"] else "FAIL"
        crit = "; ".join(f"{c['name']}: {c['value'] if c['value'] is None else round(c['value'], 1)} "
                         f"(limit {c['limit']} {c['unit']})" for c in r["criteria"])
        mv = r["merit"]["value"]
        merit_txt = "n/a" if mv is None else "%.2f %s" % (mv, r["merit"]["unit"])
        print(f"  [{mark}] {r['title']}: {crit}")
        print(f"         {r['merit']['name']}: {merit_txt} | conservation error {r['conservation_error']:.0e}")
        history_figure(r["result"], r["title"]).savefig(os.path.join(out, f"mission_{key}.png"), dpi=110)
    print(f"\nFigures saved to ./{out}/")


if __name__ == "__main__":
    main()
