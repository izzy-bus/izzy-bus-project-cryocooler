"""
smoke_app.py - Executes app.py end to end against a stub of the Streamlit API.

Purpose: catch NameErrors, wrong keys, bad arguments to the model, figure errors and
exceptions on EVERY page with every button pressed, without needing a browser.
It does NOT test real Streamlit rendering/layout - run `streamlit run app.py` for that.

    python tests/smoke_app.py
"""
import os, sys, types, runpy, contextlib, collections
import matplotlib
matplotlib.use("Agg")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)


class State(dict): # dictionary allowinf attribute access, similar to Streamlit session_state
    __getattr__ = dict.get
    def __setattr__(self, k, v): self[k] = v


class Ctx:
    """Context manager / container that forwards widget calls to the fake module."""
    def __init__(self, fake): self.fake = fake
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, name): return getattr(self.fake, name)


class FakeSt: # fale Streamlit, returning defaults to catch errors
    def __init__(self):
        self.session_state = State()
        self.pressed = set()
        self.calls = collections.Counter()
        self.errors = []
        self.sidebar = Ctx(self)
        self._seen = {}

    def _register(self, kind, label, key, extra=()):
        """Real Streamlit raises DuplicateWidgetID when two widgets share a key, or are identical
        (same type, label and parameters) with no key.  Detect both."""
        ident = ("key", key) if key else (kind, label, extra)
        if ident in self._seen:
            raise AssertionError(f"DuplicateWidgetID: {kind} '{label}' key={key!r} is created twice on one page")
        self._seen[ident] = True

    # ---- decorators / config
    def cache_data(self, *a, **k):
        if a and callable(a[0]): return a[0]
        return lambda f: f
    def set_page_config(self, **k): self.calls["set_page_config"] += 1
    # ---- layout
    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [Ctx(self) for _ in range(n)]
    def tabs(self, labels): return [Ctx(self) for _ in labels]
    def expander(self, *a, **k): return Ctx(self)
    def spinner(self, *a, **k): return Ctx(self)
    def empty(self): return Ctx(self)
    # ---- inputs (return their defaults)
    def slider(self, label, min_value=None, max_value=None, value=None, step=None, **k):
        self.calls["slider"] += 1
        self._register("slider", label, k.get("key"), (min_value, max_value, value))
        assert min_value <= value <= max_value, f"slider '{label}': default {value} outside [{min_value}, {max_value}]"
        return value
    def number_input(self, label, min_value=None, max_value=None, value=None, **k):
        self.calls["number_input"] += 1
        self._register("number_input", label, k.get("key"), (min_value, max_value, value))
        assert min_value <= value <= max_value, f"number_input '{label}' default outside range"
        return value
    def checkbox(self, label, value=False, **k):
        self.calls["checkbox"] += 1
        self._register("checkbox", label, k.get("key"), (value,))
        return self._override(k.get("key"), value)
    def radio(self, label, options, index=0, key=None, **k):
        self.calls["radio"] += 1
        self._register("radio", label, key, tuple(options))
        if key and key in self.session_state: return self.session_state[key]
        return options[index]
    def selectbox(self, label, options, index=0, key=None, **k):
        self.calls["selectbox"] += 1
        self._register("selectbox", label, key, tuple(options))
        if key and key in self.session_state: return self.session_state[key]
        return list(options)[index]
    def text_input(self, label, value="", **k):
        self._register("text_input", label, k.get("key"), (value,))
        return value
    def button(self, label, key=None, on_click=None, args=(), **k):
        self.calls["button"] += 1
        self._register("button", label, key)
        hit = label in self.pressed or (key in self.pressed if key else False)
        if hit and on_click: on_click(*args)
        return hit
    def _override(self, key, value): return value
    # ---- outputs (record only)
    def __getattr__(self, name):
        if name.startswith("_"): raise AttributeError(name)
        def f(*a, **k):
            self.calls[name] += 1
            if name == "error": self.errors.append(a)
            return Ctx(self)
        return f


def run_page(page, pressed=(), setup=None):
    fake = FakeSt()
    fake.session_state["page"] = page
    fake.pressed = set(pressed)
    if setup: setup(fake)
    class Mod(types.ModuleType):          # forwards every st.<name> to the fake (incl. catch-alls)
        def __getattr__(self, name): return getattr(fake, name)
    mod = Mod("streamlit")
    sys.modules["streamlit"] = mod
    for m in [m for m in sys.modules if m == "app"]:
        del sys.modules[m]
    runpy.run_path(os.path.join(ROOT, "app.py"), run_name="__main__")
    return fake


def main():
    ok = True
    def check(name, fn):
        nonlocal ok
        try:
            fake = fn()
            print(f"PASS  {name:<58} pyplot={fake.calls['pyplot']} dataframe={fake.calls['dataframe']} "
                  f"metric={fake.calls['metric']} warning={fake.calls['warning']}")
            return fake
        except Exception as e:
            ok = False
            import traceback; traceback.print_exc()
            print(f"FAIL  {name}: {type(e).__name__}: {e}")

    check("Main Menu", lambda: run_page("Main Menu"))
    f = check("Free Play (default run)", lambda: run_page("Free Play"))
    check("Free Play (press Run + Save + Play animation)",
          lambda: run_page("Free Play", pressed={"fp_run", "fp_save", "fp_play"}))
    check("Mission Mode (run default mission)", lambda: run_page("Mission Mode", pressed={"m_run"}))
    for key in ("hold", "burst", "quiet"):
        def go(key=key):
            return run_page("Mission Mode", pressed={"m_run", "ms_play"},
                            setup=lambda fk: fk.session_state.update({"m_sel": key}))
        check(f"Mission Mode ({key}) + report card", go)
    check("Comparison Mode (needs 2 cases: loads preset)", lambda: run_page("Comparison Mode", pressed={"cmp_preset"}))
    check("Comparison Mode (empty state message)", lambda: run_page("Comparison Mode"))
    check("Theory & Validation page", lambda: run_page("Theory & Validation"))
    # navigation callback from the main menu
    fk = run_page("Main Menu", pressed={"open_Free Play"})
    nav_ok = fk.session_state["page"] == "Free Play"
    print(("PASS" if nav_ok else "FAIL") + "  Main-menu button navigates to Free Play")
    ok &= nav_ok
    print("\nALL PAGES EXECUTED WITHOUT ERROR" if ok else "\nFAILURES ABOVE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
