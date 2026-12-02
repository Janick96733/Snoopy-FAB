"""
plotting - shared look of the result plots (tools/plot_rq1.py, tools/plot_rq2.py): one colour per entity across all
plots (validated categorical palette, fixed order), recessive axes, PNG + PDF.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT, TEXT2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

# entity -> colour (the same entity has the same colour in every plot)
POLICY_COLOR = {"Snoopy": SERIES[0], "B8_best_rule": SERIES[1], "B9_tuned_score": SERIES[2], "R1_default": SERIES[3],
                "R3_compromise": SERIES[4], "B6_passenger_rule": SERIES[5], "R2_oracle": SERIES[6], "oracle": SERIES[6],
                "random": "#9a9893", "B0_random": "#9a9893"}
POLICY_LABEL = {"Snoopy": "Snoopy", "B8_best_rule": "best rule (B8)", "B9_tuned_score": "tuned heuristic (B9)",
                "R1_default": "default solver (R1)", "R2_oracle": "one-step oracle (R2)", "oracle": "one-step oracle",
                "R3_compromise": "compromise (R3)", "B6_passenger_rule": "passenger rule (B6)", "B0_random": "random"}
GOAL_COLOR = {"delay": SERIES[0], "passenger": SERIES[1], "punctuality": SERIES[2], "balanced": SERIES[6]}
METHOD_COLOR = {"option5": SERIES[0], "direct": SERIES[2], "cloning": SERIES[1], "best_rule": SERIES[3],
                "best_preset": SERIES[4], "unchanged": "#9a9893", "option2": SERIES[6]}
METHOD_LABEL = {"option5": "Snoopy adapted (option 5)", "direct": "direct style fit", "cloning": "copying (cloning)",
                "best_rule": "best rule", "best_preset": "best goal preset", "unchanged": "Snoopy unchanged",
                "option2": "model trained for the person (option 2)"}


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 10,
        "axes.labelsize": 9, "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 8, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 5, "font.size": 9, "text.color": TEXT})


def save(fig, folder, name):
    os.makedirs(os.path.join(folder, "plots"), exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(folder, "plots", f"{name}.{ext}"), dpi=150)
    plt.close(fig)


def label(p):
    return POLICY_LABEL.get(p, p.replace("_", " "))


def color(p):
    return POLICY_COLOR.get(p, TEXT2)


def err(center, lo, hi):
    """Error bar lengths [below, above] from an interval; tiny negatives from rounding (e.g. share 0 % with CI
    0-x %) are clipped to 0, NaN to 0."""
    import numpy as np
    c, lo, hi = (np.asarray(v, dtype=float) for v in (center, lo, hi))
    return [np.nan_to_num(np.clip(c - lo, 0, None)), np.nan_to_num(np.clip(hi - c, 0, None))]


def log_n_axis(ax, ns):
    """Log x-axis with plain tick labels at the given numbers of decisions (10, 25, 50, ...)."""
    from matplotlib.ticker import FixedLocator, NullLocator
    ax.set_xscale("log")
    ns = sorted(set(int(n) for n in ns))
    ax.xaxis.set_major_locator(FixedLocator(ns))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(n) for n in ns])


def run_all(funcs, folder):
    """Call every plot function; one failing plot does not stop the others. Returns the names made."""
    setup()
    made = []
    for f in funcs:
        try:
            if f(folder) is not False:
                made.append(f.__name__)
        except Exception as e:  # noqa: BLE001
            print(f"plot {f.__name__} failed: {type(e).__name__}: {e}", flush=True)
    print(f"plots: {len(made)} of {len(funcs)} in {os.path.join(folder, 'plots')}", flush=True)
    return made
