"""
rq1_analysis - RQ1 tests computed from the raw data of a results folder (episodes.csv, decisions.pkl).

Every function returns (report lines, {table name: DataFrame}); tools/evaluate_rq1.py writes the lines to
report.md and the tables to tables/<name>.csv, which tools/plot_rq1.py reads.

  episodes   T1.1 learning curves (H1.3) · T1.2 vs best rule (H1.1) · T1.3 goals -> strategies (H1.2)
             T1.7 plan vs run · T1.10 stronger baselines (B9, R1-R3)
  decisions  T1.4 held-out situation (H1.4) with equivalence test · T1.5 counterfactual flips with CIs
             T1.6 / T1.12 freight held by time of day incl. passenger rule B6 and tests
             T1.11 same situation, different goal · decision time
"""

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from snoopy import config as C
from snoopy import stats as S
from snoopy.metrics import METRIC_NAMES
from snoopy.obs_builder import GOAL_SLICE

GOALS = list(C.GOAL_PRESETS)
PURE = {"delay": "delay", "passenger": "pax_delay", "punctuality": "late_trains"}   # goal -> its metric
W = {g: np.asarray(w, dtype=float) for g, w in C.GOAL_PRESETS.items()}
SCALES = np.asarray(C.METRIC_SCALES, dtype=float)
ALPHA = 0.05
TOST_MARGIN = 0.05                 # T1.4 / T1.13: holdout within +-5 points of the full models
REFERENCES = ("B8_best_rule", "B9_tuned_score", "R1_default", "R2_oracle", "R3_compromise")   # T1.10
FLIP_PROBES = [("passengers A↔B", [(1, 10)], ("passenger",)),
               ("connection A↔B (transfer pax, slack, frequency)", [(2, 11), (3, 12), (4, 13)], ("passenger",)),
               ("current delay A↔B", [(0, 9)], ("punctuality",)),
               ("buffer to other trains A↔B", [(6, 15)], ("delay",))]
TODS = ("night", "offpeak", "peak")
FREIGHT_POLICIES = ("B6_passenger_rule", "B8_best_rule", "B9_tuned_score", "R1_default")


def cost_under(df, g):
    return (df[[f"run_{m}" for m in METRIC_NAMES]].to_numpy() / SCALES) @ W[g]


def pool_snoopy(df: pd.DataFrame, models: Sequence[str], name: str = "Snoopy") -> pd.DataFrame:
    """Mean over the training seeds per (seed, goal)."""
    sn = df[df.policy.isin(models)]
    num = ["cost"] + [f"{s}_{m}" for s in ("run", "plan") for m in METRIC_NAMES if f"{s}_{m}" in df.columns]
    pooled = sn.groupby(["seed", "goal"], as_index=False)[num].mean()
    pooled["policy"] = name
    return pooled


def _pairs(df, pooled, ref, g):
    s = pooled[pooled.goal == g].sort_values("seed")
    b = df[(df.policy == ref) & (df.goal == g)].sort_values("seed")
    common = sorted(set(s.seed) & set(b.seed))
    return (s.set_index("seed").loc[common, "cost"].to_numpy(), b.set_index("seed").loc[common, "cost"].to_numpy())


# ---------------- episodes ----------------

def t11_learning(val: Dict[str, pd.DataFrame]):
    rows, best = [], {}
    for g in GOALS:
        vals = [v[f"ratio_{g}"].min() for v in val.values() if f"ratio_{g}" in v]
        best[g] = float(np.mean(vals)) if vals else float("nan")
    for m, v in val.items():
        for _, r in v.iterrows():
            rows.append(dict(model=m, step=r["step"], **{g: r.get(f"ratio_{g}", np.nan) for g in GOALS}))
    ok = min(best.values()) < 1 if best else False
    L = ["## T1.1 Learning curves (validation)", "",
         "Best validation ratio (mean over seeds; < 1 = better than the best rule): "
         + ", ".join(f"{g} {v:.3f}" for g, v in best.items()) + ".",
         f"H1.3 gate (passes the best-rule line for ≥ 1 goal): **{'PASS' if ok else 'FAIL'}**. Plot: plots/rq1_learning_curves.", ""]
    return L, {"learning_curves": pd.DataFrame(rows)}


def t12_vs_best_rule(df, pooled, models, rng, n_test):
    full = pd.concat([df, pooled], ignore_index=True)
    mean = full.groupby(["policy", "goal"])["cost"].mean()
    sn = df[df.policy.isin(models)]
    L = ["## T1.2 Snoopy vs the best rule (test seeds, Flatland run)", "",
         f"{n_test} test seeds; Snoopy = mean over {len(models)} training seeds per episode. Cost = w · (run metrics / "
         "scales), lower is better. Gap closed = (best rule − Snoopy) / (best rule − oracle R2). Wilcoxon signed-rank on "
         "paired seeds, Holm over the four goals, rank-biserial r > 0 = Snoopy better, 95% bootstrap CI of the mean "
         "difference, share of scenarios where Snoopy is better / worse.", "",
         "| Goal | random | best rule | Snoopy | Snoopy per seed | ratio | gap closed | diff (CI) | r | better / worse | p (Holm) |",
         "|---|" + "---|" * 10]
    tests = [S.paired(*_pairs(df, pooled, "B8_best_rule", g), rng) for g in GOALS]
    adj = S.holm([t["p"] for t in tests])
    wins, rows = [], []
    for g, t, pa in zip(GOALS, tests, adj):
        br, orc, sm = mean[("B8_best_rule", g)], mean.get(("R2_oracle", g), np.nan), mean[("Snoopy", g)]
        per = [sn[(sn.policy == m) & (sn.goal == g)]["cost"].mean() for m in models]
        gap = (br - sm) / (br - orc) if br != orc else float("nan")
        if g in PURE and pa < ALPHA and t["diff"] < 0:
            wins.append(g)
        rows.append(dict(goal=g, best_rule=br, snoopy=sm, snoopy_sd=float(np.std(per)), ratio=sm / br, gap_closed=gap,
                         diff=t["diff"], lo=t["lo"], hi=t["hi"], r=t["r"], better=t["better"], worse=t["worse"], p_holm=pa,
                         **{f"snoopy_{m}": v for m, v in zip(models, per)}))
        L.append(f"| {g} | {mean.get(('B0_random', g), np.nan):.3f} | {br:.3f} | **{sm:.3f}** | {np.mean(per):.3f} ± "
                 f"{np.std(per):.3f} | {sm / br:.3f} | {gap:.0%} | {t['diff']:+.3f} ({t['lo']:+.3f}, {t['hi']:+.3f}) | "
                 f"{t['r']:+.2f} | {t['better']:.0%} / {t['worse']:.0%} | {pa:.2g} |")
    per_seed = []
    for m in models:
        ps = []
        for g in GOALS:
            s = sn[(sn.policy == m) & (sn.goal == g)].sort_values("seed")["cost"].to_numpy()
            b = df[(df.policy == "B8_best_rule") & (df.goal == g)].sort_values("seed")["cost"].to_numpy()
            ps.append(S.paired(s, b, rng)["p"] if len(s) == len(b) else np.nan)
        per_seed.append(f"{m}: " + ", ".join(f"{g} p={p:.1g}" for g, p in zip(GOALS, ps)))
    L += ["", f"H1.1 (significantly better than the best rule for ≥ 2 of 3 goals): **{'PASS' if len(wins) >= 2 else 'FAIL'}** "
          f"({', '.join(wins) or 'none'}).", "", "Each training seed alone vs the best rule (Wilcoxon, unadjusted): "
          + "; ".join(per_seed) + ".", "",
          "All policies, mean cost per goal (unresolved = unsolvable / truncated / invalid episodes):", "",
          "| Policy | " + " | ".join(GOALS) + " | unresolved | not all arrived |", "|---|" + "---|" * (len(GOALS) + 2)]
    allp = []
    for p in sorted(full.policy.unique()):
        sub = df[df.policy == p] if p != "Snoopy" else sn
        bad = (sub.unsolvable | sub.truncated | sub.invalid).mean() if len(sub) else float("nan")
        arr = (~sub.arrived_all.astype(bool)).mean() if len(sub) and "arrived_all" in sub else float("nan")
        allp.append(dict(policy=p, unresolved=bad, not_all_arrived=arr, **{g: mean.get((p, g), np.nan) for g in GOALS}))
        L.append(f"| {p} | " + " | ".join(f"{mean.get((p, g), float('nan')):.3f}" for g in GOALS) + f" | {bad:.1%} | {arr:.1%} |")
    L.append("")
    return L, {"t12_vs_best_rule": pd.DataFrame(rows), "all_policies": pd.DataFrame(allp)}


def t13_goal_matrix(pooled, rng):
    L = ["## T1.3 Different goals, different strategies", "",
         "Rows: Snoopy given goal g; columns: its episodes scored under goal h (mean cost). The diagonal should be the "
         "lowest value in its column (✓).", "", "| Snoopy given \\ scored under | " + " | ".join(GOALS) + " |",
         "|---|" + "---|" * len(GOALS)]
    M = {(g, h): float(cost_under(pooled[pooled.goal == g], h).mean()) for g in GOALS for h in GOALS}
    for g in GOALS:
        cells = []
        for h in GOALS:
            ok = g == h and all(M[(g, h)] <= M[(k, h)] + 1e-12 for k in GOALS)
            cells.append(f"{M[(g, h)]:.3f}" + (" ✓" if ok else ""))
        L.append(f"| {g} | " + " | ".join(cells) + " |")
    L += ["", "Paired test on each goal's own metric: Snoopy(goal) vs Snoopy(other pure goal), Wilcoxon, Holm over the "
          "6 tests.", "", "| Goal | metric | vs | mean (goal) | mean (other) | r | p (Holm) |", "|---|---|---|---|---|---|---|"]
    rows, ps = [], []
    for g, m in PURE.items():
        a = pooled[pooled.goal == g].sort_values("seed")[f"run_{m}"].to_numpy()
        for o in PURE:
            if o != g:
                b = pooled[pooled.goal == o].sort_values("seed")[f"run_{m}"].to_numpy()
                t = S.paired(a, b, rng)
                rows.append((g, m, o, a.mean(), b.mean(), t))
                ps.append(t["p"])
    adj = S.holm(ps)
    ok_goals = {g: True for g in PURE}
    out = []
    for (g, m, o, am, bm, t), pa in zip(rows, adj):
        ok_goals[g] &= pa < ALPHA and t["diff"] < 0
        out.append(dict(goal=g, metric=m, vs=o, mean_goal=am, mean_other=bm, r=t["r"], p_holm=pa))
        L.append(f"| {g} | {m} | {o} | {am:.2f} | {bm:.2f} | {t['r']:+.2f} | {pa:.2g} |")
    n_ok = sum(ok_goals.values())
    L += ["", f"H1.2 (own metric significantly better than under both other goals for ≥ 2 of 3 goals): "
          f"**{'PASS' if n_ok >= 2 else 'FAIL'}** ({', '.join(g for g, v in ok_goals.items() if v) or 'none'}). "
          "Plots: plots/rq1_goal_matrix, plots/rq1_tradeoff.", ""]
    mat = pd.DataFrame([dict(given=g, scored=h, cost=M[(g, h)]) for g in GOALS for h in GOALS])
    return L, {"goal_matrix": mat, "own_metric_tests": pd.DataFrame(out)}


def t17_plan_run(df):
    L = ["## T1.7 Plan vs run", "",
         "Fully resolved episodes only; mean |run − plan| per metric. If Snoopy's gap is clearly larger when it reroutes "
         "than when it only waits (or larger than the rules'), it may exploit plan-model errors.", "",
         "| Policy | episodes | with reroute | |Δ delay| | |Δ pax_delay| | |Δ late_trains| | share plan ≠ run |",
         "|---|---|---|---|---|---|---|"]
    ok = ~(df.unsolvable | df.truncated | df.invalid)
    rows = []
    for p in sorted(df.policy.unique()):
        for label in ("all", "reroute", "wait only"):
            sub = df[ok & (df.policy == p)]
            if label == "reroute":
                sub = sub[sub.n_reroute > 0]
            elif label == "wait only":
                sub = sub[sub.n_reroute == 0]
            if (label != "all" and not p.startswith("Snoopy")) or not len(sub):
                continue
            gaps = [float(np.abs(sub[f"run_{m}"] - sub[f"plan_{m}"]).mean()) for m in METRIC_NAMES]
            diff = float((np.abs(sub[[f"run_{m}" for m in METRIC_NAMES]].to_numpy()
                                 - sub[[f"plan_{m}" for m in METRIC_NAMES]].to_numpy()).sum(axis=1) > 1e-9).mean())
            rows.append(dict(policy=p, subset=label, episodes=len(sub), gap_delay=gaps[0], gap_pax=gaps[1],
                             gap_late=gaps[2], share_differs=diff))
            L.append(f"| {p} | {len(sub)} | {label} | {gaps[0]:.3f} | {gaps[1]:.2f} | {gaps[2]:.3f} | {diff:.1%} |")
    L.append("")
    return L, {"plan_vs_run": pd.DataFrame(rows)}


def t110_baselines(df, pooled, rng):
    """Snoopy vs the best rule, the tuned heuristic B9 and the references R1-R3; Holm over the goals per reference."""
    refs = [r for r in REFERENCES if r in set(df.policy)]
    L = ["## T1.10 Stronger baselines", "",
         "Snoopy (mean over training seeds) vs each reference on the same test seeds. B9 = weighted score of facts "
         "about the held train that are all in Snoopy's input (no option costs), may reroute, weights tuned per goal on "
         "validation seeds (D79): learned vs hand-tuned with the same information; R1-R3 use solver outcomes. "
         "Ratio < 1 = Snoopy better. Wilcoxon, Holm over the four goals per reference.", "",
         "| Reference | Goal | reference | Snoopy | ratio | diff (CI) | better / worse | p (Holm) |",
         "|---|---|---|---|---|---|---|---|"]
    rows = []
    for ref in refs:
        tests = [S.paired(*_pairs(df, pooled, ref, g), rng) for g in GOALS]
        adj = S.holm([t["p"] for t in tests])
        for g, t, pa in zip(GOALS, tests, adj):
            a, b = _pairs(df, pooled, ref, g)
            rows.append(dict(reference=ref, goal=g, ref_cost=b.mean(), snoopy=a.mean(), ratio=a.mean() / b.mean(),
                             diff=t["diff"], lo=t["lo"], hi=t["hi"], better=t["better"], worse=t["worse"], p_holm=pa))
            L.append(f"| {ref} | {g} | {b.mean():.3f} | {a.mean():.3f} | {a.mean() / b.mean():.3f} | {t['diff']:+.3f} "
                     f"({t['lo']:+.3f}, {t['hi']:+.3f}) | {t['better']:.0%} / {t['worse']:.0%} | {pa:.2g} |")
    if "B9_tuned_score" not in refs:
        L += ["", "B9 missing: tune it first (tools/tune_heuristic.py)."]
    L += ["", "Plot: plots/rq1_main_result.", ""]
    return L, {"t110_references": pd.DataFrame(rows)}


# ---------------- decisions ----------------

def _correct(recs, name):
    """Per decision where the actions differ under its goal: 1 if `name`'s action is in the oracle's best set."""
    from snoopy.oracle import best_slots, normalized_regret
    out = {}
    for i, r in enumerate(recs):
        if name not in r["acts"]:
            continue
        k = r["acts"][name]
        rr = normalized_regret(r["outcome"], W[r["goal"]], SCALES, k)
        if rr is None:
            continue
        out[i] = (float(k in best_slots(r["outcome"], W[r["goal"]], SCALES)), rr)
    return out


def _random_score(recs):
    from snoopy.oracle import best_slots, normalized_regret
    acc, reg = [], []
    for r in recs:
        valid = np.flatnonzero(r["mask"])
        rs = [normalized_regret(r["outcome"], W[r["goal"]], SCALES, k) for k in valid]
        if rs[0] is None:
            continue
        best = best_slots(r["outcome"], W[r["goal"]], SCALES)
        acc.append(np.mean([k in best for k in valid]))
        reg.append(np.mean(rs))
    return float(np.mean(acc)) if acc else float("nan"), float(np.mean(reg)) if reg else float("nan")


def t14_holdout(recs, models, holdouts, rng):
    L = ["### T1.4 Held-out situation: both trains with a tight connection", ""]
    sit = [r for r in recs if r["situation"]]
    rest = [r for r in recs if not r["situation"]]
    if not holdouts:
        return L + ["No holdout run found (train with MODE = \"holdout\" in tools/train_ppo.py).", ""], {}
    L += [f"{len(sit)} decisions in the situation ({len(sit) / max(len(recs), 1):.0%}). The holdout models never saw them "
          "in training (default solver resolved them). Accuracy = action in the oracle's best set; regret 0 = oracle, "
          "1 = worst (decisions where the actions differ). 95% Wilson CIs.", "",
          "| Policy | situation: accuracy (CI) | regret | n | other decisions: accuracy | regret |", "|---|---|---|---|---|---|"]
    rows, res = [], {}
    names = list(holdouts) + list(models) + [n for n in ("B8_best_rule", "B9_tuned_score", "B6_passenger_rule",
                                                        "R1_default")
                                               if any(n in r["acts"] for r in recs[:50])]
    for name in names:
        c1, c2 = _correct(sit, name), _correct(rest, name)
        a1 = np.mean([v[0] for v in c1.values()]) if c1 else np.nan
        g1 = np.mean([v[1] for v in c1.values()]) if c1 else np.nan
        a2 = np.mean([v[0] for v in c2.values()]) if c2 else np.nan
        g2 = np.mean([v[1] for v in c2.values()]) if c2 else np.nan
        lo, hi = S.wilson(int(sum(v[0] for v in c1.values())), len(c1))
        res[name] = (a1, c1)
        rows.append(dict(policy=name, acc_situation=a1, lo=lo, hi=hi, regret_situation=g1, n=len(c1), acc_other=a2,
                         regret_other=g2))
        L.append(f"| {name} | {a1:.1%} ({lo:.1%}–{hi:.1%}) | {g1:.3f} | {len(c1)} | {a2:.1%} | {g2:.3f} |")
    ra1, rg1 = _random_score(sit)
    ra2, rg2 = _random_score(rest)
    rows.append(dict(policy="random (expected)", acc_situation=ra1, regret_situation=rg1, acc_other=ra2, regret_other=rg2))
    L.append(f"| random (expected) | {ra1:.1%} | {rg1:.3f} | | {ra2:.1%} | {rg2:.3f} |")
    ho = float(np.mean([res[h][0] for h in holdouts]))
    fu = float(np.mean([res[m][0] for m in models]))
    br = res.get("B8_best_rule", (np.nan,))[0]
    common = sorted(set.intersection(*[set(res[n][1]) for n in list(holdouts) + list(models)]))
    a = [np.mean([res[h][1][i][0] for h in holdouts]) for i in common]
    b = [np.mean([res[m][1][i][0] for m in models]) for i in common]
    tost = S.tost_paired(a, b, TOST_MARGIN, rng)
    gen = ho >= br + 0.05 and ho >= fu - 0.05
    L += ["", f"H1.4 (held-out): holdout models ≥ best rule + 5 points and within 5 points of the full models on the "
          f"situation: **{'PASS' if gen else 'FAIL'}** (holdout {ho:.1%} = mean of {len(holdouts)}, full {fu:.1%}, best rule "
          f"{br:.1%}).", "",
          f"T1.13 equivalence test (TOST, margin ±{TOST_MARGIN:.0%}, paired per decision, n = {tost['n']}): difference "
          f"holdout − full {tost['diff']:+.1%}, 90% CI ({tost['lo']:+.1%}, {tost['hi']:+.1%}), p = {tost['p']:.3g} → "
          f"**{'equivalent' if tost['equivalent'] else 'not shown equivalent'}**.", ""]
    return L, {"t14_holdout": pd.DataFrame(rows), "t14_tost": pd.DataFrame([tost])}


def t15_flips(recs, pols, rng):
    """pols: loaded SnoopyPolicy objects (the final models)."""
    X = np.stack([r["obs"] for r in recs]).astype(np.float32)
    M = np.stack([r["mask"] for r in recs]).astype(bool)
    L = ["### T1.5 Counterfactual flips", "",
         "Swap one fact between train A and train B in the input (everything else fixed), set the goal weights to each "
         "preset, and count how often the action changes (only decisions where the swapped values differ; mean over the "
         "final models; 95% bootstrap CI over decisions). The flip rate should be highest under the goal that cares about "
         "the fact (✓). There is no oracle reference rate: a swapped input is not a real situation.", "",
         "| Fact swapped | n | " + " | ".join(GOALS) + " | expected | ✓ |", "|---|---|" + "---|" * len(GOALS) + "---|---|"]
    rows, n_ok = [], 0
    for label, pairs, expected in FLIP_PROBES:
        cells = []
        Xs = X.copy()
        for i, j in pairs:
            Xs[:, [i, j]] = X[:, [j, i]]
        sel = np.any(np.abs(Xs - X) > 1e-6, axis=1)
        rates = {}
        for g in GOALS:
            A, B = X[sel].copy(), Xs[sel].copy()
            A[:, GOAL_SLICE] = W[g]
            B[:, GOAL_SLICE] = W[g]
            flips = np.mean([p.act_batch(A, M[sel]) != p.act_batch(B, M[sel]) for p in pols], axis=0) if sel.any() \
                else np.array([])
            lo, hi = S.boot_mean_ci(flips, rng)
            rates[g] = float(flips.mean()) if len(flips) else float("nan")
            rows.append(dict(fact=label, goal=g, n=int(sel.sum()), rate=rates[g], lo=lo, hi=hi,
                             expected=",".join(expected)))
            cells.append(f"{rates[g]:.1%} ({lo:.0%}–{hi:.0%})")
        pure = {g: rates[g] for g in PURE}
        ok = max(pure, key=pure.get) in expected
        n_ok += ok
        L.append(f"| {label} | {int(sel.sum())} | " + " | ".join(cells) + f" | {', '.join(expected)} | {'✓' if ok else '✗'} |")
    L += ["", f"Right feature for the right goal in {n_ok} of {len(FLIP_PROBES)} probes. Plot: plots/rq1_flips.", ""]
    return L, {"t15_flips": pd.DataFrame(rows)}


def _held(k, r):
    return (k in (0, 2)) == (r["type_a"] == "freight")


def t16_freight_by_tod(recs, models):
    """T1.6 + T1.12: share of freight trains held by time of day; Snoopy, oracle and rules incl. the passenger rule
    B6 (control: 'hold the train with fewer passengers'). Wilson CIs, chi-square over the three times of day."""
    from snoopy.oracle import best_slots
    pols = ["Snoopy", "oracle"] + [p for p in FREIGHT_POLICIES if any(p in r["acts"] for r in recs[:50])]
    L = ["### T1.6 / T1.12 Adaptation under a fixed goal: share of freight trains held, by time of day", "",
         "Decisions with exactly one freight train. Snoopy = final models (mean), oracle = share of its best actions that "
         "hold the freight train. B6 (passenger rule) is the control: it holds the train with fewer passengers, so it "
         "shows how much of a time-of-day pattern follows from passenger numbers alone. 95% Wilson CI; p = chi-square "
         "test night / off-peak / peak.", "",
         "| Goal | policy | " + " | ".join(TODS) + " | p (time of day) |", "|---|---|" + "---|" * len(TODS) + "---|"]
    rows = []
    for g in GOALS:
        for pol in pols:
            cells, counts = [], np.zeros((2, len(TODS)))
            for j, tod in enumerate(TODS):
                sub = [r for r in recs if r["goal"] == g and r["tod"] == tod and
                       (r["type_a"] == "freight") != (r["type_b"] == "freight")]
                if pol == "Snoopy":
                    v = [np.mean([_held(r["acts"][m], r) for m in models]) for r in sub]
                elif pol == "oracle":
                    v = [np.mean([_held(k, r) for k in best_slots(r["outcome"], W[g], SCALES)] or [np.nan]) for r in sub]
                    v = [x for x in v if not np.isnan(x)]
                else:
                    v = [float(_held(r["acts"][pol], r)) for r in sub if pol in r["acts"]]
                k, n = float(np.sum(v)), len(v)
                counts[:, j] = (k, n - k)
                lo, hi = S.wilson(k, n)                 # Snoopy: fractional count (mean over models)
                share = k / n if n else np.nan
                rows.append(dict(goal=g, policy=pol, tod=tod, n=n, share=share, lo=lo, hi=hi))
                cells.append(f"{share:.0%} ({lo:.0%}–{hi:.0%}, n={n})" if n else "–")
            p = S.chi2_2xk(np.round(counts))["p"]
            for r in rows[-len(TODS):]:
                r["p_tod"] = p
            L.append(f"| {g} | {pol} | " + " | ".join(cells) + f" | {p:.2g} |")
    L += ["", "Plot: plots/rq1_freight_by_tod.", ""]
    return L, {"t16_freight_by_tod": pd.DataFrame(rows)}


def t111_goal_switch(recs, models):
    """Same decision, Snoopy asked under each goal (acts_goal) vs the oracle's best actions under each goal."""
    from snoopy.oracle import best_slots
    multi = [r for r in recs if r["mask"].sum() >= 2 and "acts_goal" in r]
    L = ["### T1.11 Same situation, different goal", "",
         f"{len(multi)} decisions with ≥ 2 valid options. Each final model is asked under every goal on the same "
         "decision (only the goal input changes). Share of decisions where the action differs between two goals; oracle = "
         "share where the best actions under the two goals have nothing in common.", "",
         "| Goal pair | Snoopy (mean over models) | oracle |", "|---|---|---|"]
    rows = []
    for i, g in enumerate(GOALS):
        for h in GOALS[i + 1:]:
            s = float(np.mean([np.mean([r["acts_goal"][m][g] != r["acts_goal"][m][h] for m in models]) for r in multi]))
            o = float(np.mean([not (best_slots(r["outcome"], W[g], SCALES) & best_slots(r["outcome"], W[h], SCALES))
                               for r in multi]))
            rows.append(dict(goal_a=g, goal_b=h, snoopy=s, oracle=o))
            L.append(f"| {g} vs {h} | {s:.1%} | {o:.1%} |")

    def feats(r, k):
        a_held = k in (0, 2)
        o = r["obs"]
        f = dict(reroute=float(k >= 2))
        if o[0] != o[9]:
            f["holds_more_delayed"] = float(a_held == (o[0] > o[9]))
        if o[1] != o[10]:
            f["holds_more_passengers"] = float(a_held == (o[1] > o[10]))
        if (r["type_a"] == "freight") != (r["type_b"] == "freight"):
            f["holds_freight"] = float(_held(k, r))
        return f
    keys = ("reroute", "holds_more_delayed", "holds_more_passengers", "holds_freight")
    L += ["", "Behaviour profile on the same decisions: share of decisions where the chosen action reroutes / holds the "
          "more delayed train / holds the train with more passengers / holds the freight train (where defined).", "",
          "| Goal | who | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    prof = []
    for g in GOALS:
        for who in ("Snoopy", "oracle"):
            acc = {k: [] for k in keys}
            for r in multi:
                if who == "Snoopy":
                    fs = [feats(r, r["acts_goal"][m][g]) for m in models]
                else:
                    best = best_slots(r["outcome"], W[g], SCALES)
                    if not best:
                        continue
                    fs = [feats(r, k) for k in best]
                for k in keys:
                    v = [f[k] for f in fs if k in f]
                    if v:
                        acc[k].append(np.mean(v))
            row = {k: float(np.mean(v)) if v else np.nan for k, v in acc.items()}
            prof.append(dict(goal=g, who=who, **row))
            L.append(f"| {g} | {who} | " + " | ".join(f"{row[k]:.1%}" for k in keys) + " |")
    L += ["", "Plots: plots/rq1_goal_switch, plots/rq1_behaviour_profile.", ""]
    return L, {"t111_disagreement": pd.DataFrame(rows), "t111_profile": pd.DataFrame(prof)}


def decision_time(recs):
    t = [r["time_ms"] for r in recs if "time_ms" in r]
    if not t:
        return [], {}
    names = sorted({k for d in t for k in d})
    rows = []
    L = ["### Decision time", "", "Milliseconds per decision on one CPU core (median, 90th percentile). Snoopy = one "
         "forward pass; R2 = simulate every option to the end with the default solver.", "",
         "| Policy | median ms | p90 ms | n |", "|---|---|---|---|"]
    for n in names:
        v = np.array([d[n] for d in t if n in d])
        rows.append(dict(policy=n, median_ms=float(np.median(v)), p90_ms=float(np.percentile(v, 90)), n=len(v)))
        L.append(f"| {n} | {np.median(v):.2f} | {np.percentile(v, 90):.2f} | {len(v)} |")
    L.append("")
    return L, {"decision_time": pd.DataFrame(rows)}
