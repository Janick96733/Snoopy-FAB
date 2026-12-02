"""
goal_probes - does the policy change its action with the goal where it should? (D62)

A probe set = decisions (observation, mask, oracle outcome per action) collected once along a
fixed rule's trajectories on validation seeds. For any policy, the actions under each goal are
compared with the oracle's best actions:

  switch_rate              share of decisions where the action differs between the pure goals
  switch_on_disagreement   the same, only on decisions where the pure goals have no common best
                           action (the oracle would switch there)
  acc_<goal>               action is among the oracle's best for that goal (decisions where the
                           actions differ in cost)
  acc_on_disagreement      mean over the pure goals of the accuracy on disagreement decisions

Used by snoopy/train.py at every validation check (cheap: one batch prediction per goal).
"""

from typing import Dict, List

import numpy as np

from snoopy import config as C
from snoopy.obs_builder import GOAL_SLICE
from snoopy.oracle import best_slots, normalized_regret, outcome_matrix

GOALS = list(C.GOAL_PRESETS)
PURE = ("delay", "passenger", "punctuality")
W = {g: np.asarray(w, dtype=float) for g, w in C.GOAL_PRESETS.items()}
SCALES = np.asarray(C.METRIC_SCALES, dtype=float)


def collect(env, seeds, policy) -> List[Dict]:
    """Decisions along `policy`'s trajectories (goal balanced) with oracle outcomes and the
    best rule's action per goal."""
    from snoopy.policies import BestRule
    rule = BestRule()
    recs = []
    for seed in seeds:
        obs, _ = env.reset(options={"scenario_seed": seed, "goal": "balanced"})
        done = False
        while not done:
            mask, ctx = env.action_masks(), env.ctx
            rule_acts = {}
            for g in GOALS:
                env.goal_name = g
                rule_acts[g] = rule.act(obs, mask, ctx, env)
            env.goal_name = "balanced"
            rec = dict(obs=obs.copy(), mask=mask.copy(), outcome=outcome_matrix(env), rule=rule_acts)
            if getattr(env, "style_on", False):
                rec["style_feat"] = env.style_feat.copy()          # style terms per option (RQ2 Study 2)
            recs.append(rec)
            obs, _, term, trunc, _ = env.step(policy.act(obs, mask, ctx, env))
            done = term or trunc
    return recs


def stack(recs) -> Dict:
    return dict(obs=np.stack([r["obs"] for r in recs]).astype(np.float32),
                mask=np.stack([r["mask"] for r in recs]).astype(bool),
                outcome=[r["outcome"] for r in recs],
                rule={g: np.array([r["rule"][g] for r in recs]) for g in GOALS},
                **({"style_feat": np.stack([r["style_feat"] for r in recs])} if recs and "style_feat" in recs[0] else {}))


def style_metrics(model, probes, thetas: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Does the policy follow theta (RQ2 Study 2, T2.0 during training)? For each theta: the style-best
    option per decision = argmax over valid options of theta . style terms. Over all thetas:
      style_acc     share of decisions (style values not all equal) where Snoopy(theta) picks it
      style_follow  same, only where it differs from Snoopy(theta = 0)'s action ("relevant")
      style_switch  share of decisions where Snoopy(theta) acts differently than Snoopy(theta = 0)
    Probes must come from a "style" env (obs with theta as the last values, style_feat recorded)."""
    from snoopy.style import N_TERMS
    from snoopy import config as Cfg
    feat, masks = probes["style_feat"], probes["mask"]

    def acts(theta):
        X = probes["obs"].copy()
        X[:, -N_TERMS:] = np.clip(theta, -Cfg.STYLE["theta_clip"], Cfg.STYLE["theta_clip"]) / Cfg.STYLE["theta_clip"]
        return np.asarray(model.predict(X, deterministic=True, action_masks=masks)[0], dtype=int)
    a0 = acts(np.zeros(N_TERMS))
    acc, fol, sw, rel = [], [], [], []
    for th in thetas.values():
        th = np.asarray(th, dtype=float)
        if not th.any():
            continue
        u = np.where(masks, feat @ th, -np.inf)
        best = u.argmax(1)
        differs = np.array([np.ptp(u[i][masks[i]]) > 1e-9 if masks[i].sum() > 1 else False for i in range(len(u))])
        a = acts(th)
        acc += list((a == best)[differs])
        r = differs & (best != a0)
        fol += list((a == best)[r])
        sw.append(np.mean(a != a0))
        rel.append(r.mean())
    nan = float("nan")
    return dict(style_acc=float(np.mean(acc)) if acc else nan, style_follow=float(np.mean(fol)) if fol else nan,
                style_switch=float(np.mean(sw)) if sw else nan, style_relevant=float(np.mean(rel)) if rel else nan)


def model_actions(model, probes) -> Dict[str, np.ndarray]:
    """Deterministic MaskablePPO actions on the probe set with the goal weights set to each preset."""
    out = {}
    for g in GOALS:
        X = probes["obs"].copy()
        X[:, GOAL_SLICE] = W[g]
        out[g] = np.asarray(model.predict(X, deterministic=True, action_masks=probes["mask"])[0], dtype=int)
    return out


def metrics(acts: Dict[str, np.ndarray], probes) -> Dict[str, float]:
    outcome = probes["outcome"]
    n = len(outcome)
    best = {g: [best_slots(outcome[i], W[g], SCALES) for i in range(n)] for g in GOALS}
    disagree = np.array([all(best[g][i] for g in PURE) and not set.intersection(*[best[g][i] for g in PURE])
                         for i in range(n)])
    switch = np.array([len({int(acts[g][i]) for g in PURE}) > 1 for i in range(n)])
    out = dict(switch_rate=float(switch.mean()) if n else float("nan"),
               switch_on_disagreement=float(switch[disagree].mean()) if disagree.any() else float("nan"),
               disagreement_share=float(disagree.mean()) if n else float("nan"))
    accs_dis = []
    for g in GOALS:
        hit = []
        for i in range(n):
            if normalized_regret(outcome[i], W[g], SCALES, int(acts[g][i])) is not None:
                hit.append(int(acts[g][i]) in best[g][i])
        out[f"acc_{g}"] = float(np.mean(hit)) if hit else float("nan")
        if g in PURE and disagree.any():
            accs_dis.append(np.mean([int(acts[g][i]) in best[g][i] for i in np.flatnonzero(disagree)]))
    out["acc_on_disagreement"] = float(np.mean(accs_dis)) if accs_dis else float("nan")
    return out
