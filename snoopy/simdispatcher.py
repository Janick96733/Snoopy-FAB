"""
simdispatcher - simulated dispatchers for RQ2 Study 2 (D69).

Archetypes are rules on facts known at decision time (snoopy/style.py OptionFacts + time of day and
workload), NOT theta . style terms, so inferring a theta is a real approximation (no circularity).
Every person slips (random valid option) with probability SLIP; parameters vary per person.

  express_first         hold the lower train class; prefer waiting over rerouting; then least extra delay
  passenger_protector   never break a connection; then fewest passenger-minutes (+ personal reroute dislike)
  timetable_keeper      never delay a punctual train (late <= threshold) if avoidable; then least extra delay
  minimal_intervention  reroute only if it saves >= gain minutes against the best wait; else least extra delay
  night_pragmatist      night: never hold freight; peak: fewest passenger-minutes; off-peak: least extra delay
  stressed              busy (open conflicts >= busy): first come, first served; else like passenger_protector
Outside the model:
  random                uniform over valid options
  kpi                   KPI weights w, softmax over the oracle's outcomes (Study 1 type; needs the oracle)
  mixed                 each decision, one of two archetypes (50/50)

play() lets a person resolve scenarios and records decisions (style input with theta = 0, mask, style
terms, choice, time of day, every rule's action); play_scenarios() lets the person resolve whole new
scenarios and returns their own KPI result (T2.8). Seeds per person are deterministic (person_seeds).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from snoopy import config as C
from snoopy import style as ST

ARCHETYPES = ("express_first", "passenger_protector", "timetable_keeper", "minimal_intervention",
              "night_pragmatist", "stressed")
OUTSIDE = ("random", "kpi", "mixed")
CONTEXT_ARCHETYPES = ("night_pragmatist",)          # style changes with time of day
SLIP = 0.10
KPI_BETA = 21.2                                     # kpi persons: Study 1 "normal" noise (85% oracle agreement)
BIG = 1e6


@dataclass
class Person:
    pid: int
    kind: str                         # an archetype or an OUTSIDE kind
    group: str                        # report label, e.g. "express_first", "night_pragmatist-flat", "kpi"
    scenario_kind: str = "stage_b"
    params: Dict = field(default_factory=dict)

    @property
    def context_dependent(self) -> bool:
        return self.kind in CONTEXT_ARCHETYPES


def draw_params(kind: str, rng) -> Dict:
    p = dict(slip=SLIP, reroute_dislike=float(rng.uniform(0, 500)), punctual=int(rng.integers(2, 8)),
             gain=int(rng.integers(5, 21)), busy=int(rng.integers(2, 5)))
    if kind == "kpi":
        p["w"] = [float(x) for x in rng.dirichlet(np.ones(3))]
    if kind == "mixed":
        a, b = rng.choice(len(ARCHETYPES), 2, replace=False)
        p["mix"] = [ARCHETYPES[int(a)], ARCHETYPES[int(b)]]
    return p


def _costs(kind: str, facts, tod: Optional[str], p: Dict) -> np.ndarray:
    """Cost per slot (lower = preferred; inf = invalid)."""
    c = np.full(4, np.inf)
    waits = [o.extra for o in facts if o is not None and not o.reroute]
    best_wait = min(waits) if waits else None
    for k, o in enumerate(facts):
        if o is None:
            continue
        x, r = o.extra, float(o.reroute)
        if kind == "express_first":
            c[k] = 1000 * ST.CLASS_RANK.get(o.train_type, 2) + 10 * r + x
        elif kind in ("passenger_protector", "stressed"):
            c[k] = BIG * o.misses_connection + x * max(o.passengers, 1) + p["reroute_dislike"] * r
        elif kind == "timetable_keeper":
            c[k] = 1000 * (o.late <= p["punctual"] and x > 0) + x + 5 * r
        elif kind == "minimal_intervention":
            gain = (best_wait - x) if best_wait is not None else BIG
            c[k] = x + (0 if not o.reroute or gain >= p["gain"] else BIG)
        elif kind == "night_pragmatist":
            if tod == "night":
                c[k] = 1000 * (o.train_type == "freight") + x
            elif tod == "peak":
                c[k] = x * max(o.passengers, 1)
            else:
                c[k] = x + 5 * r
        else:
            raise ValueError(kind)
    return c


def softmax_choice(outcome, mask, w, beta, rng) -> int:
    """Noisy optimizer (kpi persons): softmax(-beta * cost under w) over the valid options with a finite outcome
    (uniform over the valid options if none has one)."""
    from snoopy.oracle import slot_costs
    c = slot_costs(outcome, w, np.asarray(C.METRIC_SCALES, dtype=float))
    ok = np.asarray(mask, dtype=bool) & ~np.isnan(c)
    p = np.zeros(len(c))
    if not ok.any():
        v = np.asarray(mask, dtype=bool)
        p[v] = 1.0 / v.sum()
    else:
        z = -beta * (c[ok] - c[ok].min())
        e = np.exp(z - z.max())
        p[ok] = e / e.sum()
    return int(rng.choice(len(p), p=p))


def choose(person: Person, facts, mask, tod: Optional[str], busy: bool, rng, outcome=None) -> int:
    """The person's action for one decision (facts: style.option_facts)."""
    valid = np.flatnonzero(mask)
    kind, p = person.kind, person.params
    if kind == "random" or rng.random() < p.get("slip", SLIP):
        return int(rng.choice(valid))
    if kind == "kpi":
        if outcome is None:
            raise ValueError("kpi persons need the oracle's outcome matrix")
        return softmax_choice(outcome, mask, np.asarray(p["w"]), KPI_BETA, rng)
    if kind == "mixed":
        kind = p["mix"][int(rng.random() < 0.5)]
    if kind == "stressed" and busy:
        return next(k for k in ST.FCFS_ORDER if mask[k])
    c = _costs(kind, facts, tod, p)
    best = np.flatnonzero(c == c[valid].min())
    return int(rng.choice(best))


def make_population(counts: Dict[str, int], seed: int = 0) -> List[Person]:
    """counts: group -> number of persons. Groups: an archetype (stage_b), "<archetype>-flat"
    (stage_b_flat), "others-flat" (the non-context archetypes in turn, stage_b_flat), an OUTSIDE kind, or
    "slip<p>" (e.g. "slip0.30": all archetypes in turn, stage_b, slip probability p instead of SLIP; T2.1 vs noise)."""
    rng = np.random.default_rng(seed)
    out = []
    plain = [a for a in ARCHETYPES if a not in CONTEXT_ARCHETYPES]
    for group, n in counts.items():
        for i in range(n):
            slip = None
            if group == "others-flat":
                kind, skind = plain[i % len(plain)], "stage_b_flat"
            elif group.startswith("slip"):
                kind, skind, slip = ARCHETYPES[i % len(ARCHETYPES)], "stage_b", float(group[4:])
            elif group.endswith("-flat"):
                kind, skind = group[:-5], "stage_b_flat"
            else:
                kind, skind = group, "stage_b"
            if kind not in ARCHETYPES + OUTSIDE:
                raise ValueError(f"unknown group {group}")
            params = draw_params(kind, rng)
            if slip is not None:
                params["slip"] = slip
            out.append(Person(pid=len(out), kind=kind, group=group, scenario_kind=skind, params=params))
    return out


def person_seeds(pid: int) -> List[int]:
    """The person's scenario order (simhuman seeds, deterministic per person)."""
    lo, hi = C.SEED_SPLITS["simhuman"]
    return [int(s) for s in np.random.default_rng(20_000 + pid).permutation(np.arange(lo, hi + 1))]


def _rule_actions(obs, mask, ctx, env) -> Dict[str, int]:
    from snoopy.policies import RULES
    return {r.name: int(r().act(obs, mask, ctx, env)) for r in RULES}


def play(person: Person, env, seeds: Sequence[int], n_decisions: int, rng) -> List[Dict]:
    """The person resolves scenarios (in order) until n_decisions are recorded. env: a "style" SnoopyEnv
    (theta = 0) of the person's scenario kind."""
    from snoopy.oracle import outcome_matrix
    recs = []
    for seed in seeds:
        if len(recs) >= n_decisions:
            break
        obs, _ = env.reset(options={"scenario_seed": int(seed), "goal": "balanced"})
        done = False
        while not done and len(recs) < n_decisions:
            mask, ctx = env.action_masks(), env.ctx
            facts = ST.option_facts(ctx, env.table)
            outcome = outcome_matrix(env) if person.kind == "kpi" else None
            a = choose(person, facts, mask, ctx.time_of_day, facts[int(np.flatnonzero(mask)[0])].busy, rng, outcome)
            recs.append(dict(pid=person.pid, seed=int(seed), obs=obs.copy(), mask=mask.copy(),
                             feat=env.style_feat.copy(), choice=int(a), tod=ctx.time_of_day,
                             rules=_rule_actions(obs, mask, ctx, env)))
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
    return recs


def play_scenarios(person: Person, env, seeds: Sequence[int], rng) -> Dict:
    """The person resolves whole scenarios; returns their decisions and their own KPI result per scenario."""
    from snoopy.metrics import METRIC_NAMES
    from snoopy.oracle import outcome_matrix
    decisions, results = [], []
    for seed in seeds:
        obs, _ = env.reset(options={"scenario_seed": int(seed), "goal": "balanced"})
        done = False
        while not done:
            mask, ctx = env.action_masks(), env.ctx
            facts = ST.option_facts(ctx, env.table)
            outcome = outcome_matrix(env) if person.kind == "kpi" else None
            a = choose(person, facts, mask, ctx.time_of_day, facts[int(np.flatnonzero(mask)[0])].busy, rng, outcome)
            decisions.append(dict(pid=person.pid, seed=int(seed), obs=obs.copy(), mask=mask.copy(),
                                  feat=env.style_feat.copy(), choice=int(a), tod=ctx.time_of_day,
                                  rules=_rule_actions(obs, mask, ctx, env)))
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        results.append(dict(seed=int(seed), metrics=[info["final_metrics"][k] for k in METRIC_NAMES],
                            failed=int(info["unsolvable"] + info["truncated"] + info["invalid_action"])))
    return dict(decisions=decisions, results=results)


def collect_person(person: Person, envs: Dict[str, object], n_fit: int, n_held: int, n_scen: int) -> Dict:
    """All data of one person: n_fit observed decisions, n_held held-back decisions on later scenarios,
    and n_scen whole new scenarios (T2.8). envs: scenario kind -> "style" SnoopyEnv."""
    rng = np.random.default_rng(10_000 + person.pid)
    seq = person_seeds(person.pid)
    env = envs[person.scenario_kind]
    fit = play(person, env, seq, n_fit, rng)
    k = seq.index(fit[-1]["seed"]) + 1
    held = play(person, env, seq[k:], n_held, rng) if n_held else []
    k2 = seq.index(held[-1]["seed"]) + 1 if held else k
    scen = play_scenarios(person, env, seq[k2:k2 + n_scen], rng) if n_scen else dict(decisions=[], results=[])
    return dict(person=person, fit=fit, held=held, scen_seeds=seq[k2:k2 + n_scen], scenarios=scen)


def reference_persons(counts: Dict[str, int]) -> Dict[str, Person]:
    """The first stage_b person of every archetype (option 2 reference, train_ppo MODE "style_person")."""
    out = {}
    for p in make_population(counts):
        if p.kind in ARCHETYPES and p.group == p.kind and p.kind not in out:
            out[p.kind] = p
    return out


def stack(recs: List[Dict]) -> Dict:
    return dict(obs=np.stack([r["obs"] for r in recs]).astype(np.float32),
                mask=np.stack([r["mask"] for r in recs]).astype(bool),
                feat=np.stack([r["feat"] for r in recs]).astype(float),
                choice=np.array([r["choice"] for r in recs], dtype=int),
                tod=np.array([r["tod"] for r in recs]),
                rules={k: np.array([r["rules"][k] for r in recs]) for k in recs[0]["rules"]})
