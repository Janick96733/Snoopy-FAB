"""
evaluate - run a policy through SnoopyEnv on fixed seeds and goals, optionally execute the
final plan in Flatland, and score it under every goal (master, Evaluation protocol).

Goal cost of an episode = w . (final metrics / METRIC_SCALES); lower is better. Rules ignore
the goal, so a goal-independent policy runs each seed once and is scored under all goals.

Goals: a list of preset names (default: all presets) or a dict {name: weights} for any mix (RQ2).
A non-preset goal is passed to the env as weights; rules then use their "balanced" choice.
"""

import json
from typing import Dict, Iterable, List, Sequence, Union

import numpy as np

from snoopy import config as C
from snoopy.adapter import execute_in_flatland
from snoopy.metrics import run_metrics, METRIC_NAMES, MISSING_DELAY


def goal_cost(metrics_vec, goal_w) -> float:
    return float(sum(w * v / s for w, v, s in zip(goal_w, metrics_vec, C.METRIC_SCALES)))


def goal_table(goals: Union[None, Sequence[str], Dict[str, Sequence[float]]]) -> Dict[str, tuple]:
    if goals is None:
        return {g: tuple(w) for g, w in C.GOAL_PRESETS.items()}
    if isinstance(goals, dict):
        return {g: tuple(w) for g, w in goals.items()}
    return {g: tuple(C.GOAL_PRESETS[g]) for g in goals}


def run_episode(env, policy, seed: int, goal: str, flatland: bool = True, goal_w=None, theta=None) -> Dict:
    """theta: style vector for a "style" env (RQ2 Study 2); None = the env's default (zeros)."""
    env_goal = goal if goal in C.GOAL_PRESETS or goal_w is None else list(goal_w)
    opts = {"scenario_seed": seed, "goal": env_goal}
    if theta is not None:
        opts["theta"] = list(theta)
    obs, info = env.reset(seed=seed, options=opts)
    done = False
    counts = [0, 0, 0, 0]                            # WAIT_A, WAIT_B, REROUTE_A, REROUTE_B
    style_return = 0.0                               # sum of theta . style terms (style env, else 0)
    while not done:
        a = policy.act(obs, env.action_masks(), env.ctx, env)
        counts[int(a)] += 1
        obs, r, term, trunc, info = env.step(a)
        style_return += info.get("style_reward", 0.0)
        done = term or trunc
    row = dict(policy=policy.name, seed=seed, goal=goal, n_decisions=info["n_decisions"],
               n_wait=counts[0] + counts[1], n_reroute=counts[2] + counts[3],
               unsolvable=info["unsolvable"], truncated=info["truncated"], invalid=info["invalid_action"],
               episode_reward=info["episode_reward"], style_return=style_return,
               n_disruptions=info.get("n_disruptions", 0))
    plan = [info["final_metrics"][k] for k in METRIC_NAMES]
    row.update({f"plan_{k}": v for k, v in zip(METRIC_NAMES, plan)})
    if flatland:
        execute_in_flatland(env.mgr)
        run = run_metrics(env.mgr.timetable, env.mgr.train_infos)
        row.update({f"run_{k}": v for k, v in zip(METRIC_NAMES, run.vector())})
        row["run_missed_connections"] = run.missed_connections
        row["arrived_all"] = all(s.actual_arrival is not None for s in env.mgr.timetable.schedules.values())
        row["run_train_delays"] = json.dumps(train_delays(env.mgr.timetable))   # per train, for distributions
        row["n_trains"] = len(env.mgr.timetable.schedules)
    return row


def train_delays(timetable) -> List[int]:
    """Delay at the destination per train of a Flatland run (MISSING_DELAY if it never arrived)."""
    return [MISSING_DELAY if s.actual_arrival is None else max(0, int(s.actual_arrival - s.original_planned_arrival))
            for _, s in sorted(timetable.schedules.items())]


def evaluate(env, policy, seeds: Iterable[int], goals=None, flatland: bool = True, theta=None) -> List[Dict]:
    """Rows per (seed, goal). Goal-independent policies run once per seed (scored for every goal).
    theta (style env): the episode reward then includes the style reward; cost stays the KPI cost."""
    table = goal_table(goals)
    names = list(table)
    rows = []
    for seed in seeds:
        if policy.uses_goal:
            runs = [run_episode(env, policy, seed, g, flatland, table[g], theta) for g in names]
        else:
            base = run_episode(env, policy, seed, names[0], flatland, table[names[0]], theta)
            runs = [dict(base, goal=g) for g in names]
        for r in runs:
            src = "run" if flatland else "plan"
            r["cost"] = goal_cost([r[f"{src}_{k}"] for k in METRIC_NAMES], table[r["goal"]])
            rows.append(r)
    return rows
