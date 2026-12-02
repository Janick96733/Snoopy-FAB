"""
generator - seeded test scenarios on any map (Stage A, D17).

A scenario = which trains run, when they depart and their type/passengers.
The same (kind, seed) always gives the same scenario, so a case named in a
harness report can be opened in the GUI.

Kinds:
  head_on  trains 0 and 1 both depart at step 1 (a head-on on test_map_s17)
  planted  two trains timed so they are on a shared cell at the same step;
           the planted conflict is computed with plain route arithmetic,
           independent of the conflict code it is used to test
  random   random subset of trains, departures and train types
  clean    no conflict possible (trains one after another, or disjoint routes)
  stage_b  training scenarios (D17, D42): conflict-free official timetable,
           targeted start delays that plant 1-3 conflicts, small jitter;
           time-of-day context, train mix and connections (D34, D36)
  stage_b_flat  the same, but train mix, passengers and connection frequencies always
           follow the off-peak profile; only the time-of-day label varies (RQ2 2x2
           design, T2.5: context without a situation change). Same seed -> same
           timetable and start delays as stage_b (unless a solvability rejection differs)
  stage_b_light / stage_b_heavy  the same as stage_b with 4-7 / 13-16 active trains instead of
           8-12 (robustness to traffic levels not seen in training, T1.8 part A)

Every builder returns (timetable, train_infos, priorities, planted) where
planted is {"pair", "cell", "step"} for planted/head_on cases (stage_b adds
"all": every planted conflict), else None.
"""

import copy
import itertools
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from core.projection import project_schedule, find_conflicts
from core.train_info import TrainType, PASSENGER_TYPES, calculate_priority

# ---------------- toggles ----------------
DEPARTURE_RANGE = (1, 40)     # random departures
MIN_ACTIVE = 2                # minimum trains in a random scenario

# Stage B (training scenarios)
STAGE_B_ACTIVE = (8, 12)      # active trains out of the pool
STAGE_B_LIGHT_ACTIVE = (4, 7)     # stage_b_light: less traffic than in training (T1.8 part A)
STAGE_B_HEAVY_ACTIVE = (13, 16)   # stage_b_heavy: more traffic than in training (T1.8 part A)
OFFICIAL_WINDOW = (1, 60)     # first-try official departure
MAX_SHIFT = 150               # max shift of an official departure to make it conflict-free
N_DISTURBED = (1, 3)          # trains with a targeted start delay
START_DELAY_RANGE = (1, 25)   # steps (= minutes)
JITTER_SHARE = 0.3            # share of the other trains that get a small extra start delay
JITTER_MAX = 2                # steps
MAX_ATTEMPTS = 25             # draws per seed before giving up (rejections are counted)

# Context (D36): time of day shapes train mix, passengers and connection frequencies
TIMES_OF_DAY = ("night", "offpeak", "peak")
CONTEXT_PROFILES = {
    #            type shares: express, local, freight, maintenance
    "night":   dict(types=(0.15, 0.25, 0.50, 0.10),
                    pax={TrainType.PASSENGER_EXPRESS: (30, 150), TrainType.PASSENGER_LOCAL: (10, 80)},
                    frequencies=(60, 120)),
    "offpeak": dict(types=(0.30, 0.45, 0.20, 0.05),
                    pax={TrainType.PASSENGER_EXPRESS: (100, 300), TrainType.PASSENGER_LOCAL: (40, 180)},
                    frequencies=(30, 60)),
    "peak":    dict(types=(0.40, 0.50, 0.10, 0.00),
                    pax={TrainType.PASSENGER_EXPRESS: (250, 500), TrainType.PASSENGER_LOCAL: (120, 350)},
                    frequencies=(15, 30)),
}

# Connections (D34): given, not simulated; counted in pax_delay
CONNECTION_SHARE = 0.6        # share of passenger trains with a connection at their target
TRANSFER_SHARE = (0.1, 0.4)   # transfer passengers / passengers on board
WINDOW_SLACK = (2, 8)         # transfer window end = official arrival + slack (steps)
# -----------------------------------------

SCENARIO_TYPES = {
    "head_on": "Head-on: trains 0 and 1 depart at step 1 (planted head-on on test_map_s17)",
    "planted": "Planted conflict: two trains timed to meet at a shared cell",
    "random": "Random: random subset of trains, departures and train types",
    "clean": "Conflict-free: trains one after another, or routes without shared cells",
    "stage_b": "Training scenario: official conflict-free timetable + targeted start delays, "
               "time of day, connections",
    "stage_b_flat": "Stage B with the off-peak train mix at every time of day (RQ2 2x2 design)",
    "stage_b_light": "Stage B with fewer trains than in training (4-7 active, robustness T1.8)",
    "stage_b_heavy": "Stage B with more trains than in training (13-16 active, robustness T1.8)",
}

TYPES = [TrainType.PASSENGER_EXPRESS, TrainType.PASSENGER_LOCAL,
         TrainType.FREIGHT, TrainType.MAINTENANCE]


@dataclass
class Scenario:
    kind: str
    seed: int
    timetable: object
    train_infos: Dict
    priorities: Dict
    planted: Optional[dict]
    description: str
    context: Optional[str] = None     # time of day (stage_b)
    attempts: int = 1                 # draws needed (stage_b); attempts - 1 were rejected
    rejected: int = 0                 # draws rejected by the solvability check


def build_scenario(kind: str, seed: int, base_timetable, base_infos,
                   check: Optional[Callable] = None) -> Scenario:
    """
    check: optional callable(tt, infos, priorities) -> bool used by stage_b to
    reject draws the default solver cannot resolve (D12). The generator itself
    has no env; ScenarioManager passes the check.
    """
    if kind == "stage_b":
        return make_stage_b(seed, base_timetable, base_infos, check)
    if kind == "stage_b_flat":
        return make_stage_b(seed, base_timetable, base_infos, check, flat_mix=True)
    if kind == "stage_b_light":
        return make_stage_b(seed, base_timetable, base_infos, check, active_range=STAGE_B_LIGHT_ACTIVE, kind=kind)
    if kind == "stage_b_heavy":
        return make_stage_b(seed, base_timetable, base_infos, check, active_range=STAGE_B_HEAVY_ACTIVE, kind=kind)
    builders = {"head_on": make_head_on, "planted": make_planted, "random": make_random, "clean": make_clean}
    if kind not in builders:
        raise ValueError(f"unknown scenario kind {kind!r}; choose from "
                         f"{sorted(builders) + ['stage_b', 'stage_b_flat', 'stage_b_light', 'stage_b_heavy']}")
    tt, infos, pri, planted = builders[kind](seed, base_timetable, base_infos)
    desc = f"{SCENARIO_TYPES[kind]} | seed {seed} | {len(tt.schedules)} trains"
    if planted:
        desc += f" | planted: trains {planted['pair']} at {planted['cell']}, step {planted['step']}"
    return Scenario(kind, seed, tt, infos, pri, planted, desc)


# ---------------- helpers ----------------

def _subset(base_tt, base_infos, active):
    tt = copy.deepcopy(base_tt)
    infos = copy.deepcopy(base_infos)
    for tid in list(tt.schedules):
        if tid not in active:
            tt.schedules.pop(tid)
            infos.pop(tid, None)
    return tt, infos


def _set_departure(schedule, dep):
    schedule.planned_departure = dep
    schedule.planned_arrival = dep + len(schedule.route)   # measured rule: arrival = dep + len(route)
    schedule.original_planned_arrival = schedule.planned_arrival


def _random_types(rng, infos, active):
    for tid in active:
        info = infos[tid]
        info.train_type = rng.choice(TYPES)
        info.passenger_count = 0 if info.train_type in (TrainType.FREIGHT, TrainType.MAINTENANCE) \
            else rng.randint(20, 500)
        info.connection_frequency = rng.choice([10, 15, 30, 60, 120])
    return {tid: calculate_priority(infos[tid]) for tid in active}


def _finish(tt, infos, pri, planted=None):
    tt.priorities = dict(pri)
    return tt, infos, pri, planted


# ---------------- builders ----------------

def make_head_on(seed, base_tt, base_infos):
    """Trains 0 and 1, both depart at step 1 (seed only sets train types)."""
    rng = random.Random(seed)
    active = [t for t in (0, 1) if t in base_tt.schedules]
    tt, infos = _subset(base_tt, base_infos, active)
    for tid in active:
        _set_departure(tt.schedules[tid], 1)
    return _finish(tt, infos, _random_types(rng, infos, active))


def make_random(seed, base_tt, base_infos):
    rng = random.Random(seed)
    ids = sorted(base_tt.schedules)
    active = sorted(rng.sample(ids, rng.randint(MIN_ACTIVE, len(ids))))
    tt, infos = _subset(base_tt, base_infos, active)
    for tid in active:
        _set_departure(tt.schedules[tid], rng.randint(*DEPARTURE_RANGE))
    return _finish(tt, infos, _random_types(rng, infos, active))


def make_planted(seed, base_tt, base_infos):
    """Two trains timed so that both are on shared cell X at the same step."""
    rng = random.Random(seed)
    ids = sorted(base_tt.schedules)
    candidates = []
    for a, b in itertools.combinations(ids, 2):
        ra, rb = base_tt.schedules[a].route, base_tt.schedules[b].route
        for i, cell in enumerate(ra[1:-1], start=1):
            if cell in rb[1:-1]:
                candidates.append((a, b, i, rb.index(cell), cell))
    if not candidates:
        raise ValueError("no two trains share a cell on this map")
    a, b, i, k, cell = rng.choice(candidates)
    dep_a = rng.randint(1, 20)
    dep_b = dep_a + i - k            # a on route_a[i] at dep_a+1+i; b on route_b[k] at dep_b+1+k
    if dep_b < 1:
        dep_a, dep_b = dep_a + (1 - dep_b), 1
    tt, infos = _subset(base_tt, base_infos, [a, b])
    _set_departure(tt.schedules[a], dep_a)
    _set_departure(tt.schedules[b], dep_b)
    pri = _random_types(rng, infos, [a, b])
    planted = {"pair": (min(a, b), max(a, b)), "cell": tuple(cell), "step": dep_a + 1 + i}
    return _finish(tt, infos, pri, planted)


def make_clean(seed, base_tt, base_infos):
    """Even seed: trains one after another. Odd seed: two trains whose routes share no cell."""
    rng = random.Random(seed)
    ids = sorted(base_tt.schedules)
    if seed % 2 == 0:
        active = sorted(rng.sample(ids, rng.randint(2, min(4, len(ids)))))
        tt, infos = _subset(base_tt, base_infos, active)
        dep = rng.randint(1, 10)
        for tid in active:
            _set_departure(tt.schedules[tid], dep)
            dep = tt.schedules[tid].planned_arrival + 3
    else:
        pairs = [(a, b) for a, b in itertools.combinations(ids, 2)
                 if not set(base_tt.schedules[a].route) & set(base_tt.schedules[b].route)]
        if not pairs:
            return make_clean(seed + 1, base_tt, base_infos)
        active = list(rng.choice(pairs))
        tt, infos = _subset(base_tt, base_infos, active)
        for tid in active:
            _set_departure(tt.schedules[tid], rng.randint(1, 20))
    return _finish(tt, infos, _random_types(rng, infos, active))


# ---------------- Stage B ----------------

def _apply_start_delay(schedule, delay):
    """Start delay on top of the official departure; the official arrival stays the reference."""
    official = schedule.planned_departure - schedule.start_delay
    schedule.start_delay = delay
    schedule.planned_departure = official + delay
    schedule.planned_arrival = schedule.planned_departure + len(schedule.route)


def _conflicts(tt, positions, arrivals, pairs=None):
    entries = {t: (tuple(tt.schedules[t].route[-1]), arrivals[t]) for t in positions if arrivals.get(t) is not None}
    return find_conflicts(positions, only_pairs=pairs, entries=entries)


def _project(tt, tids):
    pos, arr = {}, {}
    for t in tids:
        pos[t], arr[t] = project_schedule(tt.schedules[t])
    return pos, arr


def _official_timetable(rng, tt, active):
    """Add trains one by one; shift each departure until it is conflict-free (no holds, no reroutes)."""
    order = list(active)
    rng.shuffle(order)
    pos, arr = {}, {}
    for tid in order:
        s = tt.schedules[tid]
        dep0 = rng.randint(*OFFICIAL_WINDOW)
        for shift in range(MAX_SHIFT + 1):
            _set_departure(s, dep0 + shift)
            pos[tid], arr[tid] = project_schedule(s)
            pairs = {(min(tid, o), max(tid, o)) for o in pos if o != tid}
            if not pairs or not _conflicts(tt, pos, arr, pairs):
                break
        else:
            return False
    return True


def _plant_start_delays(rng, tt, active):
    """Targeted start delays on 1-3 trains so that each meets another train (D42)."""
    n_target = rng.randint(*N_DISTURBED)
    planted, disturbed = [], []
    for tid in rng.sample(list(active), len(active)):
        if len(disturbed) == n_target:
            break
        s = tt.schedules[tid]
        delays = list(range(START_DELAY_RANGE[0], START_DELAY_RANGE[1] + 1))
        rng.shuffle(delays)
        others = [t for t in active if t != tid]
        for d in delays:
            _apply_start_delay(s, d)
            pos, arr = _project(tt, active)
            found = _conflicts(tt, pos, arr, {(min(tid, o), max(tid, o)) for o in others})
            if found:
                disturbed.append(tid)
                a, b, cell, step, kind = found[0]
                planted.append({"pair": (a, b), "cell": tuple(cell), "step": step, "kind": kind,
                                "delayed": tid, "start_delay": d})
                break
        else:
            _apply_start_delay(s, 0)
    return planted, disturbed


def _assign_attributes(rng, tt, infos, active, context):
    profile = CONTEXT_PROFILES[context]
    for tid in active:
        info = infos[tid]
        info.train_type = rng.choices(TYPES, weights=profile["types"])[0]
        info.transfer_passengers, info.transfer_window_end, info.connection_frequency = 0, None, 0
        if info.train_type in PASSENGER_TYPES:
            info.passenger_count = rng.randint(*profile["pax"][info.train_type])
            if rng.random() < CONNECTION_SHARE:
                info.transfer_passengers = max(1, round(info.passenger_count * rng.uniform(*TRANSFER_SHARE)))
                info.transfer_window_end = tt.schedules[tid].original_planned_arrival + rng.randint(*WINDOW_SLACK)
                info.connection_frequency = rng.choice(profile["frequencies"])
        else:
            info.passenger_count = 0
    return {tid: calculate_priority(infos[tid]) for tid in active}


def make_stage_b(seed, base_tt, base_infos, check=None, flat_mix: bool = False, active_range=None,
                 kind: str = None) -> Scenario:
    """
    Training scenario (Stage B). Each attempt: context, active subset, official
    conflict-free timetable, targeted start delays, jitter, attributes. An
    attempt is rejected if the official timetable cannot be built, a planted
    conflict disappears through jitter, or check() says the default solver
    cannot resolve it. Deterministic per seed.
    active_range: number of active trains (default STAGE_B_ACTIVE); kind: reported kind (stage_b_light / _heavy).
    """
    lo_n, hi_n = active_range or STAGE_B_ACTIVE
    rng = random.Random(seed)
    ids = sorted(base_tt.schedules)
    rejected = 0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        context = rng.choice(TIMES_OF_DAY)
        n = rng.randint(min(lo_n, len(ids)), min(hi_n, len(ids)))
        active = sorted(rng.sample(ids, n))
        tt, infos = _subset(base_tt, base_infos, active)
        if not _official_timetable(rng, tt, active):
            continue
        for tid in active:                       # official arrival = reference for delay
            tt.schedules[tid].original_planned_arrival = tt.schedules[tid].planned_arrival
        planted, disturbed = _plant_start_delays(rng, tt, active)
        if not planted:
            continue
        for tid in active:
            if tid not in disturbed and rng.random() < JITTER_SHARE:
                _apply_start_delay(tt.schedules[tid], rng.randint(1, JITTER_MAX))
        pos, arr = _project(tt, active)
        pairs_now = {(a, b) for a, b, *_ in _conflicts(tt, pos, arr)}
        if not all(p["pair"] in pairs_now for p in planted):
            continue                             # jitter removed a planted conflict -> redraw
        pri = _assign_attributes(rng, tt, infos, active, "offpeak" if flat_mix else context)
        tt, infos, pri, _ = _finish(tt, infos, pri)
        if check is not None and not check(tt, infos, pri):
            rejected += 1
            continue
        first = planted[0]
        planted_info = {"pair": first["pair"], "cell": first["cell"], "step": first["step"], "all": planted}
        kind = kind or ("stage_b_flat" if flat_mix else "stage_b")
        desc = (f"{SCENARIO_TYPES[kind]} | seed {seed} | {context} | {len(active)} trains | "
                f"start delays: " + ", ".join(f"train {p['delayed']} +{p['start_delay']}" for p in planted))
        return Scenario(kind, seed, tt, infos, pri, planted_info, desc,
                        context=context, attempts=attempt, rejected=rejected)
    raise ValueError(f"{kind or 'stage_b'} seed {seed}: no valid scenario in {MAX_ATTEMPTS} attempts")
