"""
timing - when a resolution option takes effect in the plan (D72, D74). Pure functions on a timetable.

  divergence(timetable, option)   first step at which applying the option changes the train's planned position
                                  (or arrival); an option is still executable at step `now` if divergence > now
  open_mask(timetable, table, now)  valid options of a slot table that are still executable at `now`
  lookahead_deadline(mgr, n)      earliest deadline of the next n conflicts if the default solver decided them
                                  (live GUI, D72: offer a decision early enough for the conflicts that follow)

Used by the env with disruptions (D74: after a delay at step t, options that would change the past are masked)
and by the live dispatching GUI (ui/live_controller.py).
"""

import copy
from typing import Optional

import numpy as np

from snoopy.adapter import apply_resolution, project_schedule

NO_DIFF = 10 ** 9


def divergence(timetable, option) -> int:
    """First step at which applying the option changes the train's planned position (or arrival)."""
    p0, a0 = project_schedule(timetable.get_schedule(option.train_to_delay))
    tt = copy.deepcopy(timetable)
    apply_resolution(tt, option)
    p1, a1 = project_schedule(tt.get_schedule(option.train_to_delay))
    for t in sorted(set(p0) | set(p1)):
        if p0.get(t) != p1.get(t):
            return t
    return min(a0, a1) if a0 != a1 and None not in (a0, a1) else NO_DIFF


def open_mask(timetable, table, now: int) -> np.ndarray:
    """Valid slots whose option only changes the plan after step `now` (bool, 4)."""
    return np.array([bool(table.mask[k]) and divergence(timetable, table.slots[k]) > now for k in range(4)])


def deadline(timetable, conflict, options) -> int:
    """Last step at which every given option is still open (and before the conflict itself)."""
    return min([divergence(timetable, o) for o in options] + [conflict.timestep]) - 1


def lookahead_deadline(mgr, n: int) -> Optional[int]:
    """Earliest deadline of the next n conflicts after the current one if the default solver decided them (on a
    copy of the plan). The next conflicts only appear once the current one is decided, so a decision offered only
    before its own deadline can leave the next one with options that are already too late."""
    from snoopy.action_mapper import map_options
    if n <= 0:
        return None
    m = copy.copy(mgr)
    m.timetable = copy.deepcopy(mgr.timetable)
    m._conflict_offers = dict(mgr._conflict_offers)
    m._route_history = {t: set(r) for t, r in mgr._route_history.items()}
    conflict, options = m.get_next_conflict_and_options()
    if conflict is None or not options:
        return None
    m.apply_resolution_option(m.default_choice(options))          # the current conflict (any choice)
    out = None
    for _ in range(n):
        conflict, options = m.get_next_conflict_and_options()
        if conflict is None or not options:
            break
        table = map_options(m.timetable, conflict, options)
        slots = [table.slots[k] for k in range(4) if table.mask[k]] or options
        dl = deadline(m.timetable, conflict, slots)
        out = dl if out is None else min(out, dl)
        m.apply_resolution_option(m.default_choice(options))
    return out
