"""
action_mapper - solver options <-> the 4 fixed action slots + mask (master, Formats).

  0 WAIT_A   1 WAIT_B   2 REROUTE_A   3 REROUTE_B

A / B rule (neutral, not priority-based): A = the train that reaches the
conflict cell first in the current projection; tie -> lower train id.
Mapping uses option.train_to_delay and option.resolution_type, never the
option's position in the list. If the solver offers two options for one slot,
the one with the smaller delay_added is kept.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from snoopy.adapter import project_schedule, ResolutionType

SLOT_NAMES = ("WAIT_A", "WAIT_B", "REROUTE_A", "REROUTE_B")
N_ACTIONS = len(SLOT_NAMES)


@dataclass
class SlotTable:
    train_a: int
    train_b: int
    slots: List[Optional[object]]      # option per slot, None = not available
    mask: List[bool]

    def option(self, action: int):
        return self.slots[action]


def _first_at_cell(timetable, train_id: int, cell) -> int:
    positions, _ = project_schedule(timetable.schedules[train_id])
    steps = [t for t, c in positions.items() if tuple(c) == tuple(cell)]
    return min(steps) if steps else 10 ** 9


def order_pair(timetable, conflict) -> Tuple[int, int]:
    """(A, B): A reaches the conflict cell first; tie -> lower id."""
    a, b = conflict.train_a, conflict.train_b
    ta, tb = _first_at_cell(timetable, a, conflict.cell), _first_at_cell(timetable, b, conflict.cell)
    return (a, b) if (ta, a) <= (tb, b) else (b, a)


def map_options(timetable, conflict, options: Sequence) -> SlotTable:
    a, b = order_pair(timetable, conflict)
    slots: List[Optional[object]] = [None] * N_ACTIONS
    for o in options:
        if o.train_to_delay not in (a, b):
            continue
        is_a = o.train_to_delay == a
        if o.resolution_type == ResolutionType.WAIT:
            k = 0 if is_a else 1
        else:
            k = 2 if is_a else 3
        if slots[k] is None or o.delay_added < slots[k].delay_added:
            slots[k] = o
    return SlotTable(a, b, slots, [s is not None for s in slots])
