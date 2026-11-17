"""
safety - SafetyVerifier: collision verification for timetables.

Uses the shared projection (core.projection, D21), so it agrees with ConflictDetector and with
how the dispatcher runs the timetable in Flatland. Independent checks come from
planted conflicts and the Flatland referee run (tests/harness.py).

Fixed: K6 (spawn at departure + 1), K8 (no step horizon cut-off),
K17 (arrived trains leave the grid), K18 (pre-departure holds are off-grid).
"""

from typing import Dict, List, Tuple, Set, Optional
from dataclasses import dataclass

from core.projection import project_timetable, find_conflicts, arrival_entries
from core.log import get_logger

log = get_logger(__name__)


@dataclass
class SafetyViolation:
    """A detected safety violation."""
    timestep: int
    train_a: int
    train_b: int
    position: Tuple[int, int]
    violation_type: str  # 'same_cell', 'head_on' or 'headway'

    def __str__(self):
        return f"Step {self.timestep}: Train {self.train_a} and Train {self.train_b} at {self.position} ({self.violation_type})"


class SafetyVerifier:
    """
    Safety verification for timetables (planning view: trains start off-grid).

    max_steps is kept for backward compatibility; it only limits the range of
    project_all_positions(). Violations are always checked over the full journeys.
    """

    def __init__(self, timetable, max_steps: Optional[int] = None):
        self.timetable = timetable
        self.max_steps = max_steps
        self._positions = None
        self._arrivals = None

    def _project(self):
        if self._positions is None:
            self._positions, self._arrivals = project_timetable(self.timetable)
        return self._positions, self._arrivals

    def project_all_positions(self) -> Dict[int, Dict[int, Tuple[Optional[Tuple[int, int]], bool]]]:
        """
        Train positions per step.

        Returns:
            Dict train_id -> {step: (position or None, has_arrived)}
            for steps 0 .. max(max_steps, latest arrival).
        """
        positions, arrivals = self._project()
        last = max([a for a in arrivals.values() if a is not None], default=0) + 1
        horizon = max(self.max_steps or 0, last)
        out = {}
        for tid, pos in positions.items():
            arr = arrivals.get(tid)
            out[tid] = {t: (pos.get(t), arr is not None and t >= arr) for t in range(horizon)}
        return out

    def get_arrivals(self) -> Dict[int, Optional[int]]:
        return dict(self._project()[1])

    def verify_safety(self, verbose: bool = False,
                      ignore_destination_conflicts: bool = True) -> Tuple[bool, List[SafetyViolation]]:
        """ignore_destination_conflicts is kept for compatibility (targets are never occupied)."""
        positions, arrivals = self._project()
        entries = arrival_entries(self.timetable, arrivals)
        violations = [SafetyViolation(timestep=t, train_a=a, train_b=b, position=cell, violation_type=kind)
                      for a, b, cell, t, kind in find_conflicts(positions, entries=entries)]
        is_safe = not violations

        if verbose:
            if is_safe:
                log.info("Safety verified: no collisions")
            else:
                log.info("Safety violation: %d collision(s); first: %s",
                         len(violations), "; ".join(str(v) for v in violations[:5]))
        return is_safe, violations

    def get_conflicting_pairs(self, ignore_destination_conflicts: bool = True) -> Set[Tuple[int, int]]:
        _, violations = self.verify_safety(verbose=False)
        return {(min(v.train_a, v.train_b), max(v.train_a, v.train_b)) for v in violations}
