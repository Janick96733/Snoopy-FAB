"""
timetable - Timetable and TrainSchedule data structures.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional


@dataclass
class TrainSchedule:
    """Schedule for a single train."""
    train_id: int
    planned_departure: int  # timestep
    planned_arrival: int    # timestep (may be updated if rerouted)
    route: List[Tuple[int, int]]  # list of (row, col) positions
    
    # Train properties
    speed: float = 1.0  # 1.0 = normal, 0.5 = takes 2 steps per cell
    
    # Original plan - NEVER modified after creation
    original_planned_arrival: Optional[int] = None
    original_route_length: Optional[int] = None
    
    # Runtime tracking
    actual_departure: Optional[int] = None
    actual_arrival: Optional[int] = None
    
    # Rerouting / hold tracking
    was_rerouted: bool = False
    was_held: bool = False
    # Legacy single-hold fields (kept for UI display; mirror the LAST hold).
    # Logic uses `holds` via get_holds() (K20).
    hold_at_cell: Optional[Tuple[int, int]] = None
    hold_until: Optional[int] = None
    # All holds: list of (cell or None, hold_until).
    # cell None = pre-departure hold (train stays off the grid until hold_until).
    holds: List[Tuple[Optional[Tuple[int, int]], int]] = field(default_factory=list)
    reroute_delay_added: int = 0  # delay added by REROUTE resolutions
    wait_delay_added: int = 0     # delay added by WAIT resolutions (K25)

    # Start delay of a Stage B scenario (D42): planned_departure already includes it;
    # original_planned_arrival stays the official arrival, so it counts as delay.
    start_delay: int = 0

    # Injected delay tracking (spontaneous/random delays)
    injected_delay_steps: int = 0   # total steps held due to injection
    _inject_hold_until: int = 0     # internal: step when current injection ends
    
    def __post_init__(self):
        """Store original values on creation."""
        if self.original_planned_arrival is None:
            self.original_planned_arrival = self.planned_arrival
        if self.original_route_length is None:
            self.original_route_length = len(self.route) if self.route else 0
    
    # ---------------- hold helpers (K20, K21) ----------------

    def get_holds(self) -> List[Tuple[Optional[Tuple[int, int]], int]]:
        """All holds. Falls back to the legacy single-hold fields if `holds` is empty."""
        if self.holds:
            return list(self.holds)
        if self.was_held and self.hold_until is not None:
            cell = tuple(self.hold_at_cell) if self.hold_at_cell is not None else None
            return [(cell, int(self.hold_until))]
        return []

    def add_hold(self, cell: Optional[Tuple[int, int]], until: int):
        """Add a hold; a second hold at the same cell keeps the later end."""
        cell = tuple(cell) if cell is not None else None
        holds = self.get_holds()
        for i, (c, u) in enumerate(holds):
            if c == cell:
                holds[i] = (c, max(u, int(until)))
                break
        else:
            holds.append((cell, int(until)))
        self.holds = holds
        self._sync_legacy_hold()

    def drop_holds_not_on_route(self):
        """After a reroute: holds at cells that are no longer on the route are removed."""
        route_cells = {tuple(c) for c in self.route}
        self.holds = [(c, u) for c, u in self.get_holds() if c is None or c in route_cells]
        self._sync_legacy_hold()

    def clear_holds(self):
        self.holds = []
        self.was_held = False
        self.hold_at_cell = None
        self.hold_until = None

    def _sync_legacy_hold(self):
        if self.holds:
            self.was_held = True
            self.hold_at_cell, self.hold_until = self.holds[-1]
        else:
            self.was_held = False
            self.hold_at_cell = None
            self.hold_until = None

    @property
    def official_departure(self) -> int:
        """Departure of the official timetable (before any start delay)."""
        return self.planned_departure - self.start_delay

    @property
    def departure_delay(self) -> Optional[int]:
        """Delay at departure (vs planned)."""
        if self.actual_departure is None:
            return None
        return max(0, self.actual_departure - self.planned_departure)
    
    @property
    def arrival_delay(self) -> Optional[int]:
        """
        Delay at arrival measured against ORIGINAL plan.
        """
        if self.actual_arrival is None:
            return None
        return max(0, self.actual_arrival - self.original_planned_arrival)
    
    @property
    def is_on_time(self) -> bool:
        """On time = arrived by original planned arrival."""
        if self.actual_arrival is None:
            return False
        return self.actual_arrival <= self.original_planned_arrival


@dataclass
class Timetable:
    """
    Complete timetable for all trains.
    
    Tracks priorities for weighted delay calculation.
    """
    schedules: Dict[int, TrainSchedule]
    priorities: Dict[int, float] = field(default_factory=dict)
    
    def get_schedule(self, train_id: int):
        return self.schedules.get(train_id, None)  # None if not in timetable
    
    def set_priorities(self, priorities: Dict[int, float]):
        """Set train priorities for weighted delay calculation."""
        self.priorities = priorities
    
    def get_priority(self, train_id: int) -> float:
        """Get priority for a train (default 1.0)."""
        return self.priorities.get(train_id, 1.0)
    
    def total_delay(self) -> int:
        """Sum of all arrival delays (unweighted)."""
        total = 0
        for schedule in self.schedules.values():
            if schedule.arrival_delay is not None:
                total += schedule.arrival_delay
        return total
    
    def weighted_delay(self) -> float:
        """
        Priority-weighted total delay.
        
        Formula: sum(delay_i * priority_i) for all trains
        
        This is the key metric for evaluating dispatching decisions.
        A high-priority train's delay counts more than a low-priority one.
        """
        total = 0.0
        for train_id, schedule in self.schedules.items():
            if schedule.arrival_delay is not None:
                priority = self.get_priority(train_id)
                total += schedule.arrival_delay * priority
        return total
    
    def summary(self) -> str:
        """Text summary of results (per train and totals)."""
        lines = ["TIMETABLE RESULTS",
                 f"{'Train':<6} {'Pri':<5} {'Orig Arr':<9} {'Act Arr':<9} {'Delay':<7} {'Wtd Del':<8} {'Rerouted':<9} Status"]
        for train_id, s in sorted(self.schedules.items()):
            priority = self.get_priority(train_id)
            act_arr = s.actual_arrival if s.actual_arrival is not None else "-"
            delay = s.arrival_delay if s.arrival_delay is not None else 0
            weighted = delay * priority if s.arrival_delay is not None else 0
            if s.actual_arrival is None:
                status = "INCOMPLETE"
            elif s.is_on_time:
                status = "ON TIME"
            else:
                status = "DELAYED"
            lines.append(f"{train_id:<6} {priority:<5.1f} {s.original_planned_arrival:<9} {str(act_arr):<9} "
                         f"{delay:<7} {weighted:<8.1f} {'Yes' if s.was_rerouted else 'No':<9} {status}")
        on_time = sum(1 for s in self.schedules.values() if s.is_on_time)
        total = len(self.schedules) or 1
        lines.append(f"Total delay: {self.total_delay()}  Weighted delay: {self.weighted_delay():.1f}  "
                     f"On time: {on_time}/{len(self.schedules)} ({100 * on_time / total:.0f}%)")
        held = [t for t, s in self.schedules.items() if s.get_holds()]
        rerouted = [t for t, s in self.schedules.items() if s.was_rerouted]
        if held or rerouted:
            lines.append(f"Held: {held}  Rerouted: {rerouted}  "
                         f"Wait delay: {sum(s.wait_delay_added for s in self.schedules.values())}  "
                         f"Reroute delay: {sum(s.reroute_delay_added for s in self.schedules.values())}")
        injected = sum(s.injected_delay_steps for s in self.schedules.values())
        if injected:
            lines.append(f"Injected delay: {injected}")
        return "\n".join(lines)
