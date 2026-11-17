"""
Cost Calculator for train dispatching resolution evaluation.

Provides:
- CostWeights: Configurable weights for cost function components
- SlackInfo: Information about schedule slack/buffer
- CostCalculator: Main class for evaluating resolution costs

Cost components:
1. Direct delay cost (weighted by priority)
2. Cascade delay cost (delays caused to other trains)
3. Slack/robustness penalties and bonuses
4. Route complexity (junction usage, extra length)

Key insight: Slack measures how fragile a schedule is.
Low slack = small disturbance causes cascading conflicts.

Fixed: K44 the trial-projection cache was keyed by object id (reused after
garbage collection -> stale projections, memory-dependent rankings); now keyed
by option content and reset for every ranking.
K4 cascades are detected (new conflict pairs after applying the option),
K26 times come from the shared Projection, K28 only timetable trains are scored,
K29 junction cells are cached per map. Ranking penalties of WAIT options
(rank_penalty) are added to the total but never to delay.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Set, Any
from enum import Enum
import copy
import logging

from core.projection import project_schedule, project_timetable, find_conflicts, arrival_entries
from core.map_loader import grid_key
from core.log import get_logger

log = get_logger(__name__)

_JUNCTION_CACHE: Dict[str, Set[Tuple[int, int]]] = {}


@dataclass
class CostWeights:
    """
    Configurable weights for cost function.
    Set any weight to 0 to disable that component.
    
    Attributes:
        direct_delay: Base cost per timestep of delay
        priority_multiplier: If True, multiply delay by train priority
        cascade_delay: Multiplier for delays caused to OTHER trains
        slack_violation: Penalty when slack < min_safe_slack
        min_safe_slack: Timesteps below which schedule is "fragile"
        robustness_bonus: Reward per timestep of buffer above minimum
        junction_usage: Cost per junction in rerouted path
        route_length: Cost per extra cell vs original route
        critical_delay: Above this = "major incident" applies multiplier
        critical_multiplier: Applied to delays above critical threshold
    """
    # Primary: delay costs
    direct_delay: float = 1.0
    priority_multiplier: bool = True
    cascade_delay: float = 1.5
    
    # Slack/robustness
    slack_violation: float = 3.0
    min_safe_slack: int = 3
    robustness_bonus: float = 0.2
    
    # Network efficiency
    junction_usage: float = 0.1
    route_length: float = 0.05
    
    # Thresholds
    critical_delay: int = 15
    critical_multiplier: float = 2.0
    
    def __str__(self) -> str:
        return (
            f"CostWeights(direct={self.direct_delay}, cascade={self.cascade_delay}, "
            f"slack_viol={self.slack_violation}, robustness={self.robustness_bonus})"
        )


@dataclass
class SlackInfo:
    """
    Information about a train's schedule slack/buffer.
    
    Slack = how much can this train be delayed before causing a conflict
    with another train?
    
    Low slack = fragile schedule, any disturbance causes cascade.
    High slack = robust schedule, can absorb delays.
    """
    train_id: int
    slack_timesteps: int                      # Buffer before next conflict
    dependent_trains: List[int]               # Trains that depend on us
    blocking_sections: List[Tuple[int, int]]  # Track sections we occupy
    earliest_conflict_step: Optional[int]     # When slack runs out
    
    def is_fragile(self, threshold: int = 3) -> bool:
        """Returns True if slack is below threshold."""
        return self.slack_timesteps < threshold
    
    def __str__(self) -> str:
        status = "FRAGILE" if self.is_fragile() else "OK"
        return (
            f"Slack(train={self.train_id}, buffer={self.slack_timesteps} steps, "
            f"dependents={self.dependent_trains}, status={status})"
        )


@dataclass
class CostBreakdown:
    """Detailed breakdown of cost calculation."""
    direct_delay: float = 0.0
    cascade_delay: float = 0.0
    slack_violation: float = 0.0
    robustness_bonus: float = 0.0
    route_complexity: float = 0.0
    rank_penalty: float = 0.0
    total: float = 0.0
    
    # Additional info
    slack_info: Optional[SlackInfo] = None
    cascade_count: int = 0
    explanation: str = ""
    
    def __str__(self) -> str:
        lines = [
            "Cost Breakdown:",
            f"  Direct delay:      {self.direct_delay:>8.2f}",
            f"  Cascade delays:    {self.cascade_delay:>8.2f}",
            f"  Slack violations:  {self.slack_violation:>8.2f}",
            f"  Robustness bonus: -{self.robustness_bonus:>8.2f}",
            f"  Route complexity:  {self.route_complexity:>8.2f}",
            f"  ───────────────────────────",
            f"  TOTAL:             {self.total:>8.2f}",
        ]
        if self.slack_info:
            lines.append(f"\n  Slack: {self.slack_info.slack_timesteps} steps")
        if self.cascade_count > 0:
            lines.append(f"  Cascades: {self.cascade_count}")
        return "\n".join(lines)


class CostCalculator:
    """
    Calculates resolution costs with configurable weights.
    
    Main interface:
    - evaluate_resolution(): Score a single resolution option
    - compare_options(): Rank multiple resolution options
    
    Usage:
        calculator = CostCalculator(env, timetable)
        
        # Evaluate options
        options = generate_options(conflict)
        ranked = calculator.compare_options(options, projections)
        best_option = ranked[0]
    """
    
    def __init__(
        self, 
        env, 
        timetable, 
        weights: Optional[CostWeights] = None,
    ):
        """
        Initialize the cost calculator.
        
        Args:
            env: Flatland RailEnv
            timetable: Timetable with train schedules
            weights: Optional custom weights (default weights used if None)
        """
        self.env = env
        self.timetable = timetable
        self.weights = weights or CostWeights()
        
        # Cache for expensive calculations
        self._slack_cache: Dict[int, SlackInfo] = {}
        self._trial_cache: Dict[tuple, Tuple[Dict, Optional[int]]] = {}
        key = grid_key(self.env.rail.grid)   # content-based (K43)
        if key not in _JUNCTION_CACHE:
            _JUNCTION_CACHE[key] = set()
            self._junction_cache = _JUNCTION_CACHE[key]
            self._build_junction_cache()
        self._junction_cache = _JUNCTION_CACHE[key]
    
    def _build_junction_cache(self):
        """Identify all junction cells in the grid."""
        from flatland.envs.rail_generators import RailEnvTransitions
        
        grid = self.env.rail.grid
        rail_trans = RailEnvTransitions()
        
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                cell = grid[r, c]
                if cell == 0:
                    continue
                
                # Count how many direction combinations have transitions
                # A junction has more than 2 valid travel directions
                valid_directions = 0
                for travel_dir in range(4):
                    exits = rail_trans.get_transitions(cell, travel_dir)
                    if any(exits):
                        valid_directions += 1
                
                if valid_directions >= 3:
                    self._junction_cache.add((r, c))
    
    # ==================== MAIN INTERFACE ====================
    
    def evaluate_resolution(
        self,
        resolution,
        projections: Dict[int, Dict[int, Tuple[int, int]]],
        cascade_conflicts: Optional[List] = None
    ) -> Tuple[float, CostBreakdown]:
        """
        Evaluate total cost of a resolution.
        
        Args:
            resolution: Resolution object (REROUTE or WAIT)
            projections: Position projections for all trains
            cascade_conflicts: Optional pre-detected cascade conflicts
            
        Returns:
            Tuple of (total_cost, CostBreakdown)
        """
        w = self.weights
        breakdown = CostBreakdown()
        
        # 1. Direct delay cost
        breakdown.direct_delay = self._calc_direct_delay_cost(resolution)
        
        # 2. Cascade costs
        if cascade_conflicts is None:
            cascade_conflicts = self._detect_cascade_conflicts(resolution, projections)
        breakdown.cascade_delay = self._calc_cascade_cost(
            resolution, projections, cascade_conflicts
        )
        breakdown.cascade_count = len(cascade_conflicts) if cascade_conflicts else 0
        
        # 3. Slack/robustness
        slack_cost, slack_bonus, slack_info = self._calc_slack_cost(
            resolution, projections
        )
        breakdown.slack_violation = slack_cost
        breakdown.robustness_bonus = slack_bonus
        breakdown.slack_info = slack_info
        
        # 4. Route complexity
        breakdown.route_complexity = self._calc_route_cost(resolution)

        # 5. Ranking penalty (e.g. WAIT blocking a third train); not delay
        breakdown.rank_penalty = float(getattr(resolution, "rank_penalty", 0) or 0)
        
        # Total
        breakdown.total = (
            breakdown.direct_delay +
            breakdown.cascade_delay +
            breakdown.slack_violation -
            breakdown.robustness_bonus +
            breakdown.route_complexity +
            breakdown.rank_penalty
        )
        
        # Build explanation
        breakdown.explanation = self._build_explanation(resolution, breakdown)
        
        return breakdown.total, breakdown
    
    def compare_options(
        self,
        resolutions: List,
        projections: Dict[int, Dict[int, Tuple[int, int]]],
        cascade_conflicts_per_option: Optional[List[List]] = None
    ) -> List[Tuple[Any, float, CostBreakdown]]:
        """
        Compare multiple resolutions and rank them by cost.
        
        Args:
            resolutions: List of Resolution objects to compare
            projections: Position projections for all trains
            cascade_conflicts_per_option: Optional list of cascade conflicts
                                          per option (same order as resolutions)
        
        Returns:
            List of (resolution, cost, breakdown) sorted by cost (lowest first)
        """
        results = []
        self._trial_cache = {}      # schedules change between rankings (K44)
        
        for i, res in enumerate(resolutions):
            cascades = None
            if cascade_conflicts_per_option and i < len(cascade_conflicts_per_option):
                cascades = cascade_conflicts_per_option[i]
            
            cost, breakdown = self.evaluate_resolution(res, projections, cascades)
            results.append((res, cost, breakdown))
        
        # Sort by cost (lowest first)
        results.sort(key=lambda x: x[1])
        
        return results
    
    # ==================== COST COMPONENTS ====================
    
    def _calc_direct_delay_cost(self, resolution) -> float:
        """Cost from direct delay to the rerouted/waiting train."""
        w = self.weights
        delay = resolution.delay_added
        train_id = resolution.train_to_delay
        
        cost = delay * w.direct_delay
        
        # Priority multiplier
        if w.priority_multiplier:
            priority = self.timetable.get_priority(train_id)
            cost *= priority
        
        # Critical delay threshold
        if delay > w.critical_delay:
            excess = delay - w.critical_delay
            cost += excess * w.direct_delay * w.critical_multiplier
        
        if log.isEnabledFor(logging.DEBUG):
            log.debug(f"  Direct delay cost: {delay} steps × priority = {cost:.2f}")
        
        return cost
    
    def _calc_cascade_cost(
        self,
        resolution,
        projections: Dict[int, Dict[int, Tuple[int, int]]],
        cascade_conflicts: List
    ) -> float:
        """Cost from delays caused to other trains."""
        w = self.weights
        
        if not cascade_conflicts:
            return 0.0
        
        cost = 0.0
        for conflict in cascade_conflicts:
            # Determine which train is the "other" one affected
            if hasattr(conflict, 'train_a') and hasattr(conflict, 'train_b'):
                other_train = (
                    conflict.train_b 
                    if conflict.train_a == resolution.train_to_delay 
                    else conflict.train_a
                )
            else:
                # Simple conflict tuple format
                other_train = conflict[1] if conflict[0] == resolution.train_to_delay else conflict[0]
            
            # Estimate delay to the other train
            estimated_delay = self._estimate_cascade_delay(conflict, resolution)
            priority = self.timetable.get_priority(other_train)
            
            conflict_cost = estimated_delay * priority * w.cascade_delay
            cost += conflict_cost
            
            if log.isEnabledFor(logging.DEBUG):
                log.debug(f"  Cascade to train {other_train}: {estimated_delay} steps × "
                          f"{priority:.2f} priority × {w.cascade_delay} = {conflict_cost:.2f}")
        
        return cost
    
    def _calc_slack_cost(
        self,
        resolution,
        projections: Dict[int, Dict[int, Tuple[int, int]]]
    ) -> Tuple[float, float, SlackInfo]:
        """
        Calculate slack-related costs and bonuses.
        
        Returns:
            Tuple of (violation_cost, robustness_bonus, slack_info)
        """
        w = self.weights
        train_id = resolution.train_to_delay
        
        # Calculate slack after resolution
        slack_info = self._calculate_slack(train_id, resolution, projections)
        
        violation_cost = 0.0
        robustness_bonus = 0.0
        
        if slack_info.slack_timesteps < w.min_safe_slack:
            # Penalty for being in fragile zone
            deficit = w.min_safe_slack - slack_info.slack_timesteps
            violation_cost = deficit * w.slack_violation
            
            # Extra penalty if zero slack (critical)
            if slack_info.slack_timesteps == 0:
                violation_cost *= 2.0
            
            if log.isEnabledFor(logging.DEBUG):
                log.debug(f"  Slack violation: {slack_info.slack_timesteps} < {w.min_safe_slack} "
                          f"→ penalty {violation_cost:.2f}")
        else:
            # Bonus for having buffer
            excess = slack_info.slack_timesteps - w.min_safe_slack
            robustness_bonus = min(excess, 10) * w.robustness_bonus  # Cap bonus at 10 steps
            
            if log.isEnabledFor(logging.DEBUG) and robustness_bonus > 0:
                log.debug(f"  Robustness bonus: {excess} steps buffer → +{robustness_bonus:.2f}")
        
        return violation_cost, robustness_bonus, slack_info
    
    def _calc_route_cost(self, resolution) -> float:
        """Cost for route complexity (junctions, extra length)."""
        w = self.weights
        
        # Only applies to reroutes
        if resolution.resolution_type.value != "reroute":
            return 0.0
        
        if not resolution.new_route:
            return 0.0
        
        cost = 0.0
        route = resolution.new_route
        
        # Junction count
        junctions = sum(1 for cell in route if cell in self._junction_cache)
        cost += junctions * w.junction_usage
        
        # Extra length vs original
        if resolution.original_route:
            extra_cells = max(0, len(route) - len(resolution.original_route))
            cost += extra_cells * w.route_length
        
        if log.isEnabledFor(logging.DEBUG) and cost > 0:
            log.debug(f"  Route complexity: {junctions} junctions, "
                      f"{len(route) - len(resolution.original_route or [])} extra cells → {cost:.2f}")
        
        return cost
    
    # ==================== SLACK CALCULATION ====================
    
    def _calculate_slack(
        self,
        train_id: int,
        resolution,
        projections: Dict[int, Dict[int, Tuple[int, int]]]
    ) -> SlackInfo:
        """
        Calculate how much slack/buffer a train has after resolution.
        
        Slack = minimum time before this train's new schedule conflicts
                with any other train on a shared track section.
        """
        schedule = self.timetable.get_schedule(train_id)
        
        # Get the route (new route if rerouted, original otherwise)
        if (resolution.resolution_type.value == "reroute" and 
            resolution.new_route):
            route = resolution.new_route
        else:
            route = schedule.route
        
        if not route:
            return SlackInfo(
                train_id=train_id,
                slack_timesteps=999,
                dependent_trains=[],
                blocking_sections=[],
                earliest_conflict_step=None
            )
        
        # Find all other trains that could conflict
        dependent_trains = []
        blocking_sections = []
        min_slack = float('inf')
        earliest_conflict = None
        
        for other_id in range(self.env.get_num_agents()):
            if other_id == train_id:
                continue
            
            if other_id not in projections:
                continue
            
            other_projection = projections[other_id]
            
            # Check each cell in our route
            for cell in route:
                # Estimate when we'll be at this cell
                our_time = self._estimate_time_at_cell(train_id, cell, resolution, route)
                
                if our_time is None:
                    continue
                
                # Find when they'll be at this cell
                for their_time, their_pos in other_projection.items():
                    if their_pos == cell:
                        # Calculate buffer
                        time_diff = abs(their_time - our_time)
                        
                        if time_diff < min_slack:
                            min_slack = time_diff
                            earliest_conflict = their_time
                            
                            if other_id not in dependent_trains:
                                dependent_trains.append(other_id)
                            if cell not in blocking_sections:
                                blocking_sections.append(cell)
        
        return SlackInfo(
            train_id=train_id,
            slack_timesteps=int(min_slack) if min_slack != float('inf') else 999,
            dependent_trains=dependent_trains,
            blocking_sections=blocking_sections,
            earliest_conflict_step=earliest_conflict
        )
    
    def _trial_projection(self, train_id: int, resolution) -> Tuple[Dict, Optional[int]]:
        """Projection of train_id with the resolution applied (if it concerns this train)."""
        # K44: key by option content (object ids get reused) - valid within one ranking only
        rtype_key = getattr(getattr(resolution, "resolution_type", None), "value", None)
        key = (train_id, getattr(resolution, "train_to_delay", None), rtype_key,
               getattr(resolution, "wait_at_cell", None), getattr(resolution, "wait_until", None),
               tuple(getattr(resolution, "new_route", None) or ()))
        if key in self._trial_cache:
            return self._trial_cache[key]
        schedule = self.timetable.get_schedule(train_id)
        trial = copy.copy(schedule)
        trial.holds = list(schedule.get_holds())
        rtype = getattr(getattr(resolution, "resolution_type", None), "value", None)
        if getattr(resolution, "train_to_delay", None) == train_id:
            if rtype == "reroute" and resolution.new_route:
                trial.route = list(resolution.new_route)
                trial.drop_holds_not_on_route()
            elif rtype == "wait" and resolution.wait_until is not None:
                trial.add_hold(resolution.wait_at_cell, resolution.wait_until)
        result = project_schedule(trial, 0, self.env.agents[train_id])
        self._trial_cache[key] = result
        return result

    def _estimate_time_at_cell(
        self,
        train_id: int,
        cell: Tuple[int, int],
        resolution,
        route: List[Tuple[int, int]]
    ) -> Optional[int]:
        """First step at which the train is on `cell` (shared Projection, K26)."""
        positions, _ = self._trial_projection(train_id, resolution)
        times = [t for t, c in positions.items() if c == tuple(cell)]
        return min(times) if times else None
    
    # ==================== HELPER METHODS ====================
    
    def _detect_cascade_conflicts(
        self,
        resolution,
        projections: Dict[int, Dict[int, Tuple[int, int]]]
    ) -> List:
        """
        Detect new conflicts caused by this resolution.
        
        This simulates the resolution and checks for new conflicts
        that weren't present before.
        """
        from core.conflict import apply_resolution
        before_pos, before_arr = project_timetable(self.timetable, self.env)
        before_pos = {t: p for t, p in before_pos.items() if p}
        before = {(a, b) for a, b, _, _, _ in
                  find_conflicts(before_pos, entries=arrival_entries(self.timetable, before_arr))}
        trial_tt = copy.deepcopy(self.timetable)
        apply_resolution(trial_tt, resolution, self.env)
        after_pos, after_arr = project_timetable(trial_tt, self.env)
        after_pos = {t: p for t, p in after_pos.items() if p}
        after = {(a, b) for a, b, _, _, _ in
                 find_conflicts(after_pos, entries=arrival_entries(trial_tt, after_arr))}
        return sorted(after - before)
    
    def _estimate_cascade_delay(self, conflict, resolution) -> int:
        """
        Estimate delay to other train from a cascade conflict.
        
        Simple heuristic: minimum wait time to clear the conflict.
        Could be made more sophisticated with deeper simulation.
        """
        # Default estimate: 3 timesteps (one wait cycle)
        # This is conservative; actual delay may be less or more
        return 3
    
    def _build_explanation(self, resolution, breakdown: CostBreakdown) -> str:
        """Build human-readable explanation of cost calculation."""
        lines = []
        
        res_type = resolution.resolution_type.value.upper()
        train = resolution.train_to_delay
        delay = resolution.delay_added
        
        lines.append(f"{res_type} Train {train} (adds {delay} delay)")
        
        if breakdown.direct_delay > 0:
            lines.append(f"  Direct delay: {breakdown.direct_delay:.2f}")
        
        if breakdown.cascade_count > 0:
            lines.append(f"  Causes {breakdown.cascade_count} cascade(s): {breakdown.cascade_delay:.2f}")
        
        if breakdown.slack_info:
            slack = breakdown.slack_info.slack_timesteps
            if slack < self.weights.min_safe_slack:
                lines.append(f"  LOW SLACK WARNING: only {slack} steps buffer")
            else:
                lines.append(f"  Slack: {slack} steps buffer")
        
        if breakdown.robustness_bonus > 0:
            lines.append(f"  Robustness bonus: -{breakdown.robustness_bonus:.2f}")
        
        if breakdown.route_complexity > 0:
            lines.append(f"  Route complexity: +{breakdown.route_complexity:.2f}")
        
        lines.append(f"  TOTAL: {breakdown.total:.2f}")
        
        return "\n".join(lines)
    
# ==================== PRESET WEIGHT CONFIGURATIONS ====================

def get_priority_focused_weights() -> CostWeights:
    """Weights that heavily prioritize high-priority trains."""
    return CostWeights(
        direct_delay=1.0,
        priority_multiplier=True,
        cascade_delay=2.0,      # Cascades are very bad
        slack_violation=4.0,    # Strong penalty for fragility
        min_safe_slack=5,       # Higher slack requirement
        robustness_bonus=0.3,
        junction_usage=0.05,
        route_length=0.02,
        critical_delay=10,      # Lower threshold
        critical_multiplier=3.0,
    )
