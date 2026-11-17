"""
map_loader - load Flatland maps (.pkl), detect stations/junctions, build the
base timetable from the map's agents, and compute BFS routes.

Usage:
    from core.map_loader import load_flatland_env, build_timetable_from_env
    env, stations, junctions = load_flatland_env("maps/test_map_s17.pkl")
    timetable, train_infos, priorities = build_timetable_from_env(env, stations)

Station naming: cities are auto-detected from agent start/target positions and
named CITY_0, CITY_1, ... sorted by (row, col).
"""

from collections import deque
from typing import Dict, List, Tuple, Optional
from flatland.envs.persistence import RailEnvPersister
from flatland.envs.rail_generators import RailEnvTransitions

from core.log import get_logger

log = get_logger(__name__)


# ============== MAP IDENTITY ==============

def grid_key(grid) -> str:
    """Content-based key of a rail grid, for caches (K43: object ids can be reused)."""
    import hashlib
    return hashlib.sha1(grid.tobytes() + str(grid.shape).encode()).hexdigest()


# ============== CITY / JUNCTION DETECTION ==============

def detect_junctions(env) -> List[Tuple[int, int]]:
    """
    Detect all junction cells in the grid.

    A junction is any cell where a train has 3 or more valid travel directions
    (i.e. can branch, not just go straight or turn).
    """
    rail_trans = RailEnvTransitions()
    grid = env.rail.grid
    junctions = []

    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            cell = grid[r, c]
            if cell == 0:
                continue

            # Count directions from which this cell has valid exits
            valid_entry_dirs = 0
            for entry_dir in range(4):
                exits = rail_trans.get_transitions(cell, entry_dir)
                if any(exits):
                    valid_entry_dirs += 1

            if valid_entry_dirs >= 3:
                junctions.append((r, c))

    return junctions


def _cluster_positions(positions: set, cluster_radius: int = 3) -> List[Tuple[int, int]]:
 
    sorted_pos = sorted(positions)
    representatives = []

    for pos in sorted_pos:
        close_to_existing = any(
            abs(pos[0] - rep[0]) + abs(pos[1] - rep[1]) <= cluster_radius
            for rep in representatives
        )
        if not close_to_existing:
            representatives.append(pos)

    return representatives


def detect_stations(
    env,
    name_map: Optional[Dict[Tuple[int, int], str]] = None,
    cluster_radius: int = 3,
) -> Dict[str, Tuple[int, int]]:
   
    positions = set()
    for agent in env.agents:
        if agent.initial_position is not None:
            positions.add(tuple(agent.initial_position))
        if agent.target is not None:
            positions.add(tuple(agent.target))

    # Cluster so one city = one station
    representatives = _cluster_positions(positions, cluster_radius)

    stations = {}
    auto_idx = 0
    for rep in sorted(representatives):
        if name_map and rep in name_map:
            stations[name_map[rep]] = rep
        else:
            stations[f"CITY_{auto_idx}"] = rep
            auto_idx += 1

    return stations


# ============== MAIN LOADER ==============

def load_flatland_env(
    pkl_path: str,
    name_map: Optional[Dict[Tuple[int, int], str]] = None
) -> Tuple:
    """
    Load a Flatland environment from a .pkl file.

    Args:
        pkl_path: Path to .pkl file saved with RailEnvPersister.save()
        name_map: Optional dict mapping (row, col) -> station name.
                  Example: {(5, 0): 'GENEVA', (5, 34): 'ZURICH'}
                  Positions not in the map get auto-names like CITY_0.

    Returns:
        env:       RailEnv instance (already reset)
        stations:  Dict mapping name -> (row, col)
        junctions: List of (row, col) junction positions
    """
    env, _ = RailEnvPersister.load_new(pkl_path)
    env.reset()

    stations = detect_stations(env, name_map)
    junctions = detect_junctions(env)

    log.info("Loaded %s: grid %dx%d, %d agents, %d stations, %d junctions",
             pkl_path, env.width, env.height, env.get_num_agents(), len(stations), len(junctions))

    return env, stations, junctions


# ============== TIMETABLE BUILDER ==============

def build_timetable_from_env(
    env,
    stations: Dict[str, Tuple[int, int]],
    departure_offset: int = 1,
    stagger_departures: bool = True,
) -> Tuple:
    """
    Build a Timetable directly from env.agents.

    Reads each agent's initial_position, initial_direction, and target
    from the loaded env — these are set correctly by flatland's generator
    and work with any map.

    Args:
        env:               Loaded RailEnv
        stations:          Stations dict from load_flatland_env()
        departure_offset:  First train departs at this timestep (default 1)
        stagger_departures: If True, each train departs 1 step later than
                            the previous (avoids spawn collisions)

    Returns:
        timetable:   Timetable object ready for ConflictResolver / SafetyVerifier
        train_infos: Dict mapping train_id -> TrainInfo
        priorities:  Dict mapping train_id -> float priority
    """
    from core.timetable import Timetable, TrainSchedule
    from core.train_info import TrainInfo, TrainType, calculate_priority

    # Reverse lookup: (row, col) -> station name
    pos_to_name = {v: k for k, v in stations.items()}

    schedules = {}
    train_infos = {}
    priorities = {}

    for i, agent in enumerate(env.agents):
        start = tuple(agent.initial_position)
        target = tuple(agent.target)

        start_dir = int(agent.initial_direction)
        route = compute_route_bfs(
            env, start, target,
            use_transitions=True,
            start_direction=start_dir,
        )
        if not route:
            # Fallback: try all directions (e.g. station with multiple entries)
            route = compute_route_bfs(env, start, target, use_transitions=True)

        if not route:
            log.warning("No route for agent %d (%s -> %s), skipping.", i, start, target)
            continue

        departure = departure_offset + (i if stagger_departures else 0)

        schedules[i] = TrainSchedule(
            train_id=i,
            planned_departure=departure,
            planned_arrival=departure + len(route),
            route=route,
        )

        start_name = pos_to_name.get(start, str(start))
        target_name = pos_to_name.get(target, str(target))

        train_infos[i] = TrainInfo(
            train_id=i,
            name=f"Train-{i} ({start_name}->{target_name})",
            train_type=TrainType.PASSENGER_LOCAL,
            passenger_count=100,
        )
        priorities[i] = calculate_priority(train_infos[i])

    timetable = Timetable(schedules=schedules, priorities=priorities)

    log.info("Timetable built: %d trains scheduled", len(schedules))

    return timetable, train_infos, priorities


# ============== ROUTES (from Corridor_environment) ==============

def compute_all_routes_bfs(env, start: Tuple[int, int], goal: Tuple[int, int], 
                           max_routes: int = 5, 
                           key_junctions: List[Tuple[int, int]] = None,
                           use_transitions: bool = False,
                           start_direction: Optional[int] = None) -> List[List[Tuple[int, int]]]:
    """
    Find multiple routes from start to goal using BFS.

    Args:
        env: Rail environment
        start: Starting position (row, col)
        goal: Goal position (row, col)
        max_routes: Maximum number of routes to return
        key_junctions: unused, kept for compatibility
        use_transitions: unused, kept for compatibility (routes always follow
                         Flatland transitions)
        start_direction: If given, seed BFS only with this direction. This MUST
                         match agent.initial_direction for loaded maps so that
                         route[0]->route[1] is compatible with how the agent spawns.
                         Without this, the BFS may return routes starting in the
                         opposite direction to initial_direction, causing an immediate
                         OFF-ROUTE on the first step.
    """
    if start == goal:
        return [[start]]
    
    grid = env.rail.grid
    height, width = grid.shape
    
    # Direction offsets: N=0, E=1, S=2, W=3
    dir_offsets = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    
    # Strict mode: use Flatland's transition system
    from flatland.envs.rail_generators import RailEnvTransitions
    rail_trans = RailEnvTransitions()

    queue = deque()
    # If start_direction given, only seed from that direction.
    # This ensures route[0]->route[1] matches agent.initial_direction.
    seed_dirs = [start_direction] if start_direction is not None else range(4)
    for initial_dir in seed_dirs:
        queue.append((start, initial_dir, [start]))

    found_routes = []
    visited = set()
    max_path_length = height + width + 40

    while queue and len(found_routes) < max_routes * 10:
        pos, facing_dir, path = queue.popleft()

        if len(path) > max_path_length:
            continue

        state = (pos, facing_dir)
        if state in visited:
            continue
        visited.add(state)

        r, c = pos
        cell = grid[r, c]

        if cell == 0:
            continue

        valid_exits = rail_trans.get_transitions(cell, facing_dir)

        for exit_dir in range(4):
            if not valid_exits[exit_dir]:
                continue

            dr, dc = dir_offsets[exit_dir]
            nr, nc = r + dr, c + dc

            if not (0 <= nr < height and 0 <= nc < width):
                continue

            next_cell = grid[nr, nc]
            if next_cell == 0 or (nr, nc) in path:
                continue

            # Train continues traveling in the same direction (exit_dir)
            travel_dir = exit_dir
            next_valid = rail_trans.get_transitions(next_cell, travel_dir)
            if not any(next_valid):
                continue

            new_path = path + [(nr, nc)]

            if (nr, nc) == goal:
                found_routes.append(new_path)
            else:
                queue.append(((nr, nc), travel_dir, new_path))

    # Sort by length
    found_routes.sort(key=len)
    
    # Remove duplicates and select diverse routes
    unique_routes = []
    seen_paths = set()
    
    for route in found_routes:
        route_tuple = tuple(route)
        if route_tuple in seen_paths:
            continue
        seen_paths.add(route_tuple)
        
        if len(unique_routes) >= max_routes:
            break
        
        route_rows = set(p[0] for p in route)
        
        is_different = True
        for existing in unique_routes:
            existing_rows = set(p[0] for p in existing)
            
            if route_rows == existing_rows:
                route_middle = set(route[len(route)//3 : 2*len(route)//3])
                existing_middle = set(existing[len(existing)//3 : 2*len(existing)//3])
                
                if route_middle and existing_middle:
                    overlap = len(route_middle & existing_middle) / max(len(route_middle), len(existing_middle))
                    if overlap > 0.7:
                        is_different = False
                        break
        
        if is_different:
            unique_routes.append(route)
    
    return unique_routes


def compute_route_bfs(env, start: Tuple[int, int], goal: Tuple[int, int], 
                      use_transitions: bool = False,
                      start_direction: Optional[int] = None) -> List[Tuple[int, int]]:
    """
    Find the shortest route from start to goal.

    Args:
        env: Rail environment
        start: Starting position
        goal: Goal position
        use_transitions: unused, kept for compatibility
        start_direction: If given, constrain BFS to start in this direction only.
                         Pass agent.initial_direction for loaded maps.
    """
    routes = compute_all_routes_bfs(
        env, start, goal, max_routes=1,
        use_transitions=use_transitions,
        start_direction=start_direction,
    )
    return routes[0] if routes else []
