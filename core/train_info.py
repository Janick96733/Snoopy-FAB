"""
Train information and priority calculation.

Provides:
- TrainType: Enum for train categories
- TrainInfo: Train properties that affect priority and passenger metrics
- calculate_priority(): priority used by the default solver and the rule
  baselines (not a Snoopy input, D35/D40)

Connection model (D34): a passenger train may have a connection at its
target. If it arrives later than `transfer_window_end`, its
`transfer_passengers` wait `connection_frequency` minutes (1 step = 1 min)
for the next service. The connecting train is not simulated.

Priority (D35, rebalanced 14.10.2026):
    priority = type_weight x passenger_factor x connection_factor x delay_factor
    passenger_factor  = 1 + passengers / 500
    connection_factor = 1 + min(1, transfer_passengers x frequency / CONNECTION_SCALE)
    delay_factor      = 1 + (current_delay / 60) x 0.5
Before, connection_factor was frequency / 10 for every train (range 1-12),
which made a freight train on a 120-min line outrank a full express.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional


class TrainType(Enum):
    """Train categories with base priority weights."""
    PASSENGER_EXPRESS = "passenger_express"
    PASSENGER_LOCAL = "passenger_local"
    FREIGHT = "freight"
    MAINTENANCE = "maintenance"


PASSENGER_TYPES = (TrainType.PASSENGER_EXPRESS, TrainType.PASSENGER_LOCAL)

# Base priority weights by train type
TRAIN_TYPE_WEIGHTS: Dict[TrainType, float] = {
    TrainType.PASSENGER_EXPRESS: 1.5,
    TrainType.PASSENGER_LOCAL: 1.0,
    TrainType.FREIGHT: 0.3,
    TrainType.MAINTENANCE: 0.1,
}

# transfer passengers x frequency (passenger-minutes at stake) that doubles priority
CONNECTION_SCALE = 6000.0


@dataclass
class TrainInfo:
    """
    Information about a train that affects its priority and the passenger metric.

    Attributes:
        train_id: Unique identifier
        train_type: Category (passenger, freight, etc.)
        passenger_count: Passengers on board (0 for freight/maintenance)
        transfer_passengers: Passengers who change to a connecting line at the target (0 = no connection)
        transfer_window_end: Latest arrival step at which the connection is still reached (None = no connection)
        connection_frequency: Minutes between services of the connecting line (0 = no connection)
        speed: Cells per timestep (1.0 = normal)
        current_delay: Current delay in timesteps (set during a run)
    """
    train_id: int
    train_type: TrainType = TrainType.PASSENGER_LOCAL
    passenger_count: int = 0
    transfer_passengers: int = 0
    transfer_window_end: Optional[int] = None
    connection_frequency: int = 0
    speed: float = 1.0
    current_delay: int = 0
    name: Optional[str] = None

    def __post_init__(self):
        if self.name is None:
            self.name = f"Train {self.train_id}"

    @property
    def has_connection(self) -> bool:
        return self.transfer_passengers > 0 and self.transfer_window_end is not None

    def misses_connection(self, arrival: Optional[int]) -> bool:
        """True if a train with a connection arrives after the transfer window (or never)."""
        if not self.has_connection:
            return False
        return arrival is None or arrival > self.transfer_window_end


def _factors(info: TrainInfo):
    base = TRAIN_TYPE_WEIGHTS.get(info.train_type, 1.0)
    passenger_factor = 1.0 + info.passenger_count / 500
    at_stake = info.transfer_passengers * info.connection_frequency if info.has_connection else 0
    connection_factor = 1.0 + min(1.0, at_stake / CONNECTION_SCALE)
    delay_factor = 1.0 + (info.current_delay / 60) * 0.5
    return base, passenger_factor, connection_factor, delay_factor


def calculate_priority(train_info: TrainInfo) -> float:
    """
    Priority (higher = more important not to delay).

    Examples:
        Express, 400 pax, no connection:              1.5 x 1.8 x 1.0 = 2.70
        Express, 400 pax, 100 transfer pax, 60 min:   1.5 x 1.8 x 2.0 = 5.40
        Local, 50 pax, no connection:                 1.0 x 1.1 x 1.0 = 1.10
        Freight:                                      0.3 x 1.0 x 1.0 = 0.30
    """
    base, pf, cf, df = _factors(train_info)
    return base * pf * cf * df


def get_priority_explanation(train_info: TrainInfo) -> str:
    """Human-readable priority calculation (GUI, debugging)."""
    base, pf, cf, df = _factors(train_info)
    conn = (f"{train_info.transfer_passengers} transfer pax, {train_info.connection_frequency} min line"
            if train_info.has_connection else "no connection")
    return "\n".join([
        f"Priority calculation for {train_info.name}:",
        f"  Base ({train_info.train_type.value}): {base:.2f}",
        f"  x Passenger factor ({train_info.passenger_count} pax): {pf:.2f}",
        f"  x Connection factor ({conn}): {cf:.2f}",
        f"  x Delay factor ({train_info.current_delay} steps late): {df:.2f}",
        f"  = Total priority: {base * pf * cf * df:.2f}",
    ])
