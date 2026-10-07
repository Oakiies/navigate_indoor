"""NavigationSession — per-session state for one navigation run."""
from __future__ import annotations
import queue
from dataclasses import dataclass, field


@dataclass
class NavigationSession:
    session_id: str
    destination: str
    destination_floor: str
    video_filename: str
    retrieval_mode: str
    debug_mode: bool
    start_floor: str | None = None  # None = auto-detect

    active: bool = True
    current_floor: str = ''
    current_position: dict | None = None
    current_orientation: float | None = None
    path: list = field(default_factory=list)
    path_segments: list = field(default_factory=list)
    destination_coords: dict | None = None
    reached_dest: bool = False
    active_turn: dict | None = None  # sticky turn locked to the corner being executed
    route_cache: dict | None = None  # resolved route, held until the user leaves it
    ar_hold: dict | None = None      # last AR frame, redrawn briefly across dropouts
    ar_last_ts: float | None = None  # timestamp of the last AR decision
    ar_step_s: float | None = None   # learned gap between updates, for the hold budget
    frame_count: int = 0
    history: list = field(default_factory=list)
    debug_data: dict = field(default_factory=lambda: {
        'frames': [],
        'localization_history': [],
        'comparison_modes': ['orb', 'superpoint'],
        'baseline_mode': 'orb'
    })
    smoother: object = None  # KalmanSmoother, initialized in process_navigation
    queue: queue.Queue = field(default_factory=queue.Queue)
