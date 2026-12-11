"""Event-driven + time-stepped DFJSP-AGV-CFR workshop scheduling simulator.

Couples upper-level flexible job-shop scheduling (operation sequencing, machine
selection, AGV dispatching, finite buffers, dynamic arrivals & breakdowns) with
lower-level multi-AGV conflict-free grid routing (PIBT or MAPF-World).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from env.layouts import (
    ChargerSpec,
    JobSpec,
    WorkshopLayout,
    build_congested_workshop,
    build_green_dualzone_workshop,
    build_green_micro_workshop,
    build_small_workshop,
    build_unseen_altcorridor_workshop,
    build_unseen_bottleneck_workshop,
    build_warehouse_workshop,
    generate_fjsp_jobs,
)
from env.routers import MOVES, BaseAGVRouter, PIBTRouter


@dataclass
class EnvConfig:
    layout_type: str = "small"  # "small", "congested", "warehouse", "unseen_bottleneck", "unseen_altcorridor", "green_micro", "green_dualzone"
    num_machines: int = 8
    num_agvs: int = 12
    in_buffer_cap: int = 3
    out_buffer_cap: int = 3
    num_initial_jobs: int = 12
    num_dynamic_jobs: int = 8
    ops_per_job_range: Tuple[int, int] = (3, 4)
    proc_time_range: Tuple[int, int] = (8, 22)
    flexibility_range: Tuple[int, int] = (2, 4)
    mean_interarrival: float = 18.0
    due_date_tightness: float = 1.6
    heterogeneous_speeds: bool = False
    urgent_job_prob: float = 0.0  # Emergency rush-order ratio among dynamic jobs
    breakdown_prob: float = 0.0  # Per-tick breakdown probability per active machine
    breakdown_duration: Tuple[int, int] = (10, 25)
    use_shared_breakdown_stream: bool = True  # Pre-generate per-machine failure stream for fair paired tests
    # Green energy & AGV battery/charging extensions (G-DFJSP-AGV-C)
    enable_green_charging: bool = False
    battery_init: float = 1.0
    battery_init_range: Optional[Tuple[float, float]] = None  # Optional staggered initial SoC range
    battery_max: float = 1.0
    battery_safe: float = 0.15
    battery_warn: float = 0.35
    battery_elig_charge: float = 0.50
    battery_target_charge: float = 0.88
    battery_resume_charge: float = 0.55
    battery_safety_margin: float = 1.15
    agv_empty_drain: float = 0.008  # Normalized SoC per empty move tick
    agv_load_drain: float = 0.014  # Normalized SoC per loaded move tick
    agv_wait_drain: float = 0.0025  # Normalized SoC per congested wait tick
    agv_idle_drain: float = 0.0  # Normalized SoC per idle parked tick
    battery_energy_scale: float = 100.0  # Energy units per 1.0 normalized SoC
    charge_efficiency: float = 0.90  # Charging conversion efficiency eta_chg
    allow_opportunistic_interrupt: bool = True  # Allow early dispatch from CHARGING if soc >= battery_resume_charge
    enable_battery_limp_mode: bool = False  # BMS low-SoC protection: 50% speed + over-discharge penalty when SoC < battery_safe
    max_ticks: int = 2000
    seed: int = 0


@dataclass
class MachineState:
    machine_id: int
    pos: Tuple[int, int]
    in_buffer_cap: int
    out_buffer_cap: int
    proc_power: float = 4.0
    idle_power: float = 0.45
    in_buffer: List[Tuple[int, int]] = field(default_factory=list)  # (job_id, op_idx)
    reserved_in: int = 0  # Incoming AGVs heading to drop off at this machine
    out_buffer: List[Tuple[int, int]] = field(default_factory=list)  # completed (job_id, op_idx)
    current_op: Optional[Tuple[int, int]] = None
    remaining_proc: int = 0
    breakdown_remaining: int = 0
    busy_ticks: int = 0
    idle_ticks: int = 0
    proc_energy: float = 0.0
    idle_energy: float = 0.0

    @property
    def available_in_slots(self) -> int:
        return self.in_buffer_cap - len(self.in_buffer) - self.reserved_in


@dataclass
class ChargerState:
    charger_id: int
    pos: Tuple[int, int]
    capacity: int = 1
    charge_rate: float = 0.04
    charging_agvs: List[int] = field(default_factory=list)
    reserved_agvs: List[int] = field(default_factory=list)
    waiting_agvs: List[int] = field(default_factory=list)
    total_charge_ticks: int = 0

    @property
    def available_slots(self) -> int:
        return self.capacity - len(self.charging_agvs) - len(self.reserved_agvs) - len(self.waiting_agvs)

    @property
    def active_load(self) -> int:
        return len(self.charging_agvs) + len(self.reserved_agvs) + len(self.waiting_agvs)


@dataclass
class AGVState:
    agv_id: int
    pos: Tuple[int, int]
    home_pos: Tuple[int, int]
    target: Tuple[int, int]
    mode: str = "IDLE"  # "IDLE", "TO_PICKUP", "TO_DROPOFF", "TO_CHARGE", "CHARGING"
    job_id: Optional[int] = None
    op_idx: Optional[int] = None
    src_machine: Optional[int] = None  # None means LU depot
    dst_machine: Optional[int] = None  # None means final finished-goods depot
    charger_id: Optional[int] = None
    trip_start_tick: int = 0
    trip_ideal_bfs: int = 0
    trip_wait_ticks: int = 0
    total_wait_ticks: int = 0
    total_active_ticks: int = 0
    loaded: bool = False
    recent_waits: deque = field(default_factory=lambda: deque(maxlen=5))
    soc: float = 1.0
    min_soc_seen: float = 1.0
    charge_start_tick: int = 0
    charge_start_soc: float = 0.0
    move_energy: float = 0.0
    charge_loss_energy: float = 0.0
    num_charges: int = 0
    charge_wait_ticks: int = 0
    low_battery_violations: int = 0


@dataclass
class ChargeRecord:
    agv_id: int
    charger_id: int
    start_tick: int
    end_tick: int
    soc_start: float
    soc_end: float
    energy_loss: float


@dataclass
class JobRuntime:
    spec: JobSpec
    next_op_to_dispatch: int = 0
    completed_ops: int = 0
    current_loc_pos: Tuple[int, int] = (0, 0)
    current_loc_machine: Optional[int] = None  # None = depot
    ready_for_pickup: bool = False
    in_transit: bool = False
    finished: bool = False
    completion_tick: int = -1


@dataclass
class GanttRecord:
    machine_id: int
    job_id: int
    op_idx: int
    start_tick: int
    end_tick: int


@dataclass
class TripRecord:
    agv_id: int
    job_id: int
    op_idx: int
    phase: str  # "EMPTY_TO_PICKUP" or "LOADED_TO_DROPOFF"
    ideal_bfs: int
    actual_ticks: int
    wait_ticks: int
    start_tick: int
    end_tick: int


class DFJSPAGVEnv:
    """High-fidelity DFJSP-AGV-CFR simulator with pluggable lower-level MAPF router."""

    def __init__(self, config: EnvConfig, router: Optional[BaseAGVRouter] = None):
        self.cfg = config
        if config.layout_type == "small":
            self.layout: WorkshopLayout = build_small_workshop(
                num_machines=config.num_machines,
                in_buffer_cap=config.in_buffer_cap,
                out_buffer_cap=config.out_buffer_cap,
            )
        elif config.layout_type == "congested":
            self.layout = build_congested_workshop(
                num_machines=config.num_machines,
                in_buffer_cap=config.in_buffer_cap,
                out_buffer_cap=config.out_buffer_cap,
            )
        elif config.layout_type == "warehouse":
            self.layout = build_warehouse_workshop(
                num_machines=config.num_machines,
                in_buffer_cap=config.in_buffer_cap,
                out_buffer_cap=config.out_buffer_cap,
            )
        elif config.layout_type == "unseen_bottleneck":
            self.layout = build_unseen_bottleneck_workshop(
                num_machines=config.num_machines,
                in_buffer_cap=config.in_buffer_cap,
                out_buffer_cap=config.out_buffer_cap,
            )
        elif config.layout_type == "unseen_altcorridor":
            self.layout = build_unseen_altcorridor_workshop(
                num_machines=config.num_machines,
                in_buffer_cap=config.in_buffer_cap,
                out_buffer_cap=config.out_buffer_cap,
            )
        elif config.layout_type == "green_micro":
            self.layout = build_green_micro_workshop(
                num_machines=config.num_machines,
                in_buffer_cap=config.in_buffer_cap,
                out_buffer_cap=config.out_buffer_cap,
            )
        elif config.layout_type == "green_dualzone":
            self.layout = build_green_dualzone_workshop(
                num_machines=config.num_machines,
                in_buffer_cap=config.in_buffer_cap,
                out_buffer_cap=config.out_buffer_cap,
            )
        else:
            raise ValueError(f"Unknown layout_type: {config.layout_type}")

        self.router: BaseAGVRouter = router if router is not None else PIBTRouter()
        self._bfs_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self._bfs_path_cache: Dict[Tuple[Tuple[int, int], Tuple[int, int]], Tuple[Tuple[int, int], ...]] = {}
        self._bfs_corridor_cache: Dict[Tuple[Tuple[int, int], Tuple[int, int]], frozenset] = {}
        self.rng = np.random.default_rng(config.seed)

        self.tick: int = 0
        self.machines: List[MachineState] = []
        self.chargers: List[ChargerState] = []
        self.agvs: List[AGVState] = []
        self.jobs: Dict[int, JobRuntime] = {}
        self.gantt: List[GanttRecord] = []
        self.trips: List[TripRecord] = []
        self.charge_records: List[ChargeRecord] = []
        self.collision_blocks: int = 0
        self.candidate_conflicts: int = 0
        self.shield_overrides: int = 0
        self.disruption_count: int = 0
        self.last_disruption_tick: int = -10**6
        self.router_infer_ms: List[float] = []
        self.router_shield_ms: List[float] = []
        self._breakdown_u: Optional[np.ndarray] = None
        self._breakdown_dur: Optional[np.ndarray] = None
        self._active_gantt_start: Dict[int, int] = {}
        self._baseline_machine_plan: Dict[Tuple[int, int], int] = {}
        self._baseline_start_plan: Dict[Tuple[int, int], int] = {}
        self._baseline_makespan: float = 1.0
        self._assigned_machines: Dict[Tuple[int, int], int] = {}
        self.cell_visit_counts: np.ndarray = np.zeros(self.layout.shape, dtype=np.int32)
        self.cell_wait_counts: np.ndarray = np.zeros(self.layout.shape, dtype=np.int32)

    # ------------------------------------------------------------------
    # Distance & POGEMA Observation Utilities
    # ------------------------------------------------------------------
    def bfs_distance(self, target: Tuple[int, int]) -> np.ndarray:
        if target in self._bfs_cache:
            return self._bfs_cache[target]
        grid = self.layout.grid
        H, W = grid.shape
        dist = np.full((H, W), 10**6, dtype=np.int32)
        tx, ty = target
        dist[tx, ty] = 0
        q = deque([(tx, ty)])
        while q:
            x, y = q.popleft()
            d = dist[x, y] + 1
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < H and 0 <= ny < W and grid[nx, ny] == 0 and dist[nx, ny] > d:
                    dist[nx, ny] = d
                    q.append((nx, ny))
        self._bfs_cache[target] = dist
        return dist

    def distance_between(self, a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return int(self.bfs_distance(b)[a])

    def bfs_path(self, src: Tuple[int, int], dst: Tuple[int, int]) -> Tuple[Tuple[int, int], ...]:
        """Return a deterministic shortest traversable grid path from src to dst."""
        key = (src, dst)
        if key in self._bfs_path_cache:
            return self._bfs_path_cache[key]
        dmap = self.bfs_distance(dst)
        H, W = self.layout.shape
        path = [src]
        cur = src
        max_steps = H * W
        while cur != dst and max_steps > 0:
            max_steps -= 1
            cx, cy = cur
            best_d = int(dmap[cx, cy])
            nxt_cell = None
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < H and 0 <= ny < W and self.layout.grid[nx, ny] == 0:
                    nd = int(dmap[nx, ny])
                    if nd < best_d:
                        best_d = nd
                        nxt_cell = (nx, ny)
            if nxt_cell is None:
                break
            path.append(nxt_cell)
            cur = nxt_cell
        res = tuple(path)
        self._bfs_path_cache[key] = res
        return res

    def bfs_corridor_cells(self, src: Tuple[int, int], dst: Tuple[int, int]) -> frozenset:
        """Return traversable cells along the BFS path plus their traversable 4-neighbors.

        Respects solid partition walls: never leaks across obstacle walls unlike bounding boxes.
        """
        key = (src, dst)
        if key in self._bfs_corridor_cache:
            return self._bfs_corridor_cache[key]
        path = self.bfs_path(src, dst)
        H, W = self.layout.shape
        grid = self.layout.grid
        cells = set(path)
        for cx, cy in path:
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < H and 0 <= ny < W and grid[nx, ny] == 0:
                    cells.add((nx, ny))
        res = frozenset(cells)
        self._bfs_corridor_cache[key] = res
        return res

    def nearest_charger_distance(self, pos: Tuple[int, int]) -> Tuple[int, int]:
        """Return (min_bfs_dist, charger_id) from `pos` to the nearest charging station."""
        if not self.chargers:
            return 0, -1
        best_d = 10**6
        best_c = 0
        for c in self.chargers:
            d = self.distance_between(pos, c.pos)
            if d < best_d:
                best_d = d
                best_c = c.charger_id
        return best_d, best_c

    def estimate_trip_soc_drain(
        self,
        agv_pos: Tuple[int, int],
        pickup_pos: Tuple[int, int],
        dropoff_pos: Tuple[int, int],
    ) -> float:
        """Nominal normalized SoC drain for empty pickup leg + loaded dropoff leg."""
        d_empty = self.distance_between(agv_pos, pickup_pos)
        d_load = self.distance_between(pickup_pos, dropoff_pos)
        return float(d_empty * self.cfg.agv_empty_drain + d_load * self.cfg.agv_load_drain)

    def can_agv_safely_dispatch(
        self,
        agv: AGVState,
        jr: JobRuntime,
        mid: int,
    ) -> bool:
        """Hard battery reachability shield (Section 3.3 of Stage 2 spec)."""
        if not self.cfg.enable_green_charging:
            return True
        # Same-machine consecutive operation requires zero AGV motion
        if jr.current_loc_machine == mid:
            return True
        dst_pos = self.machines[mid].pos
        trip_drain = self.estimate_trip_soc_drain(agv.pos, jr.current_loc_pos, dst_pos)
        d_to_chg, _ = self.nearest_charger_distance(dst_pos)
        return_drain = float(d_to_chg * self.cfg.agv_empty_drain)
        required = self.cfg.battery_safety_margin * (trip_drain + return_drain) + 4.0 * self.cfg.agv_wait_drain
        return (agv.soc - required) >= self.cfg.battery_safe

    def can_agv_safely_reach_charger(self, agv: AGVState, cid: int) -> bool:
        """Check whether an AGV can reach charger `cid` without dropping below safety floor."""
        if not self.cfg.enable_green_charging:
            return False
        d_chg = self.distance_between(agv.pos, self.chargers[cid].pos)
        required = self.cfg.battery_safety_margin * float(d_chg * self.cfg.agv_empty_drain)
        return (agv.soc - required) >= self.cfg.battery_safe

    def record_baseline_plan(
        self,
        machine_plan: Dict[Tuple[int, int], int],
        start_plan: Dict[Tuple[int, int], int],
        baseline_makespan: float,
    ) -> None:
        """Store pre-disruption baseline schedule for computing rescheduling stability F_stab."""
        self._baseline_machine_plan = dict(machine_plan)
        self._baseline_start_plan = dict(start_plan)
        self._baseline_makespan = max(1.0, float(baseline_makespan))

    def clone_lightweight(self) -> "DFJSPAGVEnv":
        """Fast shallow-layout + deep-runtime snapshot for WM lookahead branching."""
        clone = object.__new__(DFJSPAGVEnv)
        clone.cfg = self.cfg
        clone.layout = self.layout
        clone.router = self.router
        clone._bfs_cache = self._bfs_cache
        clone._bfs_path_cache = self._bfs_path_cache
        clone._bfs_corridor_cache = self._bfs_corridor_cache
        clone.rng = np.random.default_rng(self.cfg.seed + self.tick + 1)
        clone.tick = self.tick
        clone.machines = [
            MachineState(
                machine_id=m.machine_id,
                pos=m.pos,
                in_buffer_cap=m.in_buffer_cap,
                out_buffer_cap=m.out_buffer_cap,
                proc_power=m.proc_power,
                idle_power=m.idle_power,
                in_buffer=list(m.in_buffer),
                reserved_in=m.reserved_in,
                out_buffer=list(m.out_buffer),
                current_op=m.current_op,
                remaining_proc=m.remaining_proc,
                breakdown_remaining=m.breakdown_remaining,
                busy_ticks=m.busy_ticks,
                idle_ticks=m.idle_ticks,
                proc_energy=m.proc_energy,
                idle_energy=m.idle_energy,
            )
            for m in self.machines
        ]
        clone.chargers = [
            ChargerState(
                charger_id=c.charger_id,
                pos=c.pos,
                capacity=c.capacity,
                charge_rate=c.charge_rate,
                charging_agvs=list(c.charging_agvs),
                reserved_agvs=list(c.reserved_agvs),
                waiting_agvs=list(c.waiting_agvs),
                total_charge_ticks=c.total_charge_ticks,
            )
            for c in self.chargers
        ]
        clone.agvs = [
            AGVState(
                agv_id=a.agv_id,
                pos=a.pos,
                home_pos=a.home_pos,
                target=a.target,
                mode=a.mode,
                job_id=a.job_id,
                op_idx=a.op_idx,
                src_machine=a.src_machine,
                dst_machine=a.dst_machine,
                charger_id=a.charger_id,
                trip_start_tick=a.trip_start_tick,
                trip_ideal_bfs=a.trip_ideal_bfs,
                trip_wait_ticks=a.trip_wait_ticks,
                total_wait_ticks=a.total_wait_ticks,
                total_active_ticks=a.total_active_ticks,
                loaded=a.loaded,
                recent_waits=deque(a.recent_waits, maxlen=5),
                soc=a.soc,
                min_soc_seen=a.min_soc_seen,
                charge_start_tick=a.charge_start_tick,
                charge_start_soc=a.charge_start_soc,
                move_energy=a.move_energy,
                charge_loss_energy=a.charge_loss_energy,
                num_charges=a.num_charges,
                charge_wait_ticks=a.charge_wait_ticks,
                low_battery_violations=a.low_battery_violations,
            )
            for a in self.agvs
        ]
        clone.jobs = {
            jid: JobRuntime(
                spec=jr.spec,
                next_op_to_dispatch=jr.next_op_to_dispatch,
                completed_ops=jr.completed_ops,
                current_loc_pos=jr.current_loc_pos,
                current_loc_machine=jr.current_loc_machine,
                ready_for_pickup=jr.ready_for_pickup,
                in_transit=jr.in_transit,
                finished=jr.finished,
                completion_tick=jr.completion_tick,
            )
            for jid, jr in self.jobs.items()
        }
        clone.gantt = list(self.gantt)
        clone.trips = list(self.trips)
        clone.charge_records = list(self.charge_records)
        clone.collision_blocks = self.collision_blocks
        clone.candidate_conflicts = self.candidate_conflicts
        clone.shield_overrides = self.shield_overrides
        clone.disruption_count = self.disruption_count
        clone.last_disruption_tick = self.last_disruption_tick
        clone.router_infer_ms = []
        clone.router_shield_ms = []
        clone._breakdown_u = self._breakdown_u
        clone._breakdown_dur = self._breakdown_dur
        clone._active_gantt_start = dict(self._active_gantt_start)
        clone._baseline_machine_plan = self._baseline_machine_plan
        clone._baseline_start_plan = self._baseline_start_plan
        clone._baseline_makespan = self._baseline_makespan
        clone._assigned_machines = dict(self._assigned_machines)
        clone.cell_visit_counts = self.cell_visit_counts.copy()
        clone.cell_wait_counts = self.cell_wait_counts.copy()
        return clone

    def get_agv_meta(self) -> List[dict]:
        """Return per-AGV load/priority/slack/SoC metadata for priority-aware tokens."""
        meta_list: List[dict] = []
        for a in self.agvs:
            soc_bucket = 2 if a.soc < 0.30 else (1 if a.soc < 0.55 else 0)
            if a.mode == "TO_CHARGE":
                meta_list.append(
                    {
                        "load_state": 1,
                        "priority_tier": 3 if a.soc < self.cfg.battery_warn else 2,
                        "slack_bucket": soc_bucket,
                        "soc_bucket": soc_bucket,
                        "is_charging_trip": 1,
                    }
                )
            elif a.mode in ("IDLE", "CHARGING") or a.job_id is None:
                meta_list.append(
                    {
                        "load_state": 0,
                        "priority_tier": 0,
                        "slack_bucket": 0,
                        "soc_bucket": soc_bucket,
                        "is_charging_trip": 0,
                    }
                )
            else:
                jr = self.jobs[a.job_id]
                load_state = 2 if a.loaded else 1
                p = jr.spec.priority
                prio_tier = 3 if p >= 2.0 else (2 if p >= 1.5 else 1)
                slack = jr.spec.due_date - self.tick
                slack_bucket = 2 if slack <= 0 else (1 if slack <= 40 else 0)
                meta_list.append(
                    {
                        "load_state": load_state,
                        "priority_tier": prio_tier,
                        "slack_bucket": slack_bucket,
                        "soc_bucket": soc_bucket,
                        "is_charging_trip": 0,
                    }
                )
        return meta_list

    def get_pogema_observations(self) -> List[dict]:
        """Return POGEMA-compatible observations with 5-cell obstacle border for MAPF-World."""
        padded = np.pad(self.layout.grid, pad_width=5, mode="constant", constant_values=1)
        return [
            {
                "global_obstacles": padded,
                "global_xy": (agv.pos[0] + 5, agv.pos[1] + 5),
                "global_target_xy": (agv.target[0] + 5, agv.target[1] + 5),
            }
            for agv in self.agvs
        ]

    # ------------------------------------------------------------------
    # Episode Lifecycle
    # ------------------------------------------------------------------
    def reset(
        self, seed: Optional[int] = None, custom_jobs: Optional[List[JobSpec]] = None
    ) -> Dict[str, Any]:
        ep_seed = self.cfg.seed if seed is None else seed
        self.rng = np.random.default_rng(ep_seed)
        self.tick = 0
        self.gantt.clear()
        self.trips.clear()
        self.charge_records.clear()
        self.collision_blocks = 0
        self.candidate_conflicts = 0
        self.shield_overrides = 0
        self.disruption_count = 0
        self.last_disruption_tick = -10**6
        self.router_infer_ms.clear()
        self.router_shield_ms.clear()
        self._active_gantt_start.clear()
        self._baseline_machine_plan.clear()
        self._baseline_start_plan.clear()
        self._baseline_makespan = 1.0
        self._assigned_machines.clear()
        self.cell_visit_counts = np.zeros(self.layout.shape, dtype=np.int32)
        self.cell_wait_counts = np.zeros(self.layout.shape, dtype=np.int32)

        # Pre-generate deterministic per-machine breakdown stream for strict paired fairness
        if self.cfg.use_shared_breakdown_stream and self.cfg.breakdown_prob > 0.0:
            bd_rng = np.random.default_rng(ep_seed + 77777)
            n_m = len(self.layout.machines)
            max_t = self.cfg.max_ticks + 5
            self._breakdown_u = bd_rng.random((n_m, max_t))
            self._breakdown_dur = bd_rng.integers(
                self.cfg.breakdown_duration[0],
                self.cfg.breakdown_duration[1] + 1,
                size=(n_m, max_t),
            )
        else:
            self._breakdown_u = None
            self._breakdown_dur = None

        self.machines = [
            MachineState(
                machine_id=ms.machine_id,
                pos=ms.pos,
                in_buffer_cap=ms.in_buffer_cap,
                out_buffer_cap=ms.out_buffer_cap,
                proc_power=ms.proc_power,
                idle_power=ms.idle_power,
            )
            for ms in self.layout.machines
        ]
        self.chargers = [
            ChargerState(
                charger_id=cs.charger_id,
                pos=cs.pos,
                capacity=cs.capacity,
                charge_rate=cs.charge_rate,
            )
            for cs in self.layout.chargers
        ]

        # Spawn AGVs on distinct parking positions
        if self.cfg.num_agvs > len(self.layout.parking_positions):
            raise ValueError(
                f"Requested {self.cfg.num_agvs} AGVs but layout only has "
                f"{len(self.layout.parking_positions)} spawn slots"
            )
        spawn_slots = self.layout.parking_positions[: self.cfg.num_agvs]
        self.agvs = []
        for i, pos in enumerate(spawn_slots):
            if self.cfg.battery_init_range is not None:
                lo, hi = self.cfg.battery_init_range
                init_soc = float(self.rng.uniform(lo, hi))
            else:
                init_soc = float(self.cfg.battery_init)
            init_soc = float(np.clip(init_soc, self.cfg.battery_safe, self.cfg.battery_max))
            self.agvs.append(
                AGVState(
                    agv_id=i,
                    pos=pos,
                    home_pos=pos,
                    target=pos,
                    soc=init_soc,
                    min_soc_seen=init_soc,
                )
            )

        if custom_jobs is not None:
            job_specs = custom_jobs
        else:
            job_specs = generate_fjsp_jobs(
                num_initial_jobs=self.cfg.num_initial_jobs,
                num_dynamic_jobs=self.cfg.num_dynamic_jobs,
                num_machines=len(self.machines),
                ops_per_job_range=self.cfg.ops_per_job_range,
                proc_time_range=self.cfg.proc_time_range,
                flexibility_range=self.cfg.flexibility_range,
                mean_interarrival=self.cfg.mean_interarrival,
                due_date_tightness=self.cfg.due_date_tightness,
                heterogeneous_speeds=self.cfg.heterogeneous_speeds,
                urgent_job_prob=self.cfg.urgent_job_prob,
                seed=ep_seed,
            )
        self.jobs = {}
        for j_spec in job_specs:
            depot = self.layout.depot_positions[j_spec.job_id % len(self.layout.depot_positions)]
            self.jobs[j_spec.job_id] = JobRuntime(
                spec=j_spec,
                current_loc_pos=depot,
                current_loc_machine=None,
                ready_for_pickup=(j_spec.release_time == 0),
            )

        self.router.reset(self.layout.grid, seed=ep_seed)
        return self.get_state()

    # ------------------------------------------------------------------
    # Upper-Level Scheduling Interface
    # ------------------------------------------------------------------
    def get_feasible_actions(self) -> List[Tuple]:
        """Return feasible upper-level actions.

        - Legacy mode (`enable_green_charging=False`):
            Returns `List[(job_id, op_idx, machine_id, agv_id)]`.
        - Green charging mode (`enable_green_charging=True`):
            Returns mixed list of:
              - Dispatch actions: `("DISP", job_id, op_idx, machine_id, agv_id)`
                filtered by the hard battery reachability shield.
              - Charge actions: `("CHG", agv_id, charger_id)`
                for IDLE AGVs eligible for proactive or mandatory charging.
        """
        if not self.cfg.enable_green_charging:
            idle_agvs = [a.agv_id for a in self.agvs if a.mode == "IDLE"]
            if not idle_agvs:
                return []
            feasible_legacy: List[Tuple[int, int, int, int]] = []
            for jid, jr in self.jobs.items():
                if jr.finished or jr.in_transit or not jr.ready_for_pickup:
                    continue
                if jr.next_op_to_dispatch >= len(jr.spec.operations):
                    continue
                op = jr.spec.operations[jr.next_op_to_dispatch]
                for mid in op.eligible_machines:
                    m = self.machines[mid]
                    if m.available_in_slots > 0:
                        for aid in idle_agvs:
                            feasible_legacy.append((jid, op.op_idx, mid, aid))
            return feasible_legacy

        # Green charging mode
        idle_agvs = [a for a in self.agvs if a.mode == "IDLE"]
        interruptible_agvs = (
            [
                a
                for a in self.agvs
                if a.mode == "CHARGING"
                and a.soc >= self.cfg.battery_resume_charge
                and (self.tick - a.charge_start_tick) >= 4
            ]
            if self.cfg.allow_opportunistic_interrupt
            else []
        )
        dispatchable_agvs = idle_agvs + interruptible_agvs

        disp_actions: List[Tuple] = []
        feasible_disp_agvs: set[int] = set()
        battery_blocked_agvs: set[int] = set()
        if dispatchable_agvs:
            for jid, jr in self.jobs.items():
                if jr.finished or jr.in_transit or not jr.ready_for_pickup:
                    continue
                if jr.next_op_to_dispatch >= len(jr.spec.operations):
                    continue
                op = jr.spec.operations[jr.next_op_to_dispatch]
                for mid in op.eligible_machines:
                    m = self.machines[mid]
                    if m.available_in_slots > 0:
                        # Avoid interrupting a CHARGING AGV for a zero-travel same-machine handoff
                        cand_agvs = idle_agvs if jr.current_loc_machine == mid else dispatchable_agvs
                        for agv in cand_agvs:
                            if self.can_agv_safely_dispatch(agv, jr, mid):
                                disp_actions.append(("DISP", jid, op.op_idx, mid, agv.agv_id))
                                feasible_disp_agvs.add(agv.agv_id)
                            elif agv.mode == "IDLE":
                                battery_blocked_agvs.add(agv.agv_id)

        chg_actions: List[Tuple] = []
        if self.chargers and idle_agvs:
            has_disp = len(disp_actions) > 0
            for agv in idle_agvs:
                truly_blocked = (
                    agv.agv_id in battery_blocked_agvs
                    and agv.agv_id not in feasible_disp_agvs
                    and agv.soc < self.cfg.battery_target_charge - 0.05
                )
                must_charge = (agv.soc < self.cfg.battery_warn) or truly_blocked
                proactive_ok = has_disp and (agv.soc < self.cfg.battery_elig_charge)
                if must_charge or proactive_ok:
                    added_any = False
                    for c in self.chargers:
                        if self.can_agv_safely_reach_charger(agv, c.charger_id):
                            chg_actions.append(("CHG", agv.agv_id, c.charger_id))
                            added_any = True
                    # Emergency fallback: if critically low, still allow heading to nearest charger
                    if not added_any and must_charge:
                        _, nearest_cid = self.nearest_charger_distance(agv.pos)
                        if nearest_cid >= 0:
                            chg_actions.append(("CHG", agv.agv_id, nearest_cid))

        return disp_actions + chg_actions

    def is_done(self) -> bool:
        all_finished = all(jr.finished for jr in self.jobs.values())
        return all_finished or self.tick >= self.cfg.max_ticks

    def _release_from_charger(self, agv: AGVState) -> None:
        """Detach an AGV from its charger, log the ChargeRecord, and promote queued AGV."""
        if agv.charger_id is None:
            return
        cid = agv.charger_id
        charger = self.chargers[cid]
        if agv.agv_id in charger.charging_agvs:
            charger.charging_agvs.remove(agv.agv_id)
            delta_soc = max(0.0, agv.soc - agv.charge_start_soc)
            loss = (
                ((1.0 - self.cfg.charge_efficiency) / max(1e-6, self.cfg.charge_efficiency))
                * delta_soc
                * self.cfg.battery_energy_scale
            )
            self.charge_records.append(
                ChargeRecord(
                    agv_id=agv.agv_id,
                    charger_id=cid,
                    start_tick=agv.charge_start_tick,
                    end_tick=self.tick,
                    soc_start=agv.charge_start_soc,
                    soc_end=agv.soc,
                    energy_loss=loss,
                )
            )
        if agv.agv_id in charger.reserved_agvs:
            charger.reserved_agvs.remove(agv.agv_id)
        if agv.agv_id in charger.waiting_agvs:
            charger.waiting_agvs.remove(agv.agv_id)

        agv.charger_id = None
        agv.mode = "IDLE"
        agv.target = agv.home_pos

        # Promote next queued AGV waiting at this charger
        while charger.waiting_agvs and len(charger.charging_agvs) < charger.capacity:
            nxt_aid = charger.waiting_agvs.pop(0)
            nxt_agv = self.agvs[nxt_aid]
            if nxt_agv.mode == "TO_CHARGE" and nxt_agv.charger_id == cid:
                self._start_charging(nxt_agv, charger)

    def _start_charging(self, agv: AGVState, charger: ChargerState) -> None:
        if agv.agv_id in charger.reserved_agvs:
            charger.reserved_agvs.remove(agv.agv_id)
        if agv.agv_id in charger.waiting_agvs:
            charger.waiting_agvs.remove(agv.agv_id)
        if agv.agv_id not in charger.charging_agvs:
            charger.charging_agvs.append(agv.agv_id)
        agv.mode = "CHARGING"
        agv.loaded = False
        agv.charger_id = charger.charger_id
        agv.target = agv.pos  # Stay docked on current cell while charging
        agv.charge_start_tick = self.tick
        agv.charge_start_soc = agv.soc
        agv.num_charges += 1

    def assign_action(self, action: Tuple) -> None:
        """Commit an upper-level dispatch or charging action.

        Supports:
          - Legacy 4-tuple: `(job_id, op_idx, machine_id, agv_id)`
          - Tagged dispatch 5-tuple: `("DISP", job_id, op_idx, machine_id, agv_id)`
          - Tagged charge 3-tuple: `("CHG", agv_id, charger_id)`
        """
        if len(action) == 3 and action[0] == "CHG":
            _, aid, cid = action
            agv = self.agvs[int(aid)]
            charger = self.chargers[int(cid)]
            assert agv.mode == "IDLE", f"AGV {aid} must be IDLE to start charging (got {agv.mode})"
            agv.charger_id = charger.charger_id
            agv.loaded = False
            agv.job_id = None
            agv.op_idx = None
            agv.src_machine = None
            agv.dst_machine = None
            agv.trip_start_tick = self.tick
            agv.trip_wait_ticks = 0
            agv.target = charger.pos
            agv.trip_ideal_bfs = self.distance_between(agv.pos, charger.pos)

            dist_manhattan = abs(agv.pos[0] - charger.pos[0]) + abs(agv.pos[1] - charger.pos[1])
            can_dock_now = (agv.pos == charger.pos) or (charger.capacity > 1 and dist_manhattan <= 1)
            if can_dock_now and len(charger.charging_agvs) < charger.capacity:
                self._start_charging(agv, charger)
            else:
                agv.mode = "TO_CHARGE"
                if agv.agv_id not in charger.reserved_agvs:
                    charger.reserved_agvs.append(agv.agv_id)
            return

        if len(action) == 5 and action[0] == "DISP":
            _, jid, op_idx, mid, aid = action
        elif len(action) == 4:
            jid, op_idx, mid, aid = action
        else:
            raise ValueError(f"Unsupported action format: {action}")

        jr = self.jobs[jid]
        agv = self.agvs[aid]
        dst_m = self.machines[mid]

        # Opportunistic charging interrupt if AGV is CHARGING and reached resume threshold
        if agv.mode == "CHARGING":
            assert (
                self.cfg.allow_opportunistic_interrupt and agv.soc >= self.cfg.battery_resume_charge
            ), f"AGV {aid} is CHARGING with SoC {agv.soc:.2f} < resume threshold"
            self._release_from_charger(agv)

        assert agv.mode == "IDLE", f"AGV {aid} is not IDLE (got {agv.mode})"
        assert jr.ready_for_pickup and not jr.in_transit, f"Job {jid} not ready"
        assert dst_m.available_in_slots > 0, f"Machine {mid} input buffer full"

        jr.ready_for_pickup = False
        jr.in_transit = True
        jr.next_op_to_dispatch += 1
        dst_m.reserved_in += 1
        self._assigned_machines[(jid, op_idx)] = mid

        agv.job_id = jid
        agv.op_idx = op_idx
        agv.src_machine = jr.current_loc_machine
        agv.dst_machine = mid
        agv.trip_start_tick = self.tick
        agv.trip_wait_ticks = 0

        # Same-machine consecutive operation: direct internal handoff (0 AGV travel)
        if jr.current_loc_machine == mid:
            for idx, item in enumerate(dst_m.out_buffer):
                if item[0] == jid:
                    dst_m.out_buffer.pop(idx)
                    break
            dst_m.reserved_in = max(0, dst_m.reserved_in - 1)
            dst_m.in_buffer.append((jid, op_idx))
            jr.in_transit = False
            agv.job_id = None
            agv.op_idx = None
            agv.src_machine = None
            agv.dst_machine = None
            return

        if agv.pos == jr.current_loc_pos:
            # Already at pickup point: immediately load and head to destination machine
            self._pickup_job(agv, jr)
            if agv.pos == agv.target:
                self._dropoff_job(agv)
        else:
            agv.mode = "TO_PICKUP"
            agv.loaded = False
            agv.target = jr.current_loc_pos
            agv.trip_ideal_bfs = self.distance_between(agv.pos, agv.target)

    def _pickup_job(self, agv: AGVState, jr: JobRuntime) -> None:
        # Remove from source machine's output buffer if applicable
        if agv.src_machine is not None:
            src_m = self.machines[agv.src_machine]
            for idx, item in enumerate(src_m.out_buffer):
                if item[0] == jr.spec.job_id:
                    src_m.out_buffer.pop(idx)
                    break

        assert agv.dst_machine is not None
        dst_pos = self.machines[agv.dst_machine].pos
        agv.mode = "TO_DROPOFF"
        agv.loaded = True
        agv.target = dst_pos
        agv.trip_start_tick = self.tick
        agv.trip_wait_ticks = 0
        agv.trip_ideal_bfs = self.distance_between(agv.pos, dst_pos)

    def _dropoff_job(self, agv: AGVState) -> None:
        assert agv.job_id is not None and agv.op_idx is not None and agv.dst_machine is not None
        jid, op_idx, mid = agv.job_id, agv.op_idx, agv.dst_machine
        jr = self.jobs[jid]
        dst_m = self.machines[mid]

        self.trips.append(
            TripRecord(
                agv_id=agv.agv_id,
                job_id=jid,
                op_idx=op_idx,
                phase="LOADED_TO_DROPOFF",
                ideal_bfs=agv.trip_ideal_bfs,
                actual_ticks=max(1, self.tick - agv.trip_start_tick),
                wait_ticks=agv.trip_wait_ticks,
                start_tick=agv.trip_start_tick,
                end_tick=self.tick,
            )
        )

        dst_m.reserved_in = max(0, dst_m.reserved_in - 1)
        dst_m.in_buffer.append((jid, op_idx))
        jr.in_transit = False
        jr.current_loc_machine = mid
        jr.current_loc_pos = dst_m.pos

        agv.mode = "IDLE"
        agv.loaded = False
        agv.job_id = None
        agv.op_idx = None
        agv.src_machine = None
        agv.dst_machine = None
        agv.target = agv.home_pos

    # ------------------------------------------------------------------
    # Physical Time-Step Advancement
    # ------------------------------------------------------------------
    def step_physics_one_tick(self) -> None:
        """Advance all AGVs, chargers, and machines by one physical tick with conflict-free shield."""
        self.tick += 1

        # 1. Release dynamically arriving jobs (and flag urgent rush-order disruptions)
        for jr in self.jobs.values():
            if not jr.finished and jr.next_op_to_dispatch == 0 and not jr.in_transit:
                if jr.spec.release_time == self.tick:
                    jr.ready_for_pickup = True
                    if jr.spec.priority >= 3.5:
                        self.disruption_count += 1
                        self.last_disruption_tick = self.tick

        # 2. Query lower-level router for multi-AGV actions
        positions = [a.pos for a in self.agvs]
        targets = [a.pos if a.mode == "CHARGING" else a.target for a in self.agvs]
        priorities: List[float] = []
        for a in self.agvs:
            if a.mode == "CHARGING":
                priorities.append(0.05)
            elif a.mode == "TO_CHARGE":
                priorities.append(2.5 + max(0.0, 1.0 - a.soc) * 2.0)
            elif a.job_id is not None:
                priorities.append(self.jobs[a.job_id].spec.priority + (1.0 if a.loaded else 0.5))
            else:
                priorities.append(0.1)

        raw_actions = self.router.act(
            positions, targets, priorities=priorities, agv_meta=self.get_agv_meta()
        )
        self.candidate_conflicts += int(getattr(self.router, "last_candidate_conflicts", 0))
        self.shield_overrides += int(getattr(self.router, "last_shield_overrides", 0))
        self.router_infer_ms.append(float(getattr(self.router, "last_infer_ms", 0.0)))
        self.router_shield_ms.append(float(getattr(self.router, "last_shield_ms", 0.0)))

        # 3. Conflict-free safety shield (vertex & edge-swap collision prevention)
        proposed: List[Tuple[int, int]] = []
        H, W = self.layout.shape
        for i, act_id in enumerate(raw_actions):
            if self.agvs[i].mode == "CHARGING":
                proposed.append(positions[i])
                continue
            if (
                self.cfg.enable_green_charging
                and self.cfg.enable_battery_limp_mode
                and self.agvs[i].soc < self.cfg.battery_safe - 1e-6
                and (self.tick % 2 == 1)
            ):
                # BMS low-SoC limp-mode: 50% max speed (holds position on odd ticks)
                proposed.append(positions[i])
                continue
            dx, dy = MOVES[int(act_id)]
            nx, ny = positions[i][0] + int(dx), positions[i][1] + int(dy)
            if 0 <= nx < H and 0 <= ny < W and self.layout.grid[nx, ny] == 0:
                proposed.append((nx, ny))
            else:
                proposed.append(positions[i])

        final_pos = self._resolve_collisions(positions, proposed)

        # 4. Update AGV positions, battery/energy dynamics, congestion stats, and triggers
        for i, agv in enumerate(self.agvs):
            moved = final_pos[i] != agv.pos
            agv.pos = final_pos[i]
            self.cell_visit_counts[agv.pos] += 1

            if agv.mode == "CHARGING":
                agv.recent_waits.append(0)
                assert agv.charger_id is not None
                charger = self.chargers[agv.charger_id]
                charger.total_charge_ticks += 1
                target_cap = min(self.cfg.battery_max, self.cfg.battery_target_charge)
                delta_soc = min(max(0.0, target_cap - agv.soc), charger.charge_rate)
                agv.soc = min(self.cfg.battery_max, agv.soc + delta_soc)
                if delta_soc > 0.0:
                    loss = (
                        ((1.0 - self.cfg.charge_efficiency) / max(1e-6, self.cfg.charge_efficiency))
                        * delta_soc
                        * self.cfg.battery_energy_scale
                    )
                    agv.charge_loss_energy += loss
                if agv.soc >= target_cap - 1e-6:
                    self._release_from_charger(agv)
                continue

            if agv.mode != "IDLE":
                agv.total_active_ticks += 1
                waited_now = (not moved) and (agv.pos != agv.target)
                agv.recent_waits.append(1 if waited_now else 0)

                # Energy & battery consumption per active tick
                in_charger_queue = (
                    agv.mode == "TO_CHARGE"
                    and agv.charger_id is not None
                    and (
                        abs(agv.pos[0] - self.chargers[agv.charger_id].pos[0])
                        + abs(agv.pos[1] - self.chargers[agv.charger_id].pos[1])
                    )
                    <= 1
                )
                if moved:
                    drain = self.cfg.agv_load_drain if agv.loaded else self.cfg.agv_empty_drain
                elif in_charger_queue:
                    # Parked in charger waiting bay: drive motors powered down
                    drain = self.cfg.agv_idle_drain
                elif waited_now:
                    drain = self.cfg.agv_wait_drain
                else:
                    drain = 0.0

                agv.move_energy += drain * self.cfg.battery_energy_scale
                if self.cfg.enable_green_charging and drain > 0.0:
                    agv.soc = max(0.0, agv.soc - drain)
                    if agv.soc < agv.min_soc_seen:
                        agv.min_soc_seen = agv.soc
                    if agv.soc < self.cfg.battery_safe - 1e-6:
                        agv.low_battery_violations += 1
                        if self.cfg.enable_battery_limp_mode:
                            # Over-discharge battery degradation / limp-mode recovery energy penalty
                            agv.move_energy += 0.5 * self.cfg.agv_load_drain * self.cfg.battery_energy_scale

                if waited_now:
                    agv.trip_wait_ticks += 1
                    agv.total_wait_ticks += 1
                    self.cell_wait_counts[agv.pos] += 1

                if agv.mode == "TO_CHARGE":
                    assert agv.charger_id is not None
                    charger = self.chargers[agv.charger_id]
                    dist_m = abs(agv.pos[0] - charger.pos[0]) + abs(agv.pos[1] - charger.pos[1])
                    can_dock = (agv.pos == charger.pos) or (charger.capacity > 1 and dist_m <= 1)
                    if can_dock and len(charger.charging_agvs) < charger.capacity:
                        self._start_charging(agv, charger)
                    elif dist_m <= 1 and len(charger.charging_agvs) >= charger.capacity:
                        agv.charge_wait_ticks += 1
                        if agv.agv_id not in charger.waiting_agvs:
                            charger.waiting_agvs.append(agv.agv_id)
                elif agv.pos == agv.target:
                    if agv.mode == "TO_PICKUP":
                        assert agv.job_id is not None and agv.op_idx is not None
                        self.trips.append(
                            TripRecord(
                                agv_id=agv.agv_id,
                                job_id=agv.job_id,
                                op_idx=agv.op_idx,
                                phase="EMPTY_TO_PICKUP",
                                ideal_bfs=agv.trip_ideal_bfs,
                                actual_ticks=max(1, self.tick - agv.trip_start_tick),
                                wait_ticks=agv.trip_wait_ticks,
                                start_tick=agv.trip_start_tick,
                                end_tick=self.tick,
                            )
                        )
                        self._pickup_job(agv, self.jobs[agv.job_id])
                    elif agv.mode == "TO_DROPOFF":
                        self._dropoff_job(agv)
            else:
                agv.recent_waits.append(0)
                if self.cfg.enable_green_charging and self.cfg.agv_idle_drain > 0.0:
                    agv.move_energy += self.cfg.agv_idle_drain * self.cfg.battery_energy_scale
                    agv.soc = max(0.0, agv.soc - self.cfg.agv_idle_drain)
                    if agv.soc < agv.min_soc_seen:
                        agv.min_soc_seen = agv.soc

        # 5. Advance machine processing, energy accounting & optional breakdowns
        for m in self.machines:
            if m.breakdown_remaining > 0:
                m.breakdown_remaining -= 1
                continue

            if m.current_op is not None:
                # Optional stochastic breakdown (uses pre-generated per-machine stream when enabled)
                if self.cfg.breakdown_prob > 0.0:
                    if self._breakdown_u is not None and self.tick < self._breakdown_u.shape[1]:
                        u_val = float(self._breakdown_u[m.machine_id, self.tick])
                        dur_val = int(self._breakdown_dur[m.machine_id, self.tick])
                    else:
                        u_val = float(self.rng.random())
                        dur_val = int(
                            self.rng.integers(self.cfg.breakdown_duration[0], self.cfg.breakdown_duration[1] + 1)
                        )
                    if u_val < self.cfg.breakdown_prob:
                        m.breakdown_remaining = dur_val
                        self.disruption_count += 1
                        self.last_disruption_tick = self.tick
                        continue

                m.remaining_proc -= 1
                m.busy_ticks += 1
                m.proc_energy += m.proc_power
                if m.remaining_proc <= 0:
                    jid, op_idx = m.current_op
                    start_t = self._active_gantt_start.pop(m.machine_id, self.tick)
                    self.gantt.append(
                        GanttRecord(
                            machine_id=m.machine_id,
                            job_id=jid,
                            op_idx=op_idx,
                            start_tick=start_t,
                            end_tick=self.tick,
                        )
                    )
                    m.current_op = None
                    jr = self.jobs[jid]
                    jr.completed_ops += 1
                    if jr.completed_ops >= len(jr.spec.operations):
                        jr.finished = True
                        jr.completion_tick = self.tick
                    else:
                        m.out_buffer.append((jid, op_idx))
                        jr.ready_for_pickup = True
            else:
                m.idle_ticks += 1
                m.idle_energy += m.idle_power

            # Start next queued operation if machine is idle
            if m.current_op is None and m.in_buffer:
                jid, op_idx = m.in_buffer.pop(0)
                proc_t = self.jobs[jid].spec.operations[op_idx].eligible_machines[m.machine_id]
                m.current_op = (jid, op_idx)
                m.remaining_proc = proc_t
                self._active_gantt_start[m.machine_id] = self.tick

    def _resolve_collisions(
        self,
        curr: List[Tuple[int, int]],
        prop: List[Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        """Iterative safety shield: reverts colliding moves to wait."""
        n = len(curr)
        nxt = list(prop)
        changed = True
        while changed:
            changed = False
            # Edge-swap check
            for i in range(n):
                if nxt[i] == curr[i]:
                    continue
                for j in range(i + 1, n):
                    if nxt[i] == curr[j] and nxt[j] == curr[i]:
                        nxt[i] = curr[i]
                        nxt[j] = curr[j]
                        self.collision_blocks += 1
                        changed = True
            # Vertex collision check
            occ: Dict[Tuple[int, int], List[int]] = {}
            for i, p in enumerate(nxt):
                occ.setdefault(p, []).append(i)
            for p, agents in occ.items():
                if len(agents) > 1:
                    # Keep any agent that stayed put; otherwise revert all movers
                    stayers = [i for i in agents if curr[i] == p]
                    for i in agents:
                        if i not in stayers and nxt[i] != curr[i]:
                            nxt[i] = curr[i]
                            self.collision_blocks += 1
                            changed = True
        return nxt

    def step(self, action: Optional[Tuple[int, int, int, int]] = None) -> Tuple[Dict[str, Any], bool]:
        """Execute an upper-level dispatch (if given) and advance until next decision point."""
        if action is not None:
            self.assign_action(action)

        # If more feasible actions exist immediately at this tick, let the scheduler keep assigning
        if not self.is_done() and self.get_feasible_actions():
            return self.get_state(), False

        # Otherwise advance physics until a feasible action appears or episode ends
        while not self.is_done():
            self.step_physics_one_tick()
            if self.get_feasible_actions():
                break

        return self.get_state(), self.is_done()

    # ------------------------------------------------------------------
    # State & Metrics Reporting
    # ------------------------------------------------------------------
    def get_state(self) -> Dict[str, Any]:
        return {
            "tick": self.tick,
            "feasible_actions": self.get_feasible_actions(),
            "machines": self.machines,
            "chargers": self.chargers,
            "agvs": self.agvs,
            "jobs": self.jobs,
        }

    def get_metrics(self) -> Dict[str, float]:
        finished_jobs = [jr for jr in self.jobs.values() if jr.finished]
        makespan = (
            max((jr.completion_tick for jr in finished_jobs), default=self.tick)
            if len(finished_jobs) == len(self.jobs)
            else self.tick
        )
        tardiness_list = [
            max(0, (jr.completion_tick if jr.finished else self.tick) - jr.spec.due_date)
            for jr in self.jobs.values()
        ]
        total_tardiness = sum(tardiness_list)
        max_tardiness = max(tardiness_list) if tardiness_list else 0
        weighted_tardiness = sum(
            jr.spec.priority
            * max(0, (jr.completion_tick if jr.finished else self.tick) - jr.spec.due_date)
            for jr in self.jobs.values()
        )
        total_active = sum(a.total_active_ticks for a in self.agvs)
        total_wait = sum(a.total_wait_ticks for a in self.agvs)
        wait_ratio = total_wait / max(1, total_active)

        detours = [
            t.actual_ticks / max(1, t.ideal_bfs)
            for t in self.trips
            if t.ideal_bfs > 0
        ]
        avg_detour = float(np.mean(detours)) if detours else 1.0
        p90_detour = float(np.percentile(detours, 90)) if detours else 1.0
        mean_eta_error = (
            float(np.mean([abs(t.actual_ticks - t.ideal_bfs) for t in self.trips]))
            if self.trips
            else 0.0
        )

        avg_util = float(
            np.mean([m.busy_ticks / max(1, self.tick) for m in self.machines])
        )

        # Green energy & charging metrics
        machine_proc_energy = float(sum(m.proc_energy for m in self.machines))
        machine_idle_energy = float(sum(m.idle_energy for m in self.machines))
        agv_move_energy = float(sum(a.move_energy for a in self.agvs))
        agv_charge_loss_energy = float(sum(a.charge_loss_energy for a in self.agvs))
        total_energy = (
            machine_proc_energy
            + machine_idle_energy
            + agv_move_energy
            + agv_charge_loss_energy
        )
        min_agv_soc = float(min((a.min_soc_seen for a in self.agvs), default=1.0))
        num_charges = float(sum(a.num_charges for a in self.agvs))
        charge_wait_ticks = float(sum(a.charge_wait_ticks for a in self.agvs))
        low_battery_violations = float(sum(a.low_battery_violations for a in self.agvs))

        # Rescheduling stability F_stab (if a baseline plan was recorded)
        reschedule_deviation = 0.0
        if self._baseline_machine_plan:
            gantt_map = {(g.job_id, g.op_idx): g for g in self.gantt}
            devs: List[float] = []
            for key, old_m in self._baseline_machine_plan.items():
                new_m = self._assigned_machines.get(key, old_m)
                m_dev = 1.0 if new_m != old_m else 0.0
                s_dev = 0.0
                if key in self._baseline_start_plan and key in gantt_map:
                    s_dev = abs(gantt_map[key].start_tick - self._baseline_start_plan[key]) / self._baseline_makespan
                devs.append(0.5 * m_dev + 0.5 * s_dev)
            reschedule_deviation = float(np.mean(devs)) if devs else 0.0

        return {
            "completed_jobs": float(len(finished_jobs)),
            "total_jobs": float(len(self.jobs)),
            "completion_rate": len(finished_jobs) / max(1, len(self.jobs)),
            "episode_completed": 1.0 if len(finished_jobs) == len(self.jobs) else 0.0,
            "makespan": float(makespan),
            "total_tardiness": float(total_tardiness),
            "max_tardiness": float(max_tardiness),
            "weighted_tardiness": float(weighted_tardiness),
            "machine_proc_energy": machine_proc_energy,
            "machine_idle_energy": machine_idle_energy,
            "agv_move_energy": agv_move_energy,
            "agv_charge_loss_energy": agv_charge_loss_energy,
            "total_energy": total_energy,
            "min_agv_soc": min_agv_soc,
            "num_charges": num_charges,
            "charge_wait_ticks": charge_wait_ticks,
            "low_battery_violations": low_battery_violations,
            "disruption_count": float(self.disruption_count),
            "reschedule_deviation": reschedule_deviation,
            "agv_wait_ratio": float(wait_ratio),
            "avg_detour_factor": avg_detour,
            "p90_detour_factor": p90_detour,
            "mean_static_eta_error": mean_eta_error,
            "machine_utilization": avg_util,
            "num_trips": float(len(self.trips)),
            "collision_blocks": float(self.collision_blocks),
            "candidate_conflicts": float(self.candidate_conflicts),
            "shield_overrides": float(self.shield_overrides),
        }
