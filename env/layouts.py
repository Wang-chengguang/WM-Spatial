"""Workshop grid layouts and FJSP job/operation generators."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class MachineSpec:
    machine_id: int
    pos: Tuple[int, int]  # Playable grid coordinates (row, col), must be traversable (0)
    in_buffer_cap: int = 3
    out_buffer_cap: int = 3
    proc_power: float = 4.0  # Energy units per active processing tick (P_m^proc)
    idle_power: float = 0.45  # Energy units per idle/standby tick (P_m^idle)


@dataclass
class ChargerSpec:
    charger_id: int
    pos: Tuple[int, int]  # Playable grid coordinates (row, col), must be traversable (0)
    capacity: int = 1  # Simultaneous charging slots (K_c^chg)
    charge_rate: float = 0.04  # Normalized SoC restored per charging tick (rho_chg)


@dataclass
class WorkshopLayout:
    name: str
    grid: np.ndarray  # (H, W) int8, 0 = free, 1 = obstacle (WITHOUT 5-cell border)
    depot_positions: List[Tuple[int, int]]  # Load/Unload (LU) stations
    machines: List[MachineSpec]
    parking_positions: List[Tuple[int, int]]  # Idle AGV parking / initial spawn slots
    chargers: List[ChargerSpec] = field(default_factory=list)  # AGV charging stations

    @property
    def shape(self) -> Tuple[int, int]:
        return self.grid.shape


def assign_heterogeneous_machine_power(
    machines: List[MachineSpec],
    fast_proc_power: float = 8.5,
    slow_proc_power: float = 1.6,
    idle_ratio: float = 0.10,
) -> List[MachineSpec]:
    """Assign super-linear speed-power profiles across machines.

    Lower-index machines correspond to faster processing speeds (0.65x..1.85x in
    `generate_fjsp_jobs(..., heterogeneous_speeds=True)`), so assigning monotonically
    decreasing `proc_power` creates a physically grounded Makespan-vs-Energy Pareto trade-off.
    """
    n = len(machines)
    if n == 0:
        return machines
    # Geometric interpolation matches super-linear spindle power law P ~ speed^alpha
    powers = (
        np.geomspace(fast_proc_power, slow_proc_power, n)
        if n > 1
        else np.array([(fast_proc_power + slow_proc_power) * 0.5])
    )
    for idx, m in enumerate(machines):
        m.proc_power = round(float(powers[idx]), 3)
        m.idle_power = round(max(0.20, float(powers[idx]) * idle_ratio), 3)
    return machines


@dataclass
class OperationSpec:
    job_id: int
    op_idx: int
    eligible_machines: Dict[int, int]  # machine_id -> processing_time (ticks)


@dataclass
class JobSpec:
    job_id: int
    release_time: int
    due_date: int
    priority: float
    operations: List[OperationSpec] = field(default_factory=list)


def build_small_workshop(
    num_machines: int = 8,
    in_buffer_cap: int = 3,
    out_buffer_cap: int = 3,
) -> WorkshopLayout:
    """16x24 narrow-aisle flexible workshop layout for rapid RL debugging (8-24 AGVs).

    Layout structure:
    - Outer walls are free aisles; machine blocks sit as 2x2 obstacle islands with
      dedicated pickup/dropoff port cells directly adjacent on horizontal aisles.
    - Left column (col=1) hosts Load/Unload (LU) depots.
    - Right area hosts AGV idle parking slots.
    """
    H, W = 16, 24
    grid = np.zeros((H, W), dtype=np.int8)

    # Place 2 rows x 4 cols of 2x2 machine blocks (obstacles), leaving narrow 2-cell aisles
    block_rows = [3, 10]
    block_cols = [5, 10, 15, 20]
    machines: List[MachineSpec] = []
    mid = 0
    for br in block_rows:
        for bc in block_cols:
            if mid >= num_machines:
                break
            grid[br : br + 2, bc : bc + 2] = 1
            # Machine port is the free cell directly above the block
            port = (br - 1, bc)
            machines.append(
                MachineSpec(
                    machine_id=mid,
                    pos=port,
                    in_buffer_cap=in_buffer_cap,
                    out_buffer_cap=out_buffer_cap,
                )
            )
            mid += 1

    # Add central divider pillars to create realistic congestion bottlenecks
    grid[7, 7:9] = 1
    grid[7, 13:15] = 1

    depot_positions = [(r, 1) for r in (2, 5, 8, 11, 13)]
    charger_coords = [(1, 12), (14, 12), (7, 21)]
    chargers = [
        ChargerSpec(charger_id=i, pos=pos, capacity=1, charge_rate=0.04)
        for i, pos in enumerate(charger_coords)
        if grid[pos[0], pos[1]] == 0
    ]
    charger_set = {c.pos for c in chargers}
    parking_positions = [
        (r, c)
        for r in range(1, H - 1)
        for c in (0, 2, 22, 23)
        if grid[r, c] == 0 and (r, c) not in depot_positions and (r, c) not in charger_set
    ]
    assign_heterogeneous_machine_power(machines)
    return WorkshopLayout(
        name="small_workshop_16x24",
        grid=grid,
        depot_positions=depot_positions,
        machines=machines,
        parking_positions=parking_positions,
        chargers=chargers,
    )


def build_congested_workshop(
    num_machines: int = 8,
    in_buffer_cap: int = 2,
    out_buffer_cap: int = 2,
) -> WorkshopLayout:
    """14x22 high-density narrow-corridor workshop with realistic bottleneck aisles (16-28 AGVs).

    Designed to stress-test multi-AGV congestion and deadlock avoidance:
    - 1-cell narrow horizontal corridors between machine bays and central spine.
    - Two narrow 1-cell choke-point gates connecting upper/lower zones.
    - Tight machine input buffers (cap=2) so congestion directly impacts Makespan.
    """
    H, W = 14, 22
    grid = np.zeros((H, W), dtype=np.int8)

    # Central horizontal spine wall with 3 narrow 1-cell gates (cols 5, 11, 17)
    grid[6, 3:19] = 1
    for gate_col in (5, 11, 17):
        grid[6, gate_col] = 0

    # Machine obstacle blocks (2x3) leaving 1-cell narrow aisles around ports
    block_rows = [2, 9]
    block_cols = [4, 9, 14, 18]
    machines: List[MachineSpec] = []
    mid = 0
    for r_idx, br in enumerate(block_rows):
        for bc in block_cols:
            if mid >= num_machines:
                break
            grid[br : br + 2, bc : min(W - 1, bc + 2)] = 1
            # Port faces the central spine so traffic funnels through the narrow corridors
            port = (br + 2, bc) if r_idx == 0 else (br - 1, bc)
            machines.append(
                MachineSpec(
                    machine_id=mid,
                    pos=port,
                    in_buffer_cap=in_buffer_cap,
                    out_buffer_cap=out_buffer_cap,
                )
            )
            mid += 1

    depot_positions = [(r, 1) for r in (2, 5, 8, 11)]
    machine_set = {m.pos for m in machines}
    depot_set = set(depot_positions)
    charger_coords = [(1, 11), (12, 11), (6, 20)]
    chargers = [
        ChargerSpec(charger_id=i, pos=pos, capacity=1, charge_rate=0.04)
        for i, pos in enumerate(charger_coords)
        if grid[pos[0], pos[1]] == 0 and pos not in machine_set and pos not in depot_set
    ]
    charger_set = {c.pos for c in chargers}
    parking_positions = [
        (r, c)
        for c in (0, 2, 20, 21)
        for r in range(1, H - 1)
        if grid[r, c] == 0
        and (r, c) not in machine_set
        and (r, c) not in depot_set
        and (r, c) not in charger_set
    ]
    assign_heterogeneous_machine_power(machines)
    return WorkshopLayout(
        name="congested_workshop_14x22",
        grid=grid,
        depot_positions=depot_positions,
        machines=machines,
        parking_positions=parking_positions,
        chargers=chargers,
    )


def build_warehouse_workshop(
    maps_yaml_path: str | Path = "inference/configs/03-warehouse/maps.yaml",
    num_machines: int = 16,
    in_buffer_cap: int = 4,
    out_buffer_cap: int = 4,
) -> WorkshopLayout:
    """Build a large-scale 34x46 workshop directly from the repo's wfi_warehouse map."""
    path = Path(maps_yaml_path)
    lines = []
    in_map = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("wfi_warehouse:"):
            in_map = True
            continue
        if in_map:
            stripped = raw.strip()
            if not stripped:
                continue
            lines.append(stripped)

    H, W = len(lines), len(lines[0])
    # In POGEMA maps.yaml: '#' is obstacle; '!', '@', '$' are traversable
    grid = np.zeros((H, W), dtype=np.int8)
    depot_positions: List[Tuple[int, int]] = []
    shelf_ports: List[Tuple[int, int]] = []
    for r, row in enumerate(lines):
        for c, ch in enumerate(row):
            if ch == "#":
                grid[r, c] = 1
            elif ch == "@":
                depot_positions.append((r, c))
            elif ch == "$":
                shelf_ports.append((r, c))

    # Distribute machine ports evenly across all 3 shelf bays (rows and columns)
    unique_rows = sorted({r for r, _ in shelf_ports})
    selected_ports: List[Tuple[int, int]] = []
    bay_cols = [11, 22, 33]
    shelf_set = set(shelf_ports)
    # Interleave bays across rows so every bay gets balanced machine coverage
    row_idx = np.linspace(0, len(unique_rows) - 1, max(1, (num_machines + len(bay_cols) - 1) // len(bay_cols)), dtype=int)
    for ri in row_idx:
        r = unique_rows[ri]
        for c in bay_cols:
            if (r, c) in shelf_set and (r, c) not in selected_ports:
                selected_ports.append((r, c))
    selected_ports = selected_ports[:num_machines]
    if len(selected_ports) < num_machines:
        for p in shelf_ports:
            if p not in selected_ports:
                selected_ports.append(p)
                if len(selected_ports) >= num_machines:
                    break
    machines = [
        MachineSpec(
            machine_id=i,
            pos=pos,
            in_buffer_cap=in_buffer_cap,
            out_buffer_cap=out_buffer_cap,
        )
        for i, pos in enumerate(selected_ports)
    ]

    machine_set = set(selected_ports)
    depot_slice = depot_positions[:12]
    depot_slice_set = set(depot_slice)
    charger_candidates = [
        (r, c)
        for r in (2, H // 2, H - 3)
        for c in (6, W - 7)
        if grid[r, c] == 0 and (r, c) not in machine_set and (r, c) not in depot_slice_set
    ]
    chargers = [
        ChargerSpec(charger_id=i, pos=pos, capacity=2, charge_rate=0.04)
        for i, pos in enumerate(charger_candidates[:4])
    ]
    charger_set = {c.pos for c in chargers}
    parking_positions = [
        (r, c)
        for r in range(H)
        for c in range(W)
        if grid[r, c] == 0 and (r, c) not in machine_set and (r, c) not in charger_set
    ]
    # Prefer left/right depot zones for spawning/parking
    parking_positions = [p for p in depot_positions if p not in charger_set] + [
        p for p in parking_positions if p not in set(depot_positions)
    ]
    assign_heterogeneous_machine_power(machines)
    return WorkshopLayout(
        name="wfi_warehouse_workshop_34x46",
        grid=grid,
        depot_positions=depot_slice,
        machines=machines,
        parking_positions=parking_positions,
        chargers=chargers,
    )


def build_unseen_bottleneck_workshop(
    num_machines: int = 8,
    in_buffer_cap: int = 2,
    out_buffer_cap: int = 2,
) -> WorkshopLayout:
    """Unseen 16x24 single-cell bottleneck workshop (never used during training).

    Topology:
    - Two production zones (upper/lower) separated by a full-width structural wall
      with only TWO 1-cell narrow doorway bottlenecks (cols 7 and 16) plus perimeter
      biconnected loop edges at cols 0 and 23 so every bottleneck lies on a cycle.
    - Forces realistic cross-partition traffic where rectangle bounding boxes leak
      across the solid wall while BFS path aggregation follows the true doorway.
    """
    H, W = 16, 24
    grid = np.zeros((H, W), dtype=np.int8)

    # Solid central horizontal wall from col 2..21 with two 1-cell doorways (cols 7, 16)
    grid[7, 2:22] = 1
    grid[8, 2:22] = 1
    for gate_c in (7, 16):
        grid[7, gate_c] = 0
        grid[8, gate_c] = 0

    # 2x2 machine bays in upper (row 2..3) and lower (row 12..13) zones
    block_rows = [2, 12]
    block_cols = [4, 9, 14, 19]
    machines: List[MachineSpec] = []
    mid = 0
    for r_idx, br in enumerate(block_rows):
        for bc in block_cols:
            if mid >= num_machines:
                break
            grid[br : br + 2, bc : bc + 2] = 1
            port = (br + 2, bc) if r_idx == 0 else (br - 1, bc)
            machines.append(
                MachineSpec(
                    machine_id=mid,
                    pos=port,
                    in_buffer_cap=in_buffer_cap,
                    out_buffer_cap=out_buffer_cap,
                )
            )
            mid += 1

    depot_positions = [(r, 1) for r in (2, 5, 10, 13)]
    machine_set = {m.pos for m in machines}
    depot_set = set(depot_positions)
    charger_coords = [(1, 11), (14, 11), (5, 22)]
    chargers = [
        ChargerSpec(charger_id=i, pos=pos, capacity=1, charge_rate=0.04)
        for i, pos in enumerate(charger_coords)
        if grid[pos[0], pos[1]] == 0 and pos not in machine_set and pos not in depot_set
    ]
    charger_set = {c.pos for c in chargers}
    parking_positions = [
        (r, c)
        for c in (0, 22, 23, 1)
        for r in range(1, H - 1)
        if grid[r, c] == 0
        and (r, c) not in machine_set
        and (r, c) not in depot_set
        and (r, c) not in charger_set
    ]
    assign_heterogeneous_machine_power(machines)
    return WorkshopLayout(
        name="unseen_bottleneck_16x24",
        grid=grid,
        depot_positions=depot_positions,
        machines=machines,
        parking_positions=parking_positions,
        chargers=chargers,
    )


def build_unseen_altcorridor_workshop(
    num_machines: int = 10,
    in_buffer_cap: int = 2,
    out_buffer_cap: int = 2,
) -> WorkshopLayout:
    """Unseen 18x26 alternative-corridor workshop with parallel routing choices.

    Topology:
    - Three parallel horizontal transit corridors (top row 1, middle rows 8-9, bottom row 16)
      connected by four vertical cross-aisles around 10 machine islands (2 rows x 5 cols).
    - Designed to test whether congestion feedback guides upper-level dispatching toward
      less-congested parallel bays and corridors under Low (12 AGV) and High (24 AGV) load.
    """
    H, W = 18, 26
    grid = np.zeros((H, W), dtype=np.int8)

    # Central island pillars creating distinct upper/lower parallel corridors with cross-links
    grid[8:10, 6:10] = 1
    grid[8:10, 16:20] = 1

    # 2 rows x 5 cols of 2x2 machine blocks
    block_rows = [3, 13]
    block_cols = [4, 8, 12, 16, 20]
    machines: List[MachineSpec] = []
    mid = 0
    for r_idx, br in enumerate(block_rows):
        for bc in block_cols:
            if mid >= num_machines:
                break
            grid[br : br + 2, bc : bc + 2] = 1
            # Alternate ports toward central corridor vs outer corridor to create real choice
            if r_idx == 0:
                port = (br + 2, bc) if (mid % 2 == 0) else (br - 1, bc)
            else:
                port = (br - 1, bc) if (mid % 2 == 0) else (br + 2, bc)
            machines.append(
                MachineSpec(
                    machine_id=mid,
                    pos=port,
                    in_buffer_cap=in_buffer_cap,
                    out_buffer_cap=out_buffer_cap,
                )
            )
            mid += 1

    depot_positions = [(r, 1) for r in (2, 6, 11, 15)]
    machine_set = {m.pos for m in machines}
    depot_set = set(depot_positions)
    charger_coords = [(1, 13), (16, 13), (8, 23), (9, 2)]
    chargers = [
        ChargerSpec(charger_id=i, pos=pos, capacity=1, charge_rate=0.04)
        for i, pos in enumerate(charger_coords)
        if grid[pos[0], pos[1]] == 0 and pos not in machine_set and pos not in depot_set
    ]
    charger_set = {c.pos for c in chargers}
    parking_positions = [
        (r, c)
        for c in (0, 24, 25, 2, 23)
        for r in range(1, H - 1)
        if grid[r, c] == 0
        and (r, c) not in machine_set
        and (r, c) not in depot_set
        and (r, c) not in charger_set
    ]
    assign_heterogeneous_machine_power(machines)
    return WorkshopLayout(
        name="unseen_altcorridor_18x26",
        grid=grid,
        depot_positions=depot_positions,
        machines=machines,
        parking_positions=parking_positions,
        chargers=chargers,
    )


def build_green_micro_workshop(
    num_machines: int = 4,
    in_buffer_cap: int = 3,
    out_buffer_cap: int = 3,
) -> WorkshopLayout:
    """Compact 10x14 green workshop for exact MILP verification and fast unit testing.

    Contains 4 heterogeneous machines (2 fast/high-power + 2 eco/low-power), 2 LU depots,
    and 2 dedicated charging stations (upper/lower bays) so charging routing choices are
    nontrivial even on small 4-6 job MILP benchmarks.
    """
    H, W = 10, 14
    grid = np.zeros((H, W), dtype=np.int8)

    block_rows = [2, 6]
    block_cols = [4, 9]
    machines: List[MachineSpec] = []
    mid = 0
    for r_idx, br in enumerate(block_rows):
        for bc in block_cols:
            if mid >= num_machines:
                break
            grid[br : br + 2, bc : bc + 2] = 1
            port = (br + 2, bc) if r_idx == 0 else (br - 1, bc)
            machines.append(
                MachineSpec(
                    machine_id=mid,
                    pos=port,
                    in_buffer_cap=in_buffer_cap,
                    out_buffer_cap=out_buffer_cap,
                )
            )
            mid += 1

    depot_positions = [(2, 1), (7, 1)]
    charger_coords = [(1, 11), (8, 11)]
    chargers = [
        ChargerSpec(charger_id=i, pos=pos, capacity=1, charge_rate=0.05)
        for i, pos in enumerate(charger_coords)
    ]
    occupied = {m.pos for m in machines} | set(depot_positions) | {c.pos for c in chargers}
    parking_positions = [
        (r, c)
        for c in (0, 2, 12, 13)
        for r in range(1, H - 1)
        if grid[r, c] == 0 and (r, c) not in occupied
    ]
    assign_heterogeneous_machine_power(machines)
    return WorkshopLayout(
        name="green_micro_10x14",
        grid=grid,
        depot_positions=depot_positions,
        machines=machines,
        parking_positions=parking_positions,
        chargers=chargers,
    )


def build_green_dualzone_workshop(
    num_machines: int = 10,
    in_buffer_cap: int = 3,
    out_buffer_cap: int = 3,
) -> WorkshopLayout:
    """New 18x26 green dual-zone workshop with separated High-Speed & Eco machine zones.

    Topology designed specifically for G-DFJSP-AGV-C:
    - Upper zone hosts fast/high-power machines; lower zone hosts slower/low-power eco machines.
    - Three charging bays are placed at the left, center-right, and lower-right corridors,
      coupling energy-efficient machine selection with spatial AGV charging congestion.
    """
    H, W = 18, 26
    grid = np.zeros((H, W), dtype=np.int8)

    # Central horizontal aisle divider with 3 transfer gates (cols 6, 13, 20)
    grid[8, 3:23] = 1
    for gc in (6, 13, 20):
        grid[8, gc] = 0

    block_rows = [3, 12]
    block_cols = [4, 8, 12, 16, 20]
    machines: List[MachineSpec] = []
    mid = 0
    for r_idx, br in enumerate(block_rows):
        for bc in block_cols:
            if mid >= num_machines:
                break
            grid[br : br + 2, bc : bc + 2] = 1
            port = (br + 2, bc) if r_idx == 0 else (br - 1, bc)
            machines.append(
                MachineSpec(
                    machine_id=mid,
                    pos=port,
                    in_buffer_cap=in_buffer_cap,
                    out_buffer_cap=out_buffer_cap,
                )
            )
            mid += 1

    depot_positions = [(r, 1) for r in (3, 7, 11, 15)]
    charger_coords = [(1, 10), (9, 23), (16, 10), (16, 20)]
    chargers = [
        ChargerSpec(charger_id=i, pos=pos, capacity=1, charge_rate=0.04)
        for i, pos in enumerate(charger_coords)
        if grid[pos[0], pos[1]] == 0
    ]
    occupied = {m.pos for m in machines} | set(depot_positions) | {c.pos for c in chargers}
    parking_positions = [
        (r, c)
        for c in (0, 2, 24, 25)
        for r in range(1, H - 1)
        if grid[r, c] == 0 and (r, c) not in occupied
    ]
    assign_heterogeneous_machine_power(machines)
    return WorkshopLayout(
        name="green_dualzone_18x26",
        grid=grid,
        depot_positions=depot_positions,
        machines=machines,
        parking_positions=parking_positions,
        chargers=chargers,
    )


def generate_fjsp_jobs(
    num_initial_jobs: int,
    num_dynamic_jobs: int,
    num_machines: int,
    ops_per_job_range: Tuple[int, int] = (3, 5),
    proc_time_range: Tuple[int, int] = (8, 25),
    flexibility_range: Tuple[int, int] = (2, 4),
    mean_interarrival: float = 18.0,
    due_date_tightness: float = 1.6,
    heterogeneous_speeds: bool = False,
    urgent_job_prob: float = 0.0,
    seed: int = 0,
) -> List[JobSpec]:
    """Generate Brandimarte/Bilge-Ulusoy style flexible jobs with dynamic Poisson arrivals.

    When `heterogeneous_speeds=True`, machines exhibit realistic industrial speed
    heterogeneity (e.g., high-speed central CNC stations vs. slower auxiliary units)
    plus tighter due dates and mixed urgency orders, where myopic rules (SPT/EDD)
    create severe bottlenecks on fast machines.
    """
    rng = np.random.default_rng(seed)
    jobs: List[JobSpec] = []
    total_jobs = num_initial_jobs + num_dynamic_jobs

    # Optional machine speed multipliers: first half of machines are faster (0.65x..0.85x),
    # second half are slower backup machines (1.35x..1.85x).
    if heterogeneous_speeds:
        speed_factors = np.linspace(0.65, 1.85, num_machines)
    else:
        speed_factors = np.ones(num_machines, dtype=np.float64)

    current_time = 0
    for j in range(total_jobs):
        if j < num_initial_jobs:
            release = 0
        else:
            current_time += max(1, int(rng.exponential(mean_interarrival)))
            release = current_time

        num_ops = int(rng.integers(ops_per_job_range[0], ops_per_job_range[1] + 1))
        ops: List[OperationSpec] = []
        est_work = 0.0
        for o in range(num_ops):
            k_min = min(flexibility_range[0], num_machines)
            k_max = min(flexibility_range[1], num_machines)
            k = int(rng.integers(k_min, k_max + 1))
            chosen = rng.choice(num_machines, size=k, replace=False)
            base_pt = int(rng.integers(proc_time_range[0], proc_time_range[1] + 1))
            eligible = {}
            for m in chosen:
                if heterogeneous_speeds:
                    noise = float(rng.uniform(0.85, 1.15))
                    pt = max(4, int(round(base_pt * speed_factors[int(m)] * noise)))
                else:
                    pt = int(rng.integers(proc_time_range[0], proc_time_range[1] + 1))
                eligible[int(m)] = pt
            est_work += float(np.min(list(eligible.values()))) if heterogeneous_speeds else float(np.mean(list(eligible.values())))
            ops.append(OperationSpec(job_id=j, op_idx=o, eligible_machines=eligible))

        # Estimate due date from expected processing + nominal transport allowance
        is_urgent = (j >= num_initial_jobs) and (urgent_job_prob > 0.0) and (float(rng.random()) < urgent_job_prob)
        eff_tightness = min(due_date_tightness, 1.15) if is_urgent else due_date_tightness
        due_date = int(release + eff_tightness * (est_work + num_ops * 12.0))
        if is_urgent:
            priority = 4.0
        elif heterogeneous_speeds:
            priority = float(rng.choice([1.0, 2.0, 3.0], p=[0.5, 0.3, 0.2]))
        else:
            priority = float(rng.choice([1.0, 1.5, 2.0], p=[0.6, 0.3, 0.1]))
        jobs.append(
            JobSpec(
                job_id=j,
                release_time=release,
                due_date=due_date,
                priority=priority,
                operations=ops,
            )
        )
    return jobs
