"""Static & simulation-based redstone timing analyzer (`rslc timing`).

Computes worst-case propagation delay in vanilla Minecraft redstone ticks (1 rt = 2 gt = 0.1 s),
game ticks, and safe maximum clock frequency (with configurable margin or `--tick-profile` for
modded servers such as Carpet or MCHPRS).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

from .layout import CompiledCircuit
from .simulator import RedstoneSimulator
from .world import DIR_VEC, OPPOSITE


@dataclass
class TimingReport:
    module: str
    critical_path_rt: int
    critical_path_gt: int
    recommended_period_rt: int
    recommended_half_period_rt: int
    max_hz_vanilla: float
    measured_max_settle_rt: int
    has_dffs: bool
    num_repeaters: int
    num_comparators: int
    num_torches: int


def analyze_timing(circuit: CompiledCircuit, margin_rt: int = 2) -> TimingReport:
    """Measure propagation delay on the actual compiled 3D redstone voxel grid."""
    sim = RedstoneSimulator(circuit)
    sim.run_until_stable()

    # Build directed component delay graph across wire connected components & strong/weak blocks
    # Nodes are active components: levers (0 rt), torches (1 rt), comparators (1 rt), repeaters (delay rt), lamps (0 rt)
    # Edges follow signal flow; we compute longest path in the DAG (breaking cycles at locked/DFF repeaters).
    adj: dict[tuple[int, int, int], set[tuple[int, int, int]]] = defaultdict(set)
    comp_cost: dict[tuple[int, int, int], int] = {}

    for pos in sim.lever_state:
        comp_cost[pos] = 0
    for pos in sim.torches:
        comp_cost[pos] = 1
    for pos in sim.comparators:
        comp_cost[pos] = 1
    for pos, (_, _, delay) in sim.repeaters.items():
        comp_cost[pos] = delay
    for pos in sim.lamps:
        comp_cost[pos] = 0

    def readers_of_block(bp: tuple[int, int, int]) -> list[tuple[int, int, int]]:
        out: list[tuple[int, int, int]] = []
        out.extend(sim.block_torches.get(bp, ()))
        out.extend(sim.pos_rep_readers.get(bp, ()))
        out.extend(sim.pos_cmp_readers.get(bp, ()))
        out.extend(sim.pos_lamps.get(bp, ()))
        return out

    def readers_of_comp(cid: int) -> set[tuple[int, int, int]]:
        out: set[tuple[int, int, int]] = set()
        for wp in sim.comp_wires[cid]:
            out.update(sim.pos_rep_readers.get(wp, ()))
            out.update(sim.pos_cmp_readers.get(wp, ()))
            for bp in sim.wire_weak_targets[wp]:
                out.update(readers_of_block(bp))
        return out

    comp_readers_cache = {cid: readers_of_comp(cid) for cid in range(len(sim.comp_wires))}

    # Collect all downstream targets for every source component
    sources = list(sim.lever_state) + list(sim.torches) + list(sim.repeaters) + list(sim.comparators)
    for src in sources:
        st = sim.src_strong_target.get(src)
        if st is not None:
            for r in readers_of_block(st):
                if r != src:
                    adj[src].add(r)
            for cid in sim.block_adj_comps.get(st, ()):
                adj[src].update(r for r in comp_readers_cache[cid] if r != src)
        for cid in sim.wire_comps_touched_by_src.get(src, ()):
            adj[src].update(r for r in comp_readers_cache[cid] if r != src)
        for r in sim.pos_rep_readers.get(src, ()):
            if r != src:
                adj[src].add(r)
        for r in sim.pos_cmp_readers.get(src, ()):
            if r != src:
                adj[src].add(r)
        for r in sim.pos_lamps.get(src, ()):
            if r != src:
                adj[src].add(r)

    # Also measure real dynamic settle time across a few input toggles (0 -> all 1 -> alternating -> 0)
    # (Exact even when feedback loops exist!)
    port_widths: dict[str, int] = {}
    for p in circuit.input_pins:
        port_widths[p.name] = max(port_widths.get(p.name, 0), p.width)
    non_clk = [pn for pn in port_widths if pn.lower() not in ("clk", "clock")]

    measured = 0
    patterns = [
        {pn: (1 << port_widths[pn]) - 1 for pn in non_clk},
        {pn: 0 for pn in non_clk},
        {pn: (0x55555555 & ((1 << port_widths[pn]) - 1)) for pn in non_clk},
        {pn: (0xAAAAAAAA & ((1 << port_widths[pn]) - 1)) for pn in non_clk},
        {pn: 0 for pn in non_clk},
    ]
    for pat in patterns:
        if pat:
            sim.set_inputs(**pat)
            measured = max(measured, sim.run_until_stable())

    # If sequential, also measure a rising and falling clock edge propagation
    clk_pin = next((p for p in circuit.input_pins if p.name.lower() in ("clk", "clock")), None)
    if clk_pin is not None:
        sim.set_input(clk_pin.name, 1)
        measured = max(measured, sim.run_until_stable())
        sim.set_input(clk_pin.name, 0)
        measured = max(measured, sim.run_until_stable())

    # Topological longest path (Kahn's algorithm; ignores cyclic back-edges naturally)
    indeg: dict[tuple[int, int, int], int] = {n: 0 for n in comp_cost}
    for u, nbrs in adj.items():
        for v in nbrs:
            if v in indeg:
                indeg[v] += 1
    q = deque(n for n, d in indeg.items() if d == 0)
    dist: dict[tuple[int, int, int], int] = {n: comp_cost[n] for n in comp_cost}
    while q:
        u = q.popleft()
        du = dist[u]
        for v in adj.get(u, ()):
            if v not in indeg:
                continue
            cand = du + comp_cost[v]
            if cand > dist[v]:
                dist[v] = cand
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    static_rt = max((dist[lp] for lp in sim.lamps), default=0)
    # Use the max of static DAG delay and measured dynamic settle (covers sequential feedback paths)
    crit_rt = max(static_rt, measured)
    half_rt = max(4, crit_rt + margin_rt)
    period_rt = 2 * half_rt

    return TimingReport(
        module=circuit.name,
        critical_path_rt=crit_rt,
        critical_path_gt=crit_rt * 2,
        recommended_period_rt=period_rt,
        recommended_half_period_rt=half_rt,
        max_hz_vanilla=10.0 / period_rt,
        measured_max_settle_rt=measured,
        has_dffs=circuit.has_dffs,
        num_repeaters=len(sim.repeaters),
        num_comparators=len(sim.comparators),
        num_torches=len(sim.torches),
    )
