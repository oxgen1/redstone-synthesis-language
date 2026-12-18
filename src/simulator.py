"""Event-driven incremental Minecraft Java Edition redstone tick simulator.

Simulates the actual generated 3D voxel grid following vanilla Java Edition mechanics:
  - Redstone wire signal strength 0..15, instantaneous propagation within a tick,
    including 1-block step up/down and opaque-block cutting above the lower dust.
  - Dust directional weak-powering of horizontal solid blocks (dot or straight-in only).
  - Redstone repeaters: delay 1..4 redstone ticks, directional input/output,
    strong powering of output block (15), and side-locking by powered repeaters/comparators.
  - Redstone comparators: 1 redstone tick delay, compare (rear >= side ? rear : 0) and
    subtract (max(0, rear - side)) modes, side input only from dust/repeaters/comparators,
    variable strong powering (0..15) of output block.
  - Standing & wall redstone torches: 1 redstone tick inversion delay, strong powering (15)
    of block directly above, weak powering of other non-attached neighbors.
  - Floor/wall/ceiling levers: strong powering (15) of mounted block, weak powering of neighbors.
  - Redstone lamps: lit when strongly or weakly powered by any neighbor.

Uses static connected-component decomposition of redstone wire and dirty-set tracking
so each tick only recomputes subgraphs affected by state transitions.
"""

from __future__ import annotations

from collections import defaultdict, deque

from .layout import CompiledCircuit
from .world import (
    DIR_VEC,
    HORIZ_DIRS,
    OPPOSITE,
    PERP_DIRS,
    World,
    lever_attach_offset,
    repeater_flow_dir,
    repeater_input_dir,
)

Pos = tuple[int, int, int]


class RedstoneSimulator:
    """Incremental block-level redstone simulator (1 rt = 2 game ticks)."""

    def __init__(self, circuit: CompiledCircuit):
        self.circuit = circuit
        self.world: World = circuit.world
        self.tick_count = 0

        self.levers: dict[str, Pos] = {}
        self.lever_state: dict[Pos, bool] = {}
        self.lever_attach: dict[Pos, Pos] = {}
        self.wires: set[Pos] = set()
        self.repeaters: dict[Pos, tuple[str, str, int]] = {}
        self.comparators: dict[Pos, tuple[str, str, str]] = {}
        self.torches: dict[Pos, Pos] = {}
        self.lamps: set[Pos] = set()
        self.copper_bulbs: dict[Pos, list[bool]] = {}  # pos -> [lit, was_powered]

        for pin in circuit.input_pins:
            pos = (pin.x, pin.y, pin.z)
            self.levers[pin.label] = pos
            self.lever_state[pos] = False
            dx, dy, dz = lever_attach_offset(self.world.get(*pos))
            self.lever_attach[pos] = (pos[0] + dx, pos[1] + dy, pos[2] + dz)

        for pos, b in self.world.blocks.items():
            name = b.name
            if name == "minecraft:redstone_wire":
                self.wires.add(pos)
            elif name == "minecraft:repeater":
                self.repeaters[pos] = (repeater_input_dir(b), repeater_flow_dir(b), int(b.prop("delay", "1")))
            elif name == "minecraft:comparator":
                self.comparators[pos] = (repeater_input_dir(b), repeater_flow_dir(b), b.prop("mode", "compare"))
            elif name == "minecraft:redstone_torch":
                self.torches[pos] = (pos[0], pos[1] - 1, pos[2])
            elif name == "minecraft:redstone_wall_torch":
                dx, dy, dz = DIR_VEC[OPPOSITE[b.prop("facing")]]
                self.torches[pos] = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
            elif name == "minecraft:redstone_lamp":
                self.lamps.add(pos)
            elif name == "minecraft:lever":
                if pos not in self.lever_state:
                    self.lever_state[pos] = b.prop("powered", "false") == "true"
                    dx, dy, dz = lever_attach_offset(b)
                    self.lever_attach[pos] = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
            elif name == "minecraft:copper_bulb":
                self.copper_bulbs[pos] = [
                    b.prop("lit", "false") == "true",
                    b.prop("powered", "false") == "true",
                ]

        # Static wire topology
        self.wire_neighbors: dict[Pos, list[Pos]] = {}
        self.wire_weak_targets: dict[Pos, list[Pos]] = {}
        self.wire_comp: dict[Pos, int] = {}
        self.comp_wires: list[list[Pos]] = []
        self._build_wire_graph()

        # Static dependency graphs for incremental updates
        # strong_sources[block_pos] -> list of (kind, src_pos) that can strongly power block_pos
        self.strong_sources: dict[Pos, list[tuple[str, Pos]]] = defaultdict(list)
        # weak_sources[block_pos] -> list of wire_pos that can weakly power block_pos
        self.weak_sources: dict[Pos, list[Pos]] = defaultdict(list)
        # comp_direct_sources[cid] -> list of (kind, src_pos, wire_pos)
        self.comp_direct_sources: list[list[tuple[str, Pos, Pos]]] = [[] for _ in self.comp_wires]
        # comp_strong_blocks[cid] -> list of (block_pos, wire_pos)
        self.comp_strong_blocks: list[list[tuple[Pos, Pos]]] = [[] for _ in self.comp_wires]

        # Reverse notification indices
        self.block_adj_comps: dict[Pos, set[int]] = defaultdict(set)
        self.block_torches: dict[Pos, list[Pos]] = defaultdict(list)
        self.pos_rep_readers: dict[Pos, list[Pos]] = defaultdict(list)  # rear + side
        self.pos_cmp_readers: dict[Pos, list[Pos]] = defaultdict(list)  # rear + side
        self.pos_lamps: dict[Pos, list[Pos]] = defaultdict(list)
        self.wire_comps_touched_by_src: dict[Pos, set[int]] = defaultdict(set)
        self.src_strong_target: dict[Pos, Pos] = {}
        self._build_dependency_graph()

        # Dynamic state (respects initial blockstate lit/powered/locked)
        self.rep_powered: dict[Pos, bool] = {
            p: self.world.get(*p).prop("powered", "false") == "true" for p in self.repeaters
        }
        self.rep_locked: dict[Pos, bool] = {
            p: self.world.get(*p).prop("locked", "false") == "true" for p in self.repeaters
        }
        self.rep_sched: dict[Pos, tuple[int, bool]] = {}

        self.cmp_power: dict[Pos, int] = {p: 0 for p in self.comparators}
        self.cmp_sched: dict[Pos, int] = {}

        self.torch_lit: dict[Pos, bool] = {
            p: self.world.get(*p).prop("lit", "true") == "true" for p in self.torches
        }
        self.torch_sched: dict[Pos, bool] = {}

        self.wire_power: dict[Pos, int] = {p: 0 for p in self.wires}
        self.strong_blocks: dict[Pos, int] = {}
        self.weak_blocks: set[Pos] = set()
        self.lamp_lit: dict[Pos, bool] = {p: False for p in self.lamps}

        # Dirty sets
        self._dirty_strong: set[Pos] = set(self.strong_sources.keys())
        self._dirty_comps: set[int] = set(range(len(self.comp_wires)))
        self._dirty_weak: set[Pos] = set(self.weak_sources.keys())
        self._dirty_torches: set[Pos] = set(self.torches.keys())
        self._dirty_reps: set[Pos] = set(self.repeaters.keys())
        self._dirty_cmps: set[Pos] = set(self.comparators.keys())
        self._dirty_lamps: set[Pos] = set(self.lamps)
        self._dirty_bulbs: set[Pos] = set()

        self._flush_dirty()

    def _build_wire_graph(self) -> None:
        w = self.world
        for pos in self.wires:
            x, y, z = pos
            nbrs: list[Pos] = []
            above_opaque = w.is_opaque(x, y + 1, z)
            conns = w.wire_connections(x, y, z)

            for d in HORIZ_DIRS:
                dx, _, dz = DIR_VEC[d]
                nx, nz = x + dx, z + dz
                if (nx, y, nz) in self.wires:
                    nbrs.append((nx, y, nz))
                elif not above_opaque and (nx, y + 1, nz) in self.wires:
                    nbrs.append((nx, y + 1, nz))
                elif not w.is_opaque(nx, y, nz) and (nx, y - 1, nz) in self.wires:
                    nbrs.append((nx, y - 1, nz))
            self.wire_neighbors[pos] = nbrs

            targets: list[Pos] = []
            if w.is_opaque(x, y - 1, z):
                targets.append((x, y - 1, z))
            connected_dirs = [d for d, v in conns.items() if v != "none"]
            for d in HORIZ_DIRS:
                dx, _, dz = DIR_VEC[d]
                np = (x + dx, y, z + dz)
                if not w.is_opaque(*np):
                    continue
                if len(connected_dirs) == 0:
                    targets.append(np)
                else:
                    opp = OPPOSITE[d]
                    p1, p2 = PERP_DIRS[d]
                    if conns[opp] != "none" and conns[p1] == "none" and conns[p2] == "none":
                        targets.append(np)
            self.wire_weak_targets[pos] = targets

        # Connected components
        for pos in self.wires:
            if pos in self.wire_comp:
                continue
            cid = len(self.comp_wires)
            comp: list[Pos] = []
            q = deque([pos])
            self.wire_comp[pos] = cid
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nb in self.wire_neighbors[cur]:
                    if nb not in self.wire_comp:
                        self.wire_comp[nb] = cid
                        q.append(nb)
            self.comp_wires.append(comp)

    def _build_dependency_graph(self) -> None:
        w = self.world

        # Strong sources & direct wire touches
        for pos, attach in self.lever_attach.items():
            if w.is_opaque(*attach):
                self.strong_sources[attach].append(("lever", pos))
                self.src_strong_target[pos] = attach
            x, y, z = pos
            for dx, dy, dz in DIR_VEC.values():
                np = (x + dx, y + dy, z + dz)
                if np in self.wire_comp:
                    cid = self.wire_comp[np]
                    self.comp_direct_sources[cid].append(("lever", pos, np))
                    self.wire_comps_touched_by_src[pos].add(cid)

        for pos, attach in self.torches.items():
            above = (pos[0], pos[1] + 1, pos[2])
            if w.is_opaque(*above):
                self.strong_sources[above].append(("torch", pos))
                self.src_strong_target[pos] = above
            x, y, z = pos
            for dx, dy, dz in DIR_VEC.values():
                np = (x + dx, y + dy, z + dz)
                if np != attach and np in self.wire_comp:
                    cid = self.wire_comp[np]
                    self.comp_direct_sources[cid].append(("torch", pos, np))
                    self.wire_comps_touched_by_src[pos].add(cid)
            self.block_torches[attach].append(pos)

        for pos, (in_dir, out_dir, _) in self.repeaters.items():
            dx, dy, dz = DIR_VEC[out_dir]
            front = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
            if w.is_opaque(*front):
                self.strong_sources[front].append(("rep", pos))
                self.src_strong_target[pos] = front
            if front in self.wire_comp:
                cid = self.wire_comp[front]
                self.comp_direct_sources[cid].append(("rep", pos, front))
                self.wire_comps_touched_by_src[pos].add(cid)
            idx, idy, idz = DIR_VEC[in_dir]
            self.pos_rep_readers[(pos[0] + idx, pos[1] + idy, pos[2] + idz)].append(pos)
            for sdir in PERP_DIRS[in_dir]:
                sdx, sdy, sdz = DIR_VEC[sdir]
                self.pos_rep_readers[(pos[0] + sdx, pos[1] + sdy, pos[2] + sdz)].append(pos)

        for pos, (in_dir, out_dir, _) in self.comparators.items():
            dx, dy, dz = DIR_VEC[out_dir]
            front = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
            if w.is_opaque(*front):
                self.strong_sources[front].append(("cmp", pos))
                self.src_strong_target[pos] = front
            if front in self.wire_comp:
                cid = self.wire_comp[front]
                self.comp_direct_sources[cid].append(("cmp", pos, front))
                self.wire_comps_touched_by_src[pos].add(cid)
            idx, idy, idz = DIR_VEC[in_dir]
            self.pos_cmp_readers[(pos[0] + idx, pos[1] + idy, pos[2] + idz)].append(pos)
            for sdir in PERP_DIRS[in_dir]:
                sdx, sdy, sdz = DIR_VEC[sdir]
                self.pos_cmp_readers[(pos[0] + sdx, pos[1] + sdy, pos[2] + sdz)].append(pos)

        for wp, targets in self.wire_weak_targets.items():
            for tp in targets:
                self.weak_sources[tp].append(wp)

        for bp in self.strong_sources:
            x, y, z = bp
            for dx, dy, dz in DIR_VEC.values():
                np = (x + dx, y + dy, z + dz)
                if np in self.wire_comp:
                    cid = self.wire_comp[np]
                    self.comp_strong_blocks[cid].append((bp, np))
                    self.block_adj_comps[bp].add(cid)

        for lp in self.lamps:
            self.pos_lamps[lp].append(lp)
            x, y, z = lp
            for dx, dy, dz in DIR_VEC.values():
                self.pos_lamps[(x + dx, y + dy, z + dz)].append(lp)

    def _mark_src_changed(self, pos: Pos) -> None:
        st = self.src_strong_target.get(pos)
        if st is not None:
            self._dirty_strong.add(st)
        cids = self.wire_comps_touched_by_src.get(pos)
        if cids:
            self._dirty_comps.update(cids)
        if pos in self.pos_rep_readers:
            self._dirty_reps.update(self.pos_rep_readers[pos])
        if pos in self.pos_cmp_readers:
            self._dirty_cmps.update(self.pos_cmp_readers[pos])
        if pos in self.pos_lamps:
            self._dirty_lamps.update(self.pos_lamps[pos])

    def _mark_block_changed(self, bp: Pos) -> None:
        if bp in self.block_torches:
            self._dirty_torches.update(self.block_torches[bp])
        if bp in self.pos_rep_readers:
            self._dirty_reps.update(self.pos_rep_readers[bp])
        if bp in self.pos_cmp_readers:
            self._dirty_cmps.update(self.pos_cmp_readers[bp])
        if bp in self.pos_lamps:
            self._dirty_lamps.update(self.pos_lamps[bp])
        if bp in self.copper_bulbs:
            self._dirty_bulbs.add(bp)

    def _flush_dirty(self) -> None:
        """Incrementally update strong blocks, dirty wire components, weak blocks, locks, and lamps."""
        # 1. Strong blocks
        if self._dirty_strong:
            strong = self.strong_blocks
            for bp in self._dirty_strong:
                lvl = 0
                for kind, sp in self.strong_sources[bp]:
                    if kind == "lever":
                        if self.lever_state[sp]:
                            lvl = 15
                            break
                    elif kind == "torch":
                        if self.torch_lit[sp]:
                            lvl = 15
                            break
                    elif kind == "rep":
                        if self.rep_powered[sp]:
                            lvl = 15
                            break
                    elif kind == "cmp":
                        cp = self.cmp_power[sp]
                        if cp > lvl:
                            lvl = cp
                old = strong.get(bp, 0)
                if lvl != old:
                    if lvl > 0:
                        strong[bp] = lvl
                    else:
                        strong.pop(bp, None)
                    cids = self.block_adj_comps.get(bp)
                    if cids:
                        self._dirty_comps.update(cids)
                    self._mark_block_changed(bp)
            self._dirty_strong.clear()

        # 2. Dirty wire components
        if self._dirty_comps:
            power = self.wire_power
            strong = self.strong_blocks
            nbrs_map = self.wire_neighbors
            weak_tgt = self.wire_weak_targets
            rep_rd = self.pos_rep_readers
            cmp_rd = self.pos_cmp_readers
            for cid in self._dirty_comps:
                c_wires = self.comp_wires[cid]
                old_vals = {w: power[w] for w in c_wires}
                for w in c_wires:
                    power[w] = 0
                q: deque[Pos] = deque()

                for kind, sp, wp in self.comp_direct_sources[cid]:
                    lvl = 0
                    if kind == "lever":
                        if self.lever_state[sp]:
                            lvl = 15
                    elif kind == "torch":
                        if self.torch_lit[sp]:
                            lvl = 15
                    elif kind == "rep":
                        if self.rep_powered[sp]:
                            lvl = 15
                    elif kind == "cmp":
                        lvl = self.cmp_power[sp]
                    if lvl > power[wp]:
                        power[wp] = lvl
                        q.append(wp)

                for bp, wp in self.comp_strong_blocks[cid]:
                    lvl = strong.get(bp, 0)
                    if lvl > power[wp]:
                        power[wp] = lvl
                        q.append(wp)

                while q:
                    cur = q.popleft()
                    cp = power[cur]
                    if cp <= 1:
                        continue
                    npow = cp - 1
                    for nb in nbrs_map[cur]:
                        if power[nb] < npow:
                            power[nb] = npow
                            q.append(nb)

                for w in c_wires:
                    nv = power[w]
                    ov = old_vals[w]
                    if nv != ov:
                        if (nv > 0) != (ov > 0):
                            for tp in weak_tgt[w]:
                                self._dirty_weak.add(tp)
                            if w in rep_rd:
                                self._dirty_reps.update(rep_rd[w])
                        if w in cmp_rd:
                            self._dirty_cmps.update(cmp_rd[w])
            self._dirty_comps.clear()

        # 3. Weak blocks
        if self._dirty_weak:
            weak = self.weak_blocks
            power = self.wire_power
            for bp in self._dirty_weak:
                now_weak = any(power[wp] > 0 for wp in self.weak_sources[bp])
                was_weak = bp in weak
                if now_weak != was_weak:
                    if now_weak:
                        weak.add(bp)
                    else:
                        weak.discard(bp)
                    self._mark_block_changed(bp)
            self._dirty_weak.clear()

        # 4. Repeater lock states (only dirty repeaters)
        if self._dirty_reps:
            for pos in self._dirty_reps:
                in_dir = self.repeaters[pos][0]
                locked = False
                x, y, z = pos
                for sdir in PERP_DIRS[in_dir]:
                    dx, dy, dz = DIR_VEC[sdir]
                    sp = (x + dx, y + dy, z + dz)
                    if sp in self.repeaters and self.rep_powered[sp] and self.repeaters[sp][1] == OPPOSITE[sdir]:
                        locked = True
                        break
                    if sp in self.comparators and self.cmp_power[sp] > 0 and self.comparators[sp][1] == OPPOSITE[sdir]:
                        locked = True
                        break
                self.rep_locked[pos] = locked

        # 5. Lamps (only dirty lamps)
        if self._dirty_lamps:
            strong = self.strong_blocks
            weak = self.weak_blocks
            for pos in self._dirty_lamps:
                lit = pos in strong or pos in weak
                if not lit:
                    x, y, z = pos
                    for d, (dx, dy, dz) in DIR_VEC.items():
                        np = (x + dx, y + dy, z + dz)
                        if np in strong:
                            lit = True
                            break
                        if self.lever_state.get(np, False):
                            lit = True
                            break
                        if self.torch_lit.get(np, False) and self.torches[np] != pos:
                            lit = True
                            break
                        if np in self.repeaters and self.rep_powered[np] and self.repeaters[np][1] == OPPOSITE[d]:
                            lit = True
                            break
                        if np in self.comparators and self.cmp_power[np] > 0 and self.comparators[np][1] == OPPOSITE[d]:
                            lit = True
                            break
                self.lamp_lit[pos] = lit
            self._dirty_lamps.clear()

        # 6. Copper bulbs (toggle `lit` on rising edge of strong/weak power)
        if self._dirty_bulbs:
            strong = self.strong_blocks
            weak = self.weak_blocks
            for pos in self._dirty_bulbs:
                now_p = pos in strong or pos in weak
                state = self.copper_bulbs[pos]
                if now_p and not state[1]:
                    state[0] = not state[0]
                    if pos in self.pos_cmp_readers:
                        self._dirty_cmps.update(self.pos_cmp_readers[pos])
                state[1] = now_p
            self._dirty_bulbs.clear()

    def _is_block_powered(self, pos: Pos) -> bool:
        return pos in self.strong_blocks or pos in self.weak_blocks

    def _repeater_sees_input(self, pos: Pos, in_dir: str) -> bool:
        dx, dy, dz = DIR_VEC[in_dir]
        ip = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
        if self.wire_power.get(ip, 0) > 0:
            return True
        if ip in self.strong_blocks or ip in self.weak_blocks:
            return True
        if self.lever_state.get(ip, False):
            return True
        if self.torch_lit.get(ip, False) and self.torches[ip] != pos:
            return True
        if ip in self.repeaters and self.rep_powered[ip] and self.repeaters[ip][1] == OPPOSITE[in_dir]:
            return True
        if ip in self.comparators and self.cmp_power[ip] > 0 and self.comparators[ip][1] == OPPOSITE[in_dir]:
            return True
        return False

    def _comparator_target_power(self, pos: Pos, in_dir: str, mode: str) -> int:
        dx, dy, dz = DIR_VEC[in_dir]
        ip = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
        if ip in self.copper_bulbs:
            # In Minecraft 1.21+, a comparator reads 15 from a lit copper bulb and 0 from an unlit one
            rear = 15 if self.copper_bulbs[ip][0] else 0
        else:
            rear = self.wire_power.get(ip, 0)
            if ip in self.strong_blocks:
                sv = self.strong_blocks[ip]
                if sv > rear:
                    rear = sv
            elif ip in self.weak_blocks:
                rear = 15
        if self.lever_state.get(ip, False):
            rear = 15
        if self.torch_lit.get(ip, False) and self.torches[ip] != pos:
            rear = 15
        if ip in self.repeaters and self.rep_powered[ip] and self.repeaters[ip][1] == OPPOSITE[in_dir]:
            rear = 15
        if ip in self.comparators and self.comparators[ip][1] == OPPOSITE[in_dir]:
            cv = self.cmp_power[ip]
            if cv > rear:
                rear = cv

        side = 0
        for sdir in PERP_DIRS[in_dir]:
            sdx, sdy, sdz = DIR_VEC[sdir]
            sp = (pos[0] + sdx, pos[1] + sdy, pos[2] + sdz)
            wv = self.wire_power.get(sp, 0)
            if wv > side:
                side = wv
            if sp in self.repeaters and self.rep_powered[sp] and self.repeaters[sp][1] == OPPOSITE[sdir]:
                side = 15
            if sp in self.comparators and self.comparators[sp][1] == OPPOSITE[sdir]:
                cv = self.cmp_power[sp]
                if cv > side:
                    side = cv

        if mode == "compare":
            return rear if rear >= side else 0
        return rear - side if rear > side else 0

    def step(self) -> bool:
        """Advance simulation by 1 redstone tick (2 game ticks). Returns True if any state changed."""
        self.tick_count += 1
        changed = False

        # Schedule dirty torches (1 rt delay)
        if self._dirty_torches:
            for pos in self._dirty_torches:
                want_lit = not self._is_block_powered(self.torches[pos])
                if want_lit != self.torch_lit[pos]:
                    self.torch_sched.setdefault(pos, want_lit)
            self._dirty_torches.clear()

        # Schedule dirty unlocked repeaters (and re-check currently scheduled ones if input went back high)
        if self._dirty_reps:
            for pos in self._dirty_reps:
                if self.rep_locked[pos]:
                    self.rep_sched.pop(pos, None)
                    continue
                in_dir, _, delay = self.repeaters[pos]
                want = self._repeater_sees_input(pos, in_dir)
                if pos not in self.rep_sched:
                    if want != self.rep_powered[pos]:
                        self.rep_sched[pos] = (delay, want)
                else:
                    _, target = self.rep_sched[pos]
                    if not target and want:
                        del self.rep_sched[pos]
            self._dirty_reps.clear()

        # Schedule dirty comparators (1 rt delay)
        if self._dirty_cmps:
            for pos in self._dirty_cmps:
                in_dir, _, mode = self.comparators[pos]
                want = self._comparator_target_power(pos, in_dir, mode)
                if want != self.cmp_power[pos]:
                    self.cmp_sched[pos] = want
                else:
                    self.cmp_sched.pop(pos, None)
            self._dirty_cmps.clear()

        # Fire scheduled torches
        if self.torch_sched:
            for pos, val in list(self.torch_sched.items()):
                if self.torch_lit[pos] != val:
                    self.torch_lit[pos] = val
                    self._mark_src_changed(pos)
                    changed = True
                # Re-check torch next tick in case attach block flipped during flight
                self._dirty_torches.add(pos)
            self.torch_sched.clear()

        # Decrement & fire scheduled repeaters
        if self.rep_sched:
            next_rep_sched: dict[Pos, tuple[int, bool]] = {}
            for pos, (rem, target) in self.rep_sched.items():
                if self.rep_locked[pos]:
                    continue
                if rem <= 1:
                    if self.rep_powered[pos] != target:
                        self.rep_powered[pos] = target
                        self._mark_src_changed(pos)
                        changed = True
                    self._dirty_reps.add(pos)
                else:
                    next_rep_sched[pos] = (rem - 1, target)
            self.rep_sched = next_rep_sched

        # Fire scheduled comparators
        if self.cmp_sched:
            for pos, val in list(self.cmp_sched.items()):
                if self.cmp_power[pos] != val:
                    self.cmp_power[pos] = val
                    self._mark_src_changed(pos)
                    changed = True
                self._dirty_cmps.add(pos)
            self.cmp_sched.clear()

        if changed:
            self._flush_dirty()
        return changed

    def run_until_stable(self, max_ticks: int = 800) -> int:
        """Step until no component state changes and no updates are pending."""
        ticks = 0
        for _ in range(max_ticks):
            ticks += 1
            ch = self.step()
            if (
                not ch
                and not self.rep_sched
                and not self.torch_sched
                and not self.cmp_sched
                and not self._dirty_torches
                and not self._dirty_reps
                and not self._dirty_cmps
            ):
                return ticks
        raise RuntimeError(f"Redstone circuit did not stabilize within {max_ticks} redstone ticks")

    # ---- High-level port I/O ----

    def set_lever(self, pos: Pos, on: bool) -> None:
        if pos not in self.lever_state:
            raise KeyError(f"No lever at {pos!r}")
        if self.lever_state[pos] != on:
            self.lever_state[pos] = on
            self._mark_src_changed(pos)
            self._flush_dirty()

    def set_input(self, port_name: str, value: int) -> None:
        matched = False
        changed = False
        for pin in self.circuit.input_pins:
            if pin.name == port_name:
                pos = (pin.x, pin.y, pin.z)
                nv = bool((value >> pin.bit) & 1)
                if self.lever_state[pos] != nv:
                    self.lever_state[pos] = nv
                    self._mark_src_changed(pos)
                    changed = True
                matched = True
        if not matched:
            raise KeyError(f"Unknown input port {port_name!r}")
        if changed:
            self._flush_dirty()

    def set_inputs(self, **kwargs: int) -> None:
        changed = False
        for k, v in kwargs.items():
            for pin in self.circuit.input_pins:
                if pin.name == k:
                    pos = (pin.x, pin.y, pin.z)
                    nv = bool((v >> pin.bit) & 1)
                    if self.lever_state[pos] != nv:
                        self.lever_state[pos] = nv
                        self._mark_src_changed(pos)
                        changed = True
        if changed:
            self._flush_dirty()

    def get_output(self, port_name: str) -> int:
        val = 0
        matched = False
        for pin in self.circuit.output_pins:
            if pin.name == port_name:
                if self.lamp_lit[(pin.x, pin.y, pin.z)]:
                    val |= 1 << pin.bit
                matched = True
        if not matched:
            raise KeyError(f"Unknown output port {port_name!r}")
        return val

    def get_outputs(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for pin in self.circuit.output_pins:
            out.setdefault(pin.name, 0)
            if self.lamp_lit[(pin.x, pin.y, pin.z)]:
                out[pin.name] |= 1 << pin.bit
        return out

    def settled_block(self, pos: Pos, blk: Block) -> Block:
        """Return `blk` with live simulated blockstate properties applied for export."""
        name = blk.name
        if name == "minecraft:redstone_wire":
            return blk.with_props(power=self.wire_power.get(pos, 0))
        if name == "minecraft:repeater":
            return blk.with_props(
                powered=self.rep_powered.get(pos, False),
                locked=self.rep_locked.get(pos, False),
            )
        if name == "minecraft:comparator":
            return blk.with_props(powered=self.cmp_power.get(pos, 0) > 0)
        if name in ("minecraft:redstone_torch", "minecraft:redstone_wall_torch"):
            return blk.with_props(lit=self.torch_lit.get(pos, True))
        if name == "minecraft:redstone_lamp":
            return blk.with_props(lit=self.lamp_lit.get(pos, False))
        if name == "minecraft:copper_bulb" and pos in self.copper_bulbs:
            lit, powered = self.copper_bulbs[pos]
            return blk.with_props(lit=lit, powered=powered)
        return blk


def simulate_steady_state(circuit: CompiledCircuit, max_ticks: int = 2000) -> RedstoneSimulator:
    """Simulate a circuit from its initial state until settled (used for schematic export)."""
    sim = RedstoneSimulator(circuit)
    sim.run_until_stable(max_ticks=max_ticks)
    return sim
