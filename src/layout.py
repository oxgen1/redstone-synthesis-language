"""Compressed 3D Minecraft Redstone place-and-route layout engine.

Features:
  - Hardened binary macros (AdderMacro, ROMMacro, RegFileMacro) with zero-overhead
    direct-alignment fast path for single-macro modules.
  - Native comparator gates: ANDN (1 subtract comparator), MUX (1 AND + 1 subtract
    comparator), XOR (2 subtract comparators), XNOR (2 subtract comparators + inverter).
  - Pitch-2 X bus staggering (1-wide spacing along X: x_g, x_g+2, x_g+4) with
    longest-reach-first output allocation and per-row (x, z) 2D skyline collision tracking.
  - Linear-scan Z-rail lifetime reuse (dead wires' Z tracks are recycled).
  - DFF return-lane reuse on y=2 (for x >= 12+px) and shared vertical clock spines.
  - Bit-slice input interleaving + local scratch rails (--pin-order auto|declared).
  - Vertical West/East polished-deepslate pin panels with wall levers, flush lamps,
    and glowing waxed oak_wall_sign labels (--no-panels to disable).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .elaborate import CONST0, CONST1, Gate, MacroInst, Netlist
from .macros import MacroCell
from .world import (
    Block,
    GRAY_CONCRETE,
    REDSTONE_LAMP,
    SMOOTH_STONE,
    SOLID_BLOCK_COLORS,
    SignData,
    World,
    comparator,
    copper_bulb,
    lever,
    repeater,
    torch,
    wall_sign,
    wall_torch,
    wire,
)

INPUT_WOOL = Block("minecraft:lime_wool")
OUTPUT_WOOL = Block("minecraft:red_wool")
DFF_WOOL = Block("minecraft:orange_wool")
BUS_STONE = GRAY_CONCRETE
RETURN_WOOL = Block("minecraft:magenta_terracotta")
CONST_WOOL = Block("minecraft:yellow_concrete")
PANEL_BLOCK = Block("minecraft:polished_deepslate")
PANEL_IN_ACCENT = Block("minecraft:lime_concrete")
PANEL_OUT_ACCENT = Block("minecraft:red_concrete")

Node = Gate | MacroInst


@dataclass(frozen=True)
class Pin:
    name: str
    bit: int
    width: int
    x: int
    y: int
    z: int

    @property
    def label(self) -> str:
        return f"{self.name}[{self.bit}]" if self.width > 1 else self.name


@dataclass
class CompiledCircuit:
    name: str
    world: World
    input_pins: list[Pin]
    output_pins: list[Pin]
    dff_info: list[tuple[str, int, int, int]]
    rail_labels: list[tuple[int, str]]
    width: int
    height: int
    length: int
    has_dffs: bool
    num_comparators: int = 0
    num_repeaters: int = 0
    num_macros: int = 0
    fold_meta: dict | None = None


def _ps(world: World, x: int, y: int, z: int, block: Block, support: Block) -> None:
    world.set(x, y - 1, z, support)
    world.set(x, y, z, block)


def _lay_east_run(
    world: World,
    x_start: int,
    x_end: int,
    y: int,
    z: int,
    support: Block,
    initial_power: int = 15,
    max_dust: int = 13,
) -> None:
    if x_start > x_end:
        return
    dust_run = 15 - initial_power
    for x in range(x_start, x_end + 1):
        if dust_run >= max_dust:
            _ps(world, x, y, z, repeater("east"), support)
            dust_run = 0
        else:
            _ps(world, x, y, z, wire(), support)
            dust_run += 1


def _lay_west_run(
    world: World,
    x_start: int,
    x_end: int,
    y: int,
    z: int,
    support: Block,
    max_dust: int = 13,
) -> None:
    if x_start < x_end:
        return
    dust_run = 0
    for x in range(x_start, x_end - 1, -1):
        if dust_run >= max_dust and x > x_end:
            _ps(world, x, y, z, repeater("west"), support)
            dust_run = 0
        else:
            _ps(world, x, y, z, wire(), support)
            dust_run += 1


def _lay_north_run(
    world: World,
    x: int,
    y: int,
    z_start: int,
    z_end: int,
    support: Block,
    initial_power: int = 15,
    max_dust: int = 10,
) -> None:
    if z_start < z_end:
        return
    dust_run = 15 - initial_power
    for z in range(z_start, z_end - 1, -1):
        if dust_run >= max_dust and z > z_end:
            _ps(world, x, y, z, repeater("north"), support)
            dust_run = 0
        else:
            _ps(world, x, y, z, wire(), support)
            dust_run += 1


def _lay_vertical_collector(
    world: World,
    x_g: int,
    z_ins: list[int],
    z_out: int,
    max_dust: int = 8,
    end_with_repeater: bool = False,
    init_powered: bool = False,
) -> None:
    z_min = min(z_ins + [z_out])
    z_max = max(z_ins + [z_out])

    if z_min < z_out:
        dist = 0
        for z in range(z_min, z_out):
            if end_with_repeater and z == z_out - 1:
                _ps(world, x_g, 5, z, repeater("south", powered=init_powered), BUS_STONE)
                dist = 0
            elif dist >= max_dust and (z % 2 == 1):
                _ps(world, x_g, 5, z, repeater("south", powered=init_powered), BUS_STONE)
                dist = 0
            else:
                _ps(world, x_g, 5, z, wire(), BUS_STONE)
                dist += 1

    if z_max > z_out:
        dist = 0
        for z in range(z_max, z_out, -1):
            if end_with_repeater and z == z_out + 1:
                _ps(world, x_g, 5, z, repeater("north", powered=init_powered), BUS_STONE)
                dist = 0
            elif dist >= max_dust and (z % 2 == 1):
                _ps(world, x_g, 5, z, repeater("north", powered=init_powered), BUS_STONE)
                dist = 0
            else:
                _ps(world, x_g, 5, z, wire(), BUS_STONE)
                dist += 1

    if not end_with_repeater:
        _ps(world, x_g, 5, z_out, wire(), BUS_STONE)


def _order_input_bits(
    inputs: list[tuple[str, list[int]]],
    interleave: bool,
) -> list[tuple[str, int, int, int]]:
    if not interleave:
        return [(pn, i, len(bits), nid) for pn, bits in inputs for i, nid in enumerate(bits)]

    singles_front: list[tuple[str, int, int, int]] = []
    singles_back: list[tuple[str, int, int, int]] = []
    by_width: dict[int, list[tuple[str, list[int]]]] = defaultdict(list)
    for pn, bits in inputs:
        if len(bits) == 1:
            if pn.lower() in ("clk", "clock", "rst", "reset"):
                singles_back.append((pn, 0, 1, bits[0]))
            else:
                singles_front.append((pn, 0, 1, bits[0]))
        else:
            by_width[len(bits)].append((pn, bits))

    result = list(singles_front)
    for width, ports in by_width.items():
        for bit in range(width):
            for pn, bits in ports:
                result.append((pn, bit, width, bits[bit]))
    result.extend(singles_back)
    return result


def _add_panels(
    world: World,
    mod_name: str,
    input_pins: list[Pin],
    output_pins: list[Pin],
    x_lamps: int,
    max_rail_z: int,
) -> None:
    z_lo, z_hi = 1, max_rail_z + 1
    in_zs = {p.z for p in input_pins}
    out_zs = {p.z for p in output_pins}

    for z in range(z_lo, z_hi + 1):
        for y in range(1, 5):
            world.set(2, y, z, PANEL_IN_ACCENT if (y == 2 and z in in_zs) else PANEL_BLOCK)
            if y == 2 and z in out_zs:
                continue
            world.set(x_lamps, y, z, PANEL_OUT_ACCENT if (y == 1 and z in out_zs) else PANEL_BLOCK)

    def place_sign(x: int, y: int, z: int, facing: str, lines: tuple[str, str, str, str], color: str = "white") -> None:
        world.set(x, y, z, wall_sign(facing))
        world.signs[(x, y, z)] = SignData(lines=lines, color=color, glowing=True, waxed=True)

    for p in input_pins:
        low = p.name.lower()
        tag = "[CLK]" if low in ("clk", "clock") else "[RST]" if low in ("rst", "reset") else "[IN]"
        place_sign(1, 3, p.z, "west", ("", p.label[:15], tag, "v"), color="white")

    for p in output_pins:
        place_sign(x_lamps + 1, 3, p.z, "east", ("", p.label[:15], "[OUT]", "v"), color="white")

    z_mid = (z_lo + z_hi) // 2
    place_sign(1, 4, z_mid, "west", ("=== INPUTS ===", mod_name[:15], f"{len(input_pins)} pin(s)", ""), color="lime")
    place_sign(x_lamps + 1, 4, z_mid, "east", ("=== OUTPUTS ===", mod_name[:15], f"{len(output_pins)} pin(s)", ""), color="yellow")


def _try_direct_single_macro(
    nl: Netlist,
    m: MacroInst,
    output_target_net: list[tuple[str, int, int, int]],
    add_baseplate: bool,
    add_panels: bool,
) -> CompiledCircuit | None:
    """Fast path: when the entire circuit is 1 MacroInst with 0 gates and 0 DFFs,
    align input levers directly to the macro's West edge and lamps directly to its East edge."""
    in_net_info: dict[int, tuple[str, int, int]] = {}
    for pn, bits in nl.inputs:
        for i, nid in enumerate(bits):
            in_net_info[nid] = (pn, i, len(bits))

    out_net_dz: dict[int, int] = {}
    for p in m.macro.outputs:
        out_net_dz[m.outputs[p.name][p.bit]] = p.dz

    # Ensure every macro input is either CONST0, CONST1, or a unique primary input (no fan-out/duplication)
    seen_in: set[int] = set()
    for p in m.macro.inputs:
        nid = m.inputs[p.name][p.bit]
        if nid in (CONST0, CONST1):
            continue
        if nid not in in_net_info or nid in seen_in:
            return None
        seen_in.add(nid)
    if seen_in != set(in_net_info.keys()):
        return None  # Unused primary inputs present

    # Ensure every primary output is a unique macro output
    seen_out: set[int] = set()
    for _, _, _, nid in output_target_net:
        if nid not in out_net_dz or nid in seen_out:
            return None
        seen_out.add(nid)

    world = World()
    oz = 2
    ox = 4 if add_panels else 3
    m.macro.emit(world, ox, oz)

    input_pins: list[Pin] = []
    for p in m.macro.inputs:
        nid = m.inputs[p.name][p.bit]
        z = oz + p.dz
        if nid == CONST0:
            continue
        if nid == CONST1:
            _ps(world, ox - 1, 2, z, torch(True), CONST_WOOL)
            continue
        pn, bit, width = in_net_info[nid]
        if add_panels:
            world.set(2, 2, z, PANEL_IN_ACCENT)
            world.set(1, 2, z, lever(False, facing="west", face="wall"))
            _ps(world, 3, 2, z, repeater("east"), INPUT_WOOL)
        else:
            _ps(world, 1, 2, z, lever(False), INPUT_WOOL)
            _ps(world, 2, 2, z, repeater("east"), INPUT_WOOL)
        input_pins.append(Pin(pn, bit, width, 1, 2, z))

    x_lamps = ox + m.macro.dx
    output_pins: list[Pin] = []
    for pn, bit, width, nid in output_target_net:
        z = oz + out_net_dz[nid]
        world.set(x_lamps, 1, z, PANEL_OUT_ACCENT if add_panels else OUTPUT_WOOL)
        world.set(x_lamps, 2, z, REDSTONE_LAMP)
        output_pins.append(Pin(pn, bit, width, x_lamps, 2, z))

    max_rail_z = oz + m.macro.dz - 2
    if add_panels:
        _add_panels(world, nl.name, input_pins, output_pins, x_lamps, max_rail_z)

    w, h, l = world.bounds()
    w += 1
    l += 1
    if add_baseplate:
        for x in range(w):
            for z in range(l):
                world.set(x, 0, z, SMOOTH_STONE)

    return CompiledCircuit(
        name=nl.name,
        world=world,
        input_pins=input_pins,
        output_pins=output_pins,
        dff_info=[],
        rail_labels=[(oz + p.dz, f"{p.name}[{p.bit}]") for p in m.macro.inputs + m.macro.outputs],
        width=w,
        height=h,
        length=l,
        has_dffs=False,
        num_comparators=sum(1 for b in world.blocks.values() if b.name == "minecraft:comparator"),
        num_repeaters=sum(1 for b in world.blocks.values() if b.name == "minecraft:repeater"),
        num_macros=1,
    )


class _Skyline:
    """Per-row (x, z) occupancy tracker enabling pitch-2 X staggering of vertical buses."""

    def __init__(self) -> None:
        self.y5_bus: set[tuple[int, int]] = set()
        self.drop_zone: set[tuple[int, int]] = set()
        self.macro_boxes: list[tuple[int, int, int, int]] = []  # (x0, x1, z0, z1) inclusive

    def can_place_bus(self, xb: int, z_lo: int, z_hi: int) -> bool:
        for x0, x1, bz0, bz1 in self.macro_boxes:
            if not (xb + 1 < x0 or xb - 1 > x1 or z_hi + 1 < bz0 or z_lo - 1 > bz1):
                return False
        for z in range(z_lo - 1, z_hi + 2):
            if (xb, z) in self.y5_bus or (xb - 1, z) in self.y5_bus or (xb + 1, z) in self.y5_bus:
                return False
        for z in range(z_lo, z_hi + 1):
            if (xb, z) in self.drop_zone or (xb - 1, z) in self.drop_zone or (xb + 1, z) in self.drop_zone:
                return False
        return True

    def can_place_drop(self, x_lo: int, x_hi: int, z_out: int) -> bool:
        for x0, x1, bz0, bz1 in self.macro_boxes:
            if not (x_hi < x0 or x_lo > x1 or z_out + 1 < bz0 or z_out - 1 > bz1):
                return False
        for x in range(x_lo, x_hi + 1):
            if (x, z_out) in self.y5_bus or (x - 1, z_out) in self.y5_bus or (x + 1, z_out) in self.y5_bus:
                return False
            if (x, z_out) in self.drop_zone:
                return False
        return True

    def mark_bus(self, xb: int, z_lo: int, z_hi: int) -> None:
        for z in range(z_lo, z_hi + 1):
            self.y5_bus.add((xb, z))

    def mark_drop(self, x_lo: int, x_hi: int, z_out: int) -> None:
        for x in range(x_lo, x_hi + 1):
            self.drop_zone.add((x, z_out))

    def mark_macro(self, x0: int, x1: int, z0: int, z1: int) -> None:
        self.macro_boxes.append((x0, x1, z0, z1))


def _next_clear_x(
    x: int,
    lo_off: int,
    hi_off: int,
    cut_origin: int,
    slice_width: int | None,
) -> int:
    """Return the smallest x' >= x such that [x'+lo_off, x'+hi_off] does not overlap
    any vertical-fold cut band [c-1, c+2] for c = cut_origin + k*slice_width (k >= 1)."""
    if slice_width is None:
        return x
    while True:
        lo = x + lo_off
        hi = x + hi_off
        k0 = max(1, (lo - 2 - cut_origin) // slice_width)
        bumped = False
        for k in (k0, k0 + 1, k0 + 2):
            c = cut_origin + k * slice_width
            if lo <= c + 2 and hi >= c - 1:
                x = (c + 3) - lo_off
                bumped = True
                break
        if not bumped:
            return x


def _overlaps_cut(
    lo: int,
    hi: int,
    cut_origin: int,
    slice_width: int | None,
) -> bool:
    if slice_width is None:
        return False
    k0 = max(1, (lo - 2 - cut_origin) // slice_width)
    for k in (k0, k0 + 1, k0 + 2):
        c = cut_origin + k * slice_width
        if lo <= c + 2 and hi >= c - 1:
            return True
    return False


def _lay_east_segmented(
    world: World,
    x_start: int,
    x_end: int,
    y: int,
    z: int,
    support: Block,
    initial_power: int = 15,
    max_dust: int = 13,
    cut_origin: int = 0,
    slice_width: int | None = None,
    crossings: dict[int, dict[int, Block]] | None = None,
) -> None:
    """Lay an East run on `y`, splitting cleanly at every vertical-fold cut band [c-1, c+2]."""
    if slice_width is None or x_start > x_end:
        _lay_east_run(world, x_start, x_end, y, z, support, initial_power=initial_power, max_dust=max_dust)
        return
    cur = x_start
    cur_p = initial_power
    k = max(1, (x_start - cut_origin) // slice_width + 1)
    while True:
        c = cut_origin + k * slice_width
        if c > x_end:
            break
        if cur <= c - 1 and x_end >= c + 2:
            _lay_east_run(world, cur, c - 2, y, z, support, initial_power=cur_p, max_dust=max_dust)
            _ps(world, c - 1, y, z, repeater("east"), support)
            if crossings is not None:
                crossings.setdefault(c, {})[z] = support
            cur = c + 2
            cur_p = 15
        k += 1
    _lay_east_run(world, cur, x_end, y, z, support, initial_power=cur_p, max_dust=max_dust)


def layout_netlist(
    nl: Netlist,
    ordered_nodes: list[Node],
    add_baseplate: bool = True,
    interleave_inputs: bool = True,
    add_panels: bool = True,
    use_copper_bulbs: bool = False,
    slice_width: int | None = None,
    defer_dff_returns: bool = False,
) -> CompiledCircuit:
    """Convert an optimized, topologically sorted Netlist into a compact 3D Minecraft World."""
    has_dffs = len(nl.dffs) > 0

    # Handle aliased outputs (two output bits sharing the exact same non-CONST0 net)
    synth_net_id = max(nl.next_net, 100_000)
    all_nodes: list[Node] = list(ordered_nodes)
    seen_out_nets: set[int] = set()
    output_target_net: list[tuple[str, int, int, int]] = []
    for pname, bits in nl.outputs:
        for i, nid in enumerate(bits):
            if nid == CONST0:
                output_target_net.append((pname, i, len(bits), CONST0))
            elif nid in seen_out_nets:
                bnid = synth_net_id
                synth_net_id += 1
                all_nodes.append(Gate(bnid, "AND", [nid]))
                output_target_net.append((pname, i, len(bits), bnid))
            else:
                seen_out_nets.add(nid)
                output_target_net.append((pname, i, len(bits), nid))

    # Fast path for single-macro circuits
    if not has_dffs and len(all_nodes) == 1 and isinstance(all_nodes[0], MacroInst):
        fast = _try_direct_single_macro(nl, all_nodes[0], output_target_net, add_baseplate, add_panels)
        if fast is not None:
            return fast

    # Detect pure toggle flip-flops (q <= ~q) when --copper-bulbs (1.21+) is enabled
    copper_tff_qs: set[int] = set()
    if use_copper_bulbs and has_dffs:
        gate_by_out = {n.out: n for n in all_nodes if isinstance(n, Gate)}
        for d in nl.dffs:
            g = gate_by_out.get(d.d)
            if g is not None and g.op == "NAND" and len(g.inputs) == 1 and g.inputs[0] == d.q:
                copper_tff_qs.add(d.q)
        # Drop any NOT(q) gate whose sole consumer was a copper-bulb TFF
        if copper_tff_qs:
            tff_d_nets = {d.d for d in nl.dffs if d.q in copper_tff_qs}
            other_uses: set[int] = set()
            for _, _, _, nid in output_target_net:
                other_uses.add(nid)
            for d in nl.dffs:
                if d.q not in copper_tff_qs:
                    other_uses.add(d.d)
                other_uses.add(d.clk)
            for n in all_nodes:
                ins = n.inputs if isinstance(n, Gate) else n.all_input_nets()
                other_uses.update(ins)
            drop_not = tff_d_nets - other_uses
            if drop_not:
                all_nodes = [n for n in all_nodes if not (isinstance(n, Gate) and n.out in drop_not)]

    world = World()
    primary_out_nets_final = {nid for _, _, _, nid in output_target_net if nid != CONST0}

    # Macro CONST1 inputs are driven directly by a local torch at ox-1 (no global CONST1 rail needed)
    need_const1 = any(CONST1 in bits for _, bits in nl.outputs)
    need_const1 = need_const1 or any((d.d == CONST1 and d.q not in copper_tff_qs) or d.clk == CONST1 for d in nl.dffs)
    for node in all_nodes:
        if isinstance(node, Gate) and CONST1 in node.inputs:
            need_const1 = True
            break

    # Count remaining uses for linear-scan Z-rail reuse
    PINNED = 10**9
    remaining_uses: dict[int, int] = defaultdict(int)
    for node in all_nodes:
        ins = node.inputs if isinstance(node, Gate) else node.all_input_nets()
        for n in set(ins):
            remaining_uses[n] += 1
    for d in nl.dffs:
        if d.d != CONST0 and d.q not in copper_tff_qs:
            remaining_uses[d.d] += PINNED
        if d.clk != CONST0:
            remaining_uses[d.clk] += PINNED
    for nid in primary_out_nets_final:
        remaining_uses[nid] += PINNED

    # ---- 1. Allocate initial Z rails (inputs, CONST1, DFF Q) ----
    next_slot = 1  # z = 2 * next_slot (even Z >= 2)
    net_z: dict[int, int] = {}
    rail_color: dict[int, Block] = {}
    rail_labels: list[tuple[int, str]] = []
    slot_owner: dict[int, int | None] = {}
    slot_free_after_x: dict[int, int] = {}
    rail_start_x: dict[int, int] = {}
    rail_ready_x: dict[int, int] = {}
    rail_init_power: dict[int, int] = {}
    rail_taps: dict[int, list[int]] = defaultdict(list)
    last_tap_x: dict[int, int] = {}

    def alloc_slot(label: str, owner: int | None = None) -> int:
        nonlocal next_slot
        z = 2 * next_slot
        next_slot += 1
        rail_labels.append((z, label))
        slot_owner[z] = owner
        slot_free_after_x[z] = -100
        return z

    px = 2 if add_panels else 0
    x_logic_min = (12 + px) if (has_dffs and not defer_dff_returns) else (5 + px)
    cut_origin = x_logic_min
    if slice_width is not None:
        min_sw = max(
            [24]
            + [m.macro.dx + 10 for m in all_nodes if isinstance(m, MacroInst)]
            + ([16 + 2 * len(nl.dffs)] if has_dffs else [])
        )
        slice_width = max(slice_width, min_sw)
    cut_crossings: dict[int, dict[int, Block]] = {}

    input_nets = _order_input_bits(nl.inputs, interleave=interleave_inputs)
    has_multi_bus = interleave_inputs and sum(1 for _, bits in nl.inputs if len(bits) > 1) >= 2
    prev_bus_bit: int | None = None
    for pname, i, width, nid in input_nets:
        if has_multi_bus and width > 1 and prev_bus_bit is not None and i != prev_bus_bit:
            alloc_slot(f"FREE:slice{prev_bus_bit}", owner=None)
        if width > 1:
            prev_bus_bit = i
        lbl = f"IN:{pname}[{i}]" if width > 1 else f"IN:{pname}"
        z = alloc_slot(lbl, owner=nid)
        net_z[nid] = z
        rail_color[nid] = INPUT_WOOL
        rail_init_power[nid] = 15
        rail_ready_x[nid] = x_logic_min
    if has_multi_bus and prev_bus_bit is not None:
        alloc_slot(f"FREE:slice{prev_bus_bit}", owner=None)

    input_pins: list[Pin] = []
    for pname, i, width, nid in input_nets:
        z = net_z[nid]
        if add_panels:
            world.set(2, 2, z, PANEL_IN_ACCENT)
            world.set(1, 2, z, lever(False, facing="west", face="wall"))
            _ps(world, 3, 2, z, repeater("east"), INPUT_WOOL)
            rail_start_x[nid] = 4
        else:
            _ps(world, 1, 2, z, lever(False), INPUT_WOOL)
            _ps(world, 2, 2, z, repeater("east"), INPUT_WOOL)
            rail_start_x[nid] = 3
        input_pins.append(Pin(pname, i, width, 1, 2, z))

    const1_z: int | None = None
    if need_const1:
        z = alloc_slot("CONST:1", owner=CONST1)
        const1_z = z
        net_z[CONST1] = z
        rail_color[CONST1] = CONST_WOOL
        _ps(world, 1 + px, 2, z, torch(True), CONST_WOOL)
        _ps(world, 2 + px, 2, z, repeater("east"), CONST_WOOL)
        rail_start_x[CONST1] = 3 + px
        rail_init_power[CONST1] = 15
        rail_ready_x[CONST1] = x_logic_min

    dff_q_ret_z: dict[int, int] = {}
    for d in nl.dffs:
        z_q = alloc_slot(f"REG:{d.label}", owner=d.q)
        z_ret = alloc_slot(f"RET:{d.label}", owner=None)
        net_z[d.q] = z_q
        rail_color[d.q] = DFF_WOOL
        rail_start_x[d.q] = 3 + px
        rail_init_power[d.q] = 15
        rail_ready_x[d.q] = x_logic_min
        dff_q_ret_z[d.q] = z_ret

    # ---- 2. Helper: gate footprint & emission ----
    sky = _Skyline()
    max_x_used = x_logic_min

    def gate_footprint(op: str, ins: list[int], z_out: int) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
        """Return (buses=[(dx, z_lo, z_hi)], drops=[(dx_lo, dx_hi)], taps=[(dx, net)]) relative to x_g."""
        if op in ("NAND", "AND"):
            z_ins = [net_z[n] for n in ins]
            zlo, zhi = min(z_ins + [z_out]), max(z_ins + [z_out])
            d_hi = 3 if op == "NAND" else 4
            return [(0, zlo, zhi)], [(1, d_hi)], [(0, n) for n in ins]
        if op == "ANDN":
            a, b = ins
            za, zb = net_z[a], net_z[b]
            buses = [
                (0, min(zb, z_out), max(zb, z_out)),
                (1, z_out, z_out),
                (2, min(za, z_out), max(za, z_out)),
            ]
            return buses, [(3, 6)], [(0, b), (2, a)]
        if op == "MUX":
            sel, a, b = ins
            zs, za, zb = net_z[sel], net_z[a], net_z[b]
            buses = [
                (0, min(zs, za, z_out), max(zs, za, z_out)),
                (5, min(zs, z_out), max(zs, z_out)),
                (6, z_out, z_out),
                (7, min(zb, z_out), max(zb, z_out)),
            ]
            return buses, [(1, 4), (8, 11)], [(0, sel), (0, a), (5, sel), (7, b)]
        # XOR / XNOR
        a, b = ins
        za, zb = net_z[a], net_z[b]
        buses = [
            (0, min(zb, z_out), max(zb, z_out)),
            (1, z_out, z_out),
            (2, min(za, z_out), max(za, z_out)),
            (6, min(za, z_out), max(za, z_out)),
            (7, z_out, z_out),
            (8, min(zb, z_out), max(zb, z_out)),
        ]
        d_hi = 12 if op == "XOR" else 14
        return buses, [(3, 6), (9, d_hi)], [(0, b), (2, a), (6, a), (8, b)]

    def _gate_span(op: str) -> int:
        return {"NAND": 4, "AND": 5, "ANDN": 7, "MUX": 12, "XOR": 13, "XNOR": 15}[op]

    def can_fit_gate(x_g: int, op: str, ins: list[int], z_out: int) -> bool:
        if slot_owner.get(z_out) is not None or slot_free_after_x.get(z_out, -100) + 2 > x_g:
            return False
        if _overlaps_cut(x_g - 1, x_g + _gate_span(op), cut_origin, slice_width):
            return False
        buses, drops, taps = gate_footprint(op, ins, z_out)
        # Check taps against existing taps and input ready times
        for dx, n in taps:
            xt = x_g + dx
            if xt < rail_ready_x[n]:
                return False
            for old in rail_taps[n]:
                if abs(xt - old) < 2:
                    return False
        for dx, zlo, zhi in buses:
            if not sky.can_place_bus(x_g + dx, zlo, zhi):
                return False
        for dlo, dhi in drops:
            if not sky.can_place_drop(x_g + dlo, x_g + dhi, z_out):
                return False
        return True

    def emit_andn_cell(x0: int, a_net: int, b_net: int, z_out: int, col: Block) -> None:
        za, zb = net_z[a_net], net_z[b_net]
        _lay_vertical_collector(world, x0, [zb], z_out, max_dust=8, end_with_repeater=False)
        _ps(world, x0 + 1, 5, z_out, wire(), BUS_STONE)
        _lay_vertical_collector(world, x0 + 2, [za], z_out, max_dust=8, end_with_repeater=True)
        _ps(world, x0 + 2, 5, z_out, comparator("east", mode="subtract"), BUS_STONE)
        _ps(world, x0 + 3, 5, z_out, wire(), col)
        _ps(world, x0 + 4, 4, z_out, wire(), col)
        _ps(world, x0 + 5, 3, z_out, wire(), col)
        _ps(world, x0 + 6, 2, z_out, wire(), col)

    def place_and_emit_gate(x_g: int, op: str, ins: list[int], out_net: int, z_out: int, col: Block, clk_steady: bool = False) -> None:
        nonlocal max_x_used
        buses, drops, taps = gate_footprint(op, ins, z_out)
        for dx, zlo, zhi in buses:
            sky.mark_bus(x_g + dx, zlo, zhi)
        for dlo, dhi in drops:
            sky.mark_drop(x_g + dlo, x_g + dhi, z_out)
        for dx, n in taps:
            xt = x_g + dx
            rail_taps[n].append(xt)
            if xt > last_tap_x.get(n, -100):
                last_tap_x[n] = xt

        if op == "NAND":
            z_ins = [net_z[n] for n in ins]
            _lay_vertical_collector(world, x_g, z_ins, z_out, max_dust=8)
            _ps(world, x_g + 1, 4, z_out, wire(), col)
            _ps(world, x_g + 2, 3, z_out, wire(), col)
            _ps(world, x_g + 3, 2, z_out, wire(), col)
            rail_start_x[out_net] = x_g + 4
            rail_ready_x[out_net] = x_g + 5
            rail_init_power[out_net] = 1
            max_x_used = max(max_x_used, x_g + 4)

        elif op == "AND":
            z_ins = [net_z[n] for n in ins]
            _lay_vertical_collector(world, x_g, z_ins, z_out, max_dust=8, init_powered=clk_steady)
            _ps(world, x_g + 1, 4, z_out, wire(), col)
            _ps(world, x_g + 2, 3, z_out, wire(), col)
            world.set(x_g + 3, 3, z_out, col)
            world.set(x_g + 4, 3, z_out, wall_torch("east", lit=not clk_steady))
            _ps(world, x_g + 4, 2, z_out, wire(), col)
            rail_start_x[out_net] = x_g + 5
            rail_ready_x[out_net] = x_g + 6
            rail_init_power[out_net] = 14
            max_x_used = max(max_x_used, x_g + 5)

        elif op == "ANDN":
            emit_andn_cell(x_g, ins[0], ins[1], z_out, col)
            rail_start_x[out_net] = x_g + 7
            rail_ready_x[out_net] = x_g + 8
            rail_init_power[out_net] = 1
            max_x_used = max(max_x_used, x_g + 7)

        elif op == "MUX":
            sel, a_net, b_net = ins
            _lay_vertical_collector(world, x_g, [net_z[sel], net_z[a_net]], z_out, max_dust=8)
            _ps(world, x_g + 1, 4, z_out, wire(), col)
            _ps(world, x_g + 2, 3, z_out, wire(), col)
            world.set(x_g + 3, 3, z_out, col)
            world.set(x_g + 4, 3, z_out, wall_torch("east", lit=True))
            _ps(world, x_g + 4, 2, z_out, wire(), col)
            for bx in (x_g + 5, x_g + 6, x_g + 7, x_g + 8):
                _ps(world, bx, 2, z_out, wire(), col)
            _ps(world, x_g + 9, 2, z_out, repeater("east"), col)
            emit_andn_cell(x_g + 5, b_net, sel, z_out, col)
            rail_start_x[out_net] = x_g + 12
            rail_ready_x[out_net] = x_g + 13
            rail_init_power[out_net] = 1
            max_x_used = max(max_x_used, x_g + 12)

        elif op in ("XOR", "XNOR"):
            a_net, b_net = ins
            emit_andn_cell(x_g, a_net, b_net, z_out, col)
            _ps(world, x_g + 7, 2, z_out, repeater("east"), col)
            _ps(world, x_g + 8, 2, z_out, wire(), col)
            _ps(world, x_g + 9, 2, z_out, wire(), col)
            _ps(world, x_g + 10, 2, z_out, repeater("east"), col)
            emit_andn_cell(x_g + 6, b_net, a_net, z_out, col)
            if op == "XOR":
                rail_start_x[out_net] = x_g + 13
                rail_ready_x[out_net] = x_g + 14
                rail_init_power[out_net] = 1
                max_x_used = max(max_x_used, x_g + 13)
            else:
                world.set(x_g + 13, 1, z_out, col)
                world.set(x_g + 13, 2, z_out, col)
                world.set(x_g + 14, 1, z_out, col)
                world.set(x_g + 14, 2, z_out, wall_torch("east", lit=True))
                rail_start_x[out_net] = x_g + 15
                rail_ready_x[out_net] = x_g + 16
                rail_init_power[out_net] = 15
                max_x_used = max(max_x_used, x_g + 15)

    def release_inputs(ins: list[int]) -> None:
        for n in set(ins):
            remaining_uses[n] -= 1
            if remaining_uses[n] == 0 and n in net_z:
                zn = net_z[n]
                slot_owner[zn] = None
                slot_free_after_x[zn] = last_tap_x.get(n, rail_ready_x[n])

    # ---- 3. Place all Gates & MacroInsts in topological order ----
    # Group contiguous same-depth Gates into batches so fresh z_out slots are assigned
    # furthest-first (enabling pitch-2 X staggering without crossing earlier drop staircases!)
    node_depth: dict[int, int] = {}
    for idx, node in enumerate(all_nodes):
        if isinstance(node, Gate):
            d = 1 + max((node_depth.get(n, 0) for n in node.inputs), default=0)
            node_depth[node.out] = d
        else:
            d = 1 + max((node_depth.get(n, 0) for n in node.all_input_nets()), default=0)
            for onet in node.all_output_nets():
                node_depth[onet] = d

    macro_stub_nets: set[int] = set()
    i_node = 0
    while i_node < len(all_nodes):
        node = all_nodes[i_node]
        if isinstance(node, MacroInst):
            i_node += 1
            m = node
            # Reuse a contiguous band of free even Z slots if available; otherwise allocate at the bottom
            n_slots = m.macro.dz // 2
            oz = None
            all_slots = [2 * s for s in range(1, next_slot)]
            for start_i in range(len(all_slots) - n_slots + 1):
                cand_zs = all_slots[start_i : start_i + n_slots]
                if all(slot_owner.get(z) is None for z in cand_zs):
                    oz = cand_zs[0]
                    for z in cand_zs:
                        slot_owner[z] = -1
                    break
            band_ready_x = x_logic_min
            if oz is None:
                oz = 2 * next_slot
                for s in range(n_slots):
                    alloc_slot(f"MACRO:{m.label}:{s}", owner=-1)
            else:
                band_ready_x = max(
                    x_logic_min,
                    max(slot_free_after_x.get(z, -100) for z in range(oz, oz + m.macro.dz, 2)) + 2,
                )

            # Route each non-constant input furthest-Z first so taps stagger at pitch-2 in X!
            # Start based on actual input readiness (not global max_x_used) so independent macros run in parallel!
            stub_info: list[tuple[int, int]] = []  # (stub_net, z_port)
            const1_ports: list[int] = []
            tap_end_x = band_ready_x
            sorted_ports = sorted(m.macro.inputs, key=lambda p: -p.dz)
            for p in sorted_ports:
                src = m.inputs[p.name][p.bit]
                zp = oz + p.dz
                if src == CONST0:
                    continue
                if src == CONST1:
                    const1_ports.append(zp)
                    continue
                sn = synth_net_id
                synth_net_id += 1
                macro_stub_nets.add(sn)
                net_z[sn] = zp
                rail_color[sn] = BUS_STONE
                x_try = max(rail_ready_x[src], band_ready_x)
                slot_owner[zp] = None
                while not can_fit_gate(x_try, "AND", [src], zp):
                    x_try += 1
                slot_owner[zp] = sn
                is_clk = p.name.lower() in ("clk", "clock")
                place_and_emit_gate(x_try, "AND", [src], sn, zp, BUS_STONE, clk_steady=is_clk)
                tap_end_x = max(tap_end_x, rail_start_x[sn])
                stub_info.append((sn, zp))

            ox = tap_end_x + 1
            # Ensure macro box doesn't overlap any previously placed bus, drop, or macro box in its Z band
            while True:
                conflict = False
                for x0, x1, bz0, bz1 in sky.macro_boxes:
                    if not (ox + m.macro.dx - 1 + 1 < x0 or ox - 1 > x1 or oz + m.macro.dz - 1 + 1 < bz0 or oz - 1 > bz1):
                        ox = x1 + 2
                        conflict = True
                        break
                if not conflict:
                    for bx, bz in sky.y5_bus:
                        if oz - 1 <= bz <= oz + m.macro.dz and ox - 1 <= bx <= ox + m.macro.dx:
                            ox = bx + 2
                            conflict = True
                            break
                if not conflict:
                    for dxp, dzp in sky.drop_zone:
                        if oz - 1 <= dzp <= oz + m.macro.dz and ox - 1 <= dxp <= ox + m.macro.dx:
                            ox = dxp + 2
                            conflict = True
                            break
                if not conflict:
                    nx = _next_clear_x(ox, -1, m.macro.dx, cut_origin, slice_width)
                    if nx != ox:
                        ox = nx
                        conflict = True
                if not conflict:
                    break

            for sn, zp in stub_info:
                _lay_east_segmented(
                    world, rail_start_x[sn], ox - 2, 2, zp, BUS_STONE,
                    initial_power=rail_init_power[sn],
                    cut_origin=cut_origin, slice_width=slice_width, crossings=cut_crossings,
                )
                _ps(world, ox - 1, 2, zp, repeater("east"), BUS_STONE)
            for zp in const1_ports:
                _ps(world, ox - 1, 2, zp, torch(True), CONST_WOOL)

            m.macro.emit(world, ox, oz)
            sky.mark_macro(ox, ox + m.macro.dx - 1, oz, oz + m.macro.dz - 1)
            max_x_used = max(max_x_used, ox + m.macro.dx)

            # Register output nets on their macro exit Z slots; free unused macro slots after macro
            used_dz: set[int] = set()
            for p in m.macro.outputs:
                onet = m.outputs[p.name][p.bit]
                zp = oz + p.dz
                used_dz.add(p.dz)
                net_z[onet] = zp
                rail_color[onet] = OUTPUT_WOOL if onet in primary_out_nets_final else Block(SOLID_BLOCK_COLORS[(zp // 2) % len(SOLID_BLOCK_COLORS)])
                rail_start_x[onet] = ox + m.macro.dx
                rail_ready_x[onet] = ox + m.macro.dx + 1
                rail_init_power[onet] = 15
                if remaining_uses.get(onet, 0) > 0:
                    slot_owner[zp] = onet
                else:
                    slot_owner[zp] = None
                    slot_free_after_x[zp] = ox + m.macro.dx
            for s in range(n_slots):
                if 2 * s not in used_dz:
                    slot_owner[oz + 2 * s] = None
                    slot_free_after_x[oz + 2 * s] = ox + m.macro.dx

            release_inputs(m.all_input_nets())
            continue

        # Collect contiguous batch of Gates at the same depth
        batch_d = node_depth[node.out]
        batch: list[Gate] = []
        while i_node < len(all_nodes) and isinstance(all_nodes[i_node], Gate) and node_depth[all_nodes[i_node].out] == batch_d:
            batch.append(all_nodes[i_node])
            i_node += 1

        # Pre-allocate reversed pool of fresh slots if this is a fan-out batch (> 1 gate)
        # so gate 0 gets the furthest Z, gate 1 stops 2 blocks earlier, etc. -> pitch-2 X!
        free_now = sum(1 for o in slot_owner.values() if o is None)
        # Only pre-allocate fresh pitch-2 stagger slots when the board isn't already wide
        need_fresh = max(0, len(batch) - free_now) if (len(batch) > 1 and next_slot <= 28) else 0
        for k in range(need_fresh):
            alloc_slot(f"POOL:d{batch_d}_{k}", owner=None)
        reuse_patience = 8 if next_slot <= 24 else 20
        for g in batch:
            uniq_ins = list(dict.fromkeys(g.inputs))
            x_min = max((rail_ready_x[n] for n in uniq_ins), default=x_logic_min)
            in_zs = [net_z[n] for n in uniq_ins]
            z_center = 0.5 * (min(in_zs) + max(in_zs))

            free_zs = [z for z, o in slot_owner.items() if o is None]
            if need_fresh > 1:
                free_zs.sort(key=lambda z: (-z,))
            else:
                free_zs.sort(key=lambda z: (max(max(in_zs), z) - min(min(in_zs), z), abs(z - z_center), z))

            chosen_x = -1
            chosen_z = -1
            x_try = x_min
            tried_new_from_xmin = False
            while True:
                for z in free_zs:
                    if can_fit_gate(x_try, g.op, g.inputs, z):
                        chosen_x, chosen_z = x_try, z
                        break
                if chosen_x >= 0:
                    break
                if x_try >= x_min + reuse_patience or not free_zs:
                    z_new = 2 * next_slot
                    if not tried_new_from_xmin:
                        tried_new_from_xmin = True
                        for xn in range(x_min, x_try + 1):
                            if can_fit_gate(xn, g.op, g.inputs, z_new):
                                alloc_slot(nl.net_names.get(g.out, f"g{g.out}"), owner=None)
                                chosen_x, chosen_z = xn, z_new
                                break
                        if chosen_x >= 0:
                            break
                    elif can_fit_gate(x_try, g.op, g.inputs, z_new):
                        alloc_slot(nl.net_names.get(g.out, f"g{g.out}"), owner=None)
                        chosen_x, chosen_z = x_try, z_new
                        break
                x_try += 1

            net_z[g.out] = chosen_z
            slot_owner[chosen_z] = g.out
            col = OUTPUT_WOOL if g.out in primary_out_nets_final else Block(SOLID_BLOCK_COLORS[(chosen_z // 2) % len(SOLID_BLOCK_COLORS)])
            rail_color[g.out] = col
            place_and_emit_gate(chosen_x, g.op, g.inputs, g.out, chosen_z, col)
            release_inputs(uniq_ins)

    # Trim any trailing unused pool slots at the bottom (never trim reserved DFF return lanes!)
    reserved_ret_zs = set(dff_q_ret_z.values())
    while next_slot > 1:
        z_top = 2 * (next_slot - 1)
        if z_top in reserved_ret_zs:
            break
        if slot_owner.get(z_top) is None and slot_free_after_x.get(z_top, -100) == -100:
            # Check no gate ever used z_top
            if not any(z == z_top for z in net_z.values()):
                next_slot -= 1
                slot_owner.pop(z_top, None)
                continue
        break

    # ---- 4. Allocate DFF stub rails (reuse freed contiguous pairs!) & place DFF bank ----
    dff_stub_d_z: list[int] = []
    dff_stub_clk_z: list[int] = []
    dff_stub_d_net: list[int] = []
    dff_stub_clk_net: list[int] = []
    for d in nl.dffs:
        dn, cn = synth_net_id, synth_net_id + 1
        synth_net_id += 2
        z_lo_req = max(dff_q_ret_z[d.q] + 2, (net_z[d.clk] + 2) if d.clk in net_z else 2)
        zd: int | None = None
        zc: int | None = None
        for s in range(1, next_slot - 1):
            z0 = 2 * s
            z1 = z0 + 2
            if z0 >= z_lo_req and slot_owner.get(z0) is None and slot_owner.get(z1) is None:
                zd, zc = z0, z1
                slot_owner[zd] = dn
                slot_owner[zc] = cn
                break
        if zd is None or zc is None:
            zd = alloc_slot(f"DFF_D:{d.label}", owner=dn)
            zc = alloc_slot(f"DFF_CLK:{d.label}", owner=cn)
        net_z[dn], net_z[cn] = zd, zc
        rail_color[dn] = rail_color[cn] = DFF_WOOL
        dff_stub_d_z.append(zd)
        dff_stub_clk_z.append(zc)
        dff_stub_d_net.append(dn)
        dff_stub_clk_net.append(cn)

    const0_out_z: dict[tuple[str, int], int] = {}
    for pname, i, width, nid in output_target_net:
        if nid == CONST0:
            lbl = f"OUT:{pname}[{i}]" if width > 1 else f"OUT:{pname}"
            const0_out_z[(pname, i)] = alloc_slot(lbl, owner=None)

    cur_x = max(
        max_x_used + 1,
        max((slot_free_after_x.get(z, -100) for z in dff_stub_d_z + dff_stub_clk_z), default=-100) + 2,
    )
    dff_info: list[tuple[str, int, int, int]] = []
    dff_returns: list[tuple[int, int, int]] = []
    if has_dffs:
        # Shared vertical clock spines
        clk_groups: dict[int, list[int]] = defaultdict(list)
        for i, d in enumerate(nl.dffs):
            if d.clk != CONST0:
                clk_groups[d.clk].append(i)
            else:
                rail_start_x[dff_stub_clk_net[i]] = cur_x

        for clk_net, idxs in clk_groups.items():
            x_c = cur_x
            z_clk = net_z[clk_net]
            zc_list = [dff_stub_clk_z[i] for i in idxs]
            while True:
                x_c_clr = _next_clear_x(x_c, -1, 5, cut_origin, slice_width)
                if x_c_clr != x_c:
                    x_c = x_c_clr
                    continue
                if any(abs(x_c - old) < 2 for old in rail_taps[clk_net]):
                    x_c += 1
                    continue
                break
            rail_taps[clk_net].append(x_c)
            _lay_vertical_collector(world, x_c, [z_clk], max(zc_list), max_dust=8, init_powered=True)
            for i in idxs:
                zc = dff_stub_clk_z[i]
                _ps(world, x_c + 1, 4, zc, wire(), DFF_WOOL)
                _ps(world, x_c + 2, 3, zc, wire(), DFF_WOOL)
                world.set(x_c + 3, 3, zc, DFF_WOOL)
                world.set(x_c + 4, 3, zc, wall_torch("east", lit=False))
                _ps(world, x_c + 4, 2, zc, wire(), DFF_WOOL)
                rail_start_x[dff_stub_clk_net[i]] = x_c + 5
                rail_init_power[dff_stub_clk_net[i]] = 14
            cur_x = x_c + 6

        # Pack DFF D stub taps at pitch 2 (largest zd first!; skip copper-bulb TFFs)
        d_order = [i for i in range(len(nl.dffs)) if nl.dffs[i].d != CONST0 and nl.dffs[i].q not in copper_tff_qs]
        d_order.sort(key=lambda i: -dff_stub_d_z[i])
        for i in range(len(nl.dffs)):
            if nl.dffs[i].d == CONST0 or nl.dffs[i].q in copper_tff_qs:
                rail_start_x[dff_stub_d_net[i]] = cur_x
        for i in d_order:
            d = nl.dffs[i]
            zd = dff_stub_d_z[i]
            dn = dff_stub_d_net[i]
            slot_owner[zd] = None
            x_try = cur_x
            while not can_fit_gate(x_try, "AND", [d.d], zd):
                x_try += 1
            slot_owner[zd] = dn
            place_and_emit_gate(x_try, "AND", [d.d], dn, zd, DFF_WOOL)
        cur_x = max(cur_x, max_x_used + 1)

        # Master-Slave locked-repeater DFF cells & y=10 feedback return paths
        n_dffs = len(nl.dffs)
        x_dff = _next_clear_x(cur_x + 1, -1, 10 + 2 * n_dffs, cut_origin, slice_width)
        for i, d in enumerate(nl.dffs):
            zd = dff_stub_d_z[i]
            zc = dff_stub_clk_z[i]
            zm = zd + 1
            zq = net_z[d.q]
            zret = dff_q_ret_z[d.q]

            if d.q in copper_tff_qs:
                # 1.21+ Copper-bulb T-flip-flop: repeater -> copper_bulb -> comparator -> wire to (x_dff+5, 2, zd)
                if d.clk != CONST0:
                    _lay_east_segmented(
                        world, rail_start_x[dff_stub_clk_net[i]], x_dff - 2, 2, zc, DFF_WOOL,
                        initial_power=rail_init_power.get(dff_stub_clk_net[i], 15),
                        cut_origin=cut_origin, slice_width=slice_width, crossings=cut_crossings,
                    )
                    _ps(world, x_dff - 1, 2, zc, repeater("east"), DFF_WOOL)
                world.set(x_dff + 0, 1, zc, DFF_WOOL)
                world.set(x_dff + 0, 2, zc, copper_bulb(False, False))
                _ps(world, x_dff + 1, 2, zc, comparator("east", mode="compare"), DFF_WOOL)
                _ps(world, x_dff + 2, 2, zc, wire(), DFF_WOOL)
                _ps(world, x_dff + 2, 2, zm, wire(), DFF_WOOL)
                _ps(world, x_dff + 2, 2, zd, wire(), DFF_WOOL)
                for bx in (x_dff + 3, x_dff + 4, x_dff + 5):
                    _ps(world, bx, 2, zd, wire(), DFF_WOOL)
                dff_info.append((d.label, x_dff + 5, 2, zd))
            else:
                if d.d != CONST0:
                    _lay_east_segmented(
                        world, rail_start_x[dff_stub_d_net[i]], x_dff - 1, 2, zd, DFF_WOOL,
                        initial_power=rail_init_power.get(dff_stub_d_net[i], 15),
                        cut_origin=cut_origin, slice_width=slice_width, crossings=cut_crossings,
                    )
                else:
                    _ps(world, x_dff - 1, 2, zd, wire(), DFF_WOOL)
                if d.clk != CONST0:
                    _lay_east_segmented(
                        world, rail_start_x[dff_stub_clk_net[i]], x_dff - 1, 2, zc, DFF_WOOL,
                        initial_power=rail_init_power.get(dff_stub_clk_net[i], 15),
                        cut_origin=cut_origin, slice_width=slice_width, crossings=cut_crossings,
                    )
                else:
                    _ps(world, x_dff - 1, 2, zc, wire(), DFF_WOOL)

                _ps(world, x_dff + 0, 2, zd, repeater("east", delay=1), DFF_WOOL)
                _ps(world, x_dff + 1, 2, zd, repeater("east", delay=2), DFF_WOOL)
                _ps(world, x_dff + 2, 2, zd, repeater("east", delay=1), DFF_WOOL)
                _ps(world, x_dff + 3, 2, zd, wire(), DFF_WOOL)
                _ps(world, x_dff + 4, 2, zd, repeater("east", delay=1), DFF_WOOL)
                _ps(world, x_dff + 5, 2, zd, wire(), DFF_WOOL)

                _ps(world, x_dff + 0, 2, zc, repeater("east", delay=1), DFF_WOOL)
                _ps(world, x_dff + 1, 2, zc, wire(), DFF_WOOL)
                _ps(world, x_dff + 2, 2, zc, wire(), DFF_WOOL)
                world.set(x_dff + 3, 1, zc, DFF_WOOL)
                world.set(x_dff + 3, 2, zc, DFF_WOOL)
                world.set(x_dff + 4, 1, zc, DFF_WOOL)
                world.set(x_dff + 4, 2, zc, wall_torch("east", lit=True))

                _ps(world, x_dff + 1, 2, zm, repeater("north", delay=1), DFF_WOOL)
                _ps(world, x_dff + 4, 2, zm, repeater("north", delay=1, powered=True), DFF_WOOL)
                dff_info.append((d.label, x_dff + 5, 2, zd))

            x_turn = x_dff + 10 + 2 * i
            _lay_east_run(world, x_dff + 6, x_turn - 5, 2, zd, RETURN_WOOL, initial_power=14)
            _ps(world, x_turn - 4, 2, zd, repeater("east"), RETURN_WOOL)
            _ps(world, x_turn - 3, 2, zd, wire(), RETURN_WOOL)
            _ps(world, x_turn - 2, 3, zd, wire(), RETURN_WOOL)
            _ps(world, x_turn - 1, 4, zd, wire(), RETURN_WOOL)
            _ps(world, x_turn, 5, zd, wire(), RETURN_WOOL)

            if zd - 1 >= zret + 2:
                _lay_north_run(world, x_turn, 5, zd - 1, zret + 2, RETURN_WOOL, initial_power=11, max_dust=11)
            _ps(world, x_turn, 5, zret + 1, repeater("north"), RETURN_WOOL)

            world.set(x_turn, 4, zret, RETURN_WOOL)
            world.set(x_turn, 5, zret, RETURN_WOOL)
            world.set(x_turn, 6, zret, torch(True))
            world.set(x_turn, 7, zret, RETURN_WOOL)
            world.set(x_turn, 8, zret, torch(False))
            world.set(x_turn, 9, zret, RETURN_WOOL)
            world.set(x_turn, 10, zret, wire())

            if defer_dff_returns:
                dff_returns.append((x_turn, zret, zq))
            else:
                _lay_west_run(world, x_turn - 1, 11 + px, 10, zret, RETURN_WOOL, max_dust=12)
                _ps(world, 10 + px, 10, zret, repeater("west"), RETURN_WOOL)

                for step in range(9):
                    _ps(world, 9 + px - step, 10 - step, zret, wire(), RETURN_WOOL)
                _ps(world, 1 + px, 2, zq + 1, wire(), DFF_WOOL)
                _ps(world, 1 + px, 2, zq, wire(), DFF_WOOL)
                _ps(world, 2 + px, 2, zq, repeater("east"), DFF_WOOL)

        x_lamps = _next_clear_x(x_dff + 10 + 2 * n_dffs + 2, -1, 0, cut_origin, slice_width)
    else:
        x_lamps = _next_clear_x(cur_x + 1, -1, 0, cut_origin, slice_width)

    # ---- 5. Lay horizontal signal rails (non-overlapping nets share Z rails!) ----
    skip_nets = set(dff_stub_d_net) | set(dff_stub_clk_net) | macro_stub_nets
    for nid, z in net_z.items():
        if nid in skip_nets:
            continue
        taps = sorted(set(rail_taps.get(nid, [])))
        is_out = nid in primary_out_nets_final
        if not taps and not is_out:
            continue

        col = rail_color[nid]
        seg_start = rail_start_x[nid]
        init_p = rail_init_power.get(nid, 15)
        for xt in taps:
            _lay_east_segmented(
                world, seg_start, xt - 2, 2, z, col, initial_power=init_p,
                cut_origin=cut_origin, slice_width=slice_width, crossings=cut_crossings,
            )
            _ps(world, xt - 1, 2, z, repeater("east"), col)
            world.set(xt, 1, z, col)
            world.set(xt, 2, z, col)
            world.set(xt, 3, z, torch(True))
            seg_start = xt + 1
            init_p = 15

        if is_out:
            _lay_east_segmented(
                world, seg_start, x_lamps - 2, 2, z, col, initial_power=init_p,
                cut_origin=cut_origin, slice_width=slice_width, crossings=cut_crossings,
            )
            _ps(world, x_lamps - 1, 2, z, repeater("east"), col)

    # ---- 6. Output lamps & vertical pin panels with glowing signs ----
    output_pins: list[Pin] = []
    for pname, i, width, nid in output_target_net:
        z = const0_out_z[(pname, i)] if nid == CONST0 else net_z[nid]
        world.set(x_lamps, 1, z, PANEL_OUT_ACCENT if add_panels else OUTPUT_WOOL)
        world.set(x_lamps, 2, z, REDSTONE_LAMP)
        output_pins.append(Pin(pname, i, width, x_lamps, 2, z))

    max_rail_z = max(list(net_z.values()) + list(const0_out_z.values()) + [2 * (next_slot - 1)], default=2)
    if add_panels:
        _add_panels(world, nl.name, input_pins, output_pins, x_lamps, max_rail_z)

    # ---- 7. Optional baseplate ----
    w, h, l = world.bounds()
    w += 1
    l += 1
    if add_baseplate:
        for x in range(w):
            for z in range(l):
                world.set(x, 0, z, SMOOTH_STONE)

    fold_meta = None
    if slice_width is not None:
        active_cuts: list[int] = []
        k = 1
        while True:
            c = cut_origin + k * slice_width
            if c >= x_lamps - 1:
                break
            active_cuts.append(c)
            k += 1
        fold_meta = {
            "cuts": active_cuts,
            "crossings": cut_crossings,
            "dff_returns": dff_returns,
            "const1_z": const1_z,
            "x_lamps": x_lamps,
            "max_rail_z": max_rail_z,
            "const0_out_zs": set(const0_out_z.values()),
            "input_start_x": 3 + px,
        }

    return CompiledCircuit(
        name=nl.name,
        world=world,
        input_pins=input_pins,
        output_pins=output_pins,
        dff_info=dff_info,
        rail_labels=rail_labels,
        width=w,
        height=h,
        length=l,
        has_dffs=has_dffs,
        num_comparators=sum(1 for b in world.blocks.values() if b.name == "minecraft:comparator"),
        num_repeaters=sum(1 for b in world.blocks.values() if b.name == "minecraft:repeater"),
        num_macros=len(nl.macros),
        fold_meta=fold_meta,
    )
