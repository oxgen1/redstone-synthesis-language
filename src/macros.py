"""Hardened, compact binary Minecraft redstone macro cells (Phase 1 / Step 3).

All macros use strictly vanilla Java Edition solid-state redstone (dust, repeaters,
comparators, torches, wall torches, opaque blocks — no pistons or quasi-connectivity).
Every macro port sits at y = 2 on a solid y = 1 block at an even relative Z offset:
  - Inputs enter on the West edge (from x = ox - 1 into x = ox).
  - Outputs exit on the East edge (x = ox + dx - 1, always driven by a repeater at power 15).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass

from .world import (
    Block,
    GRAY_CONCRETE,
    World,
    comparator,
    repeater,
    torch,
    wall_torch,
    wire,
)

ADDER_WOOL = Block("minecraft:cyan_concrete")
ROM_WOOL = Block("minecraft:purple_concrete")
ROM_ADDR_WOOL = Block("minecraft:blue_concrete")
REG_WOOL = Block("minecraft:orange_concrete")
REG_CTRL_WOOL = Block("minecraft:yellow_concrete")
BUS_STONE = GRAY_CONCRETE


@dataclass(frozen=True)
class MacroPort:
    name: str
    bit: int
    dz: int  # even offset >= 0 from macro origin oz


def _ps(world: World, x: int, y: int, z: int, block: Block, support: Block) -> None:
    world.set(x, y - 1, z, support)
    world.set(x, y, z, block)


def _east_run(
    world: World,
    x0: int,
    x1: int,
    y: int,
    z: int,
    support: Block,
    init_power: int = 15,
    max_dust: int = 12,
    avoid_even_x_rep: bool = False,
) -> None:
    if x0 > x1:
        return
    run = 15 - init_power
    for x in range(x0, x1 + 1):
        if run >= max_dust and (not avoid_even_x_rep or (x % 2 == 1)):
            _ps(world, x, y, z, repeater("east"), support)
            run = 0
        else:
            _ps(world, x, y, z, wire(), support)
            run += 1


def _lay_rail_with_taps(
    world: World,
    x_start: int,
    x_end: int,
    z: int,
    taps: list[int],
    support: Block,
    init_power: int = 15,
) -> None:
    seg = x_start
    ip = init_power
    for xt in sorted(set(taps)):
        _east_run(world, seg, xt - 2, 2, z, support, init_power=ip)
        _ps(world, xt - 1, 2, z, repeater("east"), support)
        world.set(xt, 1, z, support)
        world.set(xt, 2, z, support)
        world.set(xt, 3, z, torch(True))
        seg = xt + 1
        ip = 15
    if seg <= x_end:
        _east_run(world, seg, x_end, 2, z, support, init_power=ip)


def _emit_dual_rail(world: World, ox: int, z_t: int, col: Block) -> None:
    """Split input at (ox-1, 2, z_t) into true rail at z_t (ready ox+2) and inverted rail at z_t+2 (ready ox+6)."""
    z_f = z_t + 2
    _ps(world, ox + 0, 2, z_t, repeater("east"), col)
    _ps(world, ox + 1, 2, z_t, wire(), col)
    _ps(world, ox + 1, 2, z_t + 1, wire(), col)
    _ps(world, ox + 1, 2, z_f, wire(), col)
    _ps(world, ox + 2, 2, z_f, repeater("east"), col)
    world.set(ox + 3, 1, z_f, col)
    world.set(ox + 3, 2, z_f, col)
    world.set(ox + 4, 1, z_f, col)
    world.set(ox + 4, 2, z_f, wall_torch("east", lit=True))
    _ps(world, ox + 5, 2, z_f, wire(), col)


def _emit_drop_y8_to_y2(world: World, x0: int, z: int, col: Block) -> None:
    """Drop dust from (x0, 8, z) down to (x0+6, 2, z) with a repeater at x0+7."""
    for step in range(7):
        _ps(world, x0 + step, 8 - step, z, wire(), col)
    _ps(world, x0 + 7, 2, z, repeater("east"), col)


def _emit_north_bus(
    world: World,
    x: int,
    z_start: int,
    z_end: int,
    max_dust: int = 8,
    init_powered: bool = False,
) -> None:
    """Lay y=5 vertical bus running North (-Z) from z_start down to z_end inclusive."""
    dist = 0
    for z in range(z_start, z_end - 1, -1):
        if dist >= max_dust and (z % 2 == 1) and z > z_end:
            _ps(world, x, 5, z, repeater("north", powered=init_powered), BUS_STONE)
            dist = 0
        else:
            _ps(world, x, 5, z, wire(), BUS_STONE)
            dist += 1


class MacroCell(ABC):
    name: str
    dx: int
    dy: int
    dz: int  # even number of blocks (dz // 2 rail slots)
    inputs: list[MacroPort]
    outputs: list[MacroPort]

    @abstractmethod
    def emit(self, world: World, ox: int, oz: int) -> None:
        ...

    def input_dz(self, port_name: str, bit: int) -> int:
        for p in self.inputs:
            if p.name == port_name and p.bit == bit:
                return p.dz
        raise KeyError(f"{self.name}: unknown input {port_name}[{bit}]")

    def output_dz(self, port_name: str, bit: int) -> int:
        for p in self.outputs:
            if p.name == port_name and p.bit == bit:
                return p.dz
        raise KeyError(f"{self.name}: unknown output {port_name}[{bit}]")


class AdderMacro(MacroCell):
    """Compact stacked 2-layer comparator ripple-carry adder.

    Each bit-slice occupies 6 blocks in Z (a[i], b[i], carry/gen) and uses:
      - HA1 (all slices in parallel at ox..ox+9): P = a^b (stacked 2-layer XOR), G = a&b.
      - HA2 (staggered by 7 in X per bit): S = P^c, Cout = G | (P&c), with 0-tick
        y=4 dust bridges hopping carry over the next slice's P rail.
    """

    def __init__(self, width: int):
        assert width >= 1
        self.width = width
        self.name = f"ADD{width}"
        self.dx = 11 + 7 * (width - 1) + 11
        self.dy = 6
        self.dz = 2 + 6 * width
        self.inputs = [MacroPort("cin", 0, 0)]
        self.outputs = []
        for i in range(width):
            z0 = 2 + 6 * i
            self.inputs.append(MacroPort("a", i, z0))
            self.inputs.append(MacroPort("b", i, z0 + 2))
            self.outputs.append(MacroPort("sum", i, z0))
        self.outputs.append(MacroPort("cout", 0, 2 + 6 * (width - 1) + 4))

    def _emit_ha(self, world: World, x: int, z0: int, col: Block) -> None:
        """Emit 10-block-wide stacked 2-layer comparator half-adder:
        Inputs from x-1 on z0 (A) and z0+2 (B).
        Outputs: P=A^B wire at (x+9, 2, z0); G=A&B wall torch at (x+5, 3, z0+4) -> wire (x+5, 2, z0+4)."""
        # G = A & B at x+1 via y=5 NAND + wall torch inverter at x+5
        _ps(world, x + 0, 2, z0, repeater("east"), col)
        _ps(world, x + 0, 2, z0 + 2, repeater("east"), col)
        world.set(x + 1, 1, z0, col)
        world.set(x + 1, 2, z0, col)
        world.set(x + 1, 3, z0, torch(True))
        world.set(x + 1, 1, z0 + 2, col)
        world.set(x + 1, 2, z0 + 2, col)
        world.set(x + 1, 3, z0 + 2, torch(True))

        for z in range(z0, z0 + 5):
            _ps(world, x + 1, 5, z, wire(), BUS_STONE)
        # Invert on y=5 then drop to (x+6, 2, z0+4) so y=2 stays clear for incoming G rail in HA2
        _ps(world, x + 2, 5, z0 + 4, wire(), BUS_STONE)
        world.set(x + 3, 5, z0 + 4, col)
        world.set(x + 4, 5, z0 + 4, wall_torch("east", lit=False))
        _ps(world, x + 4, 4, z0 + 4, wire(), col)
        _ps(world, x + 5, 3, z0 + 4, wire(), col)
        _ps(world, x + 6, 2, z0 + 4, wire(), col)

        # Stacked 2-layer comparator XOR: P = (A & ~B) [y=2] | (B & ~A) [y=5]
        _ps(world, x + 2, 2, z0, repeater("east"), col)
        _ps(world, x + 2, 2, z0 + 2, repeater("east"), col)
        world.set(x + 3, 1, z0, col)
        world.set(x + 3, 2, z0, col)
        world.set(x + 3, 3, z0, torch(True))
        world.set(x + 3, 1, z0 + 2, col)
        world.set(x + 3, 2, z0 + 2, col)
        world.set(x + 3, 3, z0 + 2, torch(True))

        # y=2: A & ~B
        _ps(world, x + 4, 2, z0, wire(), col)
        _ps(world, x + 4, 2, z0 + 2, wire(), col)
        _ps(world, x + 5, 2, z0 + 2, wire(), col)
        _ps(world, x + 5, 2, z0 + 1, repeater("north"), col)
        _ps(world, x + 5, 2, z0, comparator("east", mode="subtract"), col)
        _ps(world, x + 6, 2, z0, wire(), col)
        _ps(world, x + 7, 2, z0, repeater("east"), col)
        world.set(x + 8, 1, z0, col)
        world.set(x + 8, 2, z0, col)

        # y=5: ~A - ~B = B & ~A
        _ps(world, x + 3, 5, z0, wire(), BUS_STONE)
        _ps(world, x + 4, 5, z0, wire(), BUS_STONE)
        _ps(world, x + 3, 5, z0 + 2, wire(), BUS_STONE)
        _ps(world, x + 4, 5, z0 + 2, wire(), BUS_STONE)
        _ps(world, x + 5, 5, z0 + 2, wire(), BUS_STONE)
        _ps(world, x + 5, 5, z0 + 1, repeater("north"), BUS_STONE)
        _ps(world, x + 5, 5, z0, comparator("east", mode="subtract"), BUS_STONE)
        _ps(world, x + 6, 5, z0, wire(), col)
        _ps(world, x + 7, 4, z0, wire(), col)
        _ps(world, x + 8, 3, z0, wire(), col)

        # Wired-OR merge of y=2 and y=5 at (x+9, 2, z0)
        _ps(world, x + 9, 2, z0, wire(), col)

    def _emit_carry_bridge(self, world: World, x: int, z_from: int, col: Block) -> None:
        """0-tick 1-wide bridge hopping South from (x, 2, z_from) over z_from+2 to (x, 2, z_from+4)."""
        _ps(world, x, 2, z_from, wire(), col)
        _ps(world, x, 3, z_from + 1, wire(), col)
        _ps(world, x, 4, z_from + 2, wire(), col)
        _ps(world, x, 3, z_from + 3, wire(), col)
        _ps(world, x, 2, z_from + 4, wire(), col)

    def emit(self, world: World, ox: int, oz: int) -> None:
        col = ADDER_WOOL
        x_out = ox + self.dx - 1

        # HA1 for all slices in parallel
        for i in range(self.width):
            self._emit_ha(world, ox, oz + 2 + 6 * i, col)

        # Route cin along oz from ox to ox+9, then bridge South to oz+4 (slice 0 B2) at ox+10
        _east_run(world, ox, ox + 8, 2, oz, col, init_power=15)
        _ps(world, ox + 9, 2, oz, repeater("east"), col)
        self._emit_carry_bridge(world, ox + 10, oz, col)

        # HA2 staggered by 7 in X per bit
        for i in range(self.width):
            z0 = oz + 2 + 6 * i
            x_ha2 = ox + 11 + 7 * i
            # Extend P_i from ox+10 to x_ha2-1 (flat wire; carry bridges fly overhead at y=4)
            _east_run(world, ox + 10, x_ha2 - 1, 2, z0, col, init_power=10)
            # Extend G_i from ox+7 to x_ha2+3, then repeater at x_ha2+4 strongly powers solid (x_ha2+5, 2, z0+4)
            # (supporting HA2's H_i drop at y=3) -> wired-OR at (x_ha2+6, 2, z0+4) = G_i | (P_i & C_i)!
            _east_run(world, ox + 7, x_ha2 + 3, 2, z0 + 4, col, init_power=12)
            _ps(world, x_ha2 + 4, 2, z0 + 4, repeater("east"), col)

            self._emit_ha(world, x_ha2, z0, col)

            # Carry bridge to next slice
            if i < self.width - 1:
                _ps(world, x_ha2 + 6, 2, z0 + 4, wire(), col)
                self._emit_carry_bridge(world, x_ha2 + 6, z0 + 4, col)

            # Extend sum[i] to East edge
            _east_run(world, x_ha2 + 10, x_out - 1, 2, z0, col, init_power=10)
            _ps(world, x_out, 2, z0, repeater("east"), col)

        # Extend final cout to East edge
        z_cout = oz + 2 + 6 * (self.width - 1) + 4
        x_last_c = ox + 11 + 7 * (self.width - 1) + 7
        _east_run(world, x_last_c, x_out - 1, 2, z_cout, col, init_power=12)
        _ps(world, x_out, 2, z_cout, repeater("east"), col)


class ROMMacro(MacroCell):
    """Compact 2-wide pitch-2 torch-matrix binary ROM.

    - Dual-rail address lines run East on y=2 (south of bitlines).
    - Pitch-2 wordlines run North on y=5 (x_w = ox + 8 + 2*w), active-low (0 = match).
    - Data torches at y=6 are placed only where bit b of values[w] is 1, driving
      wired-OR bitlines running East on y=8, then dropping to y=2 at the East edge.
    """

    def __init__(self, values: tuple[int, ...], width: int, addr_bits: int):
        self.values = values
        self.depth = len(values)
        self.width = width
        self.addr_bits = addr_bits
        self.name = f"ROM{self.depth}x{width}"
        self.dx = 8 + 2 * self.depth + 8
        self.dy = 9
        self.dz = 2 * width + 4 * addr_bits
        self.inputs = [MacroPort("addr", k, 2 * width + 4 * k) for k in range(addr_bits)]
        self.outputs = [MacroPort("out", b, 2 * b) for b in range(width)]

    def emit(self, world: World, ox: int, oz: int) -> None:
        z_addr_base = oz + 2 * self.width
        x0 = ox + 8  # even if ox is even; ensure bitline repeaters use opposite parity of x0
        x_end_words = x0 + 2 * (self.depth - 1)
        x_drop = x0 + 2 * self.depth

        # 1. Dual-rail address inverters
        taps_by_z: dict[int, list[int]] = defaultdict(list)
        for k in range(self.addr_bits):
            _emit_dual_rail(world, ox, z_addr_base + 4 * k, ROM_ADDR_WOOL)

        # 2. Pitch-2 wordlines (y=5)
        z_addr_max = z_addr_base + 4 * self.addr_bits - 2
        for w, val in enumerate(self.values):
            xw = x0 + 2 * w
            for k in range(self.addr_bits):
                z_tap = z_addr_base + 4 * k if ((w >> k) & 1) else z_addr_base + 4 * k + 2
                taps_by_z[z_tap].append(xw)

            # Address mismatch collector from z_addr_max North to z_addr_base
            _emit_north_bus(world, xw, z_addr_max, z_addr_base, max_dust=8)

            # Data matrix from z_addr_base - 1 North to oz
            dist = 0
            for z in range(z_addr_base - 1, oz - 1, -1):
                if (z - oz) % 2 == 0:
                    b = (z - oz) // 2
                    if (val >> b) & 1:
                        # Strongly power solid block (xw, 5, z) via repeater at z+1 -> torch at y=6
                        _ps(world, xw, 5, z + 1, repeater("north"), BUS_STONE)
                        world.set(xw, 4, z, ROM_WOOL)
                        world.set(xw, 5, z, ROM_WOOL)
                        world.set(xw, 6, z, torch(True))
                        world.set(xw, 7, z, ROM_WOOL)
                        dist = 0
                    else:
                        _ps(world, xw, 5, z, wire(), BUS_STONE)
                        dist += 1
                else:
                    if dist >= 8 and z > oz:
                        _ps(world, xw, 5, z, repeater("north"), BUS_STONE)
                        dist = 0
                    else:
                        _ps(world, xw, 5, z, wire(), BUS_STONE)
                        dist += 1

        # 3. Lay address rails with pitch-2 taps
        for k in range(self.addr_bits):
            zt = z_addr_base + 4 * k
            zf = zt + 2
            _lay_rail_with_taps(world, ox + 2, x_end_words, zt, taps_by_z[zt], ROM_ADDR_WOOL, init_power=14)
            _lay_rail_with_taps(world, ox + 6, x_end_words, zf, taps_by_z[zf], ROM_ADDR_WOOL, init_power=14)

        # 4. Wired-OR bitlines on y=8 running East, then drop y=8 -> y=2
        torch_parity = x0 % 2
        for b in range(self.width):
            zb = oz + 2 * b
            run = 0
            for x in range(x0, x_drop):
                if run >= 10 and (x % 2 != torch_parity):
                    _ps(world, x, 8, zb, repeater("east"), ROM_WOOL)
                    run = 0
                else:
                    _ps(world, x, 8, zb, wire(), ROM_WOOL)
                    run += 1
            _emit_drop_y8_to_y2(world, x_drop, zb, ROM_WOOL)


class RegFileMacro(MacroCell):
    """Compact tileable 1W1R register file using clock-gated master-slave locked-repeater DFFs.

    - Each bit band occupies 6 blocks in Z: wdata[b] (y=2), DFF data (y=2) / rdata[b] (y=8),
      DFF clock (y=2).
    - Each register r occupies 14 blocks in X: write-clock decoder spine (x_r+0),
      branch + DFF cell (x_r+4..x_r+10), read-address decoder spine (x_r+8),
      and read-gate torch driving rdata[b] on y=8 (x_r+12).
    """

    def __init__(self, depth: int, width: int, addr_bits: int):
        self.depth = depth
        self.width = width
        self.addr_bits = addr_bits
        self.name = f"RF{depth}x{width}"
        self.dx = 8 + 14 * depth + 8
        self.dy = 9
        self.dz = 6 * width + 4 + 8 * addr_bits

        z_ctrl = 6 * width
        self.inputs = [MacroPort("wdata", b, 6 * b) for b in range(width)]
        self.inputs.append(MacroPort("clk", 0, z_ctrl))
        self.inputs.append(MacroPort("we", 0, z_ctrl + 2))
        for k in range(addr_bits):
            self.inputs.append(MacroPort("waddr", k, z_ctrl + 4 + 4 * k))
        for k in range(addr_bits):
            self.inputs.append(MacroPort("raddr", k, z_ctrl + 4 + 4 * addr_bits + 4 * k))
        self.outputs = [MacroPort("rdata", b, 6 * b + 2) for b in range(width)]

    def emit(self, world: World, ox: int, oz: int) -> None:
        z_ctrl = oz + 6 * self.width
        z_clk = z_ctrl
        z_we = z_ctrl + 2
        z_wa_base = z_ctrl + 4
        z_ra_base = z_ctrl + 4 + 4 * self.addr_bits
        z_ctrl_max = z_ra_base + 4 * self.addr_bits - 2

        x0 = ox + 8
        x_drop = x0 + 14 * self.depth
        taps_by_z: dict[int, list[int]] = defaultdict(list)

        # 1. Dual-rail waddr and raddr
        for k in range(self.addr_bits):
            _emit_dual_rail(world, ox, z_wa_base + 4 * k, REG_CTRL_WOOL)
            _emit_dual_rail(world, ox, z_ra_base + 4 * k, REG_CTRL_WOOL)

        # 2. Register columns
        for r in range(self.depth):
            xr = x0 + 14 * r

            # Write-clock spine at xr: WMISMATCH = ~(clk & we & (waddr == r))
            taps_by_z[z_clk].append(xr)
            taps_by_z[z_we].append(xr)
            for k in range(self.addr_bits):
                zt = z_wa_base + 4 * k if ((r >> k) & 1) else z_wa_base + 4 * k + 2
                taps_by_z[zt].append(xr)
            _emit_north_bus(world, xr, z_ra_base - 2, oz + 4, max_dust=8, init_powered=True)

            # Read-address spine at xr+8: RMISMATCH = ~(raddr == r)
            for k in range(self.addr_bits):
                zt = z_ra_base + 4 * k if ((r >> k) & 1) else z_ra_base + 4 * k + 2
                taps_by_z[zt].append(xr + 8)
            _emit_north_bus(world, xr + 8, z_ctrl_max, oz + 2, max_dust=8)

            # Per-bit DFF + read gate
            for b in range(self.width):
                zw = oz + 6 * b
                zd = zw + 2
                zc = zw + 4

                # Drop write clock clk_r to (xr+4, 2, zc), initialized OFF for clk=0
                _ps(world, xr + 1, 4, zc, wire(), REG_WOOL)
                _ps(world, xr + 2, 3, zc, wire(), REG_WOOL)
                world.set(xr + 3, 3, zc, REG_WOOL)
                world.set(xr + 4, 3, zc, wall_torch("east", lit=False))
                _ps(world, xr + 4, 2, zc, wire(), REG_WOOL)

                # Branch wdata[b] from (xr+4, 2, zw) South to (xr+4, 2, zd)
                _ps(world, xr + 4, 2, zw + 1, wire(), REG_WOOL)
                _ps(world, xr + 4, 2, zd, wire(), REG_WOOL)

                # Master-slave locked-repeater DFF at xr+5..xr+10
                _ps(world, xr + 5, 2, zd, repeater("east", delay=1), REG_WOOL)
                _ps(world, xr + 6, 2, zd, repeater("east", delay=2), REG_WOOL)
                _ps(world, xr + 7, 2, zd, repeater("east", delay=1), REG_WOOL)
                _ps(world, xr + 8, 2, zd, wire(), REG_WOOL)
                _ps(world, xr + 9, 2, zd, repeater("east", delay=1), REG_WOOL)
                world.set(xr + 10, 1, zd, REG_WOOL)
                world.set(xr + 10, 2, zd, REG_WOOL)
                world.set(xr + 10, 3, zd, torch(True))  # ~Q[r][b]

                _ps(world, xr + 5, 2, zc, repeater("east", delay=1), REG_WOOL)
                _ps(world, xr + 6, 2, zc, wire(), REG_WOOL)
                _ps(world, xr + 7, 2, zc, wire(), REG_WOOL)
                world.set(xr + 8, 1, zc, REG_WOOL)
                world.set(xr + 8, 2, zc, REG_WOOL)
                world.set(xr + 9, 1, zc, REG_WOOL)
                world.set(xr + 9, 2, zc, wall_torch("east", lit=True))  # ~clk_r

                _ps(world, xr + 6, 2, zd + 1, repeater("north", delay=1), REG_WOOL)
                _ps(world, xr + 9, 2, zd + 1, repeater("north", delay=1, powered=True), REG_WOOL)

                # Read gate: merge RMISMATCH[r] (via diode at xr+9) with ~Q[r][b] at (xr+10, 5, zd)
                # -> invert via torch at (xr+12, 6, zd) -> rdata[b] = read_sel[r] & Q[r][b] on y=8!
                _ps(world, xr + 9, 5, zd, repeater("east"), BUS_STONE)
                _ps(world, xr + 10, 5, zd, wire(), BUS_STONE)
                _ps(world, xr + 11, 5, zd, repeater("east"), BUS_STONE)
                world.set(xr + 12, 4, zd, REG_WOOL)
                world.set(xr + 12, 5, zd, REG_WOOL)
                world.set(xr + 12, 6, zd, torch(False))
                world.set(xr + 12, 7, zd, REG_WOOL)

        # 3. Lay wdata[b] rails on y=2 with repeaters at xr+2 (14 apart -> always alive)
        for b in range(self.width):
            zw = oz + 6 * b
            rep_xs = {x0 + 14 * r + 2 for r in range(self.depth)} | {ox}
            x_last = x0 + 14 * (self.depth - 1) + 4
            for x in range(ox, x_last + 1):
                if x in rep_xs:
                    _ps(world, x, 2, zw, repeater("east"), REG_WOOL)
                else:
                    _ps(world, x, 2, zw, wire(), REG_WOOL)

        # 4. Lay clk, we, waddr, raddr rails with taps
        _lay_rail_with_taps(world, ox, x0 + 14 * (self.depth - 1), z_clk, taps_by_z[z_clk], REG_CTRL_WOOL)
        _lay_rail_with_taps(world, ox, x0 + 14 * (self.depth - 1), z_we, taps_by_z[z_we], REG_CTRL_WOOL)
        for k in range(self.addr_bits):
            zt = z_wa_base + 4 * k
            _lay_rail_with_taps(world, ox + 2, x0 + 14 * (self.depth - 1), zt, taps_by_z[zt], REG_CTRL_WOOL, init_power=14)
            _lay_rail_with_taps(world, ox + 6, x0 + 14 * (self.depth - 1), zt + 2, taps_by_z[zt + 2], REG_CTRL_WOOL, init_power=14)
            rt = z_ra_base + 4 * k
            _lay_rail_with_taps(world, ox + 2, x0 + 14 * (self.depth - 1) + 8, rt, taps_by_z[rt], REG_CTRL_WOOL, init_power=14)
            _lay_rail_with_taps(world, ox + 6, x0 + 14 * (self.depth - 1) + 8, rt + 2, taps_by_z[rt + 2], REG_CTRL_WOOL, init_power=14)

        # 5. Lay rdata[b] wired-OR bitlines on y=8, placing repeaters at xr+13 (never on y=6 torches!)
        for b in range(self.width):
            zd = oz + 6 * b + 2
            rep_xs = {x0 + 14 * r + 13 for r in range(self.depth)}
            for x in range(x0 + 12, x_drop):
                if x in rep_xs:
                    _ps(world, x, 8, zd, repeater("east"), REG_WOOL)
                else:
                    _ps(world, x, 8, zd, wire(), REG_WOOL)
            _emit_drop_y8_to_y2(world, x_drop, zd, REG_WOOL)
