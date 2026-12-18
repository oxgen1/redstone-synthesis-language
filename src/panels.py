"""Optional visual panels attached to a CompiledCircuit:
  - Standing 5x7 zero-bleed 7-segment redstone-lamp digit display (--display seg7)
  - Front-side output lamp return panel on the West wall (--front-panel)
  - Safe repeater-loop clock generator with Run/Halt lever (--clock)
"""

from __future__ import annotations

from .floorplan import _emit_torch_tower_up, _lay_south_run
from .layout import (
    CompiledCircuit,
    PANEL_BLOCK,
    PANEL_IN_ACCENT,
    PANEL_OUT_ACCENT,
    Pin,
    _lay_east_run,
    _lay_north_run,
    _lay_west_run,
    _ps,
)
from .world import (
    BLACK_CONCRETE,
    Block,
    REDSTONE_LAMP,
    SMOOTH_STONE,
    SignData,
    World,
    lever,
    repeater,
    wall_sign,
    wall_torch,
    wire,
)

DISP_WIRE_WOOL = Block("minecraft:light_gray_concrete")
RET_WOOL = Block("minecraft:cyan_concrete")
CLK_WOOL = Block("minecraft:lime_terracotta")

# 5-wide (dz=0..4) x 7-tall (y=4..10) zero-bleed 7-segment digit facing East
# (viewed from the East looking West: LEFT = South = dz=4, RIGHT = North = dz=0):
#         dz=4  3  2  1  0
#   y=10:   .   a  a  a  .
#   y= 9:   f   .  .  .  b
#   y= 8:   f   .  .  .  b
#   y= 7:   .   g  g  g  .
#   y= 6:   e   .  .  .  c
#   y= 5:   e   .  .  .  c
#   y= 4:   .   d  d  d  .
# Segments only touch diagonally; within each segment a single repeater at (x_disp-1, y_drv, dz_drv)
# strongly powers the center/bottom lamp, which lights its orthogonal neighbor lamps in vanilla MC.
SEG7_LAMPS: dict[str, list[tuple[int, int]]] = {
    "a": [(10, 1), (10, 2), (10, 3)],
    "b": [(8, 0), (9, 0)],
    "c": [(5, 0), (6, 0)],
    "d": [(4, 1), (4, 2), (4, 3)],
    "e": [(5, 4), (6, 4)],
    "f": [(8, 4), (9, 4)],
    "g": [(7, 1), (7, 2), (7, 3)],
}

SEG7_DRIVER: dict[str, tuple[int, int]] = {
    "a": (10, 2),
    "b": (8, 0),
    "c": (5, 0),
    "d": (4, 2),
    "e": (5, 4),
    "f": (8, 4),
    "g": (7, 2),
}

# Ordered strictly decreasing in z_seg (+4, +4, +2, +2, +2, +0, +0) with stride 6 inside each z_seg
# so NS runs coming from North never cross or cut an earlier drop staircase's diagonal step!
SEG7_SCHEDULE: list[tuple[str, int]] = [
    ("e", 0),   # z+4, y=5
    ("f", 6),   # z+4, y=8
    ("d", 8),   # z+2, y=4
    ("g", 14),  # z+2, y=7
    ("a", 20),  # z+2, y=10
    ("c", 22),  # z+0, y=5
    ("b", 28),  # z+0, y=8
]


def find_seg7_pins(circuit: CompiledCircuit) -> dict[str, Pin] | None:
    """Return mapping 'a'..'g' -> Pin if the circuit exposes 7-segment outputs."""
    by_label = {p.label: p for p in circuit.output_pins}
    if all(ch in by_label for ch in "abcdefg"):
        return {ch: by_label[ch] for ch in "abcdefg"}
    if all(f"seg[{i}]" in by_label for i in range(7)):
        return {ch: by_label[f"seg[{i}]"] for i, ch in enumerate("abcdefg")}
    return None


def attach_seg7_display(circuit: CompiledCircuit, add_baseplate: bool = True) -> dict[str, list[tuple[int, int, int]]]:
    """Attach a standing 5x7 redstone-lamp 7-segment digit on the East side of `circuit`.

    Returns dict mapping segment 'a'..'g' -> list of lamp (x, y, z) coordinates.
    """
    seg_pins = find_seg7_pins(circuit)
    if seg_pins is None:
        raise ValueError(
            "Circuit must have outputs named a, b, c, d, e, f, g (or seg[7]) to use --display seg7"
        )

    world = circuit.world
    x_lamps = max(p.x for p in seg_pins.values())
    pin_zs = {p.z for p in seg_pins.values()}

    # Place display strictly South of all 7 segment pins so NS runs always approach from North
    z_base = max(pin_zs) + 4
    if z_base % 2 == 1:
        z_base += 1

    y_ns = 15  # 6-torch non-inverting tower from y=2 -> y=15 (above entire y=4..10 display)
    x_c0 = x_lamps + 4
    if x_c0 % 2 == 1:
        x_c0 += 1
    x_disp = x_c0 + 44

    for ch, pin in seg_pins.items():
        _ps(world, x_lamps + 1, 2, pin.z, repeater("east"), DISP_WIRE_WOOL)

    for ch, dx_col in SEG7_SCHEDULE:
        pin = seg_pins[ch]
        zp = pin.z
        y_drv, dz_drv = SEG7_DRIVER[ch]
        z_seg = z_base + dz_drv
        xc = x_c0 + dx_col

        # Extend from x_lamps+2 to xc-2 on y=2, repeater at xc-1 into tower at xc
        _lay_east_run(world, x_lamps + 2, xc - 2, 2, zp, DISP_WIRE_WOOL, initial_power=15)
        _ps(world, xc - 1, 2, zp, repeater("east"), DISP_WIRE_WOOL)
        _emit_torch_tower_up(world, xc, zp, 2, y_ns, DISP_WIRE_WOOL)

        # NS run on y=15 at xc from zp to z_seg (refresh often so signal stays high)
        if z_seg >= zp:
            _lay_south_run(world, xc, y_ns, zp, z_seg, DISP_WIRE_WOOL, max_dust=6)
        else:
            _lay_north_run(world, xc, y_ns, zp, z_seg, DISP_WIRE_WOOL, max_dust=6)

        # Refresh before starting East drop staircase from y_ns down to y_drv
        _ps(world, xc + 1, y_ns, z_seg, repeater("east"), DISP_WIRE_WOOL)
        steps = y_ns - y_drv
        for s in range(steps + 1):
            _ps(world, xc + 2 + s, y_ns - s, z_seg, wire(), DISP_WIRE_WOOL)
        x_land = xc + 2 + steps
        _ps(world, x_land + 1, y_drv, z_seg, repeater("east"), DISP_WIRE_WOOL)
        _lay_east_run(world, x_land + 2, x_disp - 2, y_drv, z_seg, DISP_WIRE_WOOL, initial_power=15)
        _ps(world, x_disp - 1, y_drv, z_seg, repeater("east"), DISP_WIRE_WOOL)

    # Build framed black_concrete 7-segment panel facing East at x_disp
    for y in range(1, 12):
        for z in range(z_base - 1, z_base + 6):
            world.set(x_disp, y, z, BLACK_CONCRETE if y >= 3 else PANEL_BLOCK)

    lamp_coords: dict[str, list[tuple[int, int, int]]] = {}
    for ch, cells in SEG7_LAMPS.items():
        coords: list[tuple[int, int, int]] = []
        for y, dz in cells:
            world.set(x_disp, y, z_base + dz, REDSTONE_LAMP)
            coords.append((x_disp, y, z_base + dz))
        lamp_coords[ch] = coords

    # Title sign above the 7-seg display
    world.set(x_disp, 12, z_base + 2, PANEL_BLOCK)
    world.set(x_disp + 1, 12, z_base + 2, wall_sign("east"))
    world.signs[(x_disp + 1, 12, z_base + 2)] = SignData(
        lines=("=== 7-SEG ===", circuit.name[:15], "HEX 0-F", ""),
        color="yellow",
        glowing=True,
        waxed=True,
    )

    _refresh_bounds_and_baseplate(circuit, add_baseplate)
    return lamp_coords


def _pick_display_bus(circuit: CompiledCircuit, max_bits: int) -> list[Pin]:
    """Select the primary multi-bit output bus (or first `max_bits` output pins)."""
    for pref in ("acc", "count", "out", "sum", "q", "y", "rdata", "addr", "p"):
        group = sorted([p for p in circuit.output_pins if p.name == pref], key=lambda p: p.bit)
        if group:
            return group[:max_bits]
    return list(circuit.output_pins[:max_bits])


def _attach_custom_east_display(
    circuit: CompiledCircuit,
    title: str,
    subtitle: str,
    items: list[tuple[str, Pin, int, int, list[tuple[int, int]]]],
    # each item: (key, pin, y_drv, dz_drv, lamp_cells=[(y, dz), ...])
    # MUST be sorted strictly non-increasing by dz_drv, and ascending by y_drv within equal dz_drv!
    dz_width: int,
    y_frame_lo: int,
    y_frame_hi: int,
    add_baseplate: bool = True,
) -> dict[str, list[tuple[int, int, int]]]:
    """Shared zero-bleed East-facing standing lamp display router."""
    world = circuit.world
    x_lamps = max(p.x for p in circuit.output_pins)
    pin_zs = {it[1].z for it in items}

    z_base = max(pin_zs) + 4
    if z_base % 2 == 1:
        z_base += 1

    max_y_drv = max(it[2] for it in items)
    # Pick non-inverting tower height y_ns (2 -> 11, 15, 19, 23) strictly above max_y_drv + 2
    y_ns = 11
    while y_ns < max_y_drv + 3:
        y_ns += 4

    x_c0 = x_lamps + 4
    if x_c0 % 2 == 1:
        x_c0 += 1

    # Compute pitch-2 X columns (stride 6 inside equal dz_drv so drops never get cut by next wire)
    col_xs: list[int] = []
    cur_xc = x_c0
    prev_dz: int | None = None
    for _, _, _, dz_drv, _ in items:
        if prev_dz is not None:
            cur_xc += 6 if dz_drv == prev_dz else 2
        col_xs.append(cur_xc)
        prev_dz = dz_drv

    max_drop = max(y_ns - it[2] for it in items)
    x_disp = max(col_xs[i] + 2 + (y_ns - items[i][2]) + 3 for i in range(len(items)))
    x_disp = max(x_disp, col_xs[-1] + 2 + max_drop // 2 + 4)

    for _, pin, _, _, _ in items:
        _ps(world, x_lamps + 1, 2, pin.z, repeater("east"), DISP_WIRE_WOOL)

    for xc, (key, pin, y_drv, dz_drv, _) in zip(col_xs, items):
        zp = pin.z
        z_seg = z_base + dz_drv
        _lay_east_run(world, x_lamps + 2, xc - 2, 2, zp, DISP_WIRE_WOOL, initial_power=15)
        _ps(world, xc - 1, 2, zp, repeater("east"), DISP_WIRE_WOOL)
        _emit_torch_tower_up(world, xc, zp, 2, y_ns, DISP_WIRE_WOOL)
        if z_seg >= zp:
            _lay_south_run(world, xc, y_ns, zp, z_seg, DISP_WIRE_WOOL, max_dust=6)
        else:
            _lay_north_run(world, xc, y_ns, zp, z_seg, DISP_WIRE_WOOL, max_dust=6)
        _ps(world, xc + 1, y_ns, z_seg, repeater("east"), DISP_WIRE_WOOL)
        steps = y_ns - y_drv
        # Refresh partway down if drop is > 12 blocks
        for s in range(steps + 1):
            _ps(world, xc + 2 + s, y_ns - s, z_seg, wire(), DISP_WIRE_WOOL)
        x_land = xc + 2 + steps
        _ps(world, x_land + 1, y_drv, z_seg, repeater("east"), DISP_WIRE_WOOL)
        _lay_east_run(world, x_land + 2, x_disp - 2, y_drv, z_seg, DISP_WIRE_WOOL, initial_power=15)
        _ps(world, x_disp - 1, y_drv, z_seg, repeater("east"), DISP_WIRE_WOOL)

    for y in range(1, y_frame_hi + 2):
        for z in range(z_base - 1, z_base + dz_width + 1):
            world.set(x_disp, y, z, BLACK_CONCRETE if y >= y_frame_lo else PANEL_BLOCK)

    lamp_coords: dict[str, list[tuple[int, int, int]]] = {}
    for key, _, _, _, cells in items:
        coords: list[tuple[int, int, int]] = []
        for y, dz in cells:
            world.set(x_disp, y, z_base + dz, REDSTONE_LAMP)
            coords.append((x_disp, y, z_base + dz))
        lamp_coords[key] = coords

    z_mid = z_base + dz_width // 2
    y_hdr = y_frame_hi + 2
    world.set(x_disp, y_hdr, z_mid, PANEL_BLOCK)
    world.set(x_disp + 1, y_hdr, z_mid, wall_sign("east"))
    world.signs[(x_disp + 1, y_hdr, z_mid)] = SignData(
        lines=(title[:15], circuit.name[:15], subtitle[:15], ""),
        color="yellow",
        glowing=True,
        waxed=True,
    )

    _refresh_bounds_and_baseplate(circuit, add_baseplate)
    return lamp_coords


def attach_2x2_display(circuit: CompiledCircuit, add_baseplate: bool = True) -> dict[str, list[tuple[int, int, int]]]:
    """Attach a zero-bleed 2x2 redstone-lamp pixel grid facing East (left=dz=2, right=dz=0)."""
    pins = _pick_display_bus(circuit, 4)
    if len(pins) < 4:
        raise ValueError(f"Circuit needs at least 4 output bits for --display 2x2 (got {len(pins)})")
    # Bit 0=top-left (y=6,dz=2), 1=top-right (y=6,dz=0), 2=bot-left (y=4,dz=2), 3=bot-right (y=4,dz=0)
    # Schedule sorted descending by dz_drv, ascending by y_drv:
    items = [
        ("p2", pins[2], 4, 2, [(4, 2)]),
        ("p0", pins[0], 6, 2, [(6, 2)]),
        ("p3", pins[3], 4, 0, [(4, 0)]),
        ("p1", pins[1], 6, 0, [(6, 0)]),
    ]
    return _attach_custom_east_display(
        circuit, "=== 2x2 ===", "4-PIXEL GRID", items,
        dz_width=3, y_frame_lo=3, y_frame_hi=6, add_baseplate=add_baseplate,
    )


def attach_bargraph_display(circuit: CompiledCircuit, add_baseplate: bool = True) -> dict[str, list[tuple[int, int, int]]]:
    """Attach a chunky vertical 3-lamp-wide bargraph display facing East (up to 5 levels)."""
    pins = _pick_display_bus(circuit, 5)
    if not pins:
        raise ValueError("Circuit has no outputs for --display bargraph")
    items = []
    for i, pin in enumerate(pins):
        y = 4 + 2 * i
        items.append((f"b{i}", pin, y, 2, [(y, 1), (y, 2), (y, 3)]))
    return _attach_custom_east_display(
        circuit, "=== LEVEL ===", f"{len(pins)}-BIT BAR", items,
        dz_width=5, y_frame_lo=3, y_frame_hi=4 + 2 * (len(pins) - 1), add_baseplate=add_baseplate,
    )


def attach_front_panel(circuit: CompiledCircuit, add_baseplate: bool = True) -> dict[str, tuple[int, int, int]]:
    """Mirror every output lamp back over the top onto the West input wall (above the levers).

    Returns dict mapping pin.label -> mirrored lamp (x, y, z) on the West panel.
    """
    world = circuit.world
    if not circuit.output_pins:
        return {}

    # Pick non-inverting tower height strictly above existing circuitry (y_ret = 4*k + 3 >= 7)
    y_ret = 7
    while y_ret <= circuit.height:
        y_ret += 4
    x_lamps = max(p.x for p in circuit.output_pins)
    mirrored: dict[str, tuple[int, int, int]] = {}

    for p in circuit.output_pins:
        z = p.z
        # Raise from strongly-powered East lamp (x_lamps, 2, z) -> repeater at x_lamps+1 -> tower at x_lamps+2
        _ps(world, x_lamps + 1, 2, z, repeater("east"), RET_WOOL)
        _emit_torch_tower_up(world, x_lamps + 2, z, 2, y_ret, RET_WOOL)
        # Run straight West at y_ret along z back to x=3
        _lay_west_run(world, x_lamps + 1, 4, y_ret, z, RET_WOOL, max_dust=12)
        _ps(world, 3, y_ret, z, repeater("west"), RET_WOOL)
        # Flush lamp on West wall at x=2, sign above at x=1
        world.set(2, y_ret, z, REDSTONE_LAMP)
        world.set(2, y_ret + 1, z, PANEL_BLOCK)
        world.set(1, y_ret + 1, z, wall_sign("west"))
        world.signs[(1, y_ret + 1, z)] = SignData(
            lines=("", p.label[:15], "[OUT]", "v"),
            color="yellow",
            glowing=True,
            waxed=True,
        )
        mirrored[p.label] = (2, y_ret, z)

    # Extend West wall upward cleanly to y_ret + 1
    all_zs = [p.z for p in circuit.input_pins] + [p.z for p in circuit.output_pins]
    z_lo, z_hi = max(1, min(all_zs) - 1), max(all_zs) + 1
    mirror_zs = {p.z for p in circuit.output_pins}
    for z in range(z_lo, z_hi + 1):
        for y in range(1, y_ret + 2):
            if (2, y, z) in world.blocks:
                continue
            world.set(2, y, z, PANEL_OUT_ACCENT if (y == y_ret - 1 and z in mirror_zs) else PANEL_BLOCK)

    _refresh_bounds_and_baseplate(circuit, add_baseplate)
    return mirrored


def attach_clock_generator(
    circuit: CompiledCircuit,
    half_period_rt: int,
    clk_name: str = "clk",
    add_baseplate: bool = True,
) -> tuple[int, int, int] | None:
    """Attach a gated inverter-repeater clock generator wired into `clk` on the West side.

    Places a Run/Halt lever + labeled oscillating loop just South of the circuit,
    feeding the `clk` input via wired-OR with the existing manual `clk` (Step) lever.
    `half_period_rt` is the number of redstone ticks per half-cycle (clamped >= 4).
    Returns the `(x, y, z)` coordinates of the Run/Halt lever, or `None` if `clk_name` is absent.
    """
    clk_match = next(((idx, p) for idx, p in enumerate(circuit.input_pins) if p.name == clk_name), None)
    if clk_match is None:
        return None
    clk_idx, clk_pin = clk_match

    half = max(4, half_period_rt)
    rem = half - 1  # loop wall_torch adds 1 rt per half-cycle -> period T = 2 * half rt

    world = circuit.world
    z0 = circuit.length + 1
    if z0 % 2 == 1:
        z0 += 1

    z_out = z0
    z_top = z0 + 2
    z_bot = z0 + 4
    x_inv = 6

    # Run/Halt lever + steady-state-OFF enable gate (when Run=False, lock_torch holds B_inv ON -> ring halted at 0)
    run_lever_pos = (2, 2, z_top)
    world.set(3, 1, z_top, PANEL_IN_ACCENT)
    world.set(3, 2, z_top, PANEL_IN_ACCENT)
    world.set(*run_lever_pos, lever(False, facing="west", face="wall"))
    world.set(4, 2, z_top, wall_torch("east", lit=True))
    _ps(world, 5, 2, z_top, repeater("east", delay=1, powered=True), CLK_WOOL)
    world.set(x_inv, 1, z_top, CLK_WOOL)
    world.set(x_inv, 2, z_top, CLK_WOOL)
    world.set(x_inv + 1, 2, z_top, wall_torch("east", lit=False))

    world.set(3, 3, z_top, PANEL_BLOCK)
    world.set(2, 3, z_top, wall_sign("west"))
    world.signs[(2, 3, z_top)] = SignData(
        lines=("=== CLOCK ===", f"T = {2 * half} rt", f"{10.0 / (2 * half):.2f} Hz", "ON = RUN"),
        color="lime",
        glowing=True,
        waxed=True,
    )

    # Repeater delay ring returning from (x_inv + 1, 2, z_top) back into B_inv via (x_inv, 2, z_top + 1)
    n_side = max(1, (rem - 1) // 8)
    x_end = x_inv + 2 + n_side

    slots: list[tuple[int, int, int, str]] = [
        *((x_inv + 2 + i, 2, z_top, "east") for i in range(n_side)),
        *((x_end - 1 - i, 2, z_bot, "west") for i in range(n_side + 1)),
        (x_inv, 2, z_top + 1, "north"),
    ]

    if rem == 3:
        # 4 total repeater slots exist on the minimum loop; drop 1 bottom repeater to dust for 3 + 1 = 4 rt
        _ps(world, x_inv + 1, 2, z_bot, wire(), CLK_WOOL)
        for x, y, z, flow_dir in slots:
            if (x, y, z) != (x_inv + 1, 2, z_bot):
                _ps(world, x, y, z, repeater(flow_dir, delay=1), CLK_WOOL)
    else:
        delays = [1] * len(slots)
        left = rem - len(slots)
        for idx in range(len(slots)):
            add = min(3, left)
            delays[idx] += add
            left -= add
        for (x, y, z, flow_dir), d in zip(slots, delays):
            _ps(world, x, y, z, repeater(flow_dir, delay=d), CLK_WOOL)

    for z in (z_top, z_top + 1, z_bot):
        _ps(world, x_end, 2, z, wire(), CLK_WOOL)
    _ps(world, x_inv, 2, z_bot, wire(), CLK_WOOL)

    # Tap off loop inverter torch and step up to (0, 4, z_out)
    _ps(world, x_inv + 1, 2, z_top - 1, repeater("north", delay=1), CLK_WOOL)
    _ps(world, x_inv + 1, 2, z_out, wire(), CLK_WOOL)
    _ps(world, x_inv, 2, z_out, wire(), CLK_WOOL)
    _ps(world, 5, 3, z_out, wire(), CLK_WOOL)
    _ps(world, 4, 3, z_out, wire(), CLK_WOOL)
    _ps(world, 3, 4, z_out, wire(), CLK_WOOL)
    _ps(world, 2, 4, z_out, repeater("west"), CLK_WOOL)
    _ps(world, 1, 4, z_out, wire(), CLK_WOOL)
    _ps(world, 0, 4, z_out, wire(), CLK_WOOL)

    # North bus along x=0, y=4 to clk_pin.z
    z_clk = clk_pin.z
    _lay_north_run(world, 0, 4, z_out - 1, z_clk + 1, CLK_WOOL, initial_power=14, max_dust=10)
    _ps(world, 0, 4, z_clk, wire(), CLK_WOOL)

    # Splice wired-OR onto clk pin (manual lever stays functional for single-stepping)
    has_panel = (2, 2, z_clk) in world.blocks and world.blocks[(2, 2, z_clk)].is_opaque
    if has_panel:
        world.blocks.pop((2, 4, z_clk), None)
        if (1, 3, z_clk) in world.signs:
            sd = world.signs.pop((1, 3, z_clk))
            world.blocks.pop((1, 3, z_clk), None)
            if (2, 5, z_clk) not in world.blocks:
                world.set(2, 5, z_clk, PANEL_BLOCK)
            world.set(1, 5, z_clk, wall_sign("west"))
            world.signs[(1, 5, z_clk)] = sd
        _ps(world, 1, 4, z_clk, wire(), CLK_WOOL)
        world.set(2, 3, z_clk, wire())
    else:
        world.set(1, 2, z_clk, PANEL_IN_ACCENT)
        world.set(0, 2, z_clk, lever(False, facing="west", face="wall"))
        circuit.input_pins[clk_idx] = Pin(clk_pin.name, clk_pin.bit, clk_pin.width, 0, 2, z_clk)
        _ps(world, 2, 2, z_clk, repeater("east"), CLK_WOOL)
        world.blocks.pop((1, 4, z_clk), None)
        world.set(1, 3, z_clk, wire())

    _refresh_bounds_and_baseplate(circuit, add_baseplate)
    return run_lever_pos


def _refresh_bounds_and_baseplate(circuit: CompiledCircuit, add_baseplate: bool) -> None:
    w, h, l = circuit.world.bounds()
    w += 1
    l += 1
    if add_baseplate:
        for x in range(w):
            for z in range(l):
                if (x, 0, z) not in circuit.world.blocks:
                    circuit.world.set(x, 0, z, SMOOTH_STONE)
    circuit.width, circuit.height, circuit.length = w, h, l
    circuit.num_repeaters = sum(1 for b in circuit.world.blocks.values() if b.name == "minecraft:repeater")
    circuit.num_comparators = sum(1 for b in circuit.world.blocks.values() if b.name == "minecraft:comparator")
