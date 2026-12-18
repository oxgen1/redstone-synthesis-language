"""Serpentine (boustrophedon) vertical folding for compact, cube-like 3D circuits.

Takes an optimized netlist and compiles it into a multi-story stack of alternating
East (+X) and West (-X) floors connected by:
  - 1x1 non-inverting upward torch towers at the East (even -> odd) and West (odd -> even) turns
  - 2x1 non-inverting downward wall-torch towers on the East shaft (bringing ground-level
    output lamps down to y = 2 so --display seg7/2x2/bargraph and --front-panel work unchanged)
  - 2x1 non-inverting downward wall-torch towers on the West shaft (bringing DFF feedback
    from the top floor straight down to Floor 0's REG rails, so lower floors stay compact!)

All floors are pitch-2 separated in Z and stacked at heights H in {8, 12} (always multiples
of 4), ensuring zero crosstalk, 3-4 air blocks of vertical clearance between adjacent floors,
and exact non-inverting parity for every upward and downward vertical tower.
"""

from __future__ import annotations

import math

from .elaborate import MacroInst, Netlist
from .floorplan import VIA_BLOCK, _emit_torch_tower_up
from .layout import (
    CONST_WOOL,
    CompiledCircuit,
    DFF_WOOL,
    INPUT_WOOL,
    Node,
    OUTPUT_WOOL,
    PANEL_IN_ACCENT,
    PANEL_OUT_ACCENT,
    Pin,
    RETURN_WOOL,
    _add_panels,
    _lay_east_run,
    _lay_west_run,
    _ps,
    layout_netlist,
)
from .world import (
    Block,
    REDSTONE_LAMP,
    SMOOTH_STONE,
    World,
    lever,
    repeater,
    torch,
    wall_torch,
    wire,
)

DOWN_VIA_BLOCK = Block("minecraft:light_gray_concrete")
DEFAULT_MAX_HEIGHT = 240  # Comfortably fits inside vanilla 384-block worlds (above y=64 superflat)


def _mirror_block_x(b: Block) -> Block:
    """Mirror a block's East/West facing property across an X plane."""
    f = b.prop("facing")
    if f == "east":
        return b.with_props(facing="west")
    if f == "west":
        return b.with_props(facing="east")
    return b


def _emit_torch_tower_down(
    world: World,
    x_solid: int,
    x_side: int,
    z: int,
    y_top: int,
    y_bot: int,
    col: Block = DOWN_VIA_BLOCK,
) -> None:
    """Emit a 2x1 non-inverting downward wall-torch tower from strongly-powered solid
    (x_solid, y_top, z) down to weakly-powered solid (x_solid, y_bot, z).

    Requires (y_top - y_bot) >= 4, (y_top - y_bot) % 4 == 0, and |x_side - x_solid| == 1.
    """
    diff = y_top - y_bot
    assert diff >= 4 and diff % 4 == 0, f"Invalid downward tower span {y_top} -> {y_bot}"
    assert abs(x_side - x_solid) == 1
    dir_to_side = "east" if x_side > x_solid else "west"
    dir_to_solid = "west" if x_side > x_solid else "east"
    world.set(x_solid, y_top, z, col)
    n_stages = diff // 2  # always even -> non-inverting
    for i in range(n_stages):
        y = y_top - 2 * i
        lit = (i % 2 == 0)  # input=0 steady state
        if i % 2 == 0:
            world.set(x_side, y, z, wall_torch(dir_to_side, lit=lit))
            world.set(x_side, y - 2, z, col)
            world.set(x_side, y - 1, z, wire())
        else:
            world.set(x_solid, y, z, wall_torch(dir_to_solid, lit=lit))
            world.set(x_solid, y - 2, z, col)
            world.set(x_solid, y - 1, z, wire())


def _aspect_score(x: int, y: int, z: int) -> tuple[float, int]:
    """Lower is closer to a cube (primary: max/min ratio, secondary: volume)."""
    lo = max(1, min(x, y, z))
    hi = max(x, y, z)
    return (hi / lo, x * y * z)


def _bridge_cut_in_flat(flat: CompiledCircuit, cut_x: int) -> None:
    """Losslessly reconnect rails across a cut band [cut_x-1, cut_x+2] if dropping that cut."""
    meta = flat.fold_meta
    assert meta is not None
    cross = meta["crossings"].get(cut_x, {})
    for z, col in cross.items():
        # (cut_x - 1, 2, z) already holds repeater("east")
        _ps(flat.world, cut_x, 2, z, wire(), col)
        _ps(flat.world, cut_x + 1, 2, z, repeater("east"), col)


def _assemble_folded(
    flat: CompiledCircuit,
    add_baseplate: bool,
    add_panels: bool,
) -> CompiledCircuit:
    """Fold a cleanly sliced flat CompiledCircuit (with deferred DFF returns) into an odd-floor stack."""
    meta = flat.fold_meta
    assert meta is not None
    cuts: list[int] = list(meta["cuts"])
    crossings: dict[int, dict[int, Block]] = meta["crossings"]
    dff_returns: list[tuple[int, int, int]] = meta["dff_returns"]
    const1_z: int | None = meta["const1_z"]
    x_lamps_flat: int = meta["x_lamps"]
    max_rail_z: int = meta["max_rail_z"]
    const0_out_zs: set[int] = meta["const0_out_zs"]
    in_start_x: int = meta["input_start_x"]

    # Ensure odd number of floors (even number of cuts) so outputs exit East on the top floor
    if len(cuts) % 2 == 1:
        dropped = cuts.pop()
        _bridge_cut_in_flat(flat, dropped)

    n_floors = len(cuts) + 1
    assert n_floors >= 3 and n_floors % 2 == 1

    # Flat X interval [x_lo[f], x_hi[f]] copied for each floor f
    x_lo: list[int] = [in_start_x] + [c + 2 for c in cuts]
    x_hi: list[int] = [c - 1 for c in cuts] + [x_lamps_flat - 1]
    w_span = max(x_hi[f] - x_lo[f] + 1 for f in range(n_floors))

    # Measure per-floor max Y in flat world to pick tightest multiple-of-4 pitch (8 or 12)
    floor_max_y = [5] * n_floors
    for (x, y, _z) in flat.world.blocks:
        if x < x_lo[0] or x > x_hi[-1]:
            continue
        for f in range(n_floors):
            if x_lo[f] <= x <= x_hi[f]:
                if y > floor_max_y[f]:
                    floor_max_y[f] = y
                break

    floor_y: list[int] = [0]
    for f in range(n_floors - 1):
        # Need at least 3 air blocks between max_y and next floor's y=1 support, and pitch % 4 == 0
        h_f = 8 if floor_max_y[f] <= 5 else 12
        while h_f + 1 <= floor_max_y[f] + 2 or h_f % 4 != 0:
            h_f += 4
        floor_y.append(floor_y[-1] + h_f)
    y_top = floor_y[-1]
    assert y_top % 4 == 0

    # Global folded X coordinates:
    #   1: West input levers (facing west, mounted on x=2)
    #   2: West panel wall (y=1..4)
    #   3: air gap (repeater on input rails at y=2)
    #   4..5: West DFF return downward wall-torch shaft (for z = zret only)
    #   6..8: West DFF jog zret -> zq at y=2
    #   9: West UP torch towers (odd -> even turns, y >= floor_y[1] + 2)
    #   10..11: West turn transition (repeater/step-down)
    #   12 .. 12+w_span-1: Folded floor body
    #   X_BODY_R+1 .. X_BODY_R+2: East turn transition
    #   X_TURN_E = X_BODY_R+3: East UP torch towers (even -> odd turns)
    #   X_TURN_E+2 .. X_TURN_E+3: East output downward wall-torch shaft
    #   X_TURN_E+4: output buffer repeater at y=2 (strongly powers lamp, separates shaft from panel)
    #   X_LAMPS = X_TURN_E+5: Ground-level output lamps & East panel wall
    x_turn_w = 9
    x_body_l = 12
    x_body_r = x_body_l + w_span - 1
    x_turn_e = x_body_r + 3
    x_lamps = x_turn_e + 5

    world = World()

    def map_x(f: int, xf: int) -> int:
        if f % 2 == 0:
            return x_body_l + (xf - x_lo[f])
        return x_body_r - (xf - x_lo[f])

    # 1. Copy blocks (and any signs) onto each stacked floor
    for (xf, yf, zf), blk in flat.world.blocks.items():
        if yf == 0:
            continue
        if xf < x_lo[0] or xf > x_hi[-1]:
            continue
        for f in range(n_floors):
            if x_lo[f] <= xf <= x_hi[f]:
                nx = map_x(f, xf)
                nb = blk if (f % 2 == 0) else _mirror_block_x(blk)
                world.set(nx, floor_y[f] + yf, zf, nb)
                break

    for (xf, yf, zf), sdata in flat.world.signs.items():
        for f in range(n_floors):
            if x_lo[f] <= xf <= x_hi[f]:
                world.signs[(map_x(f, xf), floor_y[f] + yf, zf)] = sdata
                break

    # 2. Connect consecutive floors with 1x1 non-inverting UP torch towers
    for f, cut_x in enumerate(cuts):
        yf = floor_y[f]
        yn = floor_y[f + 1]
        hf = yn - yf
        cross = crossings.get(cut_x, {})
        x_end_mapped = map_x(f, x_hi[f])
        if f % 2 == 0:
            # Even -> Odd on East shaft (x_turn_e)
            for z, col in cross.items():
                if x_end_mapped < x_turn_e - 1:
                    _lay_east_run(world, x_end_mapped + 1, x_turn_e - 2, yf + 2, z, col, initial_power=15)
                    _ps(world, x_turn_e - 1, yf + 2, z, repeater("east"), col)
                _emit_torch_tower_up(world, x_turn_e, z, yf + 2, yf + hf + 3, VIA_BLOCK)
                _ps(world, x_turn_e - 1, yn + 2, z, wire(), col)
                _ps(world, x_turn_e - 2, yn + 2, z, repeater("west"), col)
        else:
            # Odd -> Even on West shaft (x_turn_w)
            for z, col in cross.items():
                if x_end_mapped > x_turn_w + 1:
                    _lay_west_run(world, x_end_mapped - 1, x_turn_w + 2, yf + 2, z, col)
                    _ps(world, x_turn_w + 1, yf + 2, z, repeater("west"), col)
                _emit_torch_tower_up(world, x_turn_w, z, yf + 2, yf + hf + 3, VIA_BLOCK)
                _ps(world, x_turn_w + 1, yn + 2, z, wire(), col)
                _ps(world, x_turn_w + 2, yn + 2, z, repeater("east"), col)

    # 3. West ground-level inputs & CONST1 (Floor 0)
    input_pins: list[Pin] = []
    for p in flat.input_pins:
        z = p.z
        if add_panels:
            world.set(2, 2, z, PANEL_IN_ACCENT)
            world.set(1, 2, z, lever(False, facing="west", face="wall"))
        else:
            _ps(world, 1, 2, z, lever(False), INPUT_WOOL)
            _ps(world, 2, 2, z, wire(), INPUT_WOOL)
        _ps(world, 3, 2, z, repeater("east"), INPUT_WOOL)
        _lay_east_run(world, 4, x_body_l - 2, 2, z, INPUT_WOOL, initial_power=15)
        _ps(world, x_body_l - 1, 2, z, repeater("east"), INPUT_WOOL)
        input_pins.append(Pin(p.name, p.bit, p.width, 1, 2, z))

    if const1_z is not None:
        _ps(world, x_body_l - 2, 2, const1_z, torch(True), CONST_WOOL)
        _ps(world, x_body_l - 1, 2, const1_z, repeater("east"), CONST_WOOL)

    # 4. West DFF feedback returns (top floor y_top+10 -> straight down West shaft to y=2)
    for x_turn_flat, zret, zq in dff_returns:
        x_tm = map_x(n_floors - 1, x_turn_flat)
        _lay_west_run(world, x_tm - 1, 7, y_top + 10, zret, RETURN_WOOL, max_dust=12)
        _ps(world, 6, y_top + 10, zret, repeater("west"), RETURN_WOOL)
        _emit_torch_tower_down(world, 5, 4, zret, y_top + 10, 2, DOWN_VIA_BLOCK)
        _ps(world, 6, 2, zret, repeater("east"), RETURN_WOOL)
        _ps(world, 7, 2, zret, wire(), RETURN_WOOL)
        _ps(world, 7, 2, zret - 1, wire(), DFF_WOOL)
        _ps(world, 7, 2, zq, wire(), DFF_WOOL)
        _ps(world, 8, 2, zq, repeater("east"), DFF_WOOL)
        _lay_east_run(world, 9, x_body_l - 2, 2, zq, DFF_WOOL, initial_power=15)
        _ps(world, x_body_l - 1, 2, zq, repeater("east"), DFF_WOOL)

    # 5. East ground-level outputs (top floor y_top+2 -> straight down East shaft to y=2)
    top_end_mapped = map_x(n_floors - 1, x_hi[-1])
    output_pins: list[Pin] = []
    for p in flat.output_pins:
        z = p.z
        if z not in const0_out_zs:
            _lay_east_run(world, top_end_mapped + 1, x_turn_e, y_top + 2, z, OUTPUT_WOOL, initial_power=15)
            _ps(world, x_turn_e + 1, y_top + 2, z, repeater("east"), OUTPUT_WOOL)
            _emit_torch_tower_down(world, x_turn_e + 2, x_turn_e + 3, z, y_top + 2, 2, DOWN_VIA_BLOCK)
            _ps(world, x_turn_e + 3, 2, z, repeater("east"), OUTPUT_WOOL)
            _ps(world, x_turn_e + 4, 2, z, repeater("east"), OUTPUT_WOOL)
        world.set(x_lamps, 1, z, PANEL_OUT_ACCENT if add_panels else OUTPUT_WOOL)
        world.set(x_lamps, 2, z, REDSTONE_LAMP)
        output_pins.append(Pin(p.name, p.bit, p.width, x_lamps, 2, z))

    if add_panels:
        _add_panels(world, flat.name, input_pins, output_pins, x_lamps, max_rail_z)

    # 6. Remap dff_info coordinates to top floor
    dff_info = [
        (lbl, map_x(n_floors - 1, dx), y_top + dy, dz)
        for (lbl, dx, dy, dz) in flat.dff_info
    ]

    # 7. Optional ground-level baseplate
    w, h, l = world.bounds()
    w += 1
    l += 1
    if add_baseplate:
        for x in range(w):
            for z in range(l):
                world.set(x, 0, z, SMOOTH_STONE)

    return CompiledCircuit(
        name=flat.name,
        world=world,
        input_pins=input_pins,
        output_pins=output_pins,
        dff_info=dff_info,
        rail_labels=flat.rail_labels,
        width=w,
        height=h,
        length=l,
        has_dffs=flat.has_dffs,
        num_comparators=sum(1 for b in world.blocks.values() if b.name == "minecraft:comparator"),
        num_repeaters=sum(1 for b in world.blocks.values() if b.name == "minecraft:repeater"),
        num_macros=flat.num_macros,
        fold_meta={"floors": n_floors, "floor_y": floor_y},
    )


def fold_netlist(
    nl: Netlist,
    ordered_nodes: list[Node],
    floors: int | None = None,
    max_height: int = DEFAULT_MAX_HEIGHT,
    add_baseplate: bool = True,
    interleave_inputs: bool = True,
    add_panels: bool = True,
    use_copper_bulbs: bool = False,
) -> CompiledCircuit:
    """Compile `nl` and fold it vertically into a cube-like multi-story redstone stack.

    If `floors` is None, automatically chooses the odd floor count (1, 3, 5, ...) within
    `max_height` whose 3D bounding box is closest to a cube.
    If the circuit is already compact (or `floors == 1`), returns the standard flat layout.
    """
    if floors is not None and floors <= 1:
        return layout_netlist(
            nl, ordered_nodes,
            add_baseplate=add_baseplate,
            interleave_inputs=interleave_inputs,
            add_panels=add_panels,
            use_copper_bulbs=use_copper_bulbs,
        )

    # Probe flat baseline (no baseplate/panels for speed) to pick target slice widths
    flat_probe = layout_netlist(
        nl, ordered_nodes,
        add_baseplate=False,
        interleave_inputs=interleave_inputs,
        add_panels=False,
        use_copper_bulbs=use_copper_bulbs,
    )
    w_flat, h_flat, z_flat = flat_probe.width, flat_probe.height, flat_probe.length
    has_tall_macro = any(
        isinstance(n, MacroInst) and n.macro.dy > 6 for n in ordered_nodes
    )
    min_sw = max(
        [24]
        + [n.macro.dx + 10 for n in ordered_nodes if isinstance(n, MacroInst)]
        + ([16 + 2 * len(nl.dffs)] if nl.dffs else [])
    )

    # Single-macro direct fast path cannot be folded
    if not nl.dffs and len(ordered_nodes) == 1 and isinstance(ordered_nodes[0], MacroInst):
        return layout_netlist(
            nl, ordered_nodes,
            add_baseplate=add_baseplate,
            interleave_inputs=interleave_inputs,
            add_panels=add_panels,
            use_copper_bulbs=use_copper_bulbs,
        )

    # Candidate slice widths to try
    h_est = 10 if has_tall_macro else 8
    h_top = 11 if nl.dffs else (9 if has_tall_macro else 6)

    if floors is not None:
        target_f = floors if floors % 2 == 1 else floors + 1
        target_fs = [target_f]
    else:
        target_fs = []
        for f in range(3, 21, 2):
            if (f - 1) * h_est + h_top > max_height:
                break
            if w_flat < 2 * min_sw + 10:
                break
            target_fs.append(f)

    best_flat: CompiledCircuit | None = None
    best_score: tuple[float, int] | None = None

    if floors is None:
        # Include flat (F=1) as the baseline candidate so tiny circuits stay flat
        best_score = _aspect_score(w_flat + (4 if add_panels else 0), h_flat, z_flat)

    tried_sw: set[int] = set()
    for tf in target_fs:
        # Slight upward margin for cut-band alignment padding
        sw = max(min_sw, math.ceil((w_flat + 4 * tf) / tf))
        # Try a couple of nearby widths if tf yields even cuts
        for attempt in range(4):
            if sw in tried_sw:
                break
            tried_sw.add(sw)
            cand = layout_netlist(
                nl, ordered_nodes,
                add_baseplate=False,
                interleave_inputs=interleave_inputs,
                add_panels=False,
                use_copper_bulbs=use_copper_bulbs,
                slice_width=sw,
                defer_dff_returns=True,
            )
            meta = cand.fold_meta
            if meta is None or len(meta["cuts"]) < 2:
                # Too wide to get at least 3 floors; shrink sw if possible
                if sw > min_sw:
                    sw = max(min_sw, sw - max(4, (sw - min_sw + 1) // 2))
                    continue
                break
            n_f = len(meta["cuts"]) + 1
            if n_f % 2 == 0:
                # Adjust sw toward odd floor count (prefer tf)
                if n_f > tf:
                    sw += max(4, sw // 8)
                elif sw > min_sw:
                    sw = max(min_sw, sw - max(4, sw // 8))
                else:
                    # Can't shrink further; accept & _assemble_folded will bridge last cut
                    pass
            est_f = n_f if n_f % 2 == 1 else n_f - 1
            est_y = (est_f - 1) * h_est + h_top
            if floors is None and est_y > max_height:
                sw += max(6, sw // 6)
                continue
            est_x = sw + 20
            sc = _aspect_score(est_x, est_y, z_flat)
            if best_score is None or sc < best_score:
                best_score = sc
                best_flat = cand
            if n_f == tf:
                break

    if best_flat is None:
        return layout_netlist(
            nl, ordered_nodes,
            add_baseplate=add_baseplate,
            interleave_inputs=interleave_inputs,
            add_panels=add_panels,
            use_copper_bulbs=use_copper_bulbs,
        )

    folded = _assemble_folded(best_flat, add_baseplate=add_baseplate, add_panels=add_panels)
    if floors is None and folded.height > max_height:
        # Retry with a strictly smaller max_height cap? Usually est_y is within 4 blocks; return flat if impossible
        return layout_netlist(
            nl, ordered_nodes,
            add_baseplate=add_baseplate,
            interleave_inputs=interleave_inputs,
            add_panels=add_panels,
            use_copper_bulbs=use_copper_bulbs,
        )
    return folded
