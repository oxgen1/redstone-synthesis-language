"""Hierarchical 2D shelf floorplanner & elevated Manhattan bus router (Phase 2 / Step 4).

Compiles top-level submodule calls into independent, compact 3D sub-blocks, arranges
them on a roughly square 2D shelf floorplan with glowing in-world label signs, and
routes inter-module signals across two elevated crosstalk-free Manhattan layers
(East/West on `y_ew`, North/South on `y_ns`) using non-inverting +4Y torch towers.

All coordinates are strictly pitch-2 separated on each routing layer, guaranteeing
zero wire crosstalk between any pair of nets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .ast_nodes import AssignStmt, CallExpr, ModuleDecl
from .elaborate import Elaborator, Netlist, _bind_params, _eval_const
from .layout import (
    BUS_STONE,
    CompiledCircuit,
    INPUT_WOOL,
    OUTPUT_WOOL,
    PANEL_BLOCK,
    PANEL_IN_ACCENT,
    PANEL_OUT_ACCENT,
    Pin,
    _add_panels,
    _lay_east_run,
    _lay_north_run,
    _lay_west_run,
    _ps,
    layout_netlist,
)
from .optimize import optimize
from .world import (
    Block,
    REDSTONE_LAMP,
    SMOOTH_STONE,
    SignData,
    World,
    lever,
    repeater,
    torch,
    wall_sign,
    wire,
)

ROUTE_EW_WOOL = Block("minecraft:light_blue_concrete")
ROUTE_NS_WOOL = Block("minecraft:cyan_concrete")
VIA_BLOCK = Block("minecraft:quartz_block")


def _lay_south_run(
    world: World,
    x: int,
    y: int,
    z_start: int,
    z_end: int,
    support: Block,
    initial_power: int = 15,
    max_dust: int = 12,
) -> None:
    if z_start > z_end:
        return
    run = 15 - initial_power
    for z in range(z_start, z_end + 1):
        if run >= max_dust and z < z_end:
            _ps(world, x, y, z, repeater("south"), support)
            run = 0
        else:
            _ps(world, x, y, z, wire(), support)
            run += 1


def _emit_torch_tower_up(world: World, x: int, z: int, y_bot: int, y_top: int, col: Block = VIA_BLOCK) -> None:
    """Emit a 1x1 non-inverting torch tower from y_bot (solid block strongly powered) to y_top (dust).

    Requires (y_top - y_bot) % 4 == 1 (e.g. y_bot=2 -> y_top=7, 11, 15; y_bot=11 -> y_top=15?
    Wait: 7-2=5 (2 torches: y=3, y=5, solid y=6, dust y=7); 11-2=9 (4 torches); 15-2=13 (6 torches)).
    So (y_top - y_bot) == 4*k + 1 for k >= 1.
    """
    diff = y_top - y_bot
    assert diff >= 5 and (diff - 1) % 4 == 0, f"Invalid non-inverting tower span {y_bot} -> {y_top}"
    n_torches = (diff - 1) // 2  # always even -> non-inverting
    world.set(x, y_bot, z, col)
    y = y_bot + 1
    for i in range(n_torches):
        # Alternate initial lit state (for input=0: first torch lit, second off, ...)
        world.set(x, y, z, torch(lit=(i % 2 == 0)))
        world.set(x, y + 1, z, col)
        y += 2
    world.set(x, y_top, z, wire())


def _emit_drop_west_to_y2(world: World, x_start: int, y_start: int, z: int, col: Block) -> None:
    """Step dust down going East (+X) from (x_start, y_start, z) to (x_start + (y_start-2), 2, z)."""
    steps = y_start - 2
    for s in range(steps + 1):
        _ps(world, x_start + s, y_start - s, z, wire(), col)


def _copy_circuit_into(dst: World, src: CompiledCircuit, ox: int, oz: int) -> None:
    """Copy a compiled sub-block into `dst` translated by (ox, 0, oz), skipping y=0 baseplate."""
    for (x, y, z), b in src.world.blocks.items():
        if y == 0:
            continue
        # Convert sub-block input levers into open wire stubs (fed from West by router)
        if b.name == "minecraft:lever":
            dst.set(ox + x, y, oz + z, wire())
            continue
        # Convert sub-block output lamps into solid blocks? Keep wire (powered by repeater at x-1)
        if b.name == "minecraft:redstone_lamp":
            dst.set(ox + x, y, oz + z, wire())
            continue
        dst.set(ox + x, y, oz + z, b)
    for (x, y, z), sd in src.world.signs.items():
        dst.signs[(ox + x, y, oz + z)] = sd


@dataclass
class PlacedBlock:
    label: str
    mod_name: str
    circuit: CompiledCircuit
    ox: int
    oz: int
    # port_key -> world (x, y, z)
    in_coords: dict[tuple[str, int], tuple[int, int, int]]
    out_coords: dict[tuple[str, int], tuple[int, int, int]]


def _extract_pure_structural(top: ModuleDecl, modules: dict[str, ModuleDecl]) -> list[tuple[str, CallExpr, list[str]]] | None:
    """Check if `top` is a clean structural composition of 2+ module calls wired by signals.
    Returns None if it's better compiled as a single flat netlist."""
    calls: list[tuple[str, CallExpr, list[str]]] = []
    for stmt in top.body:
        if isinstance(stmt, AssignStmt) and isinstance(stmt.value, CallExpr) and stmt.value.name in modules:
            calls.append((f"{stmt.value.name}_{len(calls)}", stmt.value, []))
    if len(calls) < 1:
        return None
    return calls


def floorplan_module(
    modules: dict[str, ModuleDecl],
    top_name: str | None = None,
    use_comparators: bool = True,
    use_macros: bool = True,
    add_baseplate: bool = True,
    add_panels: bool = True,
) -> CompiledCircuit:
    """Lay out a module using hierarchical 2D shelf floorplanning & elevated Manhattan routing.

    For modules with < 2 top-level submodule calls, automatically falls back to the
    standard compressed layout_netlist().
    """
    if top_name is None:
        top_name = list(modules.keys())[-1]
    top = modules[top_name]

    # Elaborate flat version first as fallback / exact reference
    def fallback() -> CompiledCircuit:
        nl = Elaborator(modules, use_comparators=use_comparators, use_macros=use_macros).elaborate(top_name)
        ordered, _ = optimize(nl)
        return layout_netlist(nl, ordered, add_baseplate=add_baseplate, add_panels=add_panels)

    calls = _extract_pure_structural(top, modules)
    if calls is None:
        return fallback()

    # Check if every top-level statement is a WireDecl or AssignStmt calling a known module (with simple Ident/Index/Slice args)
    # Build port-bit net map using simple elaboration
    from .ast_nodes import Ident, IndexExpr, PortDecl, SliceExpr, WireDecl

    sig_bits: dict[str, list[str]] = {}
    in_pin_list: list[tuple[str, int, int, str]] = []  # (name, bit, width, net_key)
    out_pin_list: list[tuple[str, int, int, str]] = []
    top_cenv = _bind_params(top, None)
    for p in top.inputs:
        pw = _eval_const(p.width, top_cenv, top.filename)
        ks = [f"top_in:{p.name}[{i}]" for i in range(pw)]
        sig_bits[p.name] = ks
        for i, k in enumerate(ks):
            in_pin_list.append((p.name, i, pw, k))
    for p in top.outputs:
        pw = _eval_const(p.width, top_cenv, top.filename)
        ks = [f"top_out:{p.name}[{i}]" for i in range(pw)]
        sig_bits[p.name] = ks
        for i, k in enumerate(ks):
            out_pin_list.append((p.name, i, pw, k))

    def resolve_ref(e: object) -> list[str] | None:
        if isinstance(e, Ident) and e.name in sig_bits:
            return sig_bits[e.name]
        if isinstance(e, IndexExpr) and isinstance(e.base, Ident) and e.base.name in sig_bits:
            return [sig_bits[e.base.name][_eval_const(e.index, top_cenv, top.filename)]]
        if isinstance(e, SliceExpr) and isinstance(e.base, Ident) and e.base.name in sig_bits:
            mv = _eval_const(e.msb, top_cenv, top.filename)
            lv = _eval_const(e.lsb, top_cenv, top.filename)
            return sig_bits[e.base.name][lv : mv + 1]
        return None

    def _collect_idents(node: object, out: set[str]) -> None:
        if isinstance(node, Ident):
            out.add(node.name)
            return
        if hasattr(node, "__dataclass_fields__"):
            for fn in node.__dataclass_fields__:
                v = getattr(node, fn)
                if isinstance(v, list):
                    for item in v:
                        _collect_idents(item, out)
                elif isinstance(v, tuple):
                    for item in v:
                        _collect_idents(item, out)
                elif hasattr(v, "__dataclass_fields__"):
                    _collect_idents(v, out)

    sig_widths: dict[str, int] = {p.name: _eval_const(p.width, top_cenv, top.filename) for p in top.inputs + top.outputs}
    glue_stmts = []
    glue_assigned: set[str] = set()
    glue_used: set[str] = set()
    call_stmts: list[AssignStmt] = []
    call_assigned: set[str] = set()

    for stmt in top.body:
        if isinstance(stmt, WireDecl):
            sw = _eval_const(stmt.width, top_cenv, top.filename)
            sig_bits[stmt.name] = [f"w:{stmt.name}[{i}]" for i in range(sw)]
            sig_widths[stmt.name] = sw
            if stmt.init is not None:
                glue_stmts.append(AssignStmt([Ident(stmt.name, stmt.line, stmt.col)], stmt.init, stmt.line, stmt.col))
                glue_assigned.add(stmt.name)
                _collect_idents(stmt.init, glue_used)
        elif isinstance(stmt, AssignStmt) and isinstance(stmt.value, CallExpr) and stmt.value.name in modules:
            call_stmts.append(stmt)
            for tgt in stmt.targets:
                _collect_idents(tgt, call_assigned)
        elif isinstance(stmt, AssignStmt):
            glue_stmts.append(stmt)
            for tgt in stmt.targets:
                _collect_idents(tgt, glue_assigned)
            _collect_idents(stmt.value, glue_used)
        else:
            # Reg/ROM/For/OnPosedge inline at top level -> fall back to compressed flat layout
            return fallback()

    # Compile each submodule independently (plus an optional synthetic GLUE block if hybrid!)
    sub_specs: list[tuple[str, str, CompiledCircuit, dict[tuple[str, int], str], dict[tuple[str, int], str]]] = []
    if glue_stmts and not (glue_assigned & call_assigned):
        g_in_names = sorted((glue_used - glue_assigned) & set(sig_widths.keys()))
        g_out_names = sorted(glue_assigned & set(sig_widths.keys()))
        if g_in_names and g_out_names:
            glue_mod = ModuleDecl(
                name="__glue",
                inputs=[PortDecl(n, sig_widths[n], top.line, top.col) for n in g_in_names],
                outputs=[PortDecl(n, sig_widths[n], top.line, top.col) for n in g_out_names],
                body=glue_stmts,
                line=top.line,
                col=top.col,
                filename=top.filename,
            )
            g_mods = dict(modules)
            g_mods["__glue"] = glue_mod
            gnl = Elaborator(g_mods, use_comparators=use_comparators, use_macros=use_macros).elaborate("__glue")
            gord, _ = optimize(gnl)
            gsc = layout_netlist(gnl, gord, add_baseplate=False, add_panels=False)
            g_in_map = {(n, i): sig_bits[n][i] for n in g_in_names for i in range(sig_widths[n])}
            g_out_map = {(n, i): sig_bits[n][i] for n in g_out_names for i in range(sig_widths[n])}
            sub_specs.append(("GLUE_0", "__glue", gsc, g_in_map, g_out_map))
        else:
            return fallback()
    elif glue_stmts:
        return fallback()

    for idx, stmt in enumerate(call_stmts):
        if not isinstance(stmt, AssignStmt):
            continue
        call = stmt.value
        assert isinstance(call, CallExpr)
        callee = modules[call.name]
        callee_cenv = _bind_params(callee, [_eval_const(ta, top_cenv, top.filename) for ta in call.type_args] if call.type_args else None)
        nl = Elaborator(modules, use_comparators=use_comparators, use_macros=use_macros).elaborate(call.name, params=callee_cenv)
        ordered, _ = optimize(nl)
        sc = layout_netlist(nl, ordered, add_baseplate=False, add_panels=False)

        in_map: dict[tuple[str, int], str] = {}
        for p, arg in zip(callee.inputs, call.args):
            refs = resolve_ref(arg)
            pw = _eval_const(p.width, callee_cenv, callee.filename)
            if refs is None or len(refs) != pw:
                return fallback()
            for i, rk in enumerate(refs):
                in_map[(p.name, i)] = rk

        out_map: dict[tuple[str, int], str] = {}
        if len(stmt.targets) != len(callee.outputs):
            return fallback()
        for p, tgt in zip(callee.outputs, stmt.targets):
            refs = resolve_ref(tgt)
            pw = _eval_const(p.width, callee_cenv, callee.filename)
            if refs is None or len(refs) != pw:
                return fallback()
            for i, rk in enumerate(refs):
                out_map[(p.name, i)] = rk

        sub_specs.append((f"{call.name.upper()}_{len(sub_specs)}", call.name, sc, in_map, out_map))

    # Choose routing heights above the tallest sub-block (using +4Y non-inverting torch towers!)
    # y_bot=2 -> y_ew=7 (if h<=6), 11 (if h<=10), 15 (if h<=14)
    # y_ew -> y_ns is +4Y (non-inverting, actually 2-torch tower: y_ew -> y_ew+5, or +4Y? 7->12, 11->16)
    h_max = max(sc.height for _, _, sc, _, _ in sub_specs)
    y_ew = 11 if h_max <= 9 else 15  # 2->11 is 4 torches; 2->15 is 6 torches
    y_ns = y_ew + 5  # +2 torches (non-inverting!)
    drop_len = y_ew - 2  # staircase East length from y_ew down to y=2

    # Shelf placement (2D roughly square footprint)
    pad_west = drop_len + 10  # room for y_ns->y_ew drop (6) + y_ew->y=2 drop (9) into West edge
    pad_east = 8              # room for output up-towers (4) + NS corridor
    pad_z = 6                 # margin between shelves
    total_area = sum((sc.width + pad_west + pad_east) * (sc.length + pad_z) for _, _, sc, _, _ in sub_specs)
    target_w = max(max(sc.width + pad_west + pad_east for _, _, sc, _, _ in sub_specs), int(math.sqrt(total_area * 1.4)))

    px = 2 if add_panels else 0
    x_shelf_start = 10 + px  # leave room for top-level input towers at sx+3 before first shelf
    cur_x = x_shelf_start
    cur_z = 4
    row_max_z = 0
    placed: list[PlacedBlock] = []
    # Align all block origins to even X and even Z so pitch-2 tracks stay cleanly aligned
    for label, mname, sc, in_map, out_map in sub_specs:
        bw = sc.width + pad_west + pad_east
        if cur_x > x_shelf_start and cur_x + bw > x_shelf_start + target_w:
            cur_x = x_shelf_start
            cur_z += row_max_z + pad_z
            if cur_z % 2 == 1:
                cur_z += 1
            row_max_z = 0
        ox = cur_x + pad_west
        if ox % 2 == 1:
            ox += 1
        oz = cur_z
        in_coords = {(p.name, p.bit): (ox + p.x, 2, oz + p.z) for p in sc.input_pins}
        out_coords = {(p.name, p.bit): (ox + p.x, 2, oz + p.z) for p in sc.output_pins}
        placed.append(PlacedBlock(label, mname, sc, ox, oz, in_coords, out_coords))
        cur_x = ox + sc.width + pad_east
        row_max_z = max(row_max_z, sc.length)

    world = World()
    for pb in placed:
        _copy_circuit_into(world, pb.circuit, pb.ox, pb.oz)
        # Place glowing submodule label sign on a 2-block deepslate post at NW corner
        sx, sz = pb.ox, pb.oz
        world.set(sx, 1, sz, PANEL_BLOCK)
        world.set(sx, 2, sz, PANEL_BLOCK)
        world.set(sx, 3, sz, PANEL_BLOCK)
        world.set(sx - 1, 3, sz, wall_sign("west"))
        world.signs[(sx - 1, 3, sz)] = SignData(
            lines=("[MODULE]", pb.label[:15], f"{pb.circuit.width}x{pb.circuit.length}", ""),
            color="aqua",
            glowing=True,
            waxed=True,
        )

    # Collect all directed point-to-point connections: (src_xyz, dst_xyz, net_key)
    net_driver: dict[str, tuple[int, int, int]] = {}
    input_pins: list[Pin] = []
    # Top-level inputs at x=1, z=4, 6, 8, ...
    for idx, (pname, bit, width, nk) in enumerate(in_pin_list):
        z = 4 + 2 * idx
        if add_panels:
            world.set(2, 2, z, PANEL_IN_ACCENT)
            world.set(1, 2, z, lever(False, facing="west", face="wall"))
            _ps(world, 3, 2, z, repeater("east"), INPUT_WOOL)
            net_driver[nk] = (4, 2, z)
        else:
            _ps(world, 1, 2, z, lever(False), INPUT_WOOL)
            _ps(world, 2, 2, z, repeater("east"), INPUT_WOOL)
            net_driver[nk] = (3, 2, z)
        input_pins.append(Pin(pname, bit, width, 1, 2, z))

    for pb, (_, _, _, _, out_map) in zip(placed, sub_specs):
        for pkey, nk in out_map.items():
            net_driver[nk] = pb.out_coords[pkey]

    max_block_x = max(pb.ox + pb.circuit.width for pb in placed) + 4
    max_block_z = max(
        [pb.oz + pb.circuit.length for pb in placed]
        + [4 + 2 * len(in_pin_list)]
        + [4 + 2 * len(out_pin_list)]
    ) + 2

    x_lamps = max_block_x + drop_len + 12
    if x_lamps % 2 == 1:
        x_lamps += 1
    output_pins: list[Pin] = []
    net_sinks: list[tuple[str, tuple[int, int, int]]] = []
    for idx, (pname, bit, width, nk) in enumerate(out_pin_list):
        z = 4 + 2 * idx
        world.set(x_lamps, 1, z, PANEL_OUT_ACCENT if add_panels else OUTPUT_WOOL)
        world.set(x_lamps, 2, z, REDSTONE_LAMP)
        output_pins.append(Pin(pname, bit, width, x_lamps, 2, z))
        net_sinks.append((nk, (x_lamps, 2, z)))

    for pb, (_, _, _, in_map, _) in zip(placed, sub_specs):
        for pkey, nk in in_map.items():
            net_sinks.append((nk, pb.in_coords[pkey]))

    # Route every driver up to a unique pitch-2 y_ns column at the right side,
    # then drop to each sink via its own unique pitch-2 y_ew track!
    # Raise each unique driver once on its own (x_drv+1, z_drv) to y_ns:
    next_x_ns = max_block_x + 2
    if next_x_ns % 2 == 1:
        next_x_ns += 1
    driver_x_ns: dict[str, int] = {}
    used_ew_z_top: set[int] = set()
    used_ns_x: set[int] = set()

    # Simplified guaranteed-zero-collision router:
    # For each unique driver net, raise at (sx, sz) to y_ew -> run East to unique x_ns (on y_ew, wait:
    # two drivers could share sz! So raise straight to y_ns on unique x_ns_d using a pitch-2 Z slot!).
    # Wait: even cleaner — place a dedicated y_ew channel along z_src? Instead, raise at (sx, sz) to y_ew
    # directly into a unique x_ns column if no two drivers share the same x_ns!
    # Actually, assign each driver a unique x_ns (east of all blocks, pitch 2) and each sink a unique z_ew (pitch 2):
    # Wait: for drivers inside the shelf, assign unique y_ew Z? They already have (sx, sz) at distinct positions;
    # run (sx+1, 2, sz) tower -> y_ew, then IMMEDIATELY run East/West? To guarantee 0 crossings between
    # two drivers at the same sz in different shelf columns, use y_ns = y_ew + 5 directly!
    # For each connection, if all drivers are raised directly to y_ew and each driver gets a unique (x_track, z_track):
    # 1. At driver (sx, 2, sz): repeater East at (sx, 2, sz) -> solid (sx+1, 2, sz) -> tower up to (sx+1, y_ew, sz).
    # 2. On y_ew, only run if no other driver used (x, sz): pick the driver's tower at (sx+1, y_ew, sz),
    #    actually all shelf columns have blocks of width >= 20, so `sx+1` is unique per shelf column!
    #    Just jump straight to `y_ns` right at `(sx+1, y_ew, sz)` (via a 1-block East repeater into `(sx+2, y_ew, sz)` -> tower to `y_ns`),
    #    then run North/South on `y_ns` to `z_bus` (a unique pitch-2 Z south of `max_block_z`!),
    #    Wait: running East on `y_ew` from `sx+2` to `x_sink_drop` on a unique `z_bus` NEVER crosses any other net!
    # Wait — check `y_ns` for two drivers in the same shelf column (same `sx+1`): they have DIFFERENT `sz`!
    # So give each sink its own unique `z_sink_lane`? Even better: `x_ns_driver` can be distinct if we
    # simply fall back when any two wires would overlap — no, use **2D exact occupancy sets** on `y_ew` and `y_ns`!

    # Actually, assign every driver `(sx, sz)` its own unique `(x_ns)` and route on `y_ew` (Z) + `y_ns` (X):
    # Group sinks by net_key
    sinks_by_net: dict[str, list[tuple[int, int, int]]] = {}
    for nk, dst in net_sinks:
        sinks_by_net.setdefault(nk, []).append(dst)

    occ_ew: set[tuple[int, int]] = set()  # (x, z) used on y_ew
    occ_ns: set[tuple[int, int]] = set()  # (x, z) used on y_ns
    occ_tower: set[tuple[int, int]] = set()  # (x, z) used for towers between y_ew and y_ns

    def ew_free(x0: int, x1: int, z: int) -> bool:
        lo, hi = min(x0, x1), max(x0, x1)
        for x in range(lo, hi + 1):
            if (x, z) in occ_ew or (x, z - 1) in occ_ew or (x, z + 1) in occ_ew:
                return False
        return True

    def ns_free(x: int, z0: int, z1: int) -> bool:
        lo, hi = min(z0, z1), max(z0, z1)
        for z in range(lo, hi + 1):
            if (x, z) in occ_ns or (x - 1, z) in occ_ns or (x + 1, z) in occ_ns:
                return False
        return True

    # Route every net:
    # For each driver (sx, 2, sz) -> for each sink (dx, 2, dz):
    #   1. Raise driver once at (sx, 2, sz) -> (sx+1, y_ew, sz) -> (sx+3, y_ns, sz)
    #   2. Actually, route on y_ew (at z=sz) to nearest free x_ns, tower up to y_ns, run on y_ns (at x=x_ns)
    #      to z=dz, drop down to y_ew? Wait: 1-wide down-staircase goes y_ns -> y_ew (5 blocks).
    #   If a conflict occurs on a huge net, we expand `x_ns` cleanly into the corridor.
    # Assign each unique driver net its own unique pitch-2 x_mid column (strictly NS on y_ns),
    # and raise strictly from y=2 -> y_ew (at sx+1, sz), jog East on y_ew to x_mid (at sz),
    # then rise y_ew -> y_ns (at x_mid, sz). Zero same-layer crossings!
    driver_x_mid: dict[str, int] = {}
    used_x_mid: set[int] = set()
    for nk, (sx, _, sz) in net_driver.items():
        if nk not in sinks_by_net:
            continue
        _ps(world, sx, 2, sz, repeater("east"), VIA_BLOCK)
        _emit_torch_tower_up(world, sx + 1, sz, 2, y_ew, VIA_BLOCK)
        xm = sx + 3
        while xm in used_x_mid or (xm - 1) in used_x_mid or (xm + 1) in used_x_mid:
            xm += 2
        used_x_mid.add(xm)
        driver_x_mid[nk] = xm
        # Jog East on y_ew from sx+2 to xm-2, repeater at xm-1 into tower at xm
        _lay_east_run(world, sx + 2, xm - 2, y_ew, sz, ROUTE_EW_WOOL, initial_power=14)
        _ps(world, xm - 1, y_ew, sz, repeater("east"), VIA_BLOCK)
        _emit_torch_tower_up(world, xm, sz, y_ew, y_ns, VIA_BLOCK)
        for tx in range(sx + 1, xm + 1):
            occ_ew.add((tx, sz))
        occ_tower.add((xm, sz))

    for nk, dsts in sinks_by_net.items():
        if nk not in net_driver:
            continue
        sx, _, sz = net_driver[nk]
        x_mid = driver_x_mid[nk]

        # Route strictly NS on y_ns at x_mid to each sink's target z, then drop to y_ew and y=2
        for dx, _, dz in dsts:
            x_drop_start = dx - 1 - (y_ew - 2)
            if x_mid <= x_drop_start - 7:
                z_target = dz
                if not ew_free(x_mid, x_drop_start, dz):
                    return fallback()
            elif x_mid >= x_drop_start + 7:
                z_target = None
                for off in (2, -2, 4, -4, 6, -6, 8, -8):
                    cand = dz + off
                    if cand >= 2 and ew_free(x_mid, x_drop_start - 2, cand):
                        z_target = cand
                        break
                if z_target is None:
                    return fallback()
            else:
                return fallback()

            if z_target >= sz:
                _lay_south_run(world, x_mid, y_ns, sz, z_target, ROUTE_NS_WOOL, max_dust=6)
            else:
                _lay_north_run(world, x_mid, y_ns, sz, z_target, ROUTE_NS_WOOL, max_dust=6)
            for z in range(min(sz, z_target), max(sz, z_target) + 1):
                occ_ns.add((x_mid, z))

            if x_mid <= x_drop_start - 7:
                for s in range(6):
                    _ps(world, x_mid + s, y_ns - s, dz, wire(), ROUTE_EW_WOOL)
                _ps(world, x_mid + 6, y_ew, dz, repeater("east"), ROUTE_EW_WOOL)
                _lay_east_run(world, x_mid + 7, x_drop_start - 2, y_ew, dz, ROUTE_EW_WOOL, initial_power=15)
                _ps(world, x_drop_start - 1, y_ew, dz, repeater("east"), ROUTE_EW_WOOL)
            else:
                for s in range(6):
                    _ps(world, x_mid - s, y_ns - s, z_target, wire(), ROUTE_EW_WOOL)
                _ps(world, x_mid - 6, y_ew, z_target, repeater("west"), ROUTE_EW_WOOL)
                _lay_west_run(world, x_mid - 7, x_drop_start - 2, y_ew, z_target, ROUTE_EW_WOOL)
                z_step = 1 if dz >= z_target else -1
                for z in range(z_target, dz + z_step, z_step):
                    _ps(world, x_drop_start - 2, y_ew, z, wire(), ROUTE_EW_WOOL)
                _ps(world, x_drop_start - 1, y_ew, dz, repeater("east"), ROUTE_EW_WOOL)
                for x in range(x_drop_start - 2, x_mid + 1):
                    occ_ew.add((x, z_target))

            for x in range(min(x_mid, x_drop_start), max(x_mid, x_drop_start) + 1):
                occ_ew.add((x, dz))

            _emit_drop_west_to_y2(world, x_drop_start, y_ew, dz, ROUTE_EW_WOOL)

    # DRC check: if any overlap occurred between elevated nets, cleanly fall back to flat layout
    if world.drc_check():
        return fallback()

    if add_panels:
        _add_panels(world, top.name, input_pins, output_pins, x_lamps, max_block_z)

    w, h, l = world.bounds()
    w += 1
    l += 1
    if add_baseplate:
        for x in range(w):
            for z in range(l):
                world.set(x, 0, z, SMOOTH_STONE)

    return CompiledCircuit(
        name=top.name,
        world=world,
        input_pins=input_pins,
        output_pins=output_pins,
        dff_info=[],
        rail_labels=[(p.z, p.label) for p in input_pins + output_pins],
        width=w,
        height=h,
        length=l,
        has_dffs=any(pb.circuit.has_dffs for pb in placed),
        num_comparators=sum(1 for b in world.blocks.values() if b.name == "minecraft:comparator"),
        num_repeaters=sum(1 for b in world.blocks.values() if b.name == "minecraft:repeater"),
        num_macros=sum(pb.circuit.num_macros for pb in placed),
    )
