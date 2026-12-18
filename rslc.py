#!/usr/bin/env python3
"""rslc — Compile RSL (Redstone Synthesis Language) to Minecraft Redstone."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.elaborate import Elaborator, load_modules_from_file
from src.export_litematic import write_litematic
from src.export_mcfunction import write_datapack_zip, write_mcfunction
from src.export_schem import write_schem
from src.export_viewer import write_viewer_html
from src.floorplan import floorplan_module
from src.fold import DEFAULT_MAX_HEIGHT, fold_netlist
from src.layout import CompiledCircuit, layout_netlist
from src.lexer import RSLError
from src.optimize import OptStats, optimize
from src.panels import (
    attach_2x2_display,
    attach_bargraph_display,
    attach_clock_generator,
    attach_front_panel,
    attach_seg7_display,
)
from src.simulator import RedstoneSimulator
from src.testrunner import run_vectors
from src.timing import analyze_timing


def _parse_params(items: list[str] | None) -> dict[str, int] | None:
    if not items:
        return None
    out: dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected NAME=VALUE for -P, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = int(v.strip(), 0)
    return out


def compile_file(
    path: Path,
    top: str | None = None,
    no_baseplate: bool = False,
    use_comparators: bool = True,
    use_macros: bool = True,
    interleave_inputs: bool = True,
    add_panels: bool = True,
    use_floorplan: bool = False,
    use_copper_bulbs: bool = False,
    fold: bool = True,
    floors: int | None = None,
    max_height: int = DEFAULT_MAX_HEIGHT,
    params: dict[str, int] | None = None,
) -> tuple[CompiledCircuit, OptStats]:
    modules = load_modules_from_file(path)
    nl = Elaborator(modules, use_comparators=use_comparators, use_macros=use_macros).elaborate(top_name=top, params=params)
    ordered, stats = optimize(nl)
    if use_floorplan:
        circuit = floorplan_module(
            modules,
            top_name=top,
            use_comparators=use_comparators,
            use_macros=use_macros,
            add_baseplate=not no_baseplate,
            add_panels=add_panels,
        )
    elif fold or floors is not None:
        circuit = fold_netlist(
            nl,
            ordered,
            floors=floors,
            max_height=max_height,
            add_baseplate=not no_baseplate,
            interleave_inputs=interleave_inputs,
            add_panels=add_panels,
            use_copper_bulbs=use_copper_bulbs,
        )
    else:
        circuit = layout_netlist(
            nl,
            ordered,
            add_baseplate=not no_baseplate,
            interleave_inputs=interleave_inputs,
            add_panels=add_panels,
            use_copper_bulbs=use_copper_bulbs,
        )
    drc = circuit.world.drc_check()
    if drc:
        raise RuntimeError(f"Internal DRC failed ({len(drc)} errors), first: {drc[0]}")
    return circuit, stats


def _print_summary(circuit: CompiledCircuit, stats: OptStats) -> None:
    in_str = ", ".join(p.label for p in circuit.input_pins) or "(none)"
    out_str = ", ".join(p.label for p in circuit.output_pins) or "(none)"
    vol = circuit.width * circuit.height * circuit.length
    print(f"Module:   {circuit.name}")
    print(f"Gates:    {stats.gates_before} -> {stats.gates_after} (optimized), DFFs: {stats.dffs}, macros: {stats.macros}, depth: {stats.logic_depth}")
    floors_tag = f", {circuit.fold_meta['floors']} floors" if (circuit.fold_meta and 'floors' in circuit.fold_meta) else ""
    print(f"Size:     {circuit.width} x {circuit.height} x {circuit.length} ({vol:,} vol{floors_tag})")
    print(f"Blocks:   {len(circuit.world.blocks):,} ({circuit.num_repeaters} repeaters, {circuit.num_comparators} comparators)")
    print(f"Inputs:   {in_str}")
    print(f"Outputs:  {out_str}")


def cmd_compile(args: argparse.Namespace) -> int:
    src = Path(args.input)
    if not src.exists():
        print(f"error: file not found: {src}", file=sys.stderr)
        return 1

    circuit, stats = compile_file(
        src,
        top=args.top,
        no_baseplate=args.no_baseplate,
        use_comparators=not args.no_comparators,
        use_macros=not args.no_macros,
        interleave_inputs=args.pin_order == "auto",
        add_panels=not args.no_panels,
        use_floorplan=args.floorplan,
        use_copper_bulbs=args.copper_bulbs,
        fold=not args.flat,
        floors=args.floors,
        max_height=args.max_height,
        params=_parse_params(args.param),
    )
    if args.display == "seg7":
        attach_seg7_display(circuit, add_baseplate=not args.no_baseplate)
    elif args.display == "2x2":
        attach_2x2_display(circuit, add_baseplate=not args.no_baseplate)
    elif args.display == "bargraph":
        attach_bargraph_display(circuit, add_baseplate=not args.no_baseplate)
    if args.front_panel:
        if args.no_panels:
            print("warning: --front-panel requires panels; enabling West panel mirror", file=sys.stderr)
        attach_front_panel(circuit, add_baseplate=not args.no_baseplate)
    if args.clock or args.clock_period is not None:
        if args.clock_period is not None:
            half_rt = max(4, (args.clock_period + 1) // 2)
        else:
            tr = analyze_timing(circuit)
            half_rt = tr.recommended_half_period_rt
        attach_clock_generator(circuit, half_rt, add_baseplate=not args.no_baseplate)
    drc = circuit.world.drc_check()
    if drc:
        raise RuntimeError(f"Post-panel DRC failed ({len(drc)} errors), first: {drc[0]}")
    _print_summary(circuit, stats)

    out_dir = Path(args.out_dir) if args.out_dir else src.parent / "build"
    stem = args.name or circuit.name

    wrote_any = False
    use_default = not (args.litematic or args.schem or args.mcfunction or args.datapack or args.viewer or args.no_default)
    if args.litematic or use_default:
        p = Path(args.litematic) if isinstance(args.litematic, str) else out_dir / f"{stem}.litematic"
        write_litematic(circuit, p)
        print(f"Wrote:    {p}")
        wrote_any = True

    if args.schem or use_default:
        p = Path(args.schem) if isinstance(args.schem, str) else out_dir / f"{stem}.schem"
        write_schem(circuit, p)
        print(f"Wrote:    {p}")
        wrote_any = True

    if args.mcfunction or use_default:
        p = Path(args.mcfunction) if isinstance(args.mcfunction, str) else out_dir / f"{stem}.mcfunction"
        write_mcfunction(circuit, p)
        print(f"Wrote:    {p}")
        wrote_any = True

    if args.datapack:
        p = Path(args.datapack) if isinstance(args.datapack, str) else out_dir / f"{stem}_datapack.zip"
        n_parts = write_datapack_zip(circuit, p)
        suffix = f" ({n_parts} scheduled parts)" if n_parts > 1 else ""
        print(f"Wrote:    {p}{suffix}")
        wrote_any = True

    if args.viewer or use_default:
        p = Path(args.viewer) if isinstance(args.viewer, str) else out_dir / f"{stem}.html"
        write_viewer_html(circuit, p)
        print(f"Wrote:    {p}")
        wrote_any = True

    if not wrote_any:
        print("No output files requested.")
    return 0


def cmd_sim(args: argparse.Namespace) -> int:
    src = Path(args.input)
    circuit, stats = compile_file(src, top=args.top, no_baseplate=True, fold=args.fold)
    sim = RedstoneSimulator(circuit)
    sim.run_until_stable()

    # Parse key=val input assignments
    if args.set:
        for item in args.set:
            if "=" not in item:
                print(f"error: expected NAME=VALUE, got {item!r}", file=sys.stderr)
                return 1
            k, v = item.split("=", 1)
            sim.set_input(k.strip(), int(v.strip(), 0))
        sim.run_until_stable()

    if args.cycles > 0:
        clk = args.clock
        print(f"Simulating {args.cycles} clock cycle(s) on {clk!r}:")
        print(f"  init : {sim.get_outputs()}")
        for c in range(1, args.cycles + 1):
            sim.set_input(clk, 1)
            sim.run_until_stable()
            sim.set_input(clk, 0)
            sim.run_until_stable()
            print(f"  #{c:<4d}: {sim.get_outputs()}")
    else:
        print(f"Inputs:  {', '.join(args.set or []) or '(all 0)'}")
        print(f"Outputs: {sim.get_outputs()}")
    print(f"Total redstone ticks simulated: {sim.tick_count} rt")
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    src = Path(args.input)
    vec = Path(args.vectors)
    if not src.exists():
        print(f"error: file not found: {src}", file=sys.stderr)
        return 1
    if not vec.exists():
        print(f"error: vector file not found: {vec}", file=sys.stderr)
        return 1
    circuit, _ = compile_file(
        src,
        top=args.top,
        no_baseplate=True,
        use_comparators=not args.no_comparators,
        use_macros=not args.no_macros,
        add_panels=True,
        fold=args.fold,
        params=_parse_params(args.param),
    )
    res = run_vectors(circuit, vec, verbose=args.verbose)
    print(f"{circuit.name} ({vec.name}): {res.passed} passed, {res.failed} failed")
    return 0 if res.failed == 0 else 1


def cmd_timing(args: argparse.Namespace) -> int:
    src = Path(args.input)
    circuit, stats = compile_file(
        src,
        top=args.top,
        no_baseplate=True,
        use_comparators=not args.no_comparators,
        use_macros=not args.no_macros,
        add_panels=not args.no_panels,
        fold=not args.flat,
        floors=args.floors,
        max_height=args.max_height,
        params=_parse_params(args.param),
    )
    tr = analyze_timing(circuit, margin_rt=args.margin)
    print(f"Module:         {tr.module}")
    print(f"Components:     {tr.num_repeaters} repeaters, {tr.num_comparators} comparators, {tr.num_torches} torches")
    print(f"Critical path:  {tr.critical_path_rt} rt ({tr.critical_path_gt} gt = {tr.critical_path_rt * 0.1:.1f} s vanilla)")
    print(f"Measured max:   {tr.measured_max_settle_rt} rt")
    print(f"Safe clock:     T = {tr.recommended_period_rt} rt (half-period {tr.recommended_half_period_rt} rt, +{args.margin} rt margin)")
    print(f"Max freq:       {tr.max_hz_vanilla:.3f} Hz (vanilla 20 tps; scales linearly with Carpet /tick rate)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rslc",
        description="Compile RSL (Redstone Synthesis Language) into Minecraft Java Edition redstone.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("compile", help="Compile an .rsl file to .litematic, .schem, .mcfunction, and/or HTML viewer")
    pc.add_argument("input", help="Path to .rsl source file")
    pc.add_argument("-t", "--top", help="Top-level module name (defaults to last module in file)")
    pc.add_argument("-P", "--param", action="append", help="Override module parameter, e.g. -P N=8")
    pc.add_argument("-o", "--out-dir", help="Output directory (defaults to <input_dir>/build)")
    pc.add_argument("--name", help="Output file stem (defaults to top module name)")
    pc.add_argument("--litematic", nargs="?", const=True, help="Export Litematica v6 schematic (.litematic)")
    pc.add_argument("--schem", nargs="?", const=True, help="Export Sponge Schematic v2 (.schem)")
    pc.add_argument("--mcfunction", nargs="?", const=True, help="Export vanilla .mcfunction")
    pc.add_argument("--datapack", nargs="?", const=True, help="Export ready-to-use vanilla datapack .zip")
    pc.add_argument("--viewer", nargs="?", const=True, help="Export interactive HTML5 viewer")
    pc.add_argument("--no-baseplate", action="store_true", help="Omit y=0 smooth_stone floor")
    pc.add_argument("--no-panels", action="store_true", help="Omit vertical input/output pin panels and signs")
    pc.add_argument("--front-panel", action="store_true", help="Mirror output lamps back onto the West wall above input levers")
    pc.add_argument("--display", choices=("seg7", "2x2", "bargraph"), help="Attach a standing 3D lamp display")
    pc.add_argument("--copper-bulbs", action="store_true", help="Use 1.21+ copper bulbs for toggle flip-flops (q <= ~q)")
    pc.add_argument("--clock", action="store_true", help="Attach a safe repeater-loop clock generator for `clk`")
    pc.add_argument("--clock-period", type=int, help="Override clock generator period in redstone ticks (for modded/custom speeds)")
    pc.add_argument("--no-macros", action="store_true", help="Disable hardened macros (adder/ROM/regfile)")
    pc.add_argument("--no-comparators", action="store_true", help="Disable comparator-based gates (NAND/AND only)")
    pc.add_argument("--floorplan", action="store_true", help="Use hierarchical 2D shelf floorplanner with elevated Manhattan routing")
    pc.add_argument("--flat", action="store_true", help="Keep circuit on a single flat floor (disable automatic vertical folding)")
    pc.add_argument("--floors", type=int, help="Force a specific number of vertical floors (odd; even values round up)")
    pc.add_argument("--max-height", type=int, default=DEFAULT_MAX_HEIGHT, help=f"Max Y height for auto vertical folding (default: {DEFAULT_MAX_HEIGHT})")
    pc.add_argument("--pin-order", choices=("auto", "declared"), default="auto", help="Input pin ordering (default: auto-interleave buses)")
    pc.add_argument("--no-default", action="store_true", help=argparse.SUPPRESS)
    pc.set_defaults(func=cmd_compile)

    ps = sub.add_parser("sim", help="Compile and run block-level Minecraft redstone simulation")
    ps.add_argument("input", help="Path to .rsl source file")
    ps.add_argument("-t", "--top", help="Top-level module name")
    ps.add_argument("-s", "--set", action="append", help="Set input port, e.g. -s a=5 -s b=3 (supports 0b/0x)")
    ps.add_argument("-c", "--cycles", type=int, default=0, help="Number of rising clock pulses to simulate")
    ps.add_argument("--clock", default="clk", help="Clock input name for --cycles (default: clk)")
    ps.add_argument("--fold", action="store_true", help="Simulate the vertically folded 3D circuit (slower; defaults to flat)")
    ps.set_defaults(func=cmd_sim)

    pt = sub.add_parser("test", help="Verify an .rsl file against CSV or JSON test vectors (no Python needed)")
    pt.add_argument("input", help="Path to .rsl source file")
    pt.add_argument("vectors", help="Path to .csv or .json test vector file")
    pt.add_argument("-t", "--top", help="Top-level module name")
    pt.add_argument("-P", "--param", action="append", help="Override module parameter, e.g. -P N=8")
    pt.add_argument("-v", "--verbose", action="store_true", help="Print every passing vector")
    pt.add_argument("--no-macros", action="store_true", help="Disable hardened macros")
    pt.add_argument("--no-comparators", action="store_true", help="Disable comparator-based gates")
    pt.add_argument("--fold", action="store_true", help="Test the vertically folded 3D circuit (slower; defaults to flat)")
    pt.set_defaults(func=cmd_test)

    ptm = sub.add_parser("timing", help="Analyze worst-case propagation delay & safe clock period (in redstone ticks)")
    ptm.add_argument("input", help="Path to .rsl source file")
    ptm.add_argument("-t", "--top", help="Top-level module name")
    ptm.add_argument("-P", "--param", action="append", help="Override module parameter, e.g. -P N=8")
    ptm.add_argument("--margin", type=int, default=2, help="Safety margin in redstone ticks per half-period (default: 2)")
    ptm.add_argument("--no-panels", action="store_true", help="Omit pin panels")
    ptm.add_argument("--no-macros", action="store_true", help="Disable hardened macros")
    ptm.add_argument("--no-comparators", action="store_true", help="Disable comparator-based gates")
    ptm.add_argument("--flat", action="store_true", help="Measure timing on the flat single-floor layout")
    ptm.add_argument("--floors", type=int, help="Force a specific number of vertical floors")
    ptm.add_argument("--max-height", type=int, default=DEFAULT_MAX_HEIGHT, help=f"Max Y height for auto folding (default: {DEFAULT_MAX_HEIGHT})")
    ptm.set_defaults(func=cmd_timing)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RSLError as exc:
        print(f"compile error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
