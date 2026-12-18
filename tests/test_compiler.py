"""End-to-end tests: RSL -> compile -> 3D redstone grid -> block-level Minecraft simulation & export."""

from __future__ import annotations

import random
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.elaborate import Elaborator, load_modules_from_file, load_modules_from_source
from src.export_litematic import build_litematic_bytes, decode_region_blocks, read_litematic
from src.export_mcfunction import build_mcfunction, split_mcfunction, write_datapack_zip
from src.export_schem import build_schem_bytes, read_schem
from src.export_viewer import build_viewer_html
from src.floorplan import floorplan_module
from src.fold import fold_netlist
from src.layout import CompiledCircuit, layout_netlist
from src.lexer import RSLError
from src.optimize import optimize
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
from src.world import comparator, repeater

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def compile_source(source: str, top: str | None = None, baseplate: bool = False) -> CompiledCircuit:
    mods = load_modules_from_source(source)
    nl = Elaborator(mods).elaborate(top_name=top)
    ordered, _ = optimize(nl)
    circuit = layout_netlist(nl, ordered, add_baseplate=baseplate)
    drc = circuit.world.drc_check()
    assert not drc, f"DRC failed: {drc[:5]}"
    return circuit


def compile_example(name: str, top: str | None = None, baseplate: bool = False) -> CompiledCircuit:
    mods = load_modules_from_file(EXAMPLES / name)
    nl = Elaborator(mods).elaborate(top_name=top)
    ordered, _ = optimize(nl)
    circuit = layout_netlist(nl, ordered, add_baseplate=baseplate)
    drc = circuit.world.drc_check()
    assert not drc, f"DRC failed for {name}: {drc[:5]}"
    return circuit


class TestRedstoneRSL(unittest.TestCase):
    def test_repeater_facing_convention(self) -> None:
        # In Minecraft Java DiodeBlock, facing points opposite to signal flow
        self.assertEqual(repeater("east").prop("facing"), "west")
        self.assertEqual(repeater("west").prop("facing"), "east")
        self.assertEqual(repeater("south").prop("facing"), "north")
        self.assertEqual(repeater("north").prop("facing"), "south")
        self.assertEqual(comparator("east", mode="subtract").prop("facing"), "west")
        self.assertEqual(comparator("east", mode="subtract").prop("mode"), "subtract")

    def test_half_adder_exhaustive(self) -> None:
        c = compile_example("half_adder.rsl")
        self.assertEqual(c.height, 6)
        sim = RedstoneSimulator(c)
        for a in (0, 1):
            for b in (0, 1):
                sim.set_inputs(a=a, b=b)
                sim.run_until_stable()
                self.assertEqual(sim.get_output("sum"), a ^ b, f"a={a} b={b}")
                self.assertEqual(sim.get_output("carry"), a & b, f"a={a} b={b}")

    def test_full_adder_exhaustive(self) -> None:
        c = compile_example("full_adder.rsl")
        sim = RedstoneSimulator(c)
        for a in (0, 1):
            for b in (0, 1):
                for cin in (0, 1):
                    sim.set_inputs(a=a, b=b, cin=cin)
                    sim.run_until_stable()
                    total = a + b + cin
                    self.assertEqual(sim.get_output("sum"), total & 1, f"{a},{b},{cin}")
                    self.assertEqual(sim.get_output("cout"), (total >> 1) & 1, f"{a},{b},{cin}")

    def test_adder4(self) -> None:
        c = compile_example("adder4.rsl")
        sim = RedstoneSimulator(c)
        rng = random.Random(42)
        cases = [(0, 0, 0), (15, 15, 1), (15, 0, 1), (0, 15, 1), (7, 8, 1), (5, 10, 0)]
        cases += [(rng.randrange(16), rng.randrange(16), rng.randrange(2)) for _ in range(40)]
        for a, b, cin in cases:
            sim.set_inputs(a=a, b=b, cin=cin)
            sim.run_until_stable()
            total = a + b + cin
            self.assertEqual(sim.get_output("sum"), total & 0xF, f"{a}+{b}+{cin}")
            self.assertEqual(sim.get_output("cout"), (total >> 4) & 1, f"{a}+{b}+{cin}")

    def test_alu4(self) -> None:
        c = compile_example("alu4.rsl")
        sim = RedstoneSimulator(c)
        cases = [
            (0, 0), (5, 3), (3, 5), (15, 1), (10, 10), (0xF, 0xA), (7, 12), (8, 8)
        ]
        for a, b in cases:
            for op in range(4):
                sim.set_inputs(a=a, b=b, op=op)
                sim.run_until_stable()
                expected = [
                    (a + b) & 0xF,
                    (a - b) & 0xF,
                    a & b,
                    a ^ b,
                ][op]
                self.assertEqual(sim.get_output("out"), expected, f"a={a} b={b} op={op}")
                self.assertEqual(sim.get_output("zero"), int(expected == 0), f"a={a} b={b} op={op}")

    def test_comparator4(self) -> None:
        c = compile_example("comparator4.rsl")
        sim = RedstoneSimulator(c)
        for a, b in [(0, 0), (0, 1), (1, 0), (15, 15), (7, 8), (8, 7), (15, 0), (0, 15), (9, 9)]:
            sim.set_inputs(a=a, b=b)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("eq"), int(a == b), f"{a} vs {b}")
            self.assertEqual(sim.get_output("lt"), int(a < b), f"{a} vs {b}")
            self.assertEqual(sim.get_output("gt"), int(a > b), f"{a} vs {b}")

    def test_seg7_hex_exhaustive(self) -> None:
        # Standard active-high 7-segment hex encoding (bit 0=a .. bit 6=g)
        expected = [
            0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07,
            0x7F, 0x6F, 0x77, 0x7C, 0x39, 0x5E, 0x79, 0x71,
        ]
        c = compile_example("seg7.rsl")
        sim = RedstoneSimulator(c)
        names = ("a", "b", "c", "d", "e", "f", "g")
        for val, exp in enumerate(expected):
            sim.set_input("x", val)
            sim.run_until_stable()
            got = sum((sim.get_output(n) << i) for i, n in enumerate(names))
            self.assertEqual(got, exp, f"hex {val:X}: got {got:07b} expected {exp:07b}")

    def test_panels_and_signs(self) -> None:
        c = compile_example("half_adder.rsl", baseplate=True)
        # 2 input signs + 2 output signs + 2 header signs = 6
        self.assertEqual(len(c.world.signs), 6)
        # Verify levers are wall-mounted facing west
        for p in c.input_pins:
            b = c.world.get(p.x, p.y, p.z)
            self.assertEqual(b.prop("face"), "wall")
            self.assertEqual(b.prop("facing"), "west")

        # .schem BlockEntities round-trip
        nbt = read_schem(build_schem_bytes(c))
        bes = nbt["BlockEntities"]
        assert isinstance(bes, list)
        self.assertEqual(len(bes), 6)
        for be in bes:
            self.assertEqual(be["Id"], "minecraft:sign")
            self.assertEqual(len(be["Pos"]), 3)
            self.assertEqual(be["is_waxed"], 1)
            self.assertEqual(len(be["front_text"]["messages"]), 4)

        # .mcfunction includes # Signs section with front_text NBT
        mcf = build_mcfunction(c)
        self.assertIn("# Signs", mcf)
        self.assertIn("minecraft:oak_wall_sign", mcf)
        self.assertIn("front_text:", mcf)
        self.assertIn("sum", mcf)

        # --no-panels produces 0 signs and floor levers
        mods = load_modules_from_file(EXAMPLES / "half_adder.rsl")
        nl = Elaborator(mods).elaborate()
        ordered, _ = optimize(nl)
        c_np = layout_netlist(nl, ordered, add_baseplate=False, add_panels=False)
        self.assertEqual(len(c_np.world.signs), 0)
        self.assertEqual(c_np.world.get(c_np.input_pins[0].x, c_np.input_pins[0].y, c_np.input_pins[0].z).prop("face"), "floor")

    def test_adder4_fast_macro_exhaustive(self) -> None:
        c = compile_example("adder4_fast.rsl", baseplate=True)
        self.assertEqual(c.num_macros, 1)
        sim = RedstoneSimulator(c)
        for a in range(16):
            for b in range(16):
                for cin in (0, 1):
                    sim.set_inputs(a=a, b=b, cin=cin)
                    sim.run_until_stable()
                    tot = a + b + cin
                    self.assertEqual(sim.get_output("sum"), tot & 0xF, f"{a}+{b}+{cin}")
                    self.assertEqual(sim.get_output("cout"), tot >> 4, f"{a}+{b}+{cin}")

    def test_seg7_rom_macro_exhaustive(self) -> None:
        expected = [
            0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07,
            0x7F, 0x6F, 0x77, 0x7C, 0x39, 0x5E, 0x79, 0x71,
        ]
        c = compile_example("seg7_rom.rsl", baseplate=True)
        self.assertEqual(c.num_macros, 1)
        sim = RedstoneSimulator(c)
        names = ("a", "b", "c", "d", "e", "f", "g")
        for val, exp in enumerate(expected):
            sim.set_input("x", val)
            sim.run_until_stable()
            got = sum((sim.get_output(n) << i) for i, n in enumerate(names))
            self.assertEqual(got, exp, f"rom hex {val:X}: got {got:07b} expected {exp:07b}")

    def test_regfile4x4_macro(self) -> None:
        c = compile_example("regfile4x4.rsl", baseplate=True)
        self.assertEqual(c.num_macros, 1)
        sim = RedstoneSimulator(c)
        sim.run_until_stable()
        for r in range(4):
            sim.set_input("raddr", r)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("rdata"), 0)

        vals = [0xA, 0x5, 0xF, 0x3]
        for r, v in enumerate(vals):
            sim.set_inputs(we=1, waddr=r, wdata=v, clk=0)
            sim.run_until_stable()
            sim.set_input("clk", 1)
            sim.run_until_stable()
            sim.set_input("clk", 0)
            sim.run_until_stable()

        # we=0 must hold stored value
        sim.set_inputs(we=0, waddr=0, wdata=0x0)
        sim.run_until_stable()
        sim.set_input("clk", 1)
        sim.run_until_stable()
        sim.set_input("clk", 0)
        sim.run_until_stable()

        for r, v in enumerate(vals):
            sim.set_input("raddr", r)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("rdata"), v, f"reg {r}")

    def test_match_expression_and_rom_fallback(self) -> None:
        src = """
        module dec(op[2]) -> y[3] {
            y = match (op) {
                2'd0: 3'd1,
                2'd1, 2'd2: 3'd5,
                _: 3'd7,
            };
        }
        """
        c = compile_source(src)
        sim = RedstoneSimulator(c)
        for op, exp in [(0, 1), (1, 5), (2, 5), (3, 7)]:
            sim.set_input("op", op)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("y"), exp, f"op={op}")

        # ROM with --no-macros fallback
        mods = load_modules_from_file(EXAMPLES / "seg7_rom.rsl")
        nl = Elaborator(mods, use_macros=False).elaborate()
        ordered, _ = optimize(nl)
        c_nm = layout_netlist(nl, ordered, add_baseplate=False)
        self.assertEqual(c_nm.num_macros, 0)
        sim_nm = RedstoneSimulator(c_nm)
        sim_nm.set_input("x", 0xA)
        sim_nm.run_until_stable()
        names = ("a", "b", "c", "d", "e", "f", "g")
        got = sum((sim_nm.get_output(n) << i) for i, n in enumerate(names))
        self.assertEqual(got, 0x77)

    def test_datapack_auto_split(self) -> None:
        c = compile_example("full_adder.rsl", baseplate=True)
        mcf = build_mcfunction(c)
        parts = split_mcfunction(mcf, "full_adder", max_cmds=40)
        self.assertGreater(len(parts), 1)
        self.assertEqual(parts[0][0], "full_adder.mcfunction")
        self.assertIn("schedule function rsl:full_adder_p1 1t", parts[0][1])
        self.assertNotIn("schedule function", parts[-1][1])

        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "fa_split.zip"
            n = write_datapack_zip(c, zp, max_cmds=40)
            self.assertEqual(n, len(parts))
            with zipfile.ZipFile(zp) as zf:
                for fname, _ in parts:
                    self.assertIn(f"data/rsl/function/{fname}", zf.namelist())

    def test_floorplan_hierarchical(self) -> None:
        src = """
        module inv1(a) -> y { y = ~a; }
        module inv2(a) -> y { y = ~a; }
        module top(x) -> z {
            wire t;
            t = inv1(x);
            z = inv2(t);
        }
        """
        mods = load_modules_from_source(src)
        c = floorplan_module(mods, top_name="top", add_baseplate=False)
        self.assertEqual(c.world.drc_check(), [])
        mod_signs = sorted(s.lines[1] for s in c.world.signs.values() if s.lines[0] == "[MODULE]")
        self.assertEqual(mod_signs, ["INV1_0", "INV2_1"])
        sim = RedstoneSimulator(c)
        for x in (0, 1):
            sim.set_input("x", x)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("z"), x)

    def test_generics_and_for_loop(self) -> None:
        mods = load_modules_from_file(EXAMPLES / "adder_n.rsl")
        nl = Elaborator(mods).elaborate(params={"N": 6})
        ordered, _ = optimize(nl)
        c = layout_netlist(nl, ordered, add_baseplate=False)
        self.assertEqual(c.world.drc_check(), [])
        sim = RedstoneSimulator(c)
        for a, b, cin in [(0, 0, 0), (25, 17, 1), (63, 1, 0), (63, 63, 1)]:
            sim.set_inputs(a=a, b=b, cin=cin)
            sim.run_until_stable()
            tot = a + b + cin
            self.assertEqual(sim.get_output("sum"), tot & 0x3F)
            self.assertEqual(sim.get_output("cout"), tot >> 6)

    def test_csv_and_json_vector_runner(self) -> None:
        vdir = EXAMPLES / "vectors"
        for rsl, vec in [
            ("adder4_fast.rsl", "adder4.csv"),
            ("seg7_rom.rsl", "seg7.csv"),
            ("counter4.rsl", "counter4.json"),
            ("pc.rsl", "pc.json"),
        ]:
            c = compile_example(rsl, baseplate=False)
            res = run_vectors(c, vdir / vec)
            self.assertEqual(res.failed, 0, f"{rsl} vs {vec}: {res.failures}")
            self.assertGreater(res.passed, 0)

    def test_cpu_examples_shifter_lfsr_dual_rf(self) -> None:
        # barrel_shifter4
        c = compile_example("barrel_shifter4.rsl")
        sim = RedstoneSimulator(c)
        for mode, amt, x, exp in [
            (0, 1, 0b0101, 0b1010), (0, 2, 0b0011, 0b1100),
            (1, 1, 0b1010, 0b0101), (1, 3, 0b1000, 0b0001),
            (2, 1, 0b1001, 0b0011), (3, 1, 0b1001, 0b1100),
        ]:
            sim.set_inputs(x=x, amt=amt, mode=mode)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("y"), exp, f"m={mode} a={amt} x={x:04b}")

        # lfsr4 (taps x^4 + x^3 + 1, period 15 starting from 0001)
        c = compile_example("lfsr4.rsl")
        sim = RedstoneSimulator(c)
        sim.set_inputs(rst=1, en=0, clk=0); sim.run_until_stable()
        sim.set_input("clk", 1); sim.run_until_stable()
        sim.set_input("clk", 0); sim.run_until_stable()
        seen = [sim.get_output("q")]
        self.assertEqual(seen[0], 1)
        sim.set_inputs(rst=0, en=1); sim.run_until_stable()
        for _ in range(14):
            sim.set_input("clk", 1); sim.run_until_stable()
            sim.set_input("clk", 0); sim.run_until_stable()
            seen.append(sim.get_output("q"))
        self.assertEqual(len(set(seen)), 15)

        # dual_regfile4x4
        c = compile_example("dual_regfile4x4.rsl")
        sim = RedstoneSimulator(c)
        for r, v in [(0, 0x3), (2, 0xC)]:
            sim.set_inputs(we=1, waddr=r, wdata=v, clk=0); sim.run_until_stable()
            sim.set_input("clk", 1); sim.run_until_stable()
            sim.set_input("clk", 0); sim.run_until_stable()
        sim.set_inputs(we=0, raddr1=0, raddr2=2); sim.run_until_stable()
        self.assertEqual(sim.get_output("rdata1"), 0x3)
        self.assertEqual(sim.get_output("rdata2"), 0xC)

    def test_seg7_standing_display_and_front_panel_and_timing(self) -> None:
        expected = [
            0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07,
            0x7F, 0x6F, 0x77, 0x7C, 0x39, 0x5E, 0x79, 0x71,
        ]
        c = compile_example("seg7_rom.rsl", baseplate=True)
        lamp_map = attach_seg7_display(c, add_baseplate=True)
        self.assertEqual(c.world.drc_check(), [])
        sim = RedstoneSimulator(c)
        for val, exp in enumerate(expected):
            sim.set_input("x", val)
            sim.run_until_stable()
            for i, ch in enumerate("abcdefg"):
                want = bool((exp >> i) & 1)
                for pos in lamp_map[ch]:
                    self.assertEqual(sim.lamp_lit[pos], want, f"hex {val:X} seg {ch} at {pos}")

        c2 = compile_example("half_adder.rsl", baseplate=True)
        mir = attach_front_panel(c2, add_baseplate=True)
        self.assertEqual(c2.world.drc_check(), [])
        sim2 = RedstoneSimulator(c2)
        for a in (0, 1):
            for b in (0, 1):
                sim2.set_inputs(a=a, b=b)
                sim2.run_until_stable()
                self.assertEqual(sim2.lamp_lit[mir["sum"]], bool(a ^ b))
                self.assertEqual(sim2.lamp_lit[mir["carry"]], bool(a & b))

        c3 = compile_example("counter4.rsl", baseplate=False)
        tr = analyze_timing(c3)
        self.assertGreater(tr.critical_path_rt, 0)
        self.assertGreaterEqual(tr.recommended_period_rt, 8)
        run_pos = attach_clock_generator(c3, tr.recommended_half_period_rt, add_baseplate=True)
        self.assertIsNotNone(run_pos)
        self.assertEqual(c3.world.drc_check(), [])

    def test_clock_generator(self) -> None:
        nl = Elaborator(load_modules_from_file(EXAMPLES / "counter4.rsl")).elaborate()
        ord_n, _ = optimize(nl)

        variants = [
            ("flat_panels", layout_netlist(nl, ord_n, add_baseplate=True, add_panels=True), None),
            ("folded_panels", fold_netlist(nl, ord_n, add_baseplate=True, add_panels=True), None),
            ("flat_nopanels", layout_netlist(nl, ord_n, add_baseplate=True, add_panels=False), None),
            ("min_half4", layout_netlist(nl, ord_n, add_baseplate=True, add_panels=True), 4),
        ]

        for label, c, force_half in variants:
            with self.subTest(variant=label):
                half = force_half if force_half is not None else analyze_timing(c).recommended_half_period_rt
                run_pos = attach_clock_generator(c, half, add_baseplate=True)
                self.assertIsNotNone(run_pos)
                assert run_pos is not None
                self.assertEqual(c.world.drc_check(), [])

                sim = RedstoneSimulator(c)
                sim.run_until_stable()
                self.assertEqual(sim.get_output("count"), 0)

                # Manual clk lever still single-steps while Run lever is OFF
                sim.set_inputs(en=1, rst=0)
                sim.run_until_stable()
                sim.set_input("clk", 1)
                sim.run_until_stable()
                sim.set_input("clk", 0)
                sim.run_until_stable()
                self.assertEqual(sim.get_output("count"), 1)

                # Flip Run lever ON -> autonomous oscillation advances count (only test full counting at safe period)
                sim.set_lever(run_pos, True)
                changed_steps = 0
                for _ in range(3 * 2 * max(half, analyze_timing(c).recommended_half_period_rt) + 60):
                    if sim.step():
                        changed_steps += 1
                self.assertGreaterEqual(changed_steps, 6)
                if force_half is None:
                    self.assertGreaterEqual(sim.get_output("count"), 3)

                # Flip Run lever OFF -> halts cleanly and stays stable
                sim.set_lever(run_pos, False)
                halt_ticks = sim.run_until_stable(max_ticks=400)
                self.assertLess(halt_ticks, 400)
                frozen = sim.get_output("count")
                for _ in range(2 * half + 10):
                    self.assertFalse(sim.step())
                self.assertEqual(sim.get_output("count"), frozen)

        # Front-panel + clock together must also pass DRC cleanly
        c_fp = layout_netlist(nl, ord_n, add_baseplate=True, add_panels=True)
        attach_front_panel(c_fp, add_baseplate=True)
        attach_clock_generator(c_fp, 12, add_baseplate=True)
        self.assertEqual(c_fp.world.drc_check(), [])

    def test_hybrid_floorplan_glue(self) -> None:
        src = """
        module inv1(a) -> y { y = ~a; }
        module top(x) -> z {
            wire t;
            t = inv1(x);
            z = ~t;
        }
        """
        mods = load_modules_from_source(src)
        c = floorplan_module(mods, top_name="top", add_baseplate=False)
        self.assertEqual(c.world.drc_check(), [])
        mod_signs = sorted(s.lines[1] for s in c.world.signs.values() if s.lines[0] == "[MODULE]")
        self.assertEqual(mod_signs, ["GLUE_0", "INV1_1"])
        sim = RedstoneSimulator(c)
        for x in (0, 1):
            sim.set_input("x", x)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("z"), x)

    def test_cpu4_fibonacci(self) -> None:
        c = compile_example("cpu4.rsl", baseplate=False)
        res = run_vectors(c, EXAMPLES / "vectors" / "cpu4.json")
        self.assertEqual(res.failed, 0, f"cpu4 failed: {res.failures}")
        self.assertEqual(res.passed, 15)

    def test_copper_bulb_tff(self) -> None:
        src = """
        module tff(clk) -> q {
            reg s;
            s <= ~s @ clk;
            q = s;
        }
        """
        mods = load_modules_from_source(src)
        nl = Elaborator(mods).elaborate()
        ordered, _ = optimize(nl)
        c = layout_netlist(nl, ordered, add_baseplate=False, use_copper_bulbs=True)
        self.assertEqual(c.world.drc_check(), [])
        bulbs = [b for b in c.world.blocks.values() if b.name == "minecraft:copper_bulb"]
        self.assertEqual(len(bulbs), 1)
        sim = RedstoneSimulator(c)
        sim.run_until_stable()
        self.assertEqual(sim.get_output("q"), 0)
        for exp in (1, 0, 1, 0):
            sim.set_input("clk", 1); sim.run_until_stable()
            self.assertEqual(sim.get_output("q"), exp)
            sim.set_input("clk", 0); sim.run_until_stable()
            self.assertEqual(sim.get_output("q"), exp)

    def test_2x2_and_bargraph_displays(self) -> None:
        # 2x2 display on adder4_fast (uses sum[0..3])
        c = compile_example("adder4_fast.rsl", baseplate=True)
        lm = attach_2x2_display(c, add_baseplate=True)
        self.assertEqual(c.world.drc_check(), [])
        sim = RedstoneSimulator(c)
        sim.set_inputs(a=0b0101, b=0b0000, cin=0); sim.run_until_stable()
        self.assertTrue(sim.lamp_lit[lm["p0"][0]])
        self.assertFalse(sim.lamp_lit[lm["p1"][0]])
        self.assertTrue(sim.lamp_lit[lm["p2"][0]])
        self.assertFalse(sim.lamp_lit[lm["p3"][0]])

        # bargraph display on adder4_fast (uses sum[0..3], 3 lamps per bar)
        c2 = compile_example("adder4_fast.rsl", baseplate=True)
        bg = attach_bargraph_display(c2, add_baseplate=True)
        self.assertEqual(c2.world.drc_check(), [])
        sim2 = RedstoneSimulator(c2)
        sim2.set_inputs(a=0b1010, b=0b0000, cin=0); sim2.run_until_stable()
        self.assertEqual([all(sim2.lamp_lit[p] for p in bg[f"b{i}"]) for i in range(4)], [False, True, False, True])

    def test_mux4(self) -> None:
        c = compile_example("mux4.rsl")
        sim = RedstoneSimulator(c)
        vals = (0, 1, 2, 3)
        for sel in range(4):
            sim.set_inputs(d0=vals[0], d1=vals[1], d2=vals[2], d3=vals[3], sel=sel)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("out"), vals[sel])

    def test_toggle_ff(self) -> None:
        c = compile_example("toggle.rsl")
        self.assertEqual(c.height, 11)
        sim = RedstoneSimulator(c)
        sim.run_until_stable()
        self.assertEqual(sim.get_output("q"), 0)

        for expected in [1, 0, 1, 0, 1]:
            sim.set_input("clk", 1)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("q"), expected, "on rising edge")
            # Falling edge must NOT change q
            sim.set_input("clk", 0)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("q"), expected, "must hold on falling edge")

        # Synchronous reset
        sim.set_input("rst", 1)
        sim.run_until_stable()
        self.assertEqual(sim.get_output("q"), 1, "rst is synchronous")
        sim.set_input("clk", 1)
        sim.run_until_stable()
        self.assertEqual(sim.get_output("q"), 0, "cleared on rising edge")
        sim.set_inputs(clk=0, rst=0)
        sim.run_until_stable()
        self.assertEqual(sim.get_output("q"), 0)

    def test_counter4(self) -> None:
        c = compile_example("counter4.rsl")
        sim = RedstoneSimulator(c)
        sim.set_inputs(clk=0, rst=0, en=1)
        sim.run_until_stable()
        self.assertEqual(sim.get_output("count"), 0)

        for step in range(1, 18):
            sim.set_input("clk", 1)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("count"), step % 16, f"step {step}")
            sim.set_input("clk", 0)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("count"), step % 16, f"hold step {step}")

        # Disable enable -> must hold at 1
        sim.set_input("en", 0)
        sim.run_until_stable()
        sim.set_input("clk", 1)
        sim.run_until_stable()
        self.assertEqual(sim.get_output("count"), 1)
        sim.set_input("clk", 0)
        sim.run_until_stable()

        # Reset -> 0
        sim.set_input("rst", 1)
        sim.run_until_stable()
        sim.set_input("clk", 1)
        sim.run_until_stable()
        self.assertEqual(sim.get_output("count"), 0)

    def test_shift_register_and_dff_builtin(self) -> None:
        src = """
        module shift3(clk, din) -> q[3] {
            reg s[3] @ clk;
            s[0] <= din;
            s[1] <= s[0];
            s[2] <= s[1];
            q = s;
        }
        """
        c = compile_source(src)
        sim = RedstoneSimulator(c)
        sim.run_until_stable()
        seq = [(1, 0b001), (0, 0b010), (1, 0b101), (1, 0b011), (0, 0b110), (0, 0b100), (0, 0b000)]
        for din, expected in seq:
            sim.set_input("din", din)
            sim.run_until_stable()
            sim.set_input("clk", 1)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("q"), expected)
            sim.set_input("clk", 0)
            sim.run_until_stable()

    def test_constants_aliases_and_slicing(self) -> None:
        src = """
        module misc(a[4]) -> (z, o, dup1, dup2, passthru, swp[4], sh[4], neg[4]) {
            wire inv;
            z = 0;
            o = 1;
            dup1 = inv;
            dup2 = inv;
            inv = ~a[0];
            passthru = a[2];
            swp = {a[1:0], a[3:2]};
            sh = a << 1;
            neg = -a;
        }
        """
        c = compile_source(src)
        sim = RedstoneSimulator(c)
        for a in (0, 1, 5, 10, 15):
            sim.set_input("a", a)
            sim.run_until_stable()
            self.assertEqual(sim.get_output("z"), 0)
            self.assertEqual(sim.get_output("o"), 1)
            self.assertEqual(sim.get_output("dup1"), (~a) & 1)
            self.assertEqual(sim.get_output("dup2"), (~a) & 1)
            self.assertEqual(sim.get_output("passthru"), (a >> 2) & 1)
            self.assertEqual(sim.get_output("swp"), ((a & 3) << 2) | (a >> 2))
            self.assertEqual(sim.get_output("sh"), (a << 1) & 0xF)
            self.assertEqual(sim.get_output("neg"), (-a) & 0xF)

    def test_comparator_gates_used_and_fallback(self) -> None:
        # ANDN (a & ~b), XOR, XNOR, MUX should all use comparators when enabled
        src = """
        module cmp_ops(a, b, s) -> (an, xr, xn, mx) {
            an = a & ~b;
            xr = a ^ b;
            xn = a ~^ b;
            mx = s ? a : b;
        }
        """
        c = compile_source(src)
        self.assertGreater(c.num_comparators, 0)
        sim = RedstoneSimulator(c)
        for a in (0, 1):
            for b in (0, 1):
                for s in (0, 1):
                    sim.set_inputs(a=a, b=b, s=s)
                    sim.run_until_stable()
                    self.assertEqual(sim.get_output("an"), a & (1 - b), f"{a},{b},{s}")
                    self.assertEqual(sim.get_output("xr"), a ^ b, f"{a},{b},{s}")
                    self.assertEqual(sim.get_output("xn"), (a ^ b) ^ 1, f"{a},{b},{s}")
                    self.assertEqual(sim.get_output("mx"), a if s else b, f"{a},{b},{s}")

        # Verify --no-comparators produces 0 comparators and still matches truth table
        mods = load_modules_from_source(src)
        nl = Elaborator(mods, use_comparators=False).elaborate()
        ordered, _ = optimize(nl)
        c_nc = layout_netlist(nl, ordered, add_baseplate=False)
        self.assertEqual(c_nc.num_comparators, 0)
        sim_nc = RedstoneSimulator(c_nc)
        sim_nc.set_inputs(a=1, b=0, s=1)
        sim_nc.run_until_stable()
        self.assertEqual(sim_nc.get_outputs(), {"an": 1, "xr": 1, "xn": 0, "mx": 1})

    def test_cycle_detection(self) -> None:
        src = """
        module bad(x) -> y {
            wire a;
            wire b;
            a = ~b;
            b = a & x;
            y = a;
        }
        """
        with self.assertRaises(RSLError):
            compile_source(src)

    def test_exporters(self) -> None:
        c = compile_example("full_adder.rsl", baseplate=True)

        # .schem round-trip
        raw = build_schem_bytes(c)
        nbt = read_schem(raw)
        self.assertEqual(nbt["Version"], 2)
        self.assertEqual(nbt["Width"], c.width)
        self.assertEqual(nbt["Height"], c.height)
        self.assertEqual(nbt["Length"], c.length)
        palette = nbt["Palette"]
        assert isinstance(palette, dict)
        self.assertEqual(palette["minecraft:air"], 0)
        self.assertEqual(nbt["PaletteMax"], len(palette))
        # Verify decoded varint count matches W*H*L
        bdata = nbt["BlockData"]
        assert isinstance(bdata, bytes)
        count = 0
        i = 0
        while i < len(bdata):
            val = 0
            shift = 0
            while True:
                b = bdata[i]
                i += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            self.assertLess(val, len(palette))
            count += 1
        self.assertEqual(count, c.width * c.height * c.length)

        # .mcfunction ordering
        mcf = build_mcfunction(c)
        self.assertIn("fill ~0 ~0 ~0", mcf)
        idx_solid = mcf.index("# Support & opaque blocks")
        idx_wire = mcf.index("# Redstone wire, repeaters, and levers")
        idx_torch = mcf.index("# Redstone torches")
        self.assertLess(idx_solid, idx_wire)
        self.assertLess(idx_wire, idx_torch)

        # datapack zip
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "fa.zip"
            write_datapack_zip(c, zp)
            with zipfile.ZipFile(zp) as zf:
                names = set(zf.namelist())
                self.assertIn("pack.mcmeta", names)
                self.assertIn("data/rsl/function/full_adder.mcfunction", names)

        # HTML viewer
        html = build_viewer_html(c)
        self.assertIn("full_adder", html)
        self.assertIn("redstone_lamp", html)

    def test_vertical_folding(self) -> None:
        def compile_folded(fn: str, floors: int | None = None, baseplate: bool = False) -> CompiledCircuit:
            nl = Elaborator(load_modules_from_file(EXAMPLES / fn)).elaborate()
            ord_n, _ = optimize(nl)
            return fold_netlist(nl, ord_n, floors=floors, add_baseplate=baseplate)

        # Combinational: adder4 auto-folds into a compact cube and supports --front-panel
        c_add = compile_folded("adder4.rsl")
        self.assertEqual(c_add.world.drc_check(), [])
        self.assertGreaterEqual(c_add.fold_meta["floors"], 3)
        self.assertLess(c_add.width, 80)
        res_add = run_vectors(c_add, EXAMPLES / "vectors" / "adder4.csv")
        self.assertEqual(res_add.failed, 0, res_add.failures)

        mirrored = attach_front_panel(c_add, add_baseplate=False)
        self.assertEqual(c_add.world.drc_check(), [])
        sim = RedstoneSimulator(c_add)
        sim.set_inputs(a=7, b=6, cin=0); sim.run_until_stable()
        self.assertTrue(sim.lamp_lit[mirrored["sum[0]"]])
        self.assertFalse(sim.lamp_lit[mirrored["sum[1]"]])
        self.assertTrue(sim.lamp_lit[mirrored["sum[2]"]])
        self.assertTrue(sim.lamp_lit[mirrored["sum[3]"]])

        # Explicit --floors override (even rounds up to odd)
        c_add3 = compile_folded("adder4.rsl", floors=2)
        self.assertEqual(c_add3.world.drc_check(), [])
        self.assertEqual(c_add3.fold_meta["floors"], 3)
        self.assertEqual(run_vectors(c_add3, EXAMPLES / "vectors" / "adder4.csv").failed, 0)

        # Combinational with ROM/mux: seg7 and alu4
        c_seg = compile_folded("seg7.rsl")
        self.assertEqual(c_seg.world.drc_check(), [])
        self.assertEqual(run_vectors(c_seg, EXAMPLES / "vectors" / "seg7.csv").failed, 0)

        c_alu = compile_folded("alu4.rsl")
        self.assertEqual(c_alu.world.drc_check(), [])
        self.assertGreaterEqual(c_alu.fold_meta["floors"], 3)
        sim_a = RedstoneSimulator(c_alu)
        for a, b, op, exp in [(10, 3, 0, 13), (10, 3, 1, 7), (10, 3, 2, 2), (10, 3, 3, 9), (5, 5, 1, 0)]:
            sim_a.set_inputs(a=a, b=b, op=op); sim_a.run_until_stable()
            self.assertEqual(sim_a.get_output("out"), exp, f"a={a} b={b} op={op}")

        # Sequential: counter4 & pc & dual_regfile4x4
        for fn, vec in (("counter4.rsl", "counter4.json"), ("pc.rsl", "pc.json")):
            c_seq = compile_folded(fn)
            self.assertEqual(c_seq.world.drc_check(), [])
            self.assertGreaterEqual(c_seq.fold_meta["floors"], 3)
            res = run_vectors(c_seq, EXAMPLES / "vectors" / vec)
            self.assertEqual(res.failed, 0, f"{fn}: {res.failures}")

        c_rf = compile_folded("dual_regfile4x4.rsl")
        self.assertEqual(c_rf.world.drc_check(), [])
        self.assertGreaterEqual(c_rf.fold_meta["floors"], 3)
        sim_rf = RedstoneSimulator(c_rf)
        sim_rf.run_until_stable()
        sim_rf.set_inputs(we=1, waddr=2, wdata=9, raddr1=2, raddr2=0, clk=0); sim_rf.run_until_stable()
        sim_rf.set_input("clk", 1); sim_rf.run_until_stable()
        sim_rf.set_input("clk", 0); sim_rf.run_until_stable()
        sim_rf.set_input("we", 0); sim_rf.run_until_stable()
        self.assertEqual(sim_rf.get_output("rdata1"), 9)
        self.assertEqual(sim_rf.get_output("rdata2"), 0)

        # Full 11-floor cpu4 Fibonacci + standing 7-segment display
        c_cpu = compile_folded("cpu4.rsl", baseplate=True)
        self.assertEqual(c_cpu.world.drc_check(), [])
        self.assertGreaterEqual(c_cpu.fold_meta["floors"], 5)
        self.assertLess(c_cpu.width, 250)
        res_cpu = run_vectors(c_cpu, EXAMPLES / "vectors" / "cpu4.json")
        self.assertEqual(res_cpu.failed, 0, res_cpu.failures)
        self.assertEqual(res_cpu.passed, 15)
        lm = attach_seg7_display(c_cpu, add_baseplate=True)
        self.assertEqual(c_cpu.world.drc_check(), [])
        self.assertEqual(set(lm.keys()), set("abcdefg"))

    def test_litematic_exporter(self) -> None:
        from src.simulator import simulate_steady_state
        from src.world import SMOOTH_STONE, World, wire

        # Single-ended dust extends straight to the opposite side (vanilla 1.16+)
        w = World()
        w.set(0, 0, 0, SMOOTH_STONE); w.set(1, 0, 0, SMOOTH_STONE)
        w.set(0, 1, 0, wire()); w.set(1, 1, 0, wire())
        self.assertEqual(w.wire_connections(0, 1, 0), {"north": "none", "south": "none", "east": "side", "west": "side"})

        # Round-trip both flat combinational and folded sequential circuits (raw & settled)
        nl_cnt = Elaborator(load_modules_from_file(EXAMPLES / "counter4.rsl")).elaborate()
        ord_cnt, _ = optimize(nl_cnt)
        c_cnt = fold_netlist(nl_cnt, ord_cnt, add_baseplate=True)

        for c in (compile_example("full_adder.rsl", baseplate=True), c_cnt):
            # 1. Raw (settle=False) matches finalized_block verbatim
            raw_unsettled = build_litematic_bytes(c, timestamp_ms=1700000000000, settle=False)
            nbt_raw = read_litematic(raw_unsettled)
            self.assertEqual(
                decode_region_blocks(nbt_raw["Regions"][c.name]),
                {pos: c.world.finalized_block(*pos) for pos, blk in c.world.blocks.items() if blk.name != "minecraft:air"},
            )

            # 2. Default (settle=True) bakes live steady-state wire power, repeater power/lock, torch lit & comparator TEs
            sim = simulate_steady_state(c)
            raw = build_litematic_bytes(c, timestamp_ms=1700000000000)
            nbt = read_litematic(raw)
            self.assertEqual(nbt["Version"], 6)
            self.assertEqual(nbt["SubVersion"], 1)
            self.assertEqual(nbt["MinecraftDataVersion"], 3700)

            meta = nbt["Metadata"]
            assert isinstance(meta, dict)
            self.assertEqual(meta["Name"], c.name)
            self.assertEqual(meta["RegionCount"], 1)
            self.assertEqual(meta["EnclosingSize"], {"x": c.width, "y": c.height, "z": c.length})
            self.assertEqual(meta["TotalVolume"], c.width * c.height * c.length)

            regions = nbt["Regions"]
            assert isinstance(regions, dict)
            reg = regions[c.name]
            assert isinstance(reg, dict)
            self.assertEqual(reg["Position"], {"x": 0, "y": 0, "z": 0})
            self.assertEqual(reg["Size"], {"x": c.width, "y": c.height, "z": c.length})

            palette = reg["BlockStatePalette"]
            assert isinstance(palette, list)
            self.assertEqual(palette[0], {"Name": "minecraft:air"})

            bits = max(2, (len(palette) - 1).bit_length())
            self.assertEqual(len(reg["BlockStates"]), (c.width * c.height * c.length * bits + 63) // 64)

            decoded = decode_region_blocks(reg)
            expected = {
                pos: sim.settled_block(pos, c.world.finalized_block(*pos))
                for pos, blk in c.world.blocks.items()
                if blk.name != "minecraft:air"
            }
            self.assertEqual(meta["TotalBlocks"], len(expected))
            self.assertEqual(decoded, expected)

            if c is c_cnt:
                self.assertTrue(any(b.name == "minecraft:redstone_wire" and b.prop("power") != "0" for b in decoded.values()))
                self.assertTrue(any(b.name == "minecraft:repeater" and b.prop("powered") == "true" for b in decoded.values()))
                self.assertTrue(any(b.name == "minecraft:repeater" and b.prop("locked") == "true" for b in decoded.values()))
                self.assertTrue(any(b.name in ("minecraft:redstone_torch", "minecraft:redstone_wall_torch") and b.prop("lit") == "false" for b in decoded.values()))

            powered_cmps = {pos: pw for pos, pw in sim.cmp_power.items() if pw > 0}
            tes = reg["TileEntities"]
            assert isinstance(tes, list)
            self.assertEqual(len(tes), len(c.world.signs) + len(powered_cmps))
            te_positions = {(te["x"], te["y"], te["z"]): te for te in tes}
            for pos, sd in c.world.signs.items():
                self.assertIn(pos, te_positions)
                self.assertEqual(te_positions[pos]["id"], "minecraft:sign")
                self.assertEqual(te_positions[pos]["is_waxed"], 1 if sd.waxed else 0)
            for pos, pw in powered_cmps.items():
                self.assertIn(pos, te_positions)
                self.assertEqual(te_positions[pos]["id"], "minecraft:comparator")
                self.assertEqual(te_positions[pos]["OutputSignal"], pw)
            for empty_list in ("Entities", "PendingBlockTicks", "PendingFluidTicks"):
                self.assertEqual(reg[empty_list], [])


if __name__ == "__main__":
    unittest.main()
