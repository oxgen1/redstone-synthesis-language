# RSL (`rslc`)

**Redstone Synthesis Language (RSL)** compiles small, Verilog/Rust-inspired `.rsl` files into **real, working Minecraft 1.21.1 Java Edition redstone** — with zero external Python dependencies (Python 3 stdlib only).

Write combinational logic, ROM tables, counters, ALUs, or a full 4-bit CPU, verify it against a built-in block-level redstone simulator, and export it straight into Minecraft as a **Litematica schematic**, WorldEdit schematic, vanilla datapack, or interactive HTML viewer.  
  
I built this project for fun with my clanker, I have tested Litematica and datapack loading but not WorldEdit or NBT schematics yet. Below is a 4bit CPU running a fibonacci program which outputs to a 7 segment display, loaded from Litematica on 1.21.1!

![4-bit Fibonacci CPU with 7-segment display running in Minecraft](2026-12-18_14.52.33.png)

## What It Does

- **Pure solid-state vanilla redstone** — repeaters, comparators, torches, dust, levers, lamps, and optional 1.21+ copper bulbs. No pistons, no quasi-connectivity, no command blocks.
- **Automatic vertical folding** — long circuits are folded into a multi-story serpentine stack (odd number of alternating floors) so large builds stay close to a cube and fit comfortably inside normal simulation distance.
- **Hardened macros & comparator gates** — automatically uses compact tileable adders, torch-matrix ROMs, register files, and comparator-based logic (`ANDN`, `XOR`, `XNOR`, `MUX`).
- **Built-in panels & displays** — labeled input/output pin walls with glowing waxed signs, optional `--front-panel` mirroring, `--display seg7|2x2|bargraph`, and `--clock` generators.
- **Built-in verification** — exact 3D voxel simulator, design-rule check (DRC), CSV/JSON test runner (`rslc test`), and critical-path timing analyzer (`rslc timing`).

## Quick Start

Requires Python 3.10+. No `pip install` needed.

```bash
# Compile an example (writes .litematic, .schem, .mcfunction, and .html viewer to examples/build/)
python3 rslc.py compile examples/adder4.rsl

# Compile the 4-bit Fibonacci CPU with a 7-segment display for Litematica (recommended for large builds)
python3 rslc.py compile examples/cpu4.rsl --display seg7 --litematic

# Simulate a circuit directly
python3 rslc.py sim examples/adder4.rsl -s a=7 -s b=5 -s cin=1
python3 rslc.py sim examples/counter4.rsl -s en=1 --cycles 8

# Run test vectors or check timing / safe clock speed
python3 rslc.py test examples/cpu4.rsl examples/vectors/cpu4.json -v
python3 rslc.py timing examples/cpu4.rsl
```

See [SYNTAX.md](SYNTAX.md) for the full RSL language reference.

## Loading into Minecraft

- **Litematica (`.litematic`) — recommended for large builds (like `cpu4`):**
  Copy `<name>.litematic` into your `.minecraft/schematics/` folder, load it in Litematica (`M` → *Load Schematics*), and paste it in creative mode (*Schematic Placement* → *Execute Operation* with Paste mode). Exports Litematica v6 (MC 1.20.4+, automatically upgraded on 1.21+).
- **WorldEdit / FAWE / Axiom (`.schem`):**
  Copy `<name>.schem` into `config/worldedit/schematics/`, then run `//schem load <name>` and `//paste`.
- **Vanilla Datapack (`--datapack`):**
  Drop `<name>_datapack.zip` into your world's `datapacks/` folder, run `/reload`, then `/function rsl:<name>`. Best for small-to-medium circuits; very large builds auto-split into scheduled ticks which can be finicky in vanilla if chunks unload or tick state shifts.
- **Browser Viewer (`.html`):**
  Open `<name>.html` directly in any browser to inspect layers and toggle inputs.

## CLI Options

Run `python3 rslc.py <command> --help` for inline help.

### `compile`

```bash
python3 rslc.py compile <input.rsl> [options]
```

If no output format flag is passed, `compile` writes `.litematic`, `.schem`, `.mcfunction`, and `.html` by default. Passing any format flag writes only the requested ones (each optionally accepts a custom output path).

| Option | Default | Description |
|---|---|---|
| `-t`, `--top <name>` | last module | Top-level module name |
| `-P`, `--param NAME=VALUE` | — | Override a module parameter (repeatable; supports `0b`/`0x`) |
| `-o`, `--out-dir <dir>` | `<input_dir>/build` | Output directory |
| `--name <stem>` | top module | Output filename stem |
| `--litematic [path]` | on (default set) | Export Litematica v6 schematic (`.litematic`) |
| `--schem [path]` | on (default set) | Export Sponge Schematic v2 (`.schem`) |
| `--mcfunction [path]` | on (default set) | Export vanilla `.mcfunction` |
| `--datapack [path]` | off | Export ready-to-use vanilla datapack `.zip` |
| `--viewer [path]` | on (default set) | Export interactive HTML5 viewer (`.html`) |
| `--display <type>` | off | Attach a standing 3D lamp display: `seg7`, `2x2`, or `bargraph` |
| `--front-panel` | off | Mirror output lamps onto the West wall above the input levers |
| `--no-panels` | off | Omit vertical input/output pin panels and signs |
| `--no-baseplate` | off | Omit the `y = 0` `smooth_stone` floor |
| `--clock` | off | Attach a repeater-loop clock generator for `clk` (uses analyzed safe period) |
| `--clock-period <rt>` | auto | Override clock generator period in redstone ticks (implies `--clock`) |
| `--copper-bulbs` | off | Use 1.21+ copper bulbs for toggle flip-flops (`q <= ~q`) |
| `--no-macros` | off | Disable hardened macros (adder, ROM, regfile) |
| `--no-comparators` | off | Disable comparator-based gates (NAND/AND only) |
| `--floorplan` | off | Use hierarchical 2D shelf floorplanner with elevated Manhattan routing |
| `--flat` | off | Keep circuit on a single flat floor (disable automatic vertical folding) |
| `--floors <N>` | auto | Force vertical floor count (odd; even values round up) |
| `--max-height <H>` | `240` | Max `Y` height for automatic vertical folding |
| `--pin-order <mode>` | `auto` | Input pin ordering: `auto` (interleave buses) or `declared` |

### `sim`

Compile and run the block-level redstone simulator.

```bash
python3 rslc.py sim <input.rsl> [options]
```

| Option | Default | Description |
|---|---|---|
| `-t`, `--top <name>` | last module | Top-level module name |
| `-s`, `--set NAME=VALUE` | all `0` | Set input port value (repeatable; supports `0b`/`0x`) |
| `-c`, `--cycles <N>` | `0` | Number of rising clock pulses to simulate |
| `--clock <name>` | `clk` | Clock input name used with `--cycles` |
| `--fold` | off | Simulate the vertically folded circuit (slower; defaults to flat) |

### `test`

Verify a circuit against a `.csv` or `.json` test vector file.

```bash
python3 rslc.py test <input.rsl> <vectors.csv|json> [options]
```

| Option | Default | Description |
|---|---|---|
| `-t`, `--top <name>` | last module | Top-level module name |
| `-P`, `--param NAME=VALUE` | — | Override a module parameter (repeatable) |
| `-v`, `--verbose` | off | Print every passing vector |
| `--no-macros` | off | Disable hardened macros |
| `--no-comparators` | off | Disable comparator-based gates |
| `--fold` | off | Test the vertically folded circuit (slower; defaults to flat) |

### `timing`

Analyze worst-case propagation delay and safe clock period in redstone ticks.

```bash
python3 rslc.py timing <input.rsl> [options]
```

| Option | Default | Description |
|---|---|---|
| `-t`, `--top <name>` | last module | Top-level module name |
| `-P`, `--param NAME=VALUE` | — | Override a module parameter (repeatable) |
| `--margin <rt>` | `2` | Safety margin in redstone ticks per half-period |
| `--no-panels` | off | Omit pin panels |
| `--no-macros` | off | Disable hardened macros |
| `--no-comparators` | off | Disable comparator-based gates |
| `--flat` | off | Measure timing on the flat single-floor layout (defaults to folded) |
| `--floors <N>` | auto | Force vertical floor count |
| `--max-height <H>` | `240` | Max `Y` height for automatic vertical folding |

## Examples

Located in `examples/`:

- **Combinational:** `half_adder`, `full_adder`, `adder4`, `adder4_fast`, `adder_n`, `alu4`, `comparator4`, `mux4`, `barrel_shifter4`, `seg7`, `seg7_rom`
- **Sequential & CPU:** `toggle`, `counter4`, `lfsr4`, `pc`, `regfile4x4`, `dual_regfile4x4`, `cpu4` (4-bit accumulator CPU running Fibonacci out of the box)

Matching CSV/JSON test vectors live in `examples/vectors/`.

## Running Tests

```bash
python3 -m unittest discover -s tests -t .
```

## License

MIT — see [LICENSE](LICENSE).
