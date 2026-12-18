"""Pure-Python Litematica (.litematic) gzipped NBT exporter.

Writes Litematica v6 schematics (SubVersion 1, MinecraftDataVersion 3700 / 1.20.4,
automatically upgraded by Litematica on 1.21+). Uses Litematica's continuous
64-bit straddling bit-packed `BlockStates` long array (LitematicaBitArray).
"""

from __future__ import annotations

import array
import gzip
import io
import json
import struct
import sys
import time
from pathlib import Path

from .export_schem import (
    DEFAULT_DATA_VERSION,
    TAG_BYTE,
    TAG_BYTE_ARRAY,
    TAG_COMPOUND,
    TAG_DOUBLE,
    TAG_END,
    TAG_FLOAT,
    TAG_INT,
    TAG_INT_ARRAY,
    TAG_LIST,
    TAG_LONG,
    TAG_SHORT,
    TAG_STRING,
    _write_string,
    _write_tag_header,
)
from .layout import CompiledCircuit
from .simulator import RedstoneSimulator, simulate_steady_state
from .world import AIR, Block

TAG_LONG_ARRAY = 12
LITEMATIC_VERSION = 6
LITEMATIC_SUBVERSION = 1


def _write_vec3_int(buf: io.BytesIO, name: str, x: int, y: int, z: int) -> None:
    _write_tag_header(buf, TAG_COMPOUND, name)
    _write_tag_header(buf, TAG_INT, "x")
    buf.write(struct.pack(">i", x))
    _write_tag_header(buf, TAG_INT, "y")
    buf.write(struct.pack(">i", y))
    _write_tag_header(buf, TAG_INT, "z")
    buf.write(struct.pack(">i", z))
    buf.write(b"\x00")


def build_litematic_bytes(
    circuit: CompiledCircuit,
    data_version: int = DEFAULT_DATA_VERSION,
    author: str = "rslc",
    description: str | None = None,
    timestamp_ms: int | None = None,
    settle: bool = True,
) -> bytes:
    """Serialize a CompiledCircuit to gzipped Litematica v6 (.litematic) bytes.

    When `settle=True` (default), runs the block-level simulator to steady state
    so pasted schematics (which Litematica places without neighbor updates) start
    with accurate wire power, repeater powered/locked, torch lit, lamp lit, and
    comparator OutputSignal block entity state.
    """
    w, h, l = circuit.width, circuit.height, circuit.length
    world = circuit.world
    volume = w * h * l
    sim: RedstoneSimulator | None = simulate_steady_state(circuit) if settle else None

    # Pass 1: build palette (index 0 is always minecraft:air) and record sparse non-air entries.
    palette: list[Block] = [AIR]
    palette_map: dict[Block, int] = {AIR: 0}
    entries: list[tuple[int, int]] = []
    wl = w * l

    for (x, y, z), raw_blk in world.blocks.items():
        if raw_blk.name == "minecraft:air":
            continue
        if not (0 <= x < w and 0 <= y < h and 0 <= z < l):
            continue
        fb = world.finalized_block(x, y, z)
        if sim is not None:
            fb = sim.settled_block((x, y, z), fb)
        idx = palette_map.get(fb)
        if idx is None:
            idx = len(palette)
            palette_map[fb] = idx
            palette.append(fb)
        entries.append((y * wl + z * w + x, idx))

    total_blocks = len(entries)

    # Pass 2: pack indices into Litematica's continuous (straddling) 64-bit long array.
    bits = max(2, (len(palette) - 1).bit_length())
    n_longs = (volume * bits + 63) // 64
    longs = [0] * n_longs
    mask64 = 0xFFFFFFFFFFFFFFFF

    for linear, idx in entries:
        bit_pos = linear * bits
        long_idx = bit_pos >> 6
        start_bit = bit_pos & 63
        longs[long_idx] |= (idx << start_bit) & mask64
        end_bit = start_bit + bits
        if end_bit > 64:
            longs[long_idx + 1] |= idx >> (64 - start_bit)

    long_arr = array.array("Q", longs)
    if sys.byteorder == "little":
        long_arr.byteswap()

    now_ms = int(time.time() * 1000) if timestamp_ms is None else timestamp_ms
    desc = description if description is not None else f"Compiled from RSL by rslc ({w}x{h}x{l})"

    buf = io.BytesIO()
    # Root compound with empty name
    _write_tag_header(buf, TAG_COMPOUND, "")

    _write_tag_header(buf, TAG_INT, "MinecraftDataVersion")
    buf.write(struct.pack(">i", data_version))
    _write_tag_header(buf, TAG_INT, "Version")
    buf.write(struct.pack(">i", LITEMATIC_VERSION))
    _write_tag_header(buf, TAG_INT, "SubVersion")
    buf.write(struct.pack(">i", LITEMATIC_SUBVERSION))

    # Metadata
    _write_tag_header(buf, TAG_COMPOUND, "Metadata")
    _write_tag_header(buf, TAG_STRING, "Author")
    _write_string(buf, author)
    _write_tag_header(buf, TAG_STRING, "Description")
    _write_string(buf, desc)
    _write_vec3_int(buf, "EnclosingSize", w, h, l)
    _write_tag_header(buf, TAG_STRING, "Name")
    _write_string(buf, circuit.name)
    _write_tag_header(buf, TAG_INT, "RegionCount")
    buf.write(struct.pack(">i", 1))
    _write_tag_header(buf, TAG_LONG, "TimeCreated")
    buf.write(struct.pack(">q", now_ms))
    _write_tag_header(buf, TAG_LONG, "TimeModified")
    buf.write(struct.pack(">q", now_ms))
    _write_tag_header(buf, TAG_INT, "TotalBlocks")
    buf.write(struct.pack(">i", total_blocks))
    _write_tag_header(buf, TAG_INT, "TotalVolume")
    buf.write(struct.pack(">i", volume))
    buf.write(b"\x00")  # End Metadata

    # Regions
    _write_tag_header(buf, TAG_COMPOUND, "Regions")
    _write_tag_header(buf, TAG_COMPOUND, circuit.name)

    _write_vec3_int(buf, "Position", 0, 0, 0)
    _write_vec3_int(buf, "Size", w, h, l)

    # BlockStatePalette
    _write_tag_header(buf, TAG_LIST, "BlockStatePalette")
    buf.write(struct.pack(">Bi", TAG_COMPOUND, len(palette)))
    for blk in palette:
        _write_tag_header(buf, TAG_STRING, "Name")
        _write_string(buf, blk.name)
        if blk.props:
            _write_tag_header(buf, TAG_COMPOUND, "Properties")
            for k, v in blk.props:
                _write_tag_header(buf, TAG_STRING, k)
                _write_string(buf, v)
            buf.write(b"\x00")  # End Properties
        buf.write(b"\x00")  # End palette entry

    # BlockStates (TAG_Long_Array)
    _write_tag_header(buf, TAG_LONG_ARRAY, "BlockStates")
    buf.write(struct.pack(">i", n_longs))
    buf.write(long_arr.tobytes())

    # TileEntities (1.20+ sign front_text/back_text format + powered comparators)
    signs = sorted(world.signs.items())
    powered_cmps = sorted((pos, pw) for pos, pw in sim.cmp_power.items() if pw > 0) if sim is not None else []
    _write_tag_header(buf, TAG_LIST, "TileEntities")
    buf.write(struct.pack(">Bi", TAG_COMPOUND, len(signs) + len(powered_cmps)))
    for (sx, sy, sz), sd in signs:
        _write_tag_header(buf, TAG_STRING, "id")
        _write_string(buf, "minecraft:sign")
        _write_tag_header(buf, TAG_INT, "x")
        buf.write(struct.pack(">i", sx))
        _write_tag_header(buf, TAG_INT, "y")
        buf.write(struct.pack(">i", sy))
        _write_tag_header(buf, TAG_INT, "z")
        buf.write(struct.pack(">i", sz))
        _write_tag_header(buf, TAG_BYTE, "is_waxed")
        buf.write(struct.pack(">b", 1 if sd.waxed else 0))

        for side_name, lines, color, glowing in (
            ("front_text", sd.lines, sd.color, sd.glowing),
            ("back_text", ("", "", "", ""), "black", False),
        ):
            _write_tag_header(buf, TAG_COMPOUND, side_name)
            _write_tag_header(buf, TAG_STRING, "color")
            _write_string(buf, color)
            _write_tag_header(buf, TAG_BYTE, "has_glowing_text")
            buf.write(struct.pack(">b", 1 if glowing else 0))
            _write_tag_header(buf, TAG_LIST, "messages")
            buf.write(struct.pack(">Bi", TAG_STRING, 4))
            for ln in lines:
                _write_string(buf, json.dumps({"text": ln}))
            buf.write(b"\x00")  # End side_name

        buf.write(b"\x00")  # End sign

    for (cx, cy, cz), pw in powered_cmps:
        _write_tag_header(buf, TAG_STRING, "id")
        _write_string(buf, "minecraft:comparator")
        _write_tag_header(buf, TAG_INT, "x")
        buf.write(struct.pack(">i", cx))
        _write_tag_header(buf, TAG_INT, "y")
        buf.write(struct.pack(">i", cy))
        _write_tag_header(buf, TAG_INT, "z")
        buf.write(struct.pack(">i", cz))
        _write_tag_header(buf, TAG_INT, "OutputSignal")
        buf.write(struct.pack(">i", pw))
        buf.write(b"\x00")  # End comparator

    # Empty lists required by Litematica region schema
    for list_name in ("Entities", "PendingBlockTicks", "PendingFluidTicks"):
        _write_tag_header(buf, TAG_LIST, list_name)
        buf.write(struct.pack(">Bi", TAG_COMPOUND, 0))

    buf.write(b"\x00")  # End region
    buf.write(b"\x00")  # End Regions
    buf.write(b"\x00")  # End root
    return gzip.compress(buf.getvalue())


def write_litematic(
    circuit: CompiledCircuit,
    path: Path,
    data_version: int = DEFAULT_DATA_VERSION,
    author: str = "rslc",
    settle: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_litematic_bytes(circuit, data_version=data_version, author=author, settle=settle))


def read_litematic(path_or_bytes: Path | bytes) -> dict[str, object]:
    """Minimal Litematica NBT reader (for verification/round-trip testing)."""
    raw = path_or_bytes.read_bytes() if isinstance(path_or_bytes, Path) else path_or_bytes
    data = gzip.decompress(raw)
    bio = io.BytesIO(data)

    def read_str() -> str:
        (ln,) = struct.unpack(">H", bio.read(2))
        return bio.read(ln).decode("utf-8")

    def read_payload(tt: int) -> object:
        if tt == TAG_BYTE:
            return struct.unpack(">b", bio.read(1))[0]
        if tt == TAG_SHORT:
            return struct.unpack(">h", bio.read(2))[0]
        if tt == TAG_INT:
            return struct.unpack(">i", bio.read(4))[0]
        if tt == TAG_LONG:
            return struct.unpack(">q", bio.read(8))[0]
        if tt == TAG_FLOAT:
            return struct.unpack(">f", bio.read(4))[0]
        if tt == TAG_DOUBLE:
            return struct.unpack(">d", bio.read(8))[0]
        if tt == TAG_BYTE_ARRAY:
            (ln,) = struct.unpack(">i", bio.read(4))
            return bio.read(ln)
        if tt == TAG_STRING:
            return read_str()
        if tt == TAG_LIST:
            (elem_t, ln) = struct.unpack(">Bi", bio.read(5))
            return [read_payload(elem_t) for _ in range(ln)]
        if tt == TAG_COMPOUND:
            out: dict[str, object] = {}
            while True:
                (ct,) = struct.unpack(">B", bio.read(1))
                if ct == TAG_END:
                    break
                cn = read_str()
                out[cn] = read_payload(ct)
            return out
        if tt == TAG_INT_ARRAY:
            (ln,) = struct.unpack(">i", bio.read(4))
            return list(struct.unpack(f">{ln}i", bio.read(4 * ln)))
        if tt == TAG_LONG_ARRAY:
            (ln,) = struct.unpack(">i", bio.read(4))
            return list(struct.unpack(f">{ln}q", bio.read(8 * ln)))
        raise ValueError(f"Unsupported NBT tag type {tt}")

    (root_t,) = struct.unpack(">B", bio.read(1))
    assert root_t == TAG_COMPOUND
    _root_name = read_str()
    root = read_payload(TAG_COMPOUND)
    assert isinstance(root, dict)
    return root


def decode_region_blocks(region: dict[str, object]) -> dict[tuple[int, int, int], Block]:
    """Decode non-air blocks from a parsed Litematica region compound."""
    size = region["Size"]
    assert isinstance(size, dict)
    w, h, l = abs(int(size["x"])), abs(int(size["y"])), abs(int(size["z"]))
    raw_palette = region["BlockStatePalette"]
    assert isinstance(raw_palette, list)
    palette: list[Block] = []
    for entry in raw_palette:
        assert isinstance(entry, dict)
        props_dict = entry.get("Properties", {})
        assert isinstance(props_dict, dict)
        props = tuple(sorted((str(k), str(v)) for k, v in props_dict.items()))
        palette.append(Block(str(entry["Name"]), props))

    bits = max(2, (len(palette) - 1).bit_length())
    mask = (1 << bits) - 1
    longs = region["BlockStates"]
    assert isinstance(longs, list)
    u_longs = [int(v) & 0xFFFFFFFFFFFFFFFF for v in longs]

    blocks: dict[tuple[int, int, int], Block] = {}
    linear = 0
    for y in range(h):
        for z in range(l):
            for x in range(w):
                bit_pos = linear * bits
                long_idx = bit_pos >> 6
                start_bit = bit_pos & 63
                val = (u_longs[long_idx] >> start_bit) & mask
                if start_bit + bits > 64:
                    val |= (u_longs[long_idx + 1] << (64 - start_bit)) & mask
                blk = palette[val]
                if blk.name != "minecraft:air":
                    blocks[(x, y, z)] = blk
                linear += 1
    return blocks
