"""Pure-Python Sponge Schematic v2 (.schem) gzipped NBT exporter.

Compatible with WorldEdit, FAWE, Litematica, Axiom, and Amulet (Minecraft Java 1.13–1.21+).
"""

from __future__ import annotations

import gzip
import io
import json
import struct
from pathlib import Path

from .layout import CompiledCircuit
from .simulator import RedstoneSimulator, simulate_steady_state

# NBT tag type IDs
TAG_END = 0
TAG_BYTE = 1
TAG_SHORT = 2
TAG_INT = 3
TAG_LONG = 4
TAG_FLOAT = 5
TAG_DOUBLE = 6
TAG_BYTE_ARRAY = 7
TAG_STRING = 8
TAG_LIST = 9
TAG_COMPOUND = 10
TAG_INT_ARRAY = 11

# Minecraft Java 1.20.4 DataVersion (upgraded automatically by 1.21+)
DEFAULT_DATA_VERSION = 3700


def _write_string(buf: io.BytesIO, s: str) -> None:
    data = s.encode("utf-8")
    buf.write(struct.pack(">H", len(data)))
    buf.write(data)


def _write_tag_header(buf: io.BytesIO, tag_type: int, name: str) -> None:
    buf.write(struct.pack(">B", tag_type))
    _write_string(buf, name)


def _encode_varint(buf: bytearray, value: int) -> None:
    while (value & ~0x7F) != 0:
        buf.write(bytes(((value & 0x7F) | 0x80,))) if isinstance(buf, io.BytesIO) else buf.append((value & 0x7F) | 0x80)
        value >>= 7
    buf.append(value & 0x7F)


def build_schem_bytes(
    circuit: CompiledCircuit,
    data_version: int = DEFAULT_DATA_VERSION,
    author: str = "rslc",
    settle: bool = True,
) -> bytes:
    """Serialize a CompiledCircuit to gzipped Sponge Schematic v2 bytes."""
    w, h, l = circuit.width, circuit.height, circuit.length
    world = circuit.world
    sim: RedstoneSimulator | None = simulate_steady_state(circuit) if settle else None

    palette: dict[str, int] = {"minecraft:air": 0}
    block_data = bytearray()

    for y in range(h):
        for z in range(l):
            for x in range(w):
                if (x, y, z) in world.blocks:
                    fb = world.finalized_block(x, y, z)
                    if sim is not None:
                        fb = sim.settled_block((x, y, z), fb)
                    state_str = fb.to_state_string()
                else:
                    state_str = "minecraft:air"
                idx = palette.get(state_str)
                if idx is None:
                    idx = len(palette)
                    palette[state_str] = idx
                # Inline varint encode (fast path for < 128 palette entries)
                if idx < 0x80:
                    block_data.append(idx)
                else:
                    v = idx
                    while v & ~0x7F:
                        block_data.append((v & 0x7F) | 0x80)
                        v >>= 7
                    block_data.append(v)

    buf = io.BytesIO()
    # Root compound: "Schematic"
    _write_tag_header(buf, TAG_COMPOUND, "Schematic")

    # Version = 2
    _write_tag_header(buf, TAG_INT, "Version")
    buf.write(struct.pack(">i", 2))

    # DataVersion
    _write_tag_header(buf, TAG_INT, "DataVersion")
    buf.write(struct.pack(">i", data_version))

    # Dimensions (Width=X, Height=Y, Length=Z)
    _write_tag_header(buf, TAG_SHORT, "Width")
    buf.write(struct.pack(">h", w))
    _write_tag_header(buf, TAG_SHORT, "Height")
    buf.write(struct.pack(">h", h))
    _write_tag_header(buf, TAG_SHORT, "Length")
    buf.write(struct.pack(">h", l))

    # Offset = [0, 0, 0]
    _write_tag_header(buf, TAG_INT_ARRAY, "Offset")
    buf.write(struct.pack(">i3i", 3, 0, 0, 0))

    # Metadata
    _write_tag_header(buf, TAG_COMPOUND, "Metadata")
    _write_tag_header(buf, TAG_STRING, "Name")
    _write_string(buf, circuit.name)
    _write_tag_header(buf, TAG_STRING, "Author")
    _write_string(buf, author)
    _write_tag_header(buf, TAG_INT, "WEOffsetX")
    buf.write(struct.pack(">i", 0))
    _write_tag_header(buf, TAG_INT, "WEOffsetY")
    buf.write(struct.pack(">i", 0))
    _write_tag_header(buf, TAG_INT, "WEOffsetZ")
    buf.write(struct.pack(">i", 0))
    buf.write(b"\x00")  # End Metadata

    # PaletteMax
    _write_tag_header(buf, TAG_INT, "PaletteMax")
    buf.write(struct.pack(">i", len(palette)))

    # Palette
    _write_tag_header(buf, TAG_COMPOUND, "Palette")
    for state_str, idx in palette.items():
        _write_tag_header(buf, TAG_INT, state_str)
        buf.write(struct.pack(">i", idx))
    buf.write(b"\x00")  # End Palette

    # BlockData (TAG_Byte_Array)
    _write_tag_header(buf, TAG_BYTE_ARRAY, "BlockData")
    buf.write(struct.pack(">i", len(block_data)))
    buf.write(block_data)

    # BlockEntities (sign labels in Minecraft 1.20+ front_text/back_text format + powered comparators)
    signs = sorted(world.signs.items())
    powered_cmps = sorted((pos, pw) for pos, pw in sim.cmp_power.items() if pw > 0) if sim is not None else []
    _write_tag_header(buf, TAG_LIST, "BlockEntities")
    buf.write(struct.pack(">Bi", TAG_COMPOUND, len(signs) + len(powered_cmps)))
    for (sx, sy, sz), sd in signs:
        _write_tag_header(buf, TAG_STRING, "Id")
        _write_string(buf, "minecraft:sign")
        _write_tag_header(buf, TAG_INT_ARRAY, "Pos")
        buf.write(struct.pack(">i3i", 3, sx, sy, sz))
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
            buf.write(b"\x00")  # End side_name compound

        buf.write(b"\x00")  # End sign compound

    for (cx, cy, cz), pw in powered_cmps:
        _write_tag_header(buf, TAG_STRING, "Id")
        _write_string(buf, "minecraft:comparator")
        _write_tag_header(buf, TAG_INT_ARRAY, "Pos")
        buf.write(struct.pack(">i3i", 3, cx, cy, cz))
        _write_tag_header(buf, TAG_INT, "OutputSignal")
        buf.write(struct.pack(">i", pw))
        buf.write(b"\x00")  # End comparator compound

    buf.write(b"\x00")  # End root compound
    return gzip.compress(buf.getvalue())


def write_schem(circuit: CompiledCircuit, path: Path, data_version: int = DEFAULT_DATA_VERSION, settle: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_schem_bytes(circuit, data_version=data_version, settle=settle))


def read_schem(path_or_bytes: Path | bytes) -> dict[str, object]:
    """Minimal Sponge Schematic v2 reader (for verification/round-trip testing)."""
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
        raise ValueError(f"Unsupported NBT tag type {tt}")

    (root_t,) = struct.unpack(">B", bio.read(1))
    assert root_t == TAG_COMPOUND
    _root_name = read_str()
    root = read_payload(TAG_COMPOUND)
    assert isinstance(root, dict)
    return root
