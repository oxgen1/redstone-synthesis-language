"""3D Minecraft block grid and vanilla Java Edition blockstate helpers."""

from __future__ import annotations

from dataclasses import dataclass, field


# Direction vectors (dx, dy, dz) in Minecraft coordinates:
# +X = east, -X = west, +Y = up, -Y = down, +Z = south, -Z = north
DIR_VEC: dict[str, tuple[int, int, int]] = {
    "east": (1, 0, 0),
    "west": (-1, 0, 0),
    "south": (0, 0, 1),
    "north": (0, 0, -1),
    "up": (0, 1, 0),
    "down": (0, -1, 0),
}

OPPOSITE: dict[str, str] = {
    "east": "west",
    "west": "east",
    "south": "north",
    "north": "south",
    "up": "down",
    "down": "up",
}

HORIZ_DIRS = ("north", "south", "east", "west")

PERP_DIRS: dict[str, tuple[str, str]] = {
    "north": ("east", "west"),
    "south": ("east", "west"),
    "east": ("north", "south"),
    "west": ("north", "south"),
}

NON_OPAQUE_IDS = frozenset({
    "minecraft:air",
    "minecraft:redstone_wire",
    "minecraft:repeater",
    "minecraft:comparator",
    "minecraft:redstone_torch",
    "minecraft:redstone_wall_torch",
    "minecraft:lever",
    "minecraft:oak_sign",
    "minecraft:oak_wall_sign",
})

SOLID_BLOCK_COLORS = (
    "minecraft:light_blue_wool",
    "minecraft:cyan_wool",
    "minecraft:blue_wool",
    "minecraft:purple_wool",
    "minecraft:magenta_wool",
    "minecraft:yellow_wool",
    "minecraft:pink_wool",
    "minecraft:light_gray_wool",
)


@dataclass(frozen=True)
class Block:
    """Represents a Minecraft Java Edition block with blockstate properties."""
    name: str  # e.g. "minecraft:repeater"
    props: tuple[tuple[str, str], ...] = ()

    @staticmethod
    def make(name: str, **props: str | int | bool) -> "Block":
        items: list[tuple[str, str]] = []
        for k, v in sorted(props.items()):
            if isinstance(v, bool):
                items.append((k, "true" if v else "false"))
            else:
                items.append((k, str(v)))
        return Block(name, tuple(items))

    def prop(self, key: str, default: str = "") -> str:
        for k, v in self.props:
            if k == key:
                return v
        return default

    def with_props(self, **updates: str | int | bool) -> "Block":
        d = dict(self.props)
        for k, v in updates.items():
            if isinstance(v, bool):
                d[k] = "true" if v else "false"
            else:
                d[k] = str(v)
        return Block(self.name, tuple(sorted(d.items())))

    @property
    def is_opaque(self) -> bool:
        return self.name not in NON_OPAQUE_IDS

    def to_state_string(self) -> str:
        if not self.props:
            return self.name
        inner = ",".join(f"{k}={v}" for k, v in self.props)
        return f"{self.name}[{inner}]"


AIR = Block("minecraft:air")
SMOOTH_STONE = Block("minecraft:smooth_stone")
WHITE_CONCRETE = Block("minecraft:white_concrete")
GRAY_CONCRETE = Block("minecraft:gray_concrete")
BLACK_CONCRETE = Block("minecraft:black_concrete")
REDSTONE_LAMP = Block.make("minecraft:redstone_lamp", lit=False)


def repeater(flow_dir: str, delay: int = 1, powered: bool = False, locked: bool = False) -> Block:
    """Create a repeater whose signal flows toward `flow_dir` (e.g. 'east' = +X).

    In Minecraft Java Edition (`DiodeBlock`), the `facing` blockstate property
    points from output toward input (opposite of signal travel direction):
      - flow_dir='east' (+X)  -> facing='west'
      - flow_dir='west' (-X)  -> facing='east'
      - flow_dir='south' (+Z) -> facing='north'
      - flow_dir='north' (-Z) -> facing='south'
    """
    return Block.make(
        "minecraft:repeater",
        facing=OPPOSITE[flow_dir],
        delay=delay,
        powered=powered,
        locked=locked,
    )


def repeater_flow_dir(block: Block) -> str:
    """Return the direction a repeater outputs signal toward."""
    return OPPOSITE[block.prop("facing")]


def repeater_input_dir(block: Block) -> str:
    """Return the direction a repeater reads input signal from."""
    return block.prop("facing")


def comparator(flow_dir: str, mode: str = "compare", powered: bool = False) -> Block:
    """Create a redstone comparator whose signal flows toward `flow_dir` (e.g. 'east' = +X).

    Like repeaters, `DiodeBlock` stores `facing` pointing from output toward input.
    `mode` is 'compare' (out = rear if rear >= side else 0) or 'subtract' (out = max(0, rear - side)).
    """
    assert mode in ("compare", "subtract")
    return Block.make(
        "minecraft:comparator",
        facing=OPPOSITE[flow_dir],
        mode=mode,
        powered=powered,
    )


def wall_torch(pointing_dir: str, lit: bool = True) -> Block:
    """Create a redstone wall torch attached to the block at `pos - pointing_dir`."""
    return Block.make("minecraft:redstone_wall_torch", facing=pointing_dir, lit=lit)


def torch(lit: bool = True) -> Block:
    return Block.make("minecraft:redstone_torch", lit=lit)


def copper_bulb(lit: bool = False, powered: bool = False) -> Block:
    """Create a 1.21+ copper bulb (opaque; toggles `lit` on rising edge of input power)."""
    return Block.make("minecraft:copper_bulb", lit=lit, powered=powered)


def wire(power: int = 0) -> Block:
    return Block.make("minecraft:redstone_wire", power=power)


def lever(powered: bool = False, facing: str = "north", face: str = "floor") -> Block:
    assert face in ("floor", "wall", "ceiling")
    return Block.make("minecraft:lever", face=face, facing=facing, powered=powered)


def lever_attach_offset(block: Block) -> tuple[int, int, int]:
    """Return (dx, dy, dz) from a lever to the opaque block it is mounted on."""
    face = block.prop("face", "floor")
    if face == "floor":
        return (0, -1, 0)
    if face == "ceiling":
        return (0, 1, 0)
    return DIR_VEC[OPPOSITE[block.prop("facing", "north")]]


def wall_sign(facing: str, wood: str = "oak") -> Block:
    """Create a wall sign attached to the block at `pos - facing`."""
    return Block.make(f"minecraft:{wood}_wall_sign", facing=facing, waterlogged=False)


@dataclass(frozen=True)
class SignData:
    """Minecraft Java 1.20+ sign block entity text data."""
    lines: tuple[str, str, str, str]
    color: str = "white"
    glowing: bool = True
    waxed: bool = True


@dataclass
class World:
    """Sparse 3D Minecraft block grid (all coordinates >= 0 after normalization)."""
    blocks: dict[tuple[int, int, int], Block] = field(default_factory=dict)
    signs: dict[tuple[int, int, int], SignData] = field(default_factory=dict)

    def set(self, x: int, y: int, z: int, block: Block) -> None:
        if block.name == "minecraft:air":
            self.blocks.pop((x, y, z), None)
        else:
            self.blocks[(x, y, z)] = block

    def get(self, x: int, y: int, z: int) -> Block:
        return self.blocks.get((x, y, z), AIR)

    def is_opaque(self, x: int, y: int, z: int) -> bool:
        return self.get(x, y, z).is_opaque

    def bounds(self) -> tuple[int, int, int]:
        """Return (width_x, height_y, length_z) assuming coords >= 0."""
        if not self.blocks:
            return (1, 1, 1)
        mx = max(x for x, _, _ in self.blocks) + 1
        my = max(y for _, y, _ in self.blocks) + 1
        mz = max(z for _, _, z in self.blocks) + 1
        return (mx, my, mz)

    def wire_connections(self, x: int, y: int, z: int) -> dict[str, str]:
        """Compute vanilla-like visual connection state ('none'|'side'|'up') for redstone dust at (x,y,z)."""
        conns: dict[str, str] = {}
        above_opaque = self.is_opaque(x, y + 1, z)
        for d in HORIZ_DIRS:
            dx, _, dz = DIR_VEC[d]
            nx, nz = x + dx, z + dz
            nb = self.get(nx, y, nz)
            if nb.name in (
                "minecraft:redstone_wire",
                "minecraft:redstone_torch",
                "minecraft:redstone_wall_torch",
                "minecraft:lever",
                "minecraft:comparator",
            ):
                conns[d] = "side"
            elif nb.name == "minecraft:repeater":
                f = nb.prop("facing")
                if f == d or f == OPPOSITE[d]:
                    conns[d] = "side"
                else:
                    conns[d] = "none"
            elif nb.is_opaque:
                if not above_opaque and self.get(nx, y + 1, nz).name == "minecraft:redstone_wire":
                    conns[d] = "up"
                else:
                    conns[d] = "none"
            else:
                if self.get(nx, y - 1, nz).name == "minecraft:redstone_wire":
                    conns[d] = "side"
                else:
                    conns[d] = "none"
        # Vanilla 1.16+ extends a single-ended dust connection into a straight line
        connected = [d for d, v in conns.items() if v != "none"]
        if len(connected) == 1:
            conns[OPPOSITE[connected[0]]] = "side"
        return conns

    def finalized_block(self, x: int, y: int, z: int) -> Block:
        """Return block with populated wire connection states for export."""
        b = self.get(x, y, z)
        if b.name == "minecraft:redstone_wire":
            conns = self.wire_connections(x, y, z)
            return b.with_props(**conns)
        return b

    def drc_check(self) -> list[str]:
        """Run basic Minecraft structural Design Rule Checks on placed blocks."""
        errors: list[str] = []
        for (x, y, z), b in sorted(self.blocks.items()):
            if x < 0 or y < 0 or z < 0:
                errors.append(f"Negative coordinate ({x}, {y}, {z}) for {b.name}")
            if b.name in ("minecraft:redstone_wire", "minecraft:repeater", "minecraft:comparator", "minecraft:redstone_torch"):
                if not self.is_opaque(x, y - 1, z):
                    errors.append(f"{b.name} at ({x},{y},{z}) lacks solid support below")
            elif b.name == "minecraft:lever":
                dx, dy, dz = lever_attach_offset(b)
                if not self.is_opaque(x + dx, y + dy, z + dz):
                    errors.append(f"lever at ({x},{y},{z}) ({b.prop('face')}) lacks solid support")
            elif b.name == "minecraft:redstone_wall_torch":
                dx, dy, dz = DIR_VEC[OPPOSITE[b.prop("facing")]]
                if not self.is_opaque(x + dx, y + dy, z + dz):
                    errors.append(f"wall torch at ({x},{y},{z}) ({b.prop('facing')}) lacks solid block behind it")
            elif b.name.endswith("_wall_sign"):
                dx, dy, dz = DIR_VEC[OPPOSITE[b.prop("facing")]]
                if not self.is_opaque(x + dx, y + dy, z + dz):
                    errors.append(f"wall sign at ({x},{y},{z}) ({b.prop('facing')}) lacks solid block behind it")
        return errors
