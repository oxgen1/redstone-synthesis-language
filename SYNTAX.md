# RSL Syntax Reference

RSL is a small, Verilog/Rust-inspired hardware description language that compiles down to Minecraft Java Edition redstone.

## Basics

- **Comments:** `// line comment` and `/* block comment */`
- **Imports:** `import "full_adder.rsl";` (resolved relative to the current file)
- **Constants:** `const WIDTH = 4;` (supports compile-time `+`, `-`, `*`, `/`)
- **Identifiers:** letters, digits, and `_` (cannot start with a digit)

## Literals

```rsl
0           // 1-bit or decimal integer
42          // plain decimal
4'b1010     // 4-bit binary (10)
4'd9        // 4-bit decimal (9)
8'hFF       // 8-bit hex (255)
8'b1100_0011 // underscores are allowed for readability
```

Sized literals use the form `<width>'<base><digits>`, where `<base>` is `b` (binary), `d` (decimal), or `h` (hex).

## Modules & Ports

A module has named inputs and outputs. Omitting `[N]` means a 1-bit signal.

```rsl
module half_adder(a, b) -> (sum, cout) {
    sum = a ^ b;
    cout = a & b;
}

// Single output does not need parentheses
module mux2(a, b, sel) -> y {
    y = sel ? b : a;
}
```

### Calling Other Modules

```rsl
wire s, c;
(s, c) = half_adder(x, y);
```

### Parameters (Generics)

Declare compile-time parameters with `<NAME = default>` and override them on the CLI with `-P N=8`:

```rsl
module adder_n<N = 4>(a[N], b[N], cin) -> (sum[N], cout) {
    ...
}
```

## Wires, Buses & Slicing

Bit `0` is always the **least-significant bit (LSB)** (rightmost bit).

```rsl
wire x;              // 1-bit wire
wire bus[4];         // 4-bit bus: bus[0] .. bus[3]
wire a = bus[0];     // single bit
wire hi[2] = bus[3:2]; // inclusive slice [msb:lsb]
wire cat[4] = {hi, a, 1'b0}; // concatenation (MSB first)
wire rep[4] = {4{a}};        // replication (repeat 4 times)
```

`let` can also be used as an alias for `wire`.

## Operators

| Category | Operators |
|---|---|
| Unary | `~` / `!` (invert), `-` (two's complement negate) |
| Bitwise | `&` (AND), `\|` (OR), `^` (XOR), `~&` (NAND), `~\|` (NOR), `~^` / `^~` (XNOR) |
| Shifts | `<<`, `>>` |
| Arithmetic | `+`, `-` |
| Compare (unsigned) | `==`, `!=`, `<`, `>`, `<=`, `>=` |
| Mux | `cond ? when_true : when_false` |

## Generate Loops

Repeat hardware over an exclusive range `start..end` (compile-time bounds):

```rsl
wire c[N + 1];
c[0] = cin;
for i in 0..N {
    (sum[i], c[i + 1]) = full_adder(a[i], b[i], c[i]);
}
```

## Match Expressions

Choose a value based on a selector bus. Use `_` (or `default`) as the fallback arm:

```rsl
out = match (op) {
    2'd0, 2'd1: a + b,
    2'd2:       a & b,
    _:          a ^ b,
};
```

## ROM Lookup Tables

A `rom` is a constant lookup table: `rom NAME[rows][bits] = { ... };`. Entries are listed starting at row `0`, and any omitted trailing rows are filled with `0`.

```rsl
rom TABLE[4][7] = {
    //  gfedcba
    7'b0111111,  // row 0
    7'b0000110,  // row 1
    7'b1011011,  // row 2
    7'b1001111,  // row 3
};

wire seg[7] = TABLE[x]; // live lookup using signal x
```

## Sequential Logic (Registers)

Declare registers with `reg` and update them on a rising clock edge with `<=`:

```rsl
module counter4(clk, rst, en) -> count[4] {
    reg q[4];
    on posedge(clk) {
        if (rst) {
            q <= 4'd0;
        } else if (en) {
            q <= q + 4'd1;
        }
    }
    count = q;
}
```

You can also use inline clocked assignments (`q <= d @ clk;`) or the built-in `dff(d, clk)`. Registers compile to locked-repeater D flip-flops (no pistons or quasi-connectivity). Pass `--copper-bulbs` to compile pure toggles (`q <= ~q`) as 1.21+ copper bulbs.

## Built-In Macros

These compile directly to compact, pre-laid-out redstone blocks (disable with `--no-macros`):

- `(sum, cout) = add(a, b, cin);` — ripple-carry adder/subtractor
- `rdata = regfile(clk, we, waddr, wdata, raddr);` — 1-write, 1-read register file
