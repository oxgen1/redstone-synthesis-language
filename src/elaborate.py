"""Elaborator: loads RSL modules (with imports) and flattens them to a bit-level netlist."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .ast_nodes import (
    AssignStmt,
    BinaryExpr,
    CallExpr,
    ConcatExpr,
    Expr,
    ForStmt,
    Ident,
    IfStmt,
    IndexExpr,
    MatchExpr,
    ModuleDecl,
    MuxExpr,
    NonBlockAssignStmt,
    NumberLit,
    OnPosedgeStmt,
    ROMDecl,
    ROMReadExpr,
    RegDecl,
    ReplicateExpr,
    SliceExpr,
    Stmt,
    UnaryExpr,
    WireDecl,
)
from .lexer import RSLError
from .macros import AdderMacro, MacroCell, ROMMacro, RegFileMacro
from .parser import parse_source

CONST0 = 0
CONST1 = 1


@dataclass
class Gate:
    out: int
    op: str  # "NAND", "AND", "ANDN", "XOR", "XNOR", "MUX"
    inputs: list[int]


@dataclass
class DFF:
    q: int
    d: int
    clk: int
    label: str = ""


@dataclass
class MacroInst:
    id: int
    macro: MacroCell
    inputs: dict[str, list[int]]
    outputs: dict[str, list[int]]
    label: str = ""

    def all_input_nets(self) -> list[int]:
        out: list[int] = []
        for bits in self.inputs.values():
            out.extend(bits)
        return out

    def all_output_nets(self) -> list[int]:
        out: list[int] = []
        for bits in self.outputs.values():
            out.extend(bits)
        return out


@dataclass
class Netlist:
    name: str
    inputs: list[tuple[str, list[int]]]  # [(port_name, [bit0_net, ..., bitN_net])]
    outputs: list[tuple[str, list[int]]]
    gates: dict[int, Gate] = field(default_factory=dict)
    dffs: list[DFF] = field(default_factory=list)
    macros: list[MacroInst] = field(default_factory=list)
    net_names: dict[int, str] = field(default_factory=dict)
    next_net: int = 2
    aliases: dict[int, int] = field(default_factory=dict)
    use_comparators: bool = True
    use_macros: bool = True

    def new_net(self, label: str | None = None) -> int:
        nid = self.next_net
        self.next_net += 1
        if label:
            self.net_names[nid] = label
        return nid

    def resolve(self, net: int, _seen: set[int] | None = None) -> int:
        if net not in self.aliases:
            return net
        if _seen is None:
            _seen = set()
        cur = net
        trail: list[int] = []
        while cur in self.aliases:
            if cur in _seen:
                raise RSLError("Combinational alias cycle detected during elaboration")
            _seen.add(cur)
            trail.append(cur)
            cur = self.aliases[cur]
        for t in trail:
            self.aliases[t] = cur
        return cur

    def bind(self, target: int, source: int, loc: tuple[int, int, str | None] | None = None) -> None:
        if target in self.aliases:
            msg = f"Signal bit {self.net_names.get(target, target)} is driven multiple times"
            if loc:
                raise RSLError(msg, loc[0], loc[1], loc[2])
            raise RSLError(msg)
        self.aliases[target] = source

    # ---- Gate builders ----

    def emit_nand(self, ins: list[int]) -> int:
        if not ins:
            return CONST0
        if CONST0 in ins:
            return CONST1
        filt = [x for x in ins if x != CONST1]
        if not filt:
            return CONST0
        out = self.new_net()
        self.gates[out] = Gate(out, "NAND", filt)
        return out

    def emit_and(self, ins: list[int]) -> int:
        if not ins:
            return CONST1
        if CONST0 in ins:
            return CONST0
        filt = [x for x in ins if x != CONST1]
        if not filt:
            return CONST1
        if len(filt) == 1:
            return filt[0]
        out = self.new_net()
        self.gates[out] = Gate(out, "AND", filt)
        return out

    def not_(self, a: int) -> int:
        if a == CONST0:
            return CONST1
        if a == CONST1:
            return CONST0
        return self.emit_nand([a])

    def or_(self, ins: list[int]) -> int:
        if CONST1 in ins:
            return CONST1
        filt = [x for x in ins if x != CONST0]
        if not filt:
            return CONST0
        if len(filt) == 1:
            return filt[0]
        return self.emit_nand([self.not_(x) for x in filt])

    def nor_(self, ins: list[int]) -> int:
        return self.emit_and([self.not_(x) for x in ins])

    def andn_(self, a: int, b: int) -> int:
        """Return a & ~b (1 subtract comparator when comparators are enabled)."""
        if a == CONST0 or b == CONST1 or a == b:
            return CONST0
        if b == CONST0:
            return a
        if a == CONST1:
            return self.not_(b)
        if self.use_comparators:
            out = self.new_net()
            self.gates[out] = Gate(out, "ANDN", [a, b])
            return out
        return self.emit_and([a, self.not_(b)])

    def xor_(self, a: int, b: int) -> int:
        if a == CONST0:
            return b
        if b == CONST0:
            return a
        if a == CONST1:
            return self.not_(b)
        if b == CONST1:
            return self.not_(a)
        if a == b:
            return CONST0
        if self.use_comparators:
            out = self.new_net()
            self.gates[out] = Gate(out, "XOR", [a, b])
            return out
        t = self.emit_nand([a, b])
        return self.emit_nand([self.emit_nand([a, t]), self.emit_nand([b, t])])

    def xnor_(self, a: int, b: int) -> int:
        if a == CONST0:
            return self.not_(b)
        if b == CONST0:
            return self.not_(a)
        if a == CONST1:
            return b
        if b == CONST1:
            return a
        if a == b:
            return CONST1
        if self.use_comparators:
            out = self.new_net()
            self.gates[out] = Gate(out, "XNOR", [a, b])
            return out
        return self.not_(self.xor_(a, b))

    def mux_(self, sel: int, a: int, b: int) -> int:
        """Return a when sel==1, else b."""
        if sel == CONST1:
            return a
        if sel == CONST0:
            return b
        if a == b:
            return a
        if a == CONST1 and b == CONST0:
            return sel
        if a == CONST0 and b == CONST1:
            return self.not_(sel)
        if a == CONST0:
            return self.andn_(b, sel)
        if b == CONST0:
            return self.emit_and([sel, a])
        if self.use_comparators:
            out = self.new_net()
            self.gates[out] = Gate(out, "MUX", [sel, a, b])
            return out
        return self.emit_nand([self.emit_nand([sel, a]), self.emit_nand([self.not_(sel), b])])

    def emit_macro(self, macro: MacroCell, inputs: dict[str, list[int]], label: str = "") -> MacroInst:
        out_widths: dict[str, int] = {}
        for p in macro.outputs:
            out_widths[p.name] = max(out_widths.get(p.name, 0), p.bit + 1)
        outputs: dict[str, list[int]] = {}
        for pname, w in out_widths.items():
            outputs[pname] = [
                self.new_net(f"{label or macro.name}.{pname}[{i}]" if w > 1 else f"{label or macro.name}.{pname}")
                for i in range(w)
            ]
        inst = MacroInst(id=len(self.macros), macro=macro, inputs=inputs, outputs=outputs, label=label or macro.name)
        self.macros.append(inst)
        return inst

    def add_bits(self, a: list[int], b: list[int], cin: int = CONST0, allow_macro: bool = True) -> tuple[list[int], int]:
        # Constant-fold fully constant additions at compile time
        if all(x in (CONST0, CONST1) for x in a) and all(x in (CONST0, CONST1) for x in b) and cin in (CONST0, CONST1):
            av = sum((1 << i) for i, x in enumerate(a) if x == CONST1)
            bv = sum((1 << i) for i, x in enumerate(b) if x == CONST1)
            cv = 1 if cin == CONST1 else 0
            tot = av + bv + cv
            w = len(a)
            return _int_to_bits(tot & ((1 << w) - 1), w), (CONST1 if ((tot >> w) & 1) else CONST0)

        if self.use_macros and allow_macro and len(a) >= 2:
            # Skip adder macro for trivial "+ 1" with cin=0 (half-adder chain is smaller/faster for counters)
            b_is_const1 = (cin == CONST0 and b[0] == CONST1 and all(x == CONST0 for x in b[1:]))
            if not b_is_const1:
                inst = self.emit_macro(AdderMacro(len(a)), {"a": list(a), "b": list(b), "cin": [cin]})
                return inst.outputs["sum"], inst.outputs["cout"][0]

        out: list[int] = []
        c = cin
        for ai, bi in zip(a, b):
            p = self.xor_(ai, bi)
            s = self.xor_(p, c)
            if self.use_comparators:
                c = self.mux_(p, c, ai)
            else:
                c = self.emit_nand([self.emit_nand([ai, bi]), self.emit_nand([p, c])])
            out.append(s)
        return out, c

    def flatten_aliases(self) -> None:
        """Resolve all alias chains and validate no undriven placeholders remain."""
        for g in self.gates.values():
            g.inputs = [self.resolve(x) for x in g.inputs]
        for d in self.dffs:
            d.d = self.resolve(d.d)
            d.clk = self.resolve(d.clk)
        for m in self.macros:
            for pname, bits in m.inputs.items():
                m.inputs[pname] = [self.resolve(x) for x in bits]
        self.outputs = [(name, [self.resolve(x) for x in bits]) for name, bits in self.outputs]
        self.aliases.clear()


def _int_to_bits(val: int, width: int) -> list[int]:
    return [CONST1 if ((val >> i) & 1) else CONST0 for i in range(width)]


def _eval_const(expr: int | Expr, cenv: dict[str, int], filename: str | None = None) -> int:
    if isinstance(expr, int):
        return expr
    if isinstance(expr, NumberLit):
        return expr.value
    if isinstance(expr, Ident):
        if expr.name in cenv:
            return cenv[expr.name]
        raise RSLError(f"Unknown compile-time constant {expr.name!r}", expr.line, expr.col, filename)
    if isinstance(expr, UnaryExpr) and expr.op == "-":
        return -_eval_const(expr.operand, cenv, filename)
    if isinstance(expr, BinaryExpr):
        l = _eval_const(expr.left, cenv, filename)
        r = _eval_const(expr.right, cenv, filename)
        if expr.op == "+": return l + r
        if expr.op == "-": return l - r
        if expr.op == "*": return l * r
        if expr.op == "/":
            if r == 0:
                raise RSLError("Division by zero in constant expression", expr.line, expr.col, filename)
            return l // r
    raise RSLError("Expression is not a compile-time integer constant", getattr(expr, "line", None), getattr(expr, "col", None), filename)


def _bind_params(mod: ModuleDecl, type_args: list[int] | None, overrides: dict[str, int] | None = None) -> dict[str, int]:
    cenv: dict[str, int] = {}
    if type_args is not None:
        if len(type_args) > len(mod.params):
            raise RSLError(f"Module {mod.name!r} takes at most {len(mod.params)} type param(s), got {len(type_args)}", mod.line, mod.col, mod.filename)
        for p, v in zip(mod.params, type_args):
            cenv[p.name] = v
    if overrides:
        for k, v in overrides.items():
            cenv[k] = v
    for p in mod.params:
        if p.name not in cenv:
            if p.default is not None:
                cenv[p.name] = p.default
            else:
                raise RSLError(f"Missing required parameter {p.name!r} for module {mod.name!r} (pass -P {p.name}=VALUE or {mod.name}<VALUE>(...))", mod.line, mod.col, mod.filename)
    return cenv


def _const_width(val: int) -> int:
    if val <= 1:
        return 1
    return val.bit_length()


def load_modules_from_file(path: Path) -> dict[str, ModuleDecl]:
    """Parse an RSL file and recursively load any imported files."""
    modules: dict[str, ModuleDecl] = {}
    visited: set[Path] = set()

    def _visit(p: Path) -> None:
        rp = p.resolve()
        if rp in visited:
            return
        visited.add(rp)
        source = rp.read_text(encoding="utf-8")
        prog = parse_source(source, str(p))
        for imp_path, line, col in prog.imports:
            target = (rp.parent / imp_path).resolve()
            if not target.exists():
                raise RSLError(f"Imported file not found: {imp_path!r}", line, col, str(p))
            _visit(target)
        for mod in prog.modules:
            if mod.name in modules:
                raise RSLError(f"Duplicate module definition {mod.name!r}", mod.line, mod.col, mod.filename)
            modules[mod.name] = mod

    _visit(path)
    return modules


def load_modules_from_source(source: str, filename: str = "<input>") -> dict[str, ModuleDecl]:
    prog = parse_source(source, filename)
    modules: dict[str, ModuleDecl] = {}
    for mod in prog.modules:
        if mod.name in modules:
            raise RSLError(f"Duplicate module definition {mod.name!r}", mod.line, mod.col, filename)
        modules[mod.name] = mod
    return modules


class Elaborator:
    def __init__(self, modules: dict[str, ModuleDecl], use_comparators: bool = True, use_macros: bool = True):
        self.modules = modules
        self.use_comparators = use_comparators
        self.use_macros = use_macros
        self.nl: Netlist | None = None

    def elaborate(self, top_name: str | None = None, params: dict[str, int] | None = None) -> Netlist:
        if not self.modules:
            raise RSLError("No modules defined in RSL source")
        if top_name is None:
            top_name = list(self.modules.keys())[-1]
        if top_name not in self.modules:
            raise RSLError(f"Top module {top_name!r} not found (available: {', '.join(self.modules)})")

        top = self.modules[top_name]
        top_cenv = _bind_params(top, None, params)
        nl = Netlist(
            name=top.name,
            inputs=[],
            outputs=[],
            use_comparators=self.use_comparators,
            use_macros=self.use_macros,
        )
        nl.net_names[CONST0] = "0"
        nl.net_names[CONST1] = "1"
        self.nl = nl

        in_args: list[list[int]] = []
        for p in top.inputs:
            pw = _eval_const(p.width, top_cenv, top.filename)
            if pw <= 0:
                raise RSLError(f"Port {p.name!r} width must be >= 1, got {pw}", p.line, p.col, top.filename)
            bits = [nl.new_net(f"{p.name}[{i}]" if pw > 1 else p.name) for i in range(pw)]
            nl.inputs.append((p.name, bits))
            in_args.append(bits)

        out_lists = self._instantiate(top, in_args, prefix="", call_stack=set(), cenv=top_cenv)
        for p, bits in zip(top.outputs, out_lists):
            pw = len(bits)
            for i, b in enumerate(bits):
                lbl = f"{p.name}[{i}]" if pw > 1 else p.name
                nl.net_names.setdefault(b, lbl)
            nl.outputs.append((p.name, bits))

        nl.flatten_aliases()

        # Check for undriven nets referenced by outputs or gates or DFFs
        defined: set[int] = {CONST0, CONST1}
        for _, bits in nl.inputs:
            defined.update(bits)
        defined.update(nl.gates.keys())
        for d in nl.dffs:
            defined.add(d.q)
        for m in nl.macros:
            defined.update(m.all_output_nets())
        for name, bits in nl.outputs:
            for i, b in enumerate(bits):
                if b not in defined:
                    lbl = f"{name}[{i}]" if len(bits) > 1 else name
                    raise RSLError(f"Output {lbl!r} is never assigned")
        for g in nl.gates.values():
            for x in g.inputs:
                if x not in defined:
                    raise RSLError(f"Wire {nl.net_names.get(x, x)!r} is used but never assigned")
        for d in nl.dffs:
            if d.d not in defined:
                raise RSLError(f"Register {d.label!r} D input is never assigned")
            if d.clk not in defined:
                raise RSLError(f"Register {d.label!r} clock is never assigned")
        for m in nl.macros:
            for x in m.all_input_nets():
                if x not in defined:
                    raise RSLError(f"Macro {m.label!r} input {nl.net_names.get(x, x)!r} is never assigned")
        return nl

    def _instantiate(
        self,
        mod: ModuleDecl,
        in_args: list[list[int]],
        prefix: str,
        call_stack: set[str],
        cenv: dict[str, int] | None = None,
    ) -> list[list[int]]:
        assert self.nl is not None
        nl = self.nl
        cenv = dict(cenv or _bind_params(mod, None))
        if mod.name in call_stack:
            raise RSLError(f"Recursive module instantiation of {mod.name!r}", mod.line, mod.col, mod.filename)
        if len(in_args) != len(mod.inputs):
            raise RSLError(
                f"Module {mod.name!r} expects {len(mod.inputs)} input(s), got {len(in_args)}",
                mod.line,
                mod.col,
                mod.filename,
            )

        scope: dict[str, list[int]] = {}
        roms: dict[str, ROMDecl] = {}
        reg_clks: dict[str, str | None] = {}
        reg_d_nets: dict[str, list[int]] = {}  # reg name -> placeholder D nets
        reg_next_exprs: dict[str, list[int]] = {}  # reg name -> current next-state bit nets (default = q)
        reg_names: set[str] = set()
        input_names: set[str] = set()
        fn = mod.filename

        def lbl(name: str, width: int, i: int) -> str:
            base = f"{prefix}{name}"
            return f"{base}[{i}]" if width > 1 else base

        for p, bits in zip(mod.inputs, in_args):
            pw = _eval_const(p.width, cenv, fn)
            if len(bits) != pw:
                raise RSLError(
                    f"Module {mod.name!r} input {p.name!r} expects width {pw}, got {len(bits)}",
                    p.line,
                    p.col,
                    fn,
                )
            scope[p.name] = list(bits)
            input_names.add(p.name)

        out_lists: list[list[int]] = []
        for p in mod.outputs:
            if p.name in scope:
                raise RSLError(f"Duplicate port name {p.name!r}", p.line, p.col, fn)
            pw = _eval_const(p.width, cenv, fn)
            if pw <= 0:
                raise RSLError(f"Output {p.name!r} width must be >= 1, got {pw}", p.line, p.col, fn)
            bits = [nl.new_net(lbl(p.name, pw, i)) for i in range(pw)]
            scope[p.name] = bits
            out_lists.append(bits)

        # Pre-declare all top-level wires and regs so forward references work cleanly
        for stmt in mod.body:
            if isinstance(stmt, WireDecl):
                if stmt.name in scope:
                    raise RSLError(f"Duplicate signal name {stmt.name!r}", stmt.line, stmt.col, fn)
                sw = _eval_const(stmt.width, cenv, fn)
                if sw <= 0:
                    raise RSLError(f"Wire {stmt.name!r} width must be >= 1, got {sw}", stmt.line, stmt.col, fn)
                scope[stmt.name] = [nl.new_net(lbl(stmt.name, sw, i)) for i in range(sw)]
            elif isinstance(stmt, RegDecl):
                if stmt.name in scope:
                    raise RSLError(f"Duplicate signal name {stmt.name!r}", stmt.line, stmt.col, fn)
                rw = _eval_const(stmt.width, cenv, fn)
                if rw <= 0:
                    raise RSLError(f"Register {stmt.name!r} width must be >= 1, got {rw}", stmt.line, stmt.col, fn)
                q_bits = [nl.new_net(lbl(stmt.name, rw, i)) for i in range(rw)]
                scope[stmt.name] = q_bits
                reg_names.add(stmt.name)
                reg_clks[stmt.name] = stmt.clk
                reg_next_exprs[stmt.name] = list(q_bits)  # hold value if unassigned
                reg_d_nets[stmt.name] = []

            elif isinstance(stmt, ROMDecl):
                if stmt.name in scope or stmt.name in roms:
                    raise RSLError(f"Duplicate ROM/signal name {stmt.name!r}", stmt.line, stmt.col, fn)
                roms[stmt.name] = stmt

        next_stack = call_stack | {mod.name}

        def err(msg: str, node: Expr | Stmt) -> RSLError:
            return RSLError(msg, getattr(node, "line", None), getattr(node, "col", None), fn)

        def eval_lvalue(expr: Expr, allow_reg: bool) -> tuple[list[int], set[str]]:
            if isinstance(expr, Ident):
                if expr.name not in scope:
                    raise err(f"Unknown signal {expr.name!r}", expr)
                if expr.name in input_names:
                    raise err(f"Cannot assign to input port {expr.name!r}", expr)
                if expr.name in reg_names and not allow_reg:
                    raise err(f"Register {expr.name!r} must be assigned with '<=' (non-blocking)", expr)
                if expr.name not in reg_names and allow_reg:
                    raise err(f"Wire/output {expr.name!r} must be assigned with '=' (not '<=')", expr)
                return scope[expr.name], {expr.name}
            if isinstance(expr, IndexExpr):
                base_bits, names = eval_lvalue(expr.base, allow_reg)
                iv = _eval_const(expr.index, cenv, fn)
                if not (0 <= iv < len(base_bits)):
                    raise err(f"Bit index {iv} out of range for width {len(base_bits)}", expr)
                return [base_bits[iv]], names
            if isinstance(expr, SliceExpr):
                base_bits, names = eval_lvalue(expr.base, allow_reg)
                mv = _eval_const(expr.msb, cenv, fn)
                lv = _eval_const(expr.lsb, cenv, fn)
                if mv < lv or lv < 0 or mv >= len(base_bits):
                    raise err(f"Invalid slice [{mv}:{lv}] for width {len(base_bits)}", expr)
                return base_bits[lv : mv + 1], names
            if isinstance(expr, ConcatExpr):
                bits: list[int] = []
                names: set[str] = set()
                # MSB-first -> reverse to build LSB-first
                for part in reversed(expr.parts):
                    pb, pn = eval_lvalue(part, allow_reg)
                    bits.extend(pb)
                    names.update(pn)
                return bits, names
            raise err("Invalid assignment target", expr)

        def fit_width(bits: list[int], width: int, expr: Expr, is_unsized: bool) -> list[int]:
            if len(bits) == width:
                return bits
            if is_unsized and len(bits) < width:
                return bits + [CONST0] * (width - len(bits))
            raise err(f"Width mismatch: expected {width} bit(s), got {len(bits)}", expr)

        def match_pair(
            a_expr: Expr, b_expr: Expr, hint: int | None = None
        ) -> tuple[list[int], list[int]]:
            a_uns = isinstance(a_expr, NumberLit) and a_expr.width is None
            b_uns = isinstance(b_expr, NumberLit) and b_expr.width is None
            if a_uns and not b_uns:
                b = eval_expr(b_expr, hint)
                a = eval_expr(a_expr, len(b))
                return a, b
            if b_uns and not a_uns:
                a = eval_expr(a_expr, hint)
                b = eval_expr(b_expr, len(a))
                return a, b
            if a_uns and b_uns:
                w = hint or max(_const_width(a_expr.value), _const_width(b_expr.value))
                return eval_expr(a_expr, w), eval_expr(b_expr, w)
            a = eval_expr(a_expr, hint)
            b = eval_expr(b_expr, hint)
            if len(a) != len(b):
                raise err(f"Operand width mismatch: {len(a)} vs {len(b)}", a_expr)
            return a, b

        def eval_call_multi(call: CallExpr) -> list[list[int]]:
            # Built-in dff(d, clk)
            if call.name == "dff":
                if len(call.args) != 2:
                    raise err("Built-in dff(d, clk) takes exactly 2 arguments", call)
                d_bits = eval_expr(call.args[0])
                clk_bits = eval_expr(call.args[1], 1)
                if len(clk_bits) != 1:
                    raise err(f"dff clock must be 1 bit, got {len(clk_bits)}", call.args[1])
                q_bits: list[int] = []
                for i, db in enumerate(d_bits):
                    qb = nl.new_net(f"{prefix}dff_{nl.next_net}[{i}]" if len(d_bits) > 1 else f"{prefix}dff_{nl.next_net}")
                    nl.dffs.append(DFF(q=qb, d=db, clk=clk_bits[0], label=nl.net_names.get(qb, "")))
                    q_bits.append(qb)
                return [q_bits]

            # Built-in add(a, b, cin) -> (sum, cout)
            if call.name == "add":
                if len(call.args) != 3:
                    raise err("Built-in add(a, b, cin) takes exactly 3 arguments", call)
                a_bits, b_bits = match_pair(call.args[0], call.args[1])
                cin_bits = eval_expr(call.args[2], 1)
                if len(cin_bits) != 1:
                    raise err(f"add cin must be 1 bit, got {len(cin_bits)}", call.args[2])
                s_bits, cout = nl.add_bits(a_bits, b_bits, cin=cin_bits[0])
                return [s_bits, [cout]]

            # Built-in regfile(clk, we, waddr, wdata, raddr) -> rdata
            if call.name == "regfile":
                if len(call.args) != 5:
                    raise err("Built-in regfile(clk, we, waddr, wdata, raddr) takes 5 arguments", call)
                clk_b = eval_expr(call.args[0], 1)
                we_b = eval_expr(call.args[1], 1)
                wa_b = eval_expr(call.args[2])
                wd_b = eval_expr(call.args[3])
                ra_b = eval_expr(call.args[4], len(wa_b))
                if len(clk_b) != 1 or len(we_b) != 1:
                    raise err("regfile clk and we must be 1 bit", call)
                if len(wa_b) != len(ra_b):
                    raise err(f"regfile waddr ({len(wa_b)}) and raddr ({len(ra_b)}) widths must match", call)
                depth = 1 << len(wa_b)
                width = len(wd_b)
                if nl.use_macros:
                    inst = nl.emit_macro(
                        RegFileMacro(depth, width, len(wa_b)),
                        {"clk": clk_b, "we": we_b, "waddr": wa_b, "wdata": wd_b, "raddr": ra_b},
                        label=f"{prefix}rf{depth}x{width}",
                    )
                    return [inst.outputs["rdata"]]
                # Gate-level fallback when --no-macros is set
                regs: list[list[int]] = []
                for r in range(depth):
                    rbits = _int_to_bits(r, len(wa_b))
                    wsel = nl.emit_and([we_b[0]] + [nl.xnor_(wa_b[k], rbits[k]) for k in range(len(wa_b))])
                    q_bits = [nl.new_net(f"{prefix}rf_r{r}[{b}]") for b in range(width)]
                    for b in range(width):
                        nxt = nl.mux_(wsel, wd_b[b], q_bits[b])
                        nl.dffs.append(DFF(q=q_bits[b], d=nxt, clk=clk_b[0], label=f"rf_r{r}[{b}]"))
                    regs.append(q_bits)
                out_bits = list(regs[0])
                for r in range(1, depth):
                    rbits = _int_to_bits(r, len(ra_b))
                    rsel = nl.emit_and([nl.xnor_(ra_b[k], rbits[k]) for k in range(len(ra_b))])
                    out_bits = [nl.mux_(rsel, regs[r][b], out_bits[b]) for b in range(width)]
                return [out_bits]

            if call.name not in self.modules:
                raise err(f"Unknown module {call.name!r}", call)
            callee = self.modules[call.name]
            if len(call.args) != len(callee.inputs):
                raise err(
                    f"Module {call.name!r} expects {len(callee.inputs)} argument(s), got {len(call.args)}",
                    call,
                )
            targs = [_eval_const(ta, cenv, fn) for ta in call.type_args] if call.type_args else None
            sub_cenv = _bind_params(callee, targs)
            evaluated_args = [eval_expr(arg, _eval_const(port.width, sub_cenv, callee.filename)) for arg, port in zip(call.args, callee.inputs)]
            sub_prefix = f"{prefix}{call.name}_{call.line}_{call.col}."
            return self._instantiate(callee, evaluated_args, sub_prefix, next_stack, cenv=sub_cenv)

        def eval_expr(expr: Expr, width_hint: int | None = None) -> list[int]:
            if isinstance(expr, NumberLit):
                if expr.width is not None:
                    return _int_to_bits(expr.value, expr.width)
                w = width_hint if width_hint is not None else _const_width(expr.value)
                if expr.value >= (1 << w):
                    raise err(f"Literal {expr.value} does not fit in {w} bit(s)", expr)
                return _int_to_bits(expr.value, w)

            if isinstance(expr, Ident):
                if expr.name in scope:
                    return list(scope[expr.name])
                if expr.name in cenv:
                    v = cenv[expr.name]
                    w = width_hint if width_hint is not None else _const_width(v)
                    return _int_to_bits(v, w)
                raise err(f"Unknown signal {expr.name!r}", expr)

            if isinstance(expr, IndexExpr):
                base = eval_expr(expr.base)
                iv = _eval_const(expr.index, cenv, fn)
                if not (0 <= iv < len(base)):
                    raise err(f"Bit index {iv} out of range for width {len(base)}", expr)
                return [base[iv]]

            if isinstance(expr, SliceExpr):
                base = eval_expr(expr.base)
                mv = _eval_const(expr.msb, cenv, fn)
                lv = _eval_const(expr.lsb, cenv, fn)
                if mv < lv or lv < 0 or mv >= len(base):
                    raise err(f"Invalid slice [{mv}:{lv}] for width {len(base)}", expr)
                return base[lv : mv + 1]

            if isinstance(expr, ConcatExpr):
                out: list[int] = []
                for part in reversed(expr.parts):
                    out.extend(eval_expr(part))
                return out

            if isinstance(expr, ReplicateExpr):
                cnt = _eval_const(expr.count, cenv, fn)
                if cnt <= 0:
                    raise err(f"Replication count must be >= 1, got {cnt}", expr)
                inner = eval_expr(expr.expr)
                return inner * cnt

            if isinstance(expr, UnaryExpr):
                op = expr.op
                if op == "~":
                    return [nl.not_(b) for b in eval_expr(expr.operand, width_hint)]
                if op == "!":
                    bits = eval_expr(expr.operand)
                    return [nl.nor_(bits)]
                if op == "-":
                    bits = eval_expr(expr.operand, width_hint)
                    inv = [nl.not_(b) for b in bits]
                    res, _ = nl.add_bits(inv, [CONST0] * len(bits), cin=CONST1)
                    return res
                raise err(f"Unsupported unary operator {op!r}", expr)

            if isinstance(expr, BinaryExpr):
                op = expr.op
                if op == "&&":
                    op = "&"
                elif op == "||":
                    op = "|"

                if op in ("<<", ">>"):
                    amt = _eval_const(expr.right, cenv, fn)
                    a = eval_expr(expr.left, width_hint)
                    w = len(a)
                    if amt >= w:
                        return [CONST0] * w
                    if op == "<<":
                        return [CONST0] * amt + a[: w - amt]
                    return a[amt:] + [CONST0] * amt

                if op in ("==", "!=", "<", ">", "<=", ">="):
                    a, b = match_pair(expr.left, expr.right)
                    if op == "==":
                        return [nl.emit_and([nl.xnor_(ai, bi) for ai, bi in zip(a, b)])]
                    if op == "!=":
                        return [nl.or_([nl.xor_(ai, bi) for ai, bi in zip(a, b)])]
                    # Unsigned comparison via subtraction: a - b = a + ~b + 1
                    # cout == 1 iff a >= b
                    inv_b = [nl.not_(bi) for bi in b]
                    _, ge = nl.add_bits(a, inv_b, cin=CONST1, allow_macro=False)
                    if op == ">=":
                        return [ge]
                    if op == "<":
                        return [nl.not_(ge)]
                    # For > and <=, swap operands: b >= a iff a <= b
                    inv_a = [nl.not_(ai) for ai in a]
                    _, le = nl.add_bits(b, inv_a, cin=CONST1, allow_macro=False)
                    if op == "<=":
                        return [le]
                    return [nl.not_(le)]

                a, b = match_pair(expr.left, expr.right, width_hint)
                if op == "&":
                    return [nl.emit_and([ai, bi]) for ai, bi in zip(a, b)]
                if op == "|":
                    return [nl.or_([ai, bi]) for ai, bi in zip(a, b)]
                if op == "^":
                    return [nl.xor_(ai, bi) for ai, bi in zip(a, b)]
                if op == "~&":
                    return [nl.emit_nand([ai, bi]) for ai, bi in zip(a, b)]
                if op == "~|":
                    return [nl.nor_([ai, bi]) for ai, bi in zip(a, b)]
                if op == "~^":
                    return [nl.xnor_(ai, bi) for ai, bi in zip(a, b)]
                if op == "+":
                    res, _ = nl.add_bits(a, b, cin=CONST0)
                    return res
                if op == "-":
                    inv_b = [nl.not_(bi) for bi in b]
                    res, _ = nl.add_bits(a, inv_b, cin=CONST1)
                    return res
                raise err(f"Unsupported binary operator {op!r}", expr)

            if isinstance(expr, ROMReadExpr):
                if expr.rom_name not in roms:
                    raise err(f"Unknown ROM {expr.rom_name!r}", expr)
                rdecl = roms[expr.rom_name]
                addr_bits = max(1, (rdecl.depth - 1).bit_length())
                addr = eval_expr(expr.addr, addr_bits)
                if len(addr) != addr_bits:
                    raise err(f"ROM {rdecl.name!r} (depth {rdecl.depth}) expects {addr_bits}-bit address, got {len(addr)}", expr.addr)
                if nl.use_macros:
                    inst = nl.emit_macro(
                        ROMMacro(tuple(rdecl.values), rdecl.width, addr_bits),
                        {"addr": addr},
                        label=f"{prefix}{rdecl.name}",
                    )
                    return inst.outputs["out"]
                # Gate-level fallback when --no-macros is set
                acc = _int_to_bits(0, rdecl.width)
                for w, val in enumerate(rdecl.values):
                    if val == 0:
                        continue
                    wbits = _int_to_bits(w, addr_bits)
                    hit = nl.emit_and([nl.xnor_(addr[k], wbits[k]) for k in range(addr_bits)])
                    vbits = _int_to_bits(val, rdecl.width)
                    acc = [nl.mux_(hit, vbits[b], acc[b]) for b in range(rdecl.width)]
                return acc

            if isinstance(expr, MatchExpr):
                scrut = eval_expr(expr.scrutinee)
                sw = len(scrut)
                acc = eval_expr(expr.default_expr, width_hint)
                rw = len(acc)
                for pats, res_expr in reversed(expr.arms):
                    r_bits = eval_expr(res_expr, rw)
                    r_bits = fit_width(r_bits, rw, res_expr, isinstance(res_expr, NumberLit) and res_expr.width is None)
                    hits: list[int] = []
                    for p in pats:
                        if p < 0 or p >= (1 << sw):
                            raise err(f"match pattern {p} does not fit in {sw}-bit scrutinee", expr)
                        pbits = _int_to_bits(p, sw)
                        hits.append(nl.emit_and([nl.xnor_(scrut[k], pbits[k]) for k in range(sw)]))
                    sel = nl.or_(hits) if len(hits) > 1 else hits[0]
                    acc = [nl.mux_(sel, r_bits[b], acc[b]) for b in range(rw)]
                return acc

            if isinstance(expr, MuxExpr):
                sel = eval_expr(expr.cond, 1)
                if len(sel) != 1:
                    raise err(f"Mux condition must be 1 bit, got {len(sel)}", expr.cond)
                t_bits, e_bits = match_pair(expr.then_expr, expr.else_expr, width_hint)
                return [nl.mux_(sel[0], tb, eb) for tb, eb in zip(t_bits, e_bits)]

            if isinstance(expr, CallExpr):
                outs = eval_call_multi(expr)
                if len(outs) != 1:
                    raise err(
                        f"Module {expr.name!r} returns {len(outs)} outputs; unpack them with `(a, b) = {expr.name}(...)`",
                        expr,
                    )
                return outs[0]

            raise err(f"Unsupported expression {type(expr).__name__}", expr)

        def assign_reg_bits(target: Expr, val_bits: list[int], cond: int, clk_name: str, stmt: Stmt) -> None:
            # Resolve which register bits are targeted
            if isinstance(target, Ident):
                rname = target.name
                if rname not in reg_names:
                    raise err(f"Non-blocking assignment '<=' target {rname!r} must be a 'reg'", target)
                indices = list(range(len(scope[rname])))
            elif isinstance(target, IndexExpr) and isinstance(target.base, Ident):
                rname = target.base.name
                if rname not in reg_names:
                    raise err(f"Non-blocking assignment '<=' target {rname!r} must be a 'reg'", target)
                iv = _eval_const(target.index, cenv, fn)
                if not (0 <= iv < len(scope[rname])):
                    raise err(f"Bit index {iv} out of range for register {rname!r}", target)
                indices = [iv]
            elif isinstance(target, SliceExpr) and isinstance(target.base, Ident):
                rname = target.base.name
                if rname not in reg_names:
                    raise err(f"Non-blocking assignment '<=' target {rname!r} must be a 'reg'", target)
                mv = _eval_const(target.msb, cenv, fn)
                lv = _eval_const(target.lsb, cenv, fn)
                if mv < lv or lv < 0 or mv >= len(scope[rname]):
                    raise err(f"Invalid slice [{mv}:{lv}] for register {rname!r}", target)
                indices = list(range(lv, mv + 1))
            else:
                raise err("Unsupported target for '<=' (use a register, bit index, or slice)", target)

            if reg_clks[rname] is None:
                reg_clks[rname] = clk_name
            elif reg_clks[rname] != clk_name:
                raise err(
                    f"Register {rname!r} is driven by multiple clocks ({reg_clks[rname]!r} and {clk_name!r})",
                    stmt,
                )
            if len(val_bits) != len(indices):
                raise err(f"Width mismatch assigning to {rname!r}: expected {len(indices)}, got {len(val_bits)}", stmt)
            for idx, vb in zip(indices, val_bits):
                prev = reg_next_exprs[rname][idx]
                reg_next_exprs[rname][idx] = nl.mux_(cond, vb, prev)

        def exec_stmt(stmt: Stmt, cur_clk: str | None = None, guard: int = CONST1, in_loop: bool = False) -> None:
            if isinstance(stmt, WireDecl):
                sw = _eval_const(stmt.width, cenv, fn)
                if sw <= 0:
                    raise err(f"Wire {stmt.name!r} width must be >= 1, got {sw}", stmt)
                if in_loop:
                    scope[stmt.name] = [nl.new_net(lbl(stmt.name, sw, i)) for i in range(sw)]
                if stmt.init is not None:
                    val = eval_expr(stmt.init, sw)
                    val = fit_width(val, sw, stmt.init, isinstance(stmt.init, NumberLit) and stmt.init.width is None)
                    for tb, sb in zip(scope[stmt.name], val):
                        nl.bind(tb, sb, (stmt.line, stmt.col, fn))
                return

            if isinstance(stmt, ForStmt):
                s_val = _eval_const(stmt.start, cenv, fn)
                e_val = _eval_const(stmt.end, cenv, fn)
                had_var = stmt.var in cenv
                prev_var = cenv.get(stmt.var)
                saved_keys = set(scope.keys())
                for v in range(s_val, e_val):
                    cenv[stmt.var] = v
                    saved_vals = {k: scope[k] for k in saved_keys}
                    for sub in stmt.body:
                        exec_stmt(sub, cur_clk=cur_clk, guard=guard, in_loop=True)
                    # Drop loop-local wires after each iteration
                    for k in list(scope.keys()):
                        if k not in saved_keys:
                            del scope[k]
                    scope.update(saved_vals)
                if had_var and prev_var is not None:
                    cenv[stmt.var] = prev_var
                else:
                    cenv.pop(stmt.var, None)
                return

            if isinstance(stmt, (RegDecl, ROMDecl)):
                return

            if isinstance(stmt, AssignStmt):
                if cur_clk is not None:
                    raise err("Use '<=' (not '=') inside `on posedge(...)` blocks", stmt)
                if len(stmt.targets) > 1:
                    if not isinstance(stmt.value, CallExpr):
                        raise err("Multi-target assignment requires a module call on the right-hand side", stmt)
                    outs = eval_call_multi(stmt.value)
                    if len(outs) != len(stmt.targets):
                        raise err(
                            f"Expected {len(stmt.targets)} outputs from {stmt.value.name!r}, got {len(outs)}",
                            stmt,
                        )
                    for tgt, ob in zip(stmt.targets, outs):
                        tbits, _ = eval_lvalue(tgt, allow_reg=False)
                        if len(tbits) != len(ob):
                            raise err(f"Width mismatch in multi-target assignment: {len(tbits)} vs {len(ob)}", stmt)
                        for tb, sb in zip(tbits, ob):
                            nl.bind(tb, sb, (stmt.line, stmt.col, fn))
                else:
                    tbits, _ = eval_lvalue(stmt.targets[0], allow_reg=False)
                    val = eval_expr(stmt.value, len(tbits))
                    val = fit_width(
                        val,
                        len(tbits),
                        stmt.value,
                        isinstance(stmt.value, NumberLit) and stmt.value.width is None,
                    )
                    for tb, sb in zip(tbits, val):
                        nl.bind(tb, sb, (stmt.line, stmt.col, fn))
                return

            if isinstance(stmt, NonBlockAssignStmt):
                # Determine clock
                tbits, rnames = eval_lvalue(stmt.target, allow_reg=True)
                clk = stmt.clk or cur_clk
                if clk is None and len(rnames) == 1:
                    clk = reg_clks[next(iter(rnames))]
                if clk is None:
                    raise err(
                        "Register assignment requires a clock: use `reg q @ clk;`, `q <= d @ clk;`, or `on posedge(clk) { ... }`",
                        stmt,
                    )
                val = eval_expr(stmt.value, len(tbits))
                val = fit_width(
                    val,
                    len(tbits),
                    stmt.value,
                    isinstance(stmt.value, NumberLit) and stmt.value.width is None,
                )
                assign_reg_bits(stmt.target, val, guard, clk, stmt)
                return

            if isinstance(stmt, OnPosedgeStmt):
                if cur_clk is not None:
                    raise err("Nested `on posedge` blocks are not allowed", stmt)
                if stmt.clk not in scope:
                    raise err(f"Unknown clock signal {stmt.clk!r}", stmt)
                if len(scope[stmt.clk]) != 1:
                    raise err(f"Clock signal {stmt.clk!r} must be 1 bit", stmt)
                for sub in stmt.body:
                    exec_stmt(sub, cur_clk=stmt.clk, guard=guard)
                return

            if isinstance(stmt, IfStmt):
                if cur_clk is None:
                    raise err("`if` statements are only supported inside `on posedge(...)` blocks; use `cond ? a : b` for combinational logic", stmt)
                cb = eval_expr(stmt.cond, 1)
                if len(cb) != 1:
                    raise err(f"`if` condition must be 1 bit, got {len(cb)}", stmt.cond)
                then_g = nl.emit_and([guard, cb[0]])
                else_g = nl.emit_and([guard, nl.not_(cb[0])])
                for sub in stmt.then_body:
                    exec_stmt(sub, cur_clk=cur_clk, guard=then_g)
                for sub in stmt.else_body:
                    exec_stmt(sub, cur_clk=cur_clk, guard=else_g)
                return

            raise err(f"Unsupported statement {type(stmt).__name__}", stmt)

        for stmt in mod.body:
            exec_stmt(stmt)

        # Emit DFFs for all declared registers
        for rname in sorted(reg_names):
            clk_name = reg_clks[rname]
            if clk_name is None:
                raise RSLError(f"Register {rname!r} has no clock and is never assigned", mod.line, mod.col, fn)
            if clk_name not in scope or len(scope[clk_name]) != 1:
                raise RSLError(f"Invalid clock signal {clk_name!r} for register {rname!r}", mod.line, mod.col, fn)
            clk_net = scope[clk_name][0]
            q_bits = scope[rname]
            d_bits = reg_next_exprs[rname]
            for i, (qb, db) in enumerate(zip(q_bits, d_bits)):
                nl.dffs.append(DFF(q=qb, d=db, clk=clk_net, label=lbl(rname, len(q_bits), i)))

        return out_lists
