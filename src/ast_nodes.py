"""AST node definitions for RSL."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Program:
    imports: list[tuple[str, int, int]]
    consts: dict[str, int]
    modules: list[ModuleDecl]


@dataclass
class TypeParam:
    name: str
    default: int | None
    line: int
    col: int


@dataclass
class PortDecl:
    name: str
    width: int | Expr  # evaluated at elaboration (>= 1)
    line: int
    col: int


@dataclass
class ModuleDecl:
    name: str
    inputs: list[PortDecl]
    outputs: list[PortDecl]
    body: list[Stmt]
    line: int
    col: int
    filename: str | None = None
    params: list[TypeParam] = field(default_factory=list)


# ---- Statements ----

class Stmt:
    pass


@dataclass
class WireDecl(Stmt):
    name: str
    width: int | Expr
    init: Expr | None
    line: int
    col: int


@dataclass
class RegDecl(Stmt):
    name: str
    width: int | Expr
    clk: str | None
    line: int
    col: int


@dataclass
class ForStmt(Stmt):
    var: str
    start: Expr
    end: Expr
    body: list[Stmt]
    line: int
    col: int


@dataclass
class ROMDecl(Stmt):
    name: str
    depth: int
    width: int
    values: list[int]
    line: int
    col: int


@dataclass
class AssignStmt(Stmt):
    targets: list[Expr]  # Ident, IndexExpr, SliceExpr, ConcatExpr
    value: Expr
    line: int
    col: int


@dataclass
class NonBlockAssignStmt(Stmt):
    target: Expr
    value: Expr
    clk: str | None  # optional inline @clk
    line: int
    col: int


@dataclass
class OnPosedgeStmt(Stmt):
    clk: str
    body: list[Stmt]
    line: int
    col: int


@dataclass
class IfStmt(Stmt):
    cond: Expr
    then_body: list[Stmt]
    else_body: list[Stmt]
    line: int
    col: int


# ---- Expressions ----

class Expr:
    line: int
    col: int


@dataclass
class NumberLit(Expr):
    value: int
    width: int | None  # None = unsized (inferred from context, or 1 if 0/1)
    line: int
    col: int


@dataclass
class Ident(Expr):
    name: str
    line: int
    col: int


@dataclass
class IndexExpr(Expr):
    base: Expr
    index: int | Expr
    line: int
    col: int


@dataclass
class SliceExpr(Expr):
    base: Expr
    msb: int | Expr
    lsb: int | Expr
    line: int
    col: int


@dataclass
class ConcatExpr(Expr):
    parts: list[Expr]  # MSB-first, Verilog convention
    line: int
    col: int


@dataclass
class ReplicateExpr(Expr):
    count: int | Expr
    expr: Expr
    line: int
    col: int


@dataclass
class UnaryExpr(Expr):
    op: str  # "~", "!", "-"
    operand: Expr
    line: int
    col: int


@dataclass
class BinaryExpr(Expr):
    op: str  # "&", "|", "^", "~&", "~|", "~^", "+", "-", "==", "!=", "<", ">", "<=", ">=", "<<", ">>"
    left: Expr
    right: Expr
    line: int
    col: int


@dataclass
class MuxExpr(Expr):
    cond: Expr
    then_expr: Expr
    else_expr: Expr
    line: int
    col: int


@dataclass
class MatchExpr(Expr):
    scrutinee: Expr
    arms: list[tuple[list[int], Expr]]  # (list of matching integer literals, result expr)
    default_expr: Expr
    line: int
    col: int


@dataclass
class ROMReadExpr(Expr):
    rom_name: str
    addr: Expr
    line: int
    col: int


@dataclass
class CallExpr(Expr):
    name: str
    args: list[Expr] = field(default_factory=list)
    line: int = 0
    col: int = 0
    type_args: list[Expr] = field(default_factory=list)
