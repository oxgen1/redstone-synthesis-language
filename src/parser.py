"""Recursive-descent parser for RSL."""

from __future__ import annotations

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
    PortDecl,
    Program,
    ROMDecl,
    ROMReadExpr,
    RegDecl,
    ReplicateExpr,
    SliceExpr,
    Stmt,
    TypeParam,
    UnaryExpr,
    WireDecl,
)
from .lexer import RSLError, Token, tokenize


def _parse_number_token(tok: Token, filename: str | None) -> NumberLit:
    raw = tok.value.replace("_", "")
    if "'" in raw:
        w_str, rest = raw.split("'", 1)
        width = int(w_str)
        if width <= 0:
            raise RSLError(f"Literal width must be >= 1, got {width}", tok.line, tok.col, filename)
        base_ch = rest[0].lower()
        digits = rest[1:]
        if not digits:
            raise RSLError(f"Missing digits in literal {tok.value!r}", tok.line, tok.col, filename)
        base = {"b": 2, "d": 10, "h": 16}[base_ch]
        try:
            val = int(digits, base)
        except ValueError as exc:
            raise RSLError(f"Invalid literal {tok.value!r}", tok.line, tok.col, filename) from exc
        if val >= (1 << width):
            raise RSLError(
                f"Literal {tok.value!r} (value {val}) overflows {width}-bit width",
                tok.line,
                tok.col,
                filename,
            )
        return NumberLit(val, width, tok.line, tok.col)
    val = int(raw, 10)
    return NumberLit(val, None, tok.line, tok.col)


class Parser:
    def __init__(self, tokens: list[Token], filename: str | None = None):
        self.tokens = tokens
        self.pos = 0
        self.filename = filename
        self.consts: dict[str, int] = {}
        self.rom_names: set[str] = set()

    def peek(self, offset: int = 0) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def at(self, kind: str, offset: int = 0) -> bool:
        return self.peek(offset).kind == kind

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def expect(self, kind: str, msg: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind:
            raise RSLError(
                msg or f"Expected {kind}, got {tok.kind} ({tok.value!r})",
                tok.line,
                tok.col,
                self.filename,
            )
        return self.advance()

    def match(self, kind: str) -> Token | None:
        if self.at(kind):
            return self.advance()
        return None

    def parse_program(self) -> Program:
        imports: list[tuple[str, int, int]] = []
        modules: list[ModuleDecl] = []
        while not self.at("EOF"):
            if self.at("IMPORT"):
                tok = self.advance()
                path_tok = self.expect("STRING", "Expected quoted file path after 'import'")
                self.expect("SEMI")
                imports.append((path_tok.value, tok.line, tok.col))
            elif self.at("CONST"):
                self.advance()
                name = self.expect("IDENT").value
                self.expect("ASSIGN")
                val = self._parse_const_int()
                self.expect("SEMI")
                self.consts[name] = val
            elif self.at("MODULE"):
                modules.append(self.parse_module())
            else:
                tok = self.peek()
                raise RSLError(
                    f"Expected 'module', 'const', or 'import', got {tok.value!r}",
                    tok.line,
                    tok.col,
                    self.filename,
                )
        return Program(imports=imports, consts=dict(self.consts), modules=modules)

    def _parse_const_expr(self) -> Expr:
        """Parse a compile-time integer expression (supports +, -, *, /, parens, numbers, idents)."""
        expr = self._parse_const_mul()
        while self.at("PLUS") or self.at("MINUS"):
            op = self.advance()
            right = self._parse_const_mul()
            expr = BinaryExpr(op.value, expr, right, op.line, op.col)
        return expr

    def _parse_const_mul(self) -> Expr:
        expr = self._parse_const_atom()
        while self.at("STAR") or self.at("SLASH"):
            op = self.advance()
            right = self._parse_const_atom()
            expr = BinaryExpr(op.value, expr, right, op.line, op.col)
        return expr

    def _parse_const_atom(self) -> Expr:
        tok = self.peek()
        if tok.kind == "MINUS":
            self.advance()
            return UnaryExpr("-", self._parse_const_atom(), tok.line, tok.col)
        if tok.kind == "LPAREN":
            self.advance()
            e = self._parse_const_expr()
            self.expect("RPAREN")
            return e
        if tok.kind == "NUMBER":
            self.advance()
            return _parse_number_token(tok, self.filename)
        if tok.kind == "IDENT":
            self.advance()
            if tok.value in self.consts:
                return NumberLit(self.consts[tok.value], None, tok.line, tok.col)
            return Ident(tok.value, tok.line, tok.col)
        raise RSLError(f"Expected constant expression, got {tok.value!r}", tok.line, tok.col, self.filename)

    def _eval_static_int(self, expr: Expr) -> int:
        if isinstance(expr, NumberLit):
            return expr.value
        if isinstance(expr, UnaryExpr) and expr.op == "-":
            return -self._eval_static_int(expr.operand)
        if isinstance(expr, BinaryExpr):
            l = self._eval_static_int(expr.left)
            r = self._eval_static_int(expr.right)
            if expr.op == "+": return l + r
            if expr.op == "-": return l - r
            if expr.op == "*": return l * r
            if expr.op == "/":
                if r == 0:
                    raise RSLError("Division by zero in constant expression", expr.line, expr.col, self.filename)
                return l // r
        raise RSLError("Expected integer constant", expr.line, expr.col, self.filename)

    def _parse_const_int(self) -> int:
        return self._eval_static_int(self._parse_const_expr())

    def parse_module(self) -> ModuleDecl:
        mtok = self.expect("MODULE")
        name_tok = self.expect("IDENT", "Expected module name")
        params: list[TypeParam] = []
        if self.match("LT"):
            if not self.at("GT"):
                while True:
                    ptok = self.expect("IDENT", "Expected parameter name")
                    default: int | None = None
                    if self.match("ASSIGN"):
                        default = self._parse_const_int()
                    params.append(TypeParam(ptok.value, default, ptok.line, ptok.col))
                    if not self.match("COMMA"):
                        break
            self.expect("GT", "Expected '>' after module parameters")
        self.expect("LPAREN")
        inputs: list[PortDecl] = []
        if not self.at("RPAREN"):
            inputs.append(self.parse_port())
            while self.match("COMMA"):
                if self.at("RPAREN"):
                    break
                inputs.append(self.parse_port())
        self.expect("RPAREN")

        outputs: list[PortDecl] = []
        if self.match("ARROW"):
            if self.match("LPAREN"):
                if not self.at("RPAREN"):
                    outputs.append(self.parse_port())
                    while self.match("COMMA"):
                        if self.at("RPAREN"):
                            break
                        outputs.append(self.parse_port())
                self.expect("RPAREN")
            else:
                outputs.append(self.parse_port())

        self.expect("LBRACE")
        self.rom_names = set()
        body: list[Stmt] = []
        while not self.at("RBRACE") and not self.at("EOF"):
            body.append(self.parse_stmt())
        self.expect("RBRACE")
        return ModuleDecl(
            name=name_tok.value,
            inputs=inputs,
            outputs=outputs,
            body=body,
            line=mtok.line,
            col=mtok.col,
            filename=self.filename,
            params=params,
        )

    def parse_port(self) -> PortDecl:
        ntok = self.expect("IDENT", "Expected port name")
        width: int | Expr = 1
        if self.match("LBRACKET"):
            width = self._parse_const_expr()
            self.expect("RBRACKET")
        return PortDecl(name=ntok.value, width=width, line=ntok.line, col=ntok.col)

    def parse_stmt(self) -> Stmt:
        if self.at("WIRE") or self.at("LET"):
            wtok = self.advance()
            ntok = self.expect("IDENT", "Expected wire name")
            width: int | Expr = 1
            if self.match("LBRACKET"):
                width = self._parse_const_expr()
                self.expect("RBRACKET")
            init: Expr | None = None
            if self.match("ASSIGN"):
                init = self.parse_expr()
                self.expect("SEMI")
                return WireDecl(ntok.value, width, init, wtok.line, wtok.col)
            # Support `wire c0, c1, c2;` only as a single wire? No, return first and if comma, wait:
            if self.at("COMMA"):
                # Parse remaining as sibling wires by desugaring in block parser — simpler: raise helpful message or parse in loop
                raise RSLError(
                    "Declare one wire per statement (e.g. `wire c0; wire c1;` or `wire c[3];`)",
                    self.peek().line,
                    self.peek().col,
                    self.filename,
                )
            self.expect("SEMI")
            return WireDecl(ntok.value, width, None, wtok.line, wtok.col)

        if self.at("REG"):
            rtok = self.advance()
            ntok = self.expect("IDENT", "Expected register name")
            width = 1
            if self.match("LBRACKET"):
                width = self._parse_const_expr()
                self.expect("RBRACKET")
            clk: str | None = None
            if self.match("AT"):
                clk = self.expect("IDENT", "Expected clock signal name after '@'").value
            self.expect("SEMI")
            return RegDecl(ntok.value, width, clk, rtok.line, rtok.col)

        if self.at("ROM"):
            rtok = self.advance()
            ntok = self.expect("IDENT", "Expected ROM name")
            self.expect("LBRACKET")
            depth = self._parse_const_int()
            self.expect("RBRACKET")
            self.expect("LBRACKET")
            width = self._parse_const_int()
            self.expect("RBRACKET")
            if depth <= 0 or width <= 0:
                raise RSLError("ROM depth and width must be >= 1", rtok.line, rtok.col, self.filename)
            self.expect("ASSIGN")
            self.expect("LBRACE")
            vals: list[int] = []
            if not self.at("RBRACE"):
                vals.append(self._parse_const_int())
                while self.match("COMMA"):
                    if self.at("RBRACE"):
                        break
                    vals.append(self._parse_const_int())
            self.expect("RBRACE")
            self.expect("SEMI")
            if len(vals) > depth:
                raise RSLError(f"ROM {ntok.value!r} initializer has {len(vals)} entries, max {depth}", rtok.line, rtok.col, self.filename)
            for v in vals:
                if v < 0 or v >= (1 << width):
                    raise RSLError(f"ROM {ntok.value!r} value {v} overflows {width}-bit width", rtok.line, rtok.col, self.filename)
            vals.extend([0] * (depth - len(vals)))
            self.rom_names.add(ntok.value)
            return ROMDecl(ntok.value, depth, width, vals, rtok.line, rtok.col)

        if self.at("FOR"):
            ftok = self.advance()
            vtok = self.expect("IDENT", "Expected loop variable name after 'for'")
            self.expect("IN", "Expected 'in' after loop variable")
            start = self._parse_const_expr()
            self.expect("DOTDOT", "Expected '..' in for-loop range (e.g. `for i in 0..N`)")
            end = self._parse_const_expr()
            self.expect("LBRACE")
            body: list[Stmt] = []
            while not self.at("RBRACE") and not self.at("EOF"):
                body.append(self.parse_stmt())
            self.expect("RBRACE")
            return ForStmt(vtok.value, start, end, body, ftok.line, ftok.col)

        if self.at("ON"):
            otok = self.advance()
            self.expect("POSEDGE", "Expected 'posedge' after 'on'")
            self.expect("LPAREN")
            clk = self.expect("IDENT", "Expected clock signal name").value
            self.expect("RPAREN")
            self.expect("LBRACE")
            body: list[Stmt] = []
            while not self.at("RBRACE") and not self.at("EOF"):
                body.append(self.parse_stmt())
            self.expect("RBRACE")
            return OnPosedgeStmt(clk, body, otok.line, otok.col)

        if self.at("IF"):
            return self.parse_if()

        # Multi-target assignment: (a, b[0]) = foo(...);
        if self.at("LPAREN"):
            ltok = self.advance()
            targets = [self.parse_lvalue()]
            while self.match("COMMA"):
                targets.append(self.parse_lvalue())
            self.expect("RPAREN")
            self.expect("ASSIGN")
            val = self.parse_expr()
            self.expect("SEMI")
            return AssignStmt(targets, val, ltok.line, ltok.col)

        # Single-target assignment or non-blocking assignment
        target = self.parse_lvalue()
        if self.match("ASSIGN"):
            val = self.parse_expr()
            self.expect("SEMI")
            return AssignStmt([target], val, target.line, target.col)
        if self.match("LE"):
            val = self.parse_expr()
            clk = None
            if self.match("AT"):
                clk = self.expect("IDENT", "Expected clock signal name after '@'").value
            self.expect("SEMI")
            return NonBlockAssignStmt(target, val, clk, target.line, target.col)

        tok = self.peek()
        raise RSLError(
            f"Expected '=' or '<=' in assignment, got {tok.value!r}",
            tok.line,
            tok.col,
            self.filename,
        )

    def parse_if(self) -> IfStmt:
        itok = self.expect("IF")
        self.expect("LPAREN")
        cond = self.parse_expr()
        self.expect("RPAREN")
        self.expect("LBRACE")
        then_body: list[Stmt] = []
        while not self.at("RBRACE") and not self.at("EOF"):
            then_body.append(self.parse_stmt())
        self.expect("RBRACE")
        else_body: list[Stmt] = []
        if self.match("ELSE"):
            if self.at("IF"):
                else_body.append(self.parse_if())
            else:
                self.expect("LBRACE")
                while not self.at("RBRACE") and not self.at("EOF"):
                    else_body.append(self.parse_stmt())
                self.expect("RBRACE")
        return IfStmt(cond, then_body, else_body, itok.line, itok.col)

    def parse_lvalue(self) -> Expr:
        if self.at("LBRACE"):
            ltok = self.advance()
            parts = [self.parse_lvalue()]
            while self.match("COMMA"):
                parts.append(self.parse_lvalue())
            self.expect("RBRACE")
            return ConcatExpr(parts, ltok.line, ltok.col)
        ntok = self.expect("IDENT", "Expected signal name on left-hand side")
        expr: Expr = Ident(ntok.value, ntok.line, ntok.col)
        if self.match("LBRACKET"):
            first = self._parse_const_expr()
            if self.match("COLON"):
                second = self._parse_const_expr()
                self.expect("RBRACKET")
                return SliceExpr(expr, first, second, ntok.line, ntok.col)
            self.expect("RBRACKET")
            return IndexExpr(expr, first, ntok.line, ntok.col)
        return expr

    # ---- Expressions (precedence low -> high) ----

    def parse_expr(self) -> Expr:
        return self.parse_ternary()

    def parse_ternary(self) -> Expr:
        expr = self.parse_or()
        if self.match("QUESTION"):
            then_e = self.parse_expr()
            self.expect("COLON")
            else_e = self.parse_ternary()
            return MuxExpr(expr, then_e, else_e, expr.line, expr.col)
        return expr

    def parse_or(self) -> Expr:
        expr = self.parse_xor()
        while self.at("OR") or self.at("NOR"):
            op = self.advance()
            right = self.parse_xor()
            expr = BinaryExpr(op.value, expr, right, op.line, op.col)
        return expr

    def parse_xor(self) -> Expr:
        expr = self.parse_and()
        while self.at("XOR") or self.at("XNOR"):
            op = self.advance()
            right = self.parse_and()
            op_str = "~^" if op.kind == "XNOR" else "^"
            expr = BinaryExpr(op_str, expr, right, op.line, op.col)
        return expr

    def parse_and(self) -> Expr:
        expr = self.parse_equality()
        while self.at("AND") or self.at("NAND"):
            op = self.advance()
            right = self.parse_equality()
            expr = BinaryExpr(op.value, expr, right, op.line, op.col)
        return expr

    def parse_equality(self) -> Expr:
        expr = self.parse_compare()
        while self.at("EQ") or self.at("NEQ"):
            op = self.advance()
            right = self.parse_compare()
            expr = BinaryExpr(op.value, expr, right, op.line, op.col)
        return expr

    def parse_compare(self) -> Expr:
        expr = self.parse_shift()
        while self.at("LT") or self.at("GT") or self.at("LE") or self.at("GE"):
            op = self.advance()
            right = self.parse_shift()
            expr = BinaryExpr(op.value, expr, right, op.line, op.col)
        return expr

    def parse_shift(self) -> Expr:
        expr = self.parse_add()
        while self.at("SHL") or self.at("SHR"):
            op = self.advance()
            right = self.parse_add()
            expr = BinaryExpr(op.value, expr, right, op.line, op.col)
        return expr

    def parse_add(self) -> Expr:
        expr = self.parse_unary()
        while self.at("PLUS") or self.at("MINUS"):
            op = self.advance()
            right = self.parse_unary()
            expr = BinaryExpr(op.value, expr, right, op.line, op.col)
        return expr

    def parse_unary(self) -> Expr:
        if self.at("TILDE") or self.at("BANG") or self.at("MINUS"):
            op = self.advance()
            operand = self.parse_unary()
            return UnaryExpr(op.value, operand, op.line, op.col)
        return self.parse_postfix()

    def parse_postfix(self) -> Expr:
        expr = self.parse_primary()
        while self.match("LBRACKET"):
            btok = self.tokens[self.pos - 1]
            # Dynamic indexing on a ROM: ROM[addr_expr]
            if isinstance(expr, Ident) and expr.name in self.rom_names:
                addr = self.parse_expr()
                self.expect("RBRACKET")
                expr = ROMReadExpr(expr.name, addr, btok.line, btok.col)
                continue
            first = self._parse_const_expr()
            if self.match("COLON"):
                second = self._parse_const_expr()
                self.expect("RBRACKET")
                expr = SliceExpr(expr, first, second, btok.line, btok.col)
            else:
                self.expect("RBRACKET")
                expr = IndexExpr(expr, first, btok.line, btok.col)
        return expr

    def _looks_like_generic_call(self) -> bool:
        """Return True if the current '<' begins `<type_args>(` rather than a `<` comparison."""
        if not self.at("LT"):
            return False
        depth = 0
        off = 0
        while True:
            tk = self.peek(off).kind
            if tk in ("EOF", "SEMI", "LBRACE", "RBRACE", "EQ", "NEQ", "LE", "GE"):
                return False
            if tk == "LT":
                depth += 1
            elif tk == "GT":
                depth -= 1
                if depth == 0:
                    return self.peek(off + 1).kind == "LPAREN"
            off += 1

    def parse_primary(self) -> Expr:
        tok = self.peek()
        if tok.kind == "MATCH":
            mtok = self.advance()
            self.expect("LPAREN")
            scrut = self.parse_expr()
            self.expect("RPAREN")
            self.expect("LBRACE")
            arms: list[tuple[list[int], Expr]] = []
            default_expr: Expr | None = None
            while not self.at("RBRACE") and not self.at("EOF"):
                if self.match("DEFAULT") or (self.at("IDENT") and self.peek().value == "_"):
                    if self.tokens[self.pos - 1].kind != "DEFAULT":
                        self.advance()
                    self.match("ARROW") or self.expect("COLON")
                    default_expr = self.parse_expr()
                else:
                    pats = [self._parse_const_int()]
                    while self.match("COMMA"):
                        if self.at("COLON") or self.at("ARROW"):
                            break
                        pats.append(self._parse_const_int())
                    self.match("ARROW") or self.expect("COLON")
                    arms.append((pats, self.parse_expr()))
                self.match("COMMA") or self.match("SEMI")
            self.expect("RBRACE")
            if default_expr is None:
                raise RSLError("`match` expression requires a `default:` or `_:` arm", mtok.line, mtok.col, self.filename)
            return MatchExpr(scrut, arms, default_expr, mtok.line, mtok.col)
        if tok.kind == "NUMBER":
            self.advance()
            return _parse_number_token(tok, self.filename)
        if tok.kind == "IDENT":
            self.advance()
            if tok.value in self.consts and not self.at("LPAREN"):
                return NumberLit(self.consts[tok.value], None, tok.line, tok.col)
            type_args: list[Expr] = []
            if self._looks_like_generic_call():
                self.advance()  # '<'
                while not self.at("GT") and not self.at("EOF"):
                    type_args.append(self._parse_const_expr())
                    if not self.match("COMMA"):
                        break
                self.expect("GT")
            if self.match("LPAREN"):
                args: list[Expr] = []
                if not self.at("RPAREN"):
                    args.append(self.parse_expr())
                    while self.match("COMMA"):
                        if self.at("RPAREN"):
                            break
                        args.append(self.parse_expr())
                self.expect("RPAREN")
                return CallExpr(tok.value, args, tok.line, tok.col, type_args=type_args)
            return Ident(tok.value, tok.line, tok.col)
        if tok.kind == "LPAREN":
            self.advance()
            expr = self.parse_expr()
            self.expect("RPAREN")
            return expr
        if tok.kind == "LBRACE":
            ltok = self.advance()
            first = self.parse_expr()
            # Check for replication {N{expr}}
            if self.match("LBRACE"):
                inner = self.parse_expr()
                self.expect("RBRACE")
                self.expect("RBRACE")
                return ReplicateExpr(first, inner, ltok.line, ltok.col)
            parts = [first]
            while self.match("COMMA"):
                parts.append(self.parse_expr())
            self.expect("RBRACE")
            return ConcatExpr(parts, ltok.line, ltok.col)
        raise RSLError(f"Unexpected token {tok.kind} ({tok.value!r}) in expression", tok.line, tok.col, self.filename)


def parse_source(source: str, filename: str | None = None) -> Program:
    tokens = tokenize(source, filename)
    return Parser(tokens, filename).parse_program()
