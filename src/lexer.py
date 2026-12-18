"""Lexer for RSL (Redstone Synthesis Language)."""

from __future__ import annotations

from dataclasses import dataclass


class RSLError(Exception):
    """Base error for RSL compilation failures with optional source location."""

    def __init__(self, message: str, line: int | None = None, col: int | None = None, filename: str | None = None):
        self.raw_message = message
        self.line = line
        self.col = col
        self.filename = filename
        loc = ""
        if filename:
            loc += f"{filename}:"
        if line is not None:
            loc += f"{line}:"
            if col is not None:
                loc += f"{col}:"
        if loc:
            super().__init__(f"{loc} {message}")
        else:
            super().__init__(message)


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int


KEYWORDS = {
    "module",
    "wire",
    "let",
    "reg",
    "rom",
    "match",
    "default",
    "for",
    "in",
    "on",
    "posedge",
    "if",
    "else",
    "import",
    "const",
}

MULTI_CHAR_TOKENS = {
    "->": "ARROW",
    "..": "DOTDOT",
    "==": "EQ",
    "!=": "NEQ",
    "<=": "LE",
    ">=": "GE",
    "<<": "SHL",
    ">>": "SHR",
    "~&": "NAND",
    "~|": "NOR",
    "~^": "XNOR",
    "^~": "XNOR",
    "&&": "AND",
    "||": "OR",
}

SINGLE_CHAR_TOKENS = {
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    "{": "LBRACE",
    "}": "RBRACE",
    ",": "COMMA",
    ";": "SEMI",
    ":": "COLON",
    "?": "QUESTION",
    "=": "ASSIGN",
    "~": "TILDE",
    "!": "BANG",
    "&": "AND",
    "|": "OR",
    "^": "XOR",
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "<": "LT",
    ">": "GT",
    "@": "AT",
}


def tokenize(source: str, filename: str | None = None) -> list[Token]:
    """Convert RSL source text into a list of tokens ending with EOF."""
    tokens: list[Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    def advance() -> str:
        nonlocal i, line, col
        ch = source[i]
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1
        return ch

    while i < n:
        ch = source[i]

        # Whitespace
        if ch in " \t\r\n":
            advance()
            continue

        # Line comment
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                advance()
            continue

        # Block comment
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start_line, start_col = line, col
            advance()
            advance()
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                advance()
            if i + 1 >= n:
                raise RSLError("Unterminated block comment", start_line, start_col, filename)
            advance()
            advance()
            continue

        start_line, start_col = line, col

        # String literal (for import)
        if ch == '"':
            advance()
            buf: list[str] = []
            while i < n and source[i] != '"':
                if source[i] == "\\" and i + 1 < n:
                    advance()
                    buf.append(advance())
                else:
                    buf.append(advance())
            if i >= n:
                raise RSLError("Unterminated string literal", start_line, start_col, filename)
            advance()
            tokens.append(Token("STRING", "".join(buf), start_line, start_col))
            continue

        # Numbers & sized literals (e.g. 0, 1, 42, 4'b1010, 8'hFF, 4'd9)
        if ch.isdigit():
            buf = []
            while i < n and (source[i].isdigit() or source[i] == "_"):
                buf.append(advance())
            if i < n and source[i] == "'":
                buf.append(advance())
                if i >= n or source[i].lower() not in "bdh":
                    raise RSLError("Expected base specifier (b, d, or h) after '", line, col, filename)
                buf.append(advance())
                while i < n and (source[i].isalnum() or source[i] == "_"):
                    buf.append(advance())
            tokens.append(Token("NUMBER", "".join(buf), start_line, start_col))
            continue

        # Identifiers and keywords
        if ch.isalpha() or ch == "_":
            buf = []
            while i < n and (source[i].isalnum() or source[i] == "_"):
                buf.append(advance())
            word = "".join(buf)
            kind = word.upper() if word in KEYWORDS else "IDENT"
            tokens.append(Token(kind, word, start_line, start_col))
            continue

        # Two-character operators
        if i + 1 < n and source[i : i + 2] in MULTI_CHAR_TOKENS:
            op = source[i : i + 2]
            advance()
            advance()
            tokens.append(Token(MULTI_CHAR_TOKENS[op], op, start_line, start_col))
            continue

        # Single-character operators/punctuation
        if ch in SINGLE_CHAR_TOKENS:
            advance()
            tokens.append(Token(SINGLE_CHAR_TOKENS[ch], ch, start_line, start_col))
            continue

        raise RSLError(f"Unexpected character {ch!r}", start_line, start_col, filename)

    tokens.append(Token("EOF", "", line, col))
    return tokens
