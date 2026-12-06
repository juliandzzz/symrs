"""Read the MIT Rubi Mathematica chapter rules without evaluating Mathematica.

`read_rules(path)` yields Int definitions in source order using the legacy
chapter-compiler dialect. Pass `full=True` for computed heads, WL literal
and pattern forms, and other syntax used by the full corpus. Only top-level
definitions are read unless `include_step_fallbacks=True` also selects the
non-display branch of the upstream `$LoadShowSteps` wrappers.

Pass an `issues` list to collect errors on skipped Int statements, or use
`parse_rules` with the same options to reject skipped statements. `Rule.line`
is the physical line of the leading `Int` token.

AST nodes:

    ("name", text)
    ("integer", int)
    ("real", spelling)           # retain WL precision and exponent spelling
    ("string", value)
    ("blank", name, optional, type_name_or_none)
    ("call", head, (arg, ...))    # head is str, or an AST for a computed head

Infix operators use calls (including binary arithmetic, comparison, and
logical operators). Bare blanks have name ""; x_. sets optional to True.
Explicit default values use Optional calls; nested guards remain Condition
calls, including guards scoped inside With or Module.

No Mathematica kernel is required. The source corpus is MIT-licensed Rubi
(https://rulebasedintegration.org/).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, NoReturn

Ast = tuple

__all__ = ["Ast", "ParseError", "ParseIssue", "Rule", "parse_rules", "read_rules"]


class Rule(NamedTuple):
    """One Int[lhs] := rhs [/; guard] rule from a Rubi chapter file."""

    line: int
    lhs: Ast
    rhs: Ast
    guard: Ast | None


@dataclass(frozen=True, slots=True)
class ParseIssue:
    """A skipped Int statement that is outside the supported syntax."""

    path: Path
    line: int
    column: int
    message: str
    source: str


class ParseError(ValueError):
    """A tokenizer or strict-parser error with a physical source location."""

    def __init__(
        self,
        message: str,
        *,
        path: Path | None = None,
        line: int = 1,
        column: int = 1,
        source: str = "",
    ) -> None:
        self.message = message
        self.path = path
        self.line = line
        self.column = column
        self.source = source
        location = f"{path}:{line}:{column}" if path is not None else f"{line}:{column}"
        super().__init__(f"{location}: {message}")


def read_rules(
    path: Path,
    *,
    issues: list[ParseIssue] | None = None,
    full: bool = False,
    include_step_fallbacks: bool = False,
    step_fallback_lines: list[int] | None = None,
) -> Iterator[Rule]:
    """Yield Int rules, optionally collecting diagnostics for skipped rules.

    Append the physical line of each yielded non-display fallback to
    `step_fallback_lines` when supplied.
    """

    path = Path(path)
    source = path.read_text(encoding="utf-8-sig")
    source_lines = source.splitlines()
    masked = _mask_comments(source, path)
    for statement in _statements(_tokenize(masked, path, source_lines)):
        from_step_fallback = include_step_fallbacks and statement[0].text == "If"
        if from_step_fallback:
            statement = _step_fallback(statement)
        if not statement or statement[0].kind != "NAME" or statement[0].text != "Int":
            continue
        try:
            rule = _parse_rule(statement, path, source_lines, full=full)
        except ParseError as error:
            if issues is not None:
                issues.append(
                    ParseIssue(
                        path=path,
                        line=error.line,
                        column=error.column,
                        message=error.message,
                        source=error.source,
                    )
                )
            continue
        if from_step_fallback and step_fallback_lines is not None:
            step_fallback_lines.append(rule.line)
        yield rule


def parse_rules(
    path: Path, *, full: bool = False, include_step_fallbacks: bool = False
) -> list[Rule]:
    """Like read_rules, but raise ParseError if a rule is skipped."""

    issues: list[ParseIssue] = []
    rules = list(
        read_rules(
            path,
            issues=issues,
            full=full,
            include_step_fallbacks=include_step_fallbacks,
        )
    )
    if issues:
        issue = issues[0]
        raise ParseError(
            issue.message,
            path=issue.path,
            line=issue.line,
            column=issue.column,
            source=issue.source,
        )
    return rules


# ---------------------------------------------------------------------------
# Lexer


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str
    text: str
    line: int
    column: int
    start: int
    end: int
    value: int | None = None


_MULTI_CHAR_TOKENS = (
    ("=!=", "UNSAME"),
    ("===", "SAME"),
    ("//.", "REPLACE_REPEATED"),
    ("___", "BLANK_NULL_SEQUENCE"),
    ("...", "REPEATED_NULL"),
    ("@@@", "APPLY_LEVEL_ONE"),
    (":=", "SET_DELAYED"),
    (":>", "RULE_DELAYED"),
    ("/.", "REPLACE_ALL"),
    ("/;", "CONDITION"),
    ("->", "RULE"),
    ("==", "EQUAL"),
    ("!=", "UNEQUAL"),
    ("<=", "LESS_EQUAL"),
    (">=", "GREATER_EQUAL"),
    ("&&", "AND"),
    ("||", "OR"),
    ("[[", "PART_OPEN"),
    ("@@", "APPLY"),
    ("/@", "MAP"),
    ("//", "POSTFIX"),
    ("##", "HASH_SEQUENCE"),
    ("..", "REPEATED"),
    ("__", "BLANK_SEQUENCE"),
    ("_.", "OPTIONAL_BLANK"),
)

_SINGLE_CHAR_TOKENS = {
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "^": "CARET",
    "=": "SET",
    "<": "LESS",
    ">": "GREATER",
    "!": "NOT",
    "&": "AMPERSAND",
    "|": "BAR",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    "{": "LBRACE",
    "}": "RBRACE",
    ",": "COMMA",
    ";": "SEMICOLON",
    ".": "DOT",
    "'": "DERIVATIVE",
    "?": "QUESTION",
    "@": "AT",
    "~": "TILDE",
    "#": "HASH",
    "%": "PERCENT",
    ":": "COLON",
    "_": "UNDERSCORE",
}


_NUMBER = re.compile(
    r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:`{1,2}(?:[+-]?[0-9]+(?:\.[0-9]*)?)?)?(?:\*\^[+-]?[0-9]+)?"
)
_STRING_ESCAPE = re.compile(r'\\(["\\nrt\n])')
_STRING_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "r": "\r", "t": "\t", "\n": ""}


def _mask_comments(source: str, path: Path) -> str:
    """Replace nested Mathematica comments with spaces, preserving newlines."""

    chars = list(source)
    index = 0
    in_string = False
    while index < len(source):
        char = source[index]
        if in_string:
            if char == "\\":
                index += 2
                continue
            if char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            index += 1
            continue
        if char == "(" and index + 1 < len(source) and source[index + 1] == "*":
            start = index
            chars[index] = chars[index + 1] = " "
            depth = 1
            index += 2
            while index < len(source) and depth:
                if (
                    source[index] == "("
                    and index + 1 < len(source)
                    and source[index + 1] == "*"
                ):
                    depth += 1
                    chars[index] = chars[index + 1] = " "
                    index += 2
                elif (
                    source[index] == "*"
                    and index + 1 < len(source)
                    and source[index + 1] == ")"
                ):
                    depth -= 1
                    chars[index] = chars[index + 1] = " "
                    index += 2
                else:
                    if source[index] != "\n":
                        chars[index] = " "
                    index += 1
            if depth:
                line, column = _line_column(source, start)
                raise ParseError(
                    "unterminated comment",
                    path=path,
                    line=line,
                    column=column,
                    source=_line_at(source.splitlines(), line),
                )
            continue
        index += 1
    return "".join(chars)


def _tokenize(source: str, path: Path, source_lines: list[str]) -> list[_Token]:
    """Tokenize masked source, keeping physical locations and adjacency."""

    tokens: list[_Token] = []
    index = 0
    line = 1
    column = 1
    size = len(source)
    while index < size:
        char = source[index]
        if char == "\n":
            line += 1
            column = 1
            index += 1
            continue
        if char in " \t\r\f\v":
            index += 1
            column += 1
            continue
        start = index
        start_line = line
        start_column = column
        if char == '"':
            index += 1
            column += 1
            while index < size:
                current = source[index]
                if current == "\\":
                    if index + 1 < size and source[index + 1] == "\n":
                        line += 1
                        column = 1
                    else:
                        column += 2
                    index += 2
                    continue
                index += 1
                if current == "\n":
                    line += 1
                    column = 1
                else:
                    column += 1
                if current == '"':
                    break
            else:
                raise ParseError(
                    "unterminated string",
                    path=path,
                    line=start_line,
                    column=start_column,
                    source=_line_at(source_lines, start_line),
                )
            tokens.append(
                _Token(
                    "STRING",
                    source[start:index],
                    start_line,
                    start_column,
                    start,
                    index,
                )
            )
            continue
        number = _NUMBER.match(source, index)
        if number is not None:
            text = number[0]
            index = number.end()
            column += len(text)
            kind = "INTEGER" if text.isdecimal() else "REAL"
            value = int(text) if kind == "INTEGER" else None
            tokens.append(
                _Token(kind, text, start_line, start_column, start, index, value)
            )
            continue
        if char.isalpha() or char == "$" or (ord(char) > 127 and char.isidentifier()):
            index += 1
            column += 1
            while index < size and (source[index].isalnum() or source[index] == "$"):
                index += 1
                column += 1
            tokens.append(
                _Token(
                    "NAME", source[start:index], start_line, start_column, start, index
                )
            )
            continue
        if char == "\\" and index + 1 < size and source[index + 1] == "[":
            close = source.find("]", index + 2)
            if close < 0:
                raise ParseError(
                    "unterminated named character",
                    path=path,
                    line=start_line,
                    column=start_column,
                    source=_line_at(source_lines, start_line),
                )
            name = source[index + 2 : close]
            text = source[start : close + 1]
            index = close + 1
            column += len(text)
            if name == "Star":
                tokens.append(
                    _Token("STAR_OP", text, start_line, start_column, start, index)
                )
            elif name in {"Pi", "E", "I"}:
                tokens.append(
                    _Token("NAME", name, start_line, start_column, start, index)
                )
            else:
                tokens.append(
                    _Token(
                        "NAMED_CHARACTER", text, start_line, start_column, start, index
                    )
                )
            continue
        matched = False
        for spelling, kind in _MULTI_CHAR_TOKENS:
            if source.startswith(spelling, index):
                index += len(spelling)
                column += len(spelling)
                tokens.append(
                    _Token(kind, spelling, start_line, start_column, start, index)
                )
                matched = True
                break
        if matched:
            continue
        kind = _SINGLE_CHAR_TOKENS.get(char)
        if kind is not None:
            index += 1
            column += 1
            tokens.append(_Token(kind, char, start_line, start_column, start, index))
            continue
        index += 1
        column += 1
        tokens.append(_Token("UNKNOWN", char, start_line, start_column, start, index))
    return tokens


# ---------------------------------------------------------------------------
# Statement boundaries


_OPENERS = {"LPAREN", "LBRACKET", "LBRACE", "PART_OPEN"}
_CLOSERS = {"RPAREN", "RBRACKET", "RBRACE"}
_END_TOKENS = _CLOSERS | {
    "NAME",
    "NAMED_CHARACTER",
    "INTEGER",
    "REAL",
    "STRING",
    "UNDERSCORE",
    "OPTIONAL_BLANK",
    "BLANK_SEQUENCE",
    "BLANK_NULL_SEQUENCE",
    "AMPERSAND",
    "DERIVATIVE",
    "REPEATED",
    "REPEATED_NULL",
    "HASH",
    "HASH_SEQUENCE",
}


def _statements(tokens: list[_Token]) -> list[list[_Token]]:
    """Split a token stream into top-level source statements."""

    statements: list[list[_Token]] = []
    current: list[_Token] = []
    depth = 0
    for token in tokens:
        if not current:
            current = [token]
            depth = _depth_delta(token, 0)
            continue
        previous = current[-1]
        if (
            token.line > previous.line + previous.text.count("\n")
            and depth == 0
            and previous.kind in _END_TOKENS
            and token.kind not in _INFIX
            and token.kind not in _FULL_INFIX
            and token.kind not in _POSTFIX_HEADS
            and token.kind not in _OTHER_CONTINUATIONS
        ):
            statements.append(current)
            current = [token]
            depth = _depth_delta(token, 0)
            continue
        if token.kind == "SEMICOLON" and depth == 0:
            statements.append(current)
            current = []
            depth = 0
            continue
        current.append(token)
        depth = _depth_delta(token, depth)
    if current:
        statements.append(current)
    return statements


def _depth_delta(token: _Token, depth: int) -> int:
    if token.kind == "PART_OPEN":
        return depth + 2
    if token.kind in _OPENERS:
        return depth + 1
    if token.kind in _CLOSERS:
        return max(depth - 1, 0)
    return depth


def _step_fallback(tokens: list[_Token]) -> list[_Token]:
    prefix = ("If", "[", "TrueQ", "[", "$LoadShowSteps", "]", ",")
    if tuple(t.text for t in tokens[: len(prefix)]) != prefix:
        return []
    if tokens[-1].kind != "RBRACKET":
        return []

    # Select the third argument without evaluating either branch or its guard.
    depth = 0
    for index in range(len(prefix), len(tokens) - 1):
        token = tokens[index]
        if token.kind == "COMMA" and depth == 0:
            return tokens[index + 1 : -1]
        depth = _depth_delta(token, depth)
    return []


# ---------------------------------------------------------------------------
# Pratt parser


# (left binding power, right binding power, head)
_INFIX = {
    "PLUS": (310, 311, "Plus"),
    "MINUS": (310, 311, "Subtract"),
    "STAR": (400, 401, "Times"),
    "STAR_OP": (400, 401, "Star"),
    "SLASH": (470, 471, "Divide"),
    "CARET": (590, 590, "Power"),
    "EQUAL": (290, 291, "Equal"),
    "UNEQUAL": (290, 291, "Unequal"),
    "LESS": (290, 291, "Less"),
    "LESS_EQUAL": (290, 291, "LessEqual"),
    "GREATER": (290, 291, "Greater"),
    "GREATER_EQUAL": (290, 291, "GreaterEqual"),
    "SAME": (290, 291, "SameQ"),
    "UNSAME": (290, 291, "UnsameQ"),
    "AND": (215, 216, "And"),
    "OR": (205, 206, "Or"),
    "CONDITION": (130, 131, "Condition"),
    "RULE": (120, 120, "Rule"),
    "RULE_DELAYED": (120, 120, "RuleDelayed"),
    "REPLACE_ALL": (110, 111, "ReplaceAll"),
    "REPLACE_REPEATED": (110, 111, "ReplaceRepeated"),
    "SEMICOLON": (10, 11, "CompoundExpression"),
    "SET": (40, 40, "Set"),
}
_ASSIGNMENT_BP = 40
_CHAINING_RELATIONS = {
    "EQUAL",
    "UNEQUAL",
    "LESS",
    "LESS_EQUAL",
    "GREATER",
    "GREATER_EQUAL",
}
_FULL_INFIX = {
    "BAR": (160, 161, "Alternatives"),
    "COLON": (150, 151, "Optional"),
    "AT": (640, 640, ""),
    "APPLY": (620, 620, "Apply"),
    "APPLY_LEVEL_ONE": (620, 620, "Apply"),
    "MAP": (620, 620, "Map"),
    "POSTFIX": (70, 71, ""),
    "DOT": (490, 491, "Dot"),
    "SET_DELAYED": (_ASSIGNMENT_BP, _ASSIGNMENT_BP, "SetDelayed"),
}
_POSTFIX_HEADS = {
    "AMPERSAND": (90, "Function"),
    "REPEATED": (170, "Repeated"),
    "REPEATED_NULL": (170, "RepeatedNull"),
}
_OTHER_CONTINUATIONS = {
    "COMMA",
    "QUESTION",
    "SEMICOLON",
    "TILDE",
    "DERIVATIVE",
    *_CLOSERS,
}
_BLANK_HEADS = {
    "BLANK_SEQUENCE": "BlankSequence",
    "BLANK_NULL_SEQUENCE": "BlankNullSequence",
}
_BLANK_TOKENS = {"UNDERSCORE", "OPTIONAL_BLANK", *_BLANK_HEADS}
_EXPRESSION_STARTS = {
    "NAME",
    "NAMED_CHARACTER",
    "INTEGER",
    "REAL",
    "STRING",
    "LPAREN",
    "LBRACE",
    "NOT",
    "MINUS",
    "PLUS",
    "HASH",
    "HASH_SEQUENCE",
    *_BLANK_TOKENS,
}

_IMPLICIT_TIMES_BP = 400
_CALL_BP = 700
_PATTERN_TEST_BP = 680
_NOT_BP = 230
_UNARY_BP = 480
_FACTORIAL_BP = 610
_TILDE_BP = 630


class _Parser:
    def __init__(
        self, tokens: list[_Token], path: Path, source_lines: list[str], *, full: bool
    ) -> None:
        self.tokens = tokens
        self.path = path
        self.source_lines = source_lines
        self.position = 0
        self.full = full

    def _peek(self) -> _Token | None:
        if self.position >= len(self.tokens):
            return None
        return self.tokens[self.position]

    def _advance(self) -> _Token:
        token = self.tokens[self.position]
        self.position += 1
        return token

    def _at(self, kind: str) -> bool:
        token = self._peek()
        return token is not None and token.kind == kind

    def _match(self, kind: str) -> bool:
        if self._at(kind):
            self._advance()
            return True
        return False

    def _expect(self, kind: str, description: str) -> _Token:
        token = self._peek()
        if token is None or token.kind != kind:
            self._fail(f"expected {description}")
        return self._advance()

    def _fail(self, message: str, token: _Token | None = None) -> NoReturn:
        if token is None:
            token = self._peek()
        if token is None:
            if not self.tokens:
                line, column = 1, 1
            else:
                previous = self.tokens[-1]
                line = previous.line + previous.text.count("\n")
                if line == previous.line:
                    column = previous.column + len(previous.text)
                else:
                    column = len(previous.text.rsplit("\n", 1)[-1]) + 1
        else:
            line = token.line
            column = token.column
        raise ParseError(
            message,
            path=self.path,
            line=line,
            column=column,
            source=_line_at(self.source_lines, line),
        )

    def parse_expression(self, minimum_binding_power: int = 0) -> Ast:
        left = self._parse_prefix()
        while True:
            token = self._peek()
            if token is None:
                break
            if token.kind == "LBRACKET":
                if _CALL_BP < minimum_binding_power:
                    break
                left = self._parse_call(left)
                continue
            if token.kind == "PART_OPEN":
                if _CALL_BP < minimum_binding_power:
                    break
                left = self._parse_part(left)
                continue
            if token.kind == "NOT":
                if _FACTORIAL_BP < minimum_binding_power:
                    break
                self._advance()
                left = ("call", "Factorial", (left,))
                continue
            if token.kind == "QUESTION":
                if _PATTERN_TEST_BP < minimum_binding_power:
                    break
                self._advance()
                right = self.parse_expression(_PATTERN_TEST_BP + 1)
                left = ("call", "PatternTest", (left, right))
                continue
            if self.full and token.kind == "DERIVATIVE":
                if _CALL_BP < minimum_binding_power:
                    break
                order = 0
                while self._match("DERIVATIVE"):
                    order += 1
                derivative = ("call", "Derivative", (("integer", order),))
                left = ("call", derivative, (left,))
                continue
            if self.full and token.kind == "TILDE":
                if _TILDE_BP < minimum_binding_power:
                    break
                self._advance()
                head = self.parse_expression(_TILDE_BP + 1)
                self._expect("TILDE", "second '~'")
                right = self.parse_expression(_TILDE_BP + 1)
                left = _call(head, (left, right))
                continue
            if self.full and (postfix := _POSTFIX_HEADS.get(token.kind)) is not None:
                binding_power, head = postfix
                if binding_power < minimum_binding_power:
                    break
                self._advance()
                left = ("call", head, (left,))
                continue
            binding = _INFIX.get(token.kind)
            if binding is None and self.full:
                binding = _FULL_INFIX.get(token.kind)
            if binding is not None:
                left_bp, right_bp, head = binding
                if left_bp < minimum_binding_power:
                    break
                self._advance()
                if token.kind == "SEMICOLON" and (
                    (next_token := self._peek()) is None
                    or next_token.kind in _CLOSERS
                    or next_token.kind == "COMMA"
                ):
                    right = ("name", "Null")
                else:
                    right = self.parse_expression(right_bp)
                if self.full and token.kind in _CHAINING_RELATIONS:
                    left = self._parse_comparison(left, head, right, right_bp)
                else:
                    left = _infix(token.kind, head, left, right)
                continue
            if (
                token.kind in _EXPRESSION_STARTS
                and _IMPLICIT_TIMES_BP >= minimum_binding_power
            ):
                right = self.parse_expression(_IMPLICIT_TIMES_BP + 1)
                left = ("call", "Times", (left, right))
                continue
            break
        return left

    def _parse_comparison(self, left: Ast, head: str, right: Ast, right_bp: int) -> Ast:
        operands = [left, right]
        relations = [head]
        while (token := self._peek()) is not None and token.kind in _CHAINING_RELATIONS:
            self._advance()
            relations.append(_INFIX[token.kind][2])
            operands.append(self.parse_expression(right_bp))
        if all(relation == head for relation in relations):
            return ("call", head, tuple(operands))
        args = [left]
        for relation, operand in zip(relations, operands[1:], strict=True):
            args.extend((("name", relation), operand))
        return ("call", "Inequality", tuple(args))

    def _parse_prefix(self) -> Ast:
        token = self._peek()
        if token is None:
            self._fail("expected an expression")
        if token.kind == "INTEGER":
            self._advance()
            return ("integer", token.value)
        if token.kind == "NAME" or (self.full and token.kind == "NAMED_CHARACTER"):
            self._advance()
            following = self._peek()
            if (
                following is not None
                and following.start == token.end
                and following.kind in _BLANK_TOKENS
            ):
                return self._parse_blank(token.text)
            return ("name", token.text)
        if token.kind in _BLANK_TOKENS:
            return self._parse_blank("")
        if self.full and token.kind in {"HASH", "HASH_SEQUENCE"}:
            return self._parse_slot()
        if token.kind == "LPAREN":
            self._advance()
            expression = self.parse_expression(0)
            self._expect("RPAREN", "')'")
            return expression
        if token.kind == "LBRACE":
            self._advance()
            return ("call", "List", tuple(self._parse_sequence("RBRACE")))
        if token.kind == "NOT":
            self._advance()
            return ("call", "Not", (self.parse_expression(_NOT_BP),))
        if token.kind == "MINUS":
            self._advance()
            return ("call", "Negate", (self.parse_expression(_UNARY_BP),))
        if token.kind == "PLUS":
            self._advance()
            return self.parse_expression(_UNARY_BP)
        if token.kind == "STRING":
            if not self.full:
                self._fail("unsupported string literal", token)
            self._advance()
            return (
                "string",
                _STRING_ESCAPE.sub(lambda m: _STRING_ESCAPES[m[1]], token.text[1:-1]),
            )
        if token.kind == "REAL":
            if not self.full:
                self._fail("unsupported real literal", token)
            self._advance()
            return ("real", token.text)
        if token.kind == "NAMED_CHARACTER":
            self._fail(f"unsupported named character {token.text}", token)
        self._fail(f"unexpected token {token.text!r}", token)

    def _parse_blank(self, name: str) -> Ast:
        token = self._advance()
        if token.kind == "OPTIONAL_BLANK":
            return ("blank", name, True, None)
        following = self._peek()
        type_name = None
        if (
            following is not None
            and following.start == token.end
            and following.kind in {"NAME", "NAMED_CHARACTER"}
        ):
            type_name = self._advance().text
        if token.kind == "UNDERSCORE":
            return ("blank", name, False, type_name)
        if not self.full:
            self._fail("unsupported pattern sequence blank", token)
        blank = (
            "call",
            _BLANK_HEADS[token.kind],
            () if type_name is None else (("name", type_name),),
        )
        return ("call", "Pattern", (("name", name), blank)) if name else blank

    def _parse_slot(self) -> Ast:
        token = self._advance()
        head = "Slot" if token.kind == "HASH" else "SlotSequence"
        index = ("integer", 1)
        following = self._peek()
        if following is not None and following.start == token.end:
            if following.kind == "INTEGER":
                index = ("integer", self._advance().value)
            elif following.kind in {"STRING", "NAME"} and token.kind == "HASH":
                if following.kind == "STRING":
                    index = self._parse_prefix()
                else:
                    index = ("string", self._advance().text)
        return ("call", head, (index,))

    def _parse_call(self, head: Ast) -> Ast:
        if head[0] != "name" and not self.full:
            self._fail("only symbol-headed function calls are supported")
        self._expect("LBRACKET", "opening bracket")
        return _call(head, tuple(self._parse_sequence("RBRACKET")))

    def _parse_part(self, value: Ast) -> Ast:
        self._expect("PART_OPEN", "'[['")
        indices: list[Ast] = []
        while True:
            indices.append(self.parse_expression(0))
            if self._match("COMMA"):
                continue
            self._expect("RBRACKET", "']]'")
            self._expect("RBRACKET", "']]'")
            return ("call", "Part", (value, *indices))

    def _parse_sequence(self, closing_kind: str) -> list[Ast]:
        items: list[Ast] = []
        if self._match(closing_kind):
            return items
        while True:
            items.append(self.parse_expression(0))
            if self._match("COMMA"):
                continue
            self._expect(closing_kind, "',' or closing delimiter")
            return items


def _parse_rule(
    tokens: list[_Token], path: Path, source_lines: list[str], *, full: bool
) -> Rule:
    parser = _Parser(tokens, path, source_lines, full=full)
    first = tokens[0]
    lhs = parser.parse_expression(_ASSIGNMENT_BP + 1)
    lhs_guard = None
    if full and lhs[:2] == ("call", "Condition") and len(lhs[2]) == 2:
        lhs, lhs_guard = lhs[2]
    if lhs[:2] != ("call", "Int"):
        parser._fail("expected an Int[...] left-hand side", first)
    parser._expect("SET_DELAYED", "':='")
    rhs = parser.parse_expression(0)
    guard = lhs_guard
    if rhs[:2] == ("call", "Condition") and len(rhs[2]) == 2:
        rhs, rhs_guard = rhs[2]
        guard = rhs_guard if guard is None else ("call", "And", (guard, rhs_guard))
    trailing = parser._peek()
    if trailing is not None:
        parser._fail(f"unexpected trailing token {trailing.text!r}", trailing)
    return Rule(line=first.line, lhs=lhs, rhs=rhs, guard=guard)


def _call(head: Ast, args: tuple[Ast, ...]) -> Ast:
    return ("call", head[1] if head[0] == "name" else head, args)


def _infix(kind: str, head: str, left: Ast, right: Ast) -> Ast:
    if kind == "AT":
        return _call(left, (right,))
    if kind == "POSTFIX":
        return _call(right, (left,))
    if kind == "APPLY_LEVEL_ONE":
        return ("call", "Apply", (left, right, ("call", "List", (("integer", 1),))))
    if kind == "COLON" and left[0] == "name":
        head = "Pattern"
    if kind == "BAR" and left[:2] == ("call", "Alternatives"):
        return ("call", head, (*left[2], right))
    return ("call", head, (left, right))


def _line_column(source: str, index: int) -> tuple[int, int]:
    line = source.count("\n", 0, index) + 1
    previous_newline = source.rfind("\n", 0, index)
    column = index + 1 if previous_newline < 0 else index - previous_newline
    return line, column


def _line_at(source_lines: list[str], line: int) -> str:
    if 1 <= line <= len(source_lines):
        return source_lines[line - 1]
    return ""
