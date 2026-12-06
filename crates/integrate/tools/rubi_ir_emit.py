"""Serialize lowered rules and conservative decision postings as a compact binary blob."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from struct import pack
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from rubi_ir_lower import Default, DefaultKind, Op, OpCode, Pat, PatKind, Program

if TYPE_CHECKING:
    from rubi_full_compile import FileAudit, LocatedRule


RUBI_BIN_MAGIC = b"RUBITBL\x01"



class Shape(StrEnum):
    ANY = "Any"
    ATOM = "Atom"
    ADD = "Add"
    MUL = "Mul"
    CALL = "Call"
    POW = "Pow"


class Exponent(StrEnum):
    ANY = "Any"
    NEGATIVE = "NegativeInt"
    POSITIVE = "PositiveInt"
    HALF = "HalfInt"
    RATIONAL = "Rational"
    SYMBOLIC = "Symbolic"


_ROWS = (
    (Shape.ATOM, Exponent.ANY),
    (Shape.ADD, Exponent.ANY),
    (Shape.MUL, Exponent.ANY),
    (Shape.CALL, Exponent.ANY),
    (Shape.POW, Exponent.NEGATIVE),
    (Shape.POW, Exponent.POSITIVE),
    (Shape.POW, Exponent.HALF),
    (Shape.POW, Exponent.RATIONAL),
    (Shape.POW, Exponent.SYMBOLIC),
)
_HEAD_BUCKETS = 65


@dataclass(frozen=True, slots=True)
class Key:
    shape: Shape
    exponent: Exponent
    heads: int

    def rows(self):
        for row, (shape, exponent) in enumerate(_ROWS):
            if self.shape not in {Shape.ANY, shape}:
                continue
            if self.exponent not in {Exponent.ANY, exponent}:
                continue
            yield row


@dataclass(frozen=True, slots=True)
class DecisionTable:
    heads: tuple[str, ...]
    keys: tuple[Key, ...]
    buckets: tuple[tuple[int, int], ...]
    postings: tuple[int, ...]


def decide(patterns: list[Pat]) -> DecisionTable:
    required = [_required_heads(pattern) for pattern in patterns]
    frequency = Counter(head for needs in required for head in needs)
    names = tuple(sorted(sorted(frequency, key=lambda n: (-frequency[n], n))[:64]))
    bits = {head: 1 << index for index, head in enumerate(names)}
    buckets: list[list[int]] = [[] for _ in range(len(_ROWS) * _HEAD_BUCKETS)]
    keys = []
    for index, (pattern, needs) in enumerate(zip(patterns, required, strict=True)):
        shape, exponent = _shape(pattern)
        heads = needs & bits.keys()
        mask = sum(bits[head] for head in heads)
        key = Key(shape, exponent, mask)
        keys.append(key)
        primary = min(heads, key=lambda n: (frequency[n], n)) if heads else None
        bucket = bits[primary].bit_length() if primary is not None else 0
        for row in key.rows():
            buckets[row * _HEAD_BUCKETS + bucket].append(index)
    spans = []
    postings = []
    for bucket in buckets:
        spans.append((len(postings), len(bucket)))
        postings.extend(bucket)
    return DecisionTable(names, tuple(keys), tuple(spans), tuple(postings))



def emit(
    output: Path,
    rules: list[LocatedRule],
    sources: list[FileAudit],
    *,
    check: bool = False,
) -> None:
    decision = decide([entry.rule.pattern for entry in rules])
    arena = _BinaryArena()
    encoded_rules: list[tuple[str, str, int, Key, int, int | None, int]] = []
    for order, entry in enumerate(rules):
        rule = entry.rule
        key = decision.keys[order]
        pattern = arena.pattern(rule.pattern)
        guard = arena.program(rule.guard) if rule.guard is not None else None
        rhs = arena.program(rule.rhs)
        encoded_rules.append(
            (entry.id, entry.source.section, entry.source.chapter, key, pattern, guard, rhs)
        )

    files = _render_binary(arena, encoded_rules, decision)
    counts = Counter(entry.source.relative for entry in rules)
    manifest = ["emitted\tparsed\tparse_failures\tlowering_failures\tquarantined\tsource\n"]
    for report in sources:
        relative = report.source.relative
        parse = sum(d.stage == "parse" for d in report.failures)
        lower = sum(d.stage == "lower" for d in report.failures)
        quarantined = sum(entry.quarantine is not None for entry in report.rules)
        manifest.append(
            f"{counts[relative]}\t{report.parsed}\t{parse}\t{lower}\t{quarantined}\t{relative}\n"
        )
    files[Path("sources.tsv")] = "".join(manifest).encode()
    _sync(output, files, check=check)


def _shape(pattern: Pat) -> tuple[Shape, Exponent]:
    match pattern.kind, pattern.args:
        case ((PatKind.INT | PatKind.RAT | PatKind.SYM), _):
            return Shape.ATOM, Exponent.ANY
        case PatKind.BLANK, (_, ("Integer" | "Rational" | "Symbol")):
            return Shape.ATOM, Exponent.ANY
        case PatKind.INTEGRATION_VAR, _:
            return Shape.ATOM, Exponent.ANY
        case (PatKind.ADD | PatKind.MUL) as op, (children,) if (
            sum(not _optional(p) for p in children) >= 2
        ):
            return (Shape.ADD if op == PatKind.ADD else Shape.MUL), Exponent.ANY
        case PatKind.POW, (_, exponent) if not _optional(exponent):
            exponent = _unwrapped(exponent)
            if exponent.kind == PatKind.INT and exponent.args[0]:
                classification = (
                    Exponent.NEGATIVE if exponent.args[0] < 0 else Exponent.POSITIVE
                )
            elif exponent.kind == PatKind.RAT:
                classification = (
                    Exponent.HALF if exponent.args[1] == 2 else Exponent.RATIONAL
                )
            elif exponent.kind == PatKind.SYM:
                classification = Exponent.SYMBOLIC
            else:
                classification = Exponent.ANY
            return Shape.POW, classification
        case PatKind.CALL, ("exp", (child,)) if not _optional(child):
            return Shape.POW, Exponent.ANY
        case PatKind.CALL, ("Power" | "real_power", (base, exponent)) if not (
            _optional(base) or _optional(exponent)
        ):
            return Shape.POW, Exponent.ANY
        case PatKind.CALL, ("exp" | "Power" | "real_power", _):
            return Shape.ANY, Exponent.ANY
        case PatKind.CALL, (_, _):
            return Shape.CALL, Exponent.ANY
        case PatKind.ALTERNATIVES, (children,) if children:
            possibilities = {_shape(child) for child in children}
            if len(possibilities) == 1:
                return possibilities.pop()
        case ((PatKind.CONDITION | PatKind.TEST), (child, _)):
            return _shape(child)
        case PatKind.CAPTURE, (_, child):
            return _shape(child)
    return Shape.ANY, Exponent.ANY


def _required_heads(pattern: Pat) -> frozenset[str]:
    match pattern.kind, pattern.args:
        case PatKind.CALL, ("exp", _):
            # Its logical argument can be an unvisited exact core power exponent.
            return frozenset({"exp"})
        case PatKind.CALL, ("Power" | "real_power", _):
            return frozenset()
        case PatKind.CALL, (head, children):
            return frozenset({head}).union(*map(_required_heads, children))
        case ((PatKind.ADD | PatKind.MUL), (children,)):
            return frozenset().union(*map(_required_heads, children))
        case PatKind.POW, (base, _):
            return _required_heads(base)
        case PatKind.ALTERNATIVES, (children,) if children:
            first, *rest = children
            return _required_heads(first).intersection(*map(_required_heads, rest))
        case ((PatKind.CONDITION | PatKind.TEST), (child, _)):
            return _required_heads(child)
        case PatKind.CAPTURE, (_, child):
            return _required_heads(child)
    return frozenset()


def _optional(pattern: Pat) -> bool:
    pattern = _unwrapped(pattern)
    if pattern.kind == PatKind.ALTERNATIVES:
        return any(map(_optional, pattern.args[0]))
    return pattern.kind in {PatKind.OPTIONAL, PatKind.OPT_VAR}


def _unwrapped(pattern: Pat) -> Pat:
    match pattern.kind, pattern.args:
        case ((PatKind.CONDITION | PatKind.TEST), (child, _)) | (
            PatKind.CAPTURE,
            (_, child),
        ):
            return _unwrapped(child)
        case _:
            return pattern




_SHAPE_TAG = {
    Shape.ANY: 0,
    Shape.ATOM: 1,
    Shape.ADD: 2,
    Shape.MUL: 3,
    Shape.CALL: 4,
    Shape.POW: 5,
}
_EXPONENT_TAG = {
    Exponent.ANY: 0,
    Exponent.NEGATIVE: 1,
    Exponent.POSITIVE: 2,
    Exponent.HALF: 3,
    Exponent.RATIONAL: 4,
    Exponent.SYMBOLIC: 5,
}
_BLANK_TAG = {
    "Any": 0,
    "Integer": 1,
    "Rational": 2,
    "Real": 3,
    "Symbol": 4,
}
_DEFAULT_TAG = {
    DefaultKind.ADD: 0,
    DefaultKind.MUL: 1,
    DefaultKind.POW: 2,
    DefaultKind.EXPLICIT: 3,
}


class _StringPool:
    def __init__(self) -> None:
        self.buf = bytearray()
        self.offsets: dict[str, tuple[int, int]] = {}

    def intern(self, text: str) -> bytes:
        span = self.offsets.get(text)
        if span is None:
            raw = text.encode("utf-8")
            span = (len(self.buf), len(raw))
            self.buf.extend(raw)
            self.offsets[text] = span
        return pack("<II", span[0], span[1])


class _BinaryArena:
    def __init__(self) -> None:
        self.strings = _StringPool()
        self.pattern_ids: dict[Pat, int] = {}
        self.patterns: list[bytes] = []
        self.edges: list[int] = []
        self.edge_spans: dict[tuple[int, ...], tuple[int, int]] = {}
        self.program_ids: dict[Program, int] = {}
        self.programs: list[tuple[int, int]] = []
        self.op_ids: dict[bytes, int] = {}
        self.opcodes: list[int] = []

    def pattern(self, pat: Pat) -> int:
        if pat in self.pattern_ids:
            return self.pattern_ids[pat]
        encoded = self._encode_pattern(pat)
        index = len(self.patterns)
        self.pattern_ids[pat] = index
        self.patterns.append(encoded)
        return index

    def program(self, program: Program) -> int:
        if program in self.program_ids:
            return self.program_ids[program]
        operations = []
        for op in program:
            encoded = self._encode_op(op)
            operations.append(self.op_ids.setdefault(encoded, len(self.op_ids)))
        index = len(self.programs)
        self.program_ids[program] = index
        self.programs.append((len(self.opcodes), len(operations)))
        self.opcodes.extend(operations)
        return index

    def _edges(self, children: tuple[Pat, ...]) -> bytes:
        refs = tuple(map(self.pattern, children))
        if refs not in self.edge_spans:
            self.edge_spans[refs] = (len(self.edges), len(refs))
            self.edges.extend(refs)
        start, length = self.edge_spans[refs]
        return pack("<II", start, length)

    def _default(self, default: Default) -> bytes:
        tag = _DEFAULT_TAG[default.kind]
        if default.kind == DefaultKind.EXPLICIT:
            return pack("<BI", tag, self.program(default.expression))
        return pack("<B", tag)

    def _encode_pattern(self, pat: Pat) -> bytes:
        match pat.kind, pat.args:
            case PatKind.VAR, (slot,):
                return pack("<BB", 0, slot)
            case PatKind.BLANK, (slot, kind):
                slot_byte = 0xFF if slot is None else slot
                if kind in _BLANK_TAG:
                    return pack("<BBB", 1, slot_byte, _BLANK_TAG[kind])
                return pack("<BBB", 1, slot_byte, 5) + self.strings.intern(kind)
            case PatKind.INTEGRATION_VAR, ():
                return pack("<B", 2)
            case PatKind.OPT_VAR, (slot, default):
                return pack("<BB", 3, slot) + self._default(default)
            case PatKind.OPTIONAL, (child, default):
                return pack("<BI", 4, self.pattern(child)) + self._default(default)
            case PatKind.INT, (val,):
                return pack("<Bq", 5, val)
            case PatKind.RAT, (num, den):
                return pack("<Bqq", 6, num, den)
            case PatKind.SYM, (name,):
                return pack("<B", 7) + self.strings.intern(name)
            case PatKind.ADD, (children,):
                return pack("<B", 8) + self._edges(children)
            case PatKind.MUL, (children,):
                return pack("<B", 9) + self._edges(children)
            case PatKind.VALUE, (prog,):
                return pack("<BI", 10, self.program(prog))
            case PatKind.POW, (base, exp):
                return pack("<BII", 11, self.pattern(base), self.pattern(exp))
            case PatKind.CALL, (head, children):
                return pack("<B", 12) + self.strings.intern(head) + self._edges(children)
            case PatKind.CALL_SLOT, (slot, children):
                return pack("<BB", 13, slot) + self._edges(children)
            case PatKind.ALTERNATIVES, (children,):
                return pack("<B", 14) + self._edges(children)
            case PatKind.TEST, (child, pred):
                return pack("<BI", 15, self.pattern(child)) + self.strings.intern(pred)
            case PatKind.CONDITION, (child, guard):
                return pack("<BII", 16, self.pattern(child), self.program(guard))
            case PatKind.CAPTURE, (slot, child):
                return pack("<BBI", 17, slot, self.pattern(child))
            case _:
                raise ValueError(f"unsupported pattern node: {pat}")

    def _encode_op(self, op: Op) -> bytes:
        match op.code, op.args:
            case OpCode.SLOT, (slot,):
                return pack("<BB", 0, slot)
            case OpCode.VAR, ():
                return pack("<B", 1)
            case OpCode.INT, (val,):
                return pack("<Bq", 2, val)
            case OpCode.RAT, (num, den):
                return pack("<Bqq", 3, num, den)
            case OpCode.SYM, (name,):
                return pack("<B", 4) + self.strings.intern(name)
            case OpCode.ADD, (n,):
                return pack("<BB", 5, n)
            case OpCode.MUL, (n,):
                return pack("<BB", 6, n)
            case OpCode.POW, ():
                return pack("<B", 7)
            case OpCode.CALL, (head, n):
                return pack("<B", 8) + self.strings.intern(head) + pack("<B", n)
            case OpCode.CALL_VALUE, (n,):
                return pack("<BB", 9, n)
            case OpCode.BUILTIN, (head, n):
                return pack("<B", 10) + self.strings.intern(head) + pack("<B", n)
            case OpCode.PRED, (head, n):
                return pack("<B", 11) + self.strings.intern(head) + pack("<B", n)
            case OpCode.AND, (a, b):
                return pack("<BII", 12, self.program(a), self.program(b))
            case OpCode.OR, (a, b):
                return pack("<BII", 13, self.program(a), self.program(b))
            case OpCode.NOT, ():
                return pack("<B", 14)
            case OpCode.IF, (a, b):
                return pack("<BII", 15, self.program(a), self.program(b))
            case OpCode.FRESH, (slot,):
                return pack("<BB", 16, slot)
            case OpCode.MATCH, (pat,):
                return pack("<BI", 17, self.pattern(pat))
            case OpCode.FINITE_SUM, (slot, lo, hi, body):
                return pack("<BBIII", 18, slot, self.program(lo), self.program(hi), self.program(body))
            case OpCode.EVAL, (prog,):
                return pack("<BI", 19, self.program(prog))
            case OpCode.BIND, (slot,):
                return pack("<BB", 20, slot)
            case OpCode.DROP, ():
                return pack("<B", 21)
            case OpCode.DIST, (n,):
                return pack("<BB", 22, n)
            case OpCode.SUBST, ():
                return pack("<B", 23)
            case OpCode.RECURSE, ():
                return pack("<B", 24)
            case OpCode.FAIL, ():
                return pack("<B", 25)
            case OpCode.REJECT, ():
                return pack("<B", 26)
            case _:
                raise ValueError(f"unsupported op: {op}")


_HEADER = (
    "// Generated by tools/rubi_full_compile.py; do not edit.\n"
    "// Derived from RUBI (MIT); see tools/RUBI-LICENSE.\n\n"
)


def _render_binary(
    arena: _BinaryArena,
    rules: list[tuple[str, str, int, Key, int, int | None, int]],
    decision: DecisionTable,
) -> dict[Path, bytes]:
    if len(arena.op_ids) > 2**16:
        raise ValueError(
            f"opcode dictionary no longer fits u16: {len(arena.op_ids):,} entries"
        )
    body = bytearray()
    for order, (rule_id, section, chapter, key, pat_root, guard, rhs) in enumerate(rules):
        body.extend(arena.strings.intern(rule_id))
        body.extend(arena.strings.intern(section))
        body.extend(
            pack(
                "<BBBBIQIII",
                chapter,
                _SHAPE_TAG[key.shape],
                _EXPONENT_TAG[key.exponent],
                0,
                order,
                key.heads,
                pat_root,
                0xFFFFFFFF if guard is None else guard,
                rhs,
            )
        )
    for pat_bytes in arena.patterns:
        body.extend(pat_bytes)
    if arena.edges:
        body.extend(pack(f"<{len(arena.edges)}I", *arena.edges))
    for start, length in arena.programs:
        body.extend(pack("<II", start, length))
    for op_bytes in arena.op_ids:
        body.extend(op_bytes)
    if arena.opcodes:
        body.extend(pack(f"<{len(arena.opcodes)}H", *arena.opcodes))
    for head in decision.heads:
        body.extend(arena.strings.intern(head))
    for start, length in decision.buckets:
        body.extend(pack("<II", start, length))
    if decision.postings:
        body.extend(pack(f"<{len(decision.postings)}I", *decision.postings))

    header = RUBI_BIN_MAGIC + pack(
        "<10I",
        len(rules),
        len(arena.patterns),
        len(arena.edges),
        len(arena.programs),
        len(arena.op_ids),
        len(arena.opcodes),
        len(decision.heads),
        len(decision.buckets),
        len(decision.postings),
        len(arena.strings.buf),
    )
    mod_rs = (
        _HEADER
        + "use std::sync::LazyLock;\n\n"
        + "use super::binary::{decode_decision_tree, rule_count as binary_rule_count};\n"
        + "use super::dispatch::RubiDecisionTree;\n\n"
        + 'const RUBI_TABLES_BIN: &[u8] = include_bytes!("rubi_tables.bin");\n\n'
        + "pub static DECISION_TREE: LazyLock<RubiDecisionTree> =\n"
        + "    LazyLock::new(|| decode_decision_tree(RUBI_TABLES_BIN));\n\n"
        + "pub const fn rule_count() -> usize {\n"
        + "    binary_rule_count(RUBI_TABLES_BIN)\n"
        + "}\n"
    ).encode()
    return {
        Path("rubi_tables.bin"): header + bytes(arena.strings.buf) + bytes(body),
        Path("mod.rs"): mod_rs,
    }


def _sync(output: Path, files: dict[Path, bytes], *, check: bool) -> None:
    if output.is_symlink():
        raise ValueError(f"output directory is a symbolic link: {output}")
    paths = set()
    for path in output.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"symbolic link in generated output: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"not a regular file: {path}")
        paths.add(path.relative_to(output))
    stale = sorted(paths - files.keys())
    drift = sorted(
        path
        for path, data in files.items()
        if path not in paths or (output / path).read_bytes() != data
    )
    if stale or (check and drift):

        def names(paths):
            return ", ".join(map(str, paths[:5])) + (
                f" (+{len(paths) - 5} more)" if len(paths) > 5 else ""
            )

        details = []
        if stale:
            details.append(
                f"unexpected files (remove before regeneration): {names(stale)}"
            )
        if check and drift:
            details.append(f"missing or changed generated files: {names(drift)}")
        raise ValueError("; ".join(details))
    for relative in drift:
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                file.write(files[relative])
                file.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

