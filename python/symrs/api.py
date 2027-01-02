"""Offline API search and introspection for humans and AI coding agents.

Indexes the typed ``.py`` and ``.pyi`` sources shipped with ``symrs`` using
only the Python standard library so callers can discover submodules, exact
typed signatures, overloads, class methods, and domain guides offline.

CLI usage::

    python -m symrs.api modules
    python -m symrs.api list ant
    python -m symrs.api search "galois group"
    python -m symrs.api show symrs.ant.NumberField
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

from ._api_index import build_live_api_index

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

__all__ = [
    "MemberInfo",
    "ModuleEntry",
    "SearchHit",
    "SymbolInfo",
    "list_module",
    "list_modules",
    "search",
    "show",
]


@dataclass(frozen=True)
class MemberInfo:
    """A public method or attribute documented on a ``symrs`` class."""

    name: str
    kind: str
    signatures: tuple[str, ...]
    summary: str
    doc: str


@dataclass(frozen=True)
class ModuleEntry:
    """Summary metadata for a public ``symrs`` submodule."""

    name: str
    section: str
    description: str
    guide: str | None
    classes: tuple[str, ...]
    functions: tuple[str, ...]
    constants: tuple[str, ...]


@dataclass(frozen=True)
class SymbolInfo:
    """Full typed API record for a public class, function, or constant."""

    qualname: str
    name: str
    module: str
    kind: str
    signatures: tuple[str, ...]
    summary: str
    doc: str
    guide: str | None
    aliases: tuple[str, ...]
    methods: tuple[MemberInfo, ...]
    attributes: tuple[MemberInfo, ...]
    value: str | None


@dataclass(frozen=True)
class SearchHit:
    """Ranked search match returned by :func:`search`."""

    qualname: str
    name: str
    module: str
    kind: str
    signature: str
    summary: str
    guide: str | None
    aliases: tuple[str, ...]
    score: int


@lru_cache(maxsize=1)
def _load_index() -> tuple[
    tuple[ModuleEntry, ...],
    dict[str, SymbolInfo],
    dict[str, str],
    dict[str, str],
]:
    raw: dict[str, Any] = build_live_api_index()
    modules = tuple(
        ModuleEntry(
            name=entry["name"],
            section=entry["section"],
            description=entry["description"],
            guide=entry.get("guide"),
            classes=tuple(entry.get("classes", ())),
            functions=tuple(entry.get("functions", ())),
            constants=tuple(entry.get("constants", ())),
        )
        for entry in raw["modules"]
    )
    symbols: dict[str, SymbolInfo] = {}
    exact_map: dict[str, str] = {}
    lower_map: dict[str, str] = {}
    for qualname, entry in raw["symbols"].items():
        info = SymbolInfo(
            qualname=qualname,
            name=entry["name"],
            module=entry["module"],
            kind=entry["kind"],
            signatures=tuple(entry.get("signatures", ())),
            summary=entry.get("summary", ""),
            doc=entry.get("doc", ""),
            guide=entry.get("guide"),
            aliases=tuple(entry.get("aliases", ())),
            methods=tuple(
                MemberInfo(
                    name=m["name"],
                    kind=m.get("kind", "method"),
                    signatures=tuple(m.get("signatures", ())),
                    summary=m.get("summary", ""),
                    doc=m.get("doc", ""),
                )
                for m in entry.get("methods", ())
            ),
            attributes=tuple(
                MemberInfo(
                    name=a["name"],
                    kind=a.get("kind", "attribute"),
                    signatures=tuple(a.get("signatures", ())),
                    summary=a.get("summary", ""),
                    doc=a.get("doc", ""),
                )
                for a in entry.get("attributes", ())
            ),
            value=entry.get("value"),
        )
        symbols[qualname] = info
        exact_map[qualname] = qualname
        lower_map.setdefault(qualname.lower(), qualname)
        if qualname.startswith("symrs."):
            short = qualname[len("symrs.") :]
            exact_map.setdefault(short, qualname)
            lower_map.setdefault(short.lower(), qualname)
        for alias in info.aliases:
            exact_map.setdefault(alias, qualname)
            lower_map.setdefault(alias.lower(), qualname)
            if alias.startswith("symrs."):
                short_alias = alias[len("symrs.") :]
                exact_map.setdefault(short_alias, qualname)
                lower_map.setdefault(short_alias.lower(), qualname)
    return modules, symbols, exact_map, lower_map


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        split = _CAMEL_RE.sub(" ", raw).lower().split()
        tokens.extend(split)
        lowered = raw.lower()
        if len(split) > 1:
            tokens.append(lowered)
    return tokens


def _normalize_module(module: str) -> str:
    cleaned = module.strip().removeprefix("symrs.")
    return cleaned


def list_modules(*, section: str | None = None) -> list[ModuleEntry]:
    """Return all public ``symrs`` submodules, optionally filtered by section."""
    modules, _, _, _ = _load_index()
    if section is None:
        return list(modules)
    needle = section.strip().lower()
    return [m for m in modules if needle in m.section.lower()]


def list_module(module: str, *, kind: str | None = None) -> list[SymbolInfo]:
    """Return all public symbols exported by a given ``symrs`` submodule."""
    modules, symbols, exact_map, lower_map = _load_index()
    mod_name = _normalize_module(module)
    entry = next((m for m in modules if m.name == mod_name), None)
    if entry is not None:
        names = (*entry.classes, *entry.functions, *entry.constants)
        out: list[SymbolInfo] = []
        seen: set[str] = set()
        for name in names:
            key = f"symrs.{mod_name}.{name}"
            qualname = exact_map.get(key) or lower_map.get(key.lower())
            if qualname is None or qualname in seen:
                continue
            info = symbols[qualname]
            if kind is not None and info.kind != kind:
                continue
            seen.add(qualname)
            out.append(info)
        return out

    nested = [
        info
        for info in symbols.values()
        if (info.module == mod_name or info.module.startswith(f"{mod_name}."))
        and (kind is None or info.kind == kind)
    ]
    if nested:
        return nested
    available = ", ".join(m.name for m in modules)
    raise KeyError(f"Unknown symrs module {module!r}. Available: {available}")


def show(target: str) -> SymbolInfo:
    """Look up a module summary or exact signatures and members for a symbol.

    Accepts a module (``tensor`` or ``symrs.tensor``), full qualname
    (``symrs.ant.NumberField``), module-relative name (``ant.NumberField``),
    bare symbol name (``NumberField``), or class member (``NumberField.class_group``).
    """
    modules, symbols, exact_map, lower_map = _load_index()
    cleaned = target.strip()
    module = _normalize_module(cleaned)
    entry = next((m for m in modules if m.name == module), None)
    if entry is not None:
        return SymbolInfo(
            qualname=f"symrs.{module}",
            name=module,
            module="symrs",
            kind="submodule",
            signatures=(f"import symrs.{module}",),
            summary=entry.description,
            doc=entry.description,
            guide=entry.guide,
            aliases=(),
            methods=(),
            attributes=(),
            value=None,
        )
    lowered = cleaned.lower()
    if cleaned in exact_map:
        return symbols[exact_map[cleaned]]
    if lowered in lower_map:
        return symbols[lower_map[lowered]]

    # Support Class.method or symrs.mod.Class.method lookups.
    if "." in cleaned:
        owner_part, _, member_name = cleaned.rpartition(".")
        owner_key = owner_part.lower()
        owner_qual = exact_map.get(owner_part) or lower_map.get(owner_key)
        if owner_qual is None:
            owner_matches = [s for s in symbols.values() if s.name == owner_part]
            if not owner_matches:
                owner_matches = [s for s in symbols.values() if s.name.lower() == owner_key]
            if len(owner_matches) == 1:
                owner_qual = owner_matches[0].qualname
        if owner_qual is not None:
            owner = symbols[owner_qual]
            for member in (*owner.methods, *owner.attributes):
                if member.name == member_name or member.name.lower() == member_name.lower():
                    return SymbolInfo(
                        qualname=f"{owner.qualname}.{member.name}",
                        name=member.name,
                        module=owner.module,
                        kind=member.kind,
                        signatures=member.signatures,
                        summary=member.summary,
                        doc=member.doc,
                        guide=owner.guide,
                        aliases=(),
                        methods=(),
                        attributes=(),
                        value=None,
                    )

    # Bare symbol name lookup.
    exact_name = [s for s in symbols.values() if s.name == cleaned]
    if not exact_name:
        exact_name = [s for s in symbols.values() if s.name.lower() == lowered]
    if len(exact_name) == 1:
        return exact_name[0]
    if len(exact_name) > 1:
        options = ", ".join(s.qualname for s in exact_name)
        raise KeyError(f"Ambiguous symbol {target!r}. Specify one of: {options}")

    suggestions = search(cleaned, limit=5)
    if suggestions:
        hint = ", ".join(hit.qualname for hit in suggestions)
        raise KeyError(f"Unknown symbol {target!r}. Did you mean: {hint}")
    raise KeyError(f"Unknown symbol {target!r}.")


def search(
    query: str,
    *,
    module: str | None = None,
    kind: str | None = None,
    limit: int = 15,
) -> list[SearchHit]:
    """Search ``symrs`` classes, functions, constants, and methods by keywords."""
    _, symbols, _, _ = _load_index()
    q_raw = query.strip().lower()
    if not q_raw:
        return []
    q_tokens = list(dict.fromkeys(_tokenize(q_raw)))
    if not q_tokens:
        return []
    mod_filter = _normalize_module(module) if module else None

    hits: list[SearchHit] = []
    for info in symbols.values():
        if mod_filter is not None and not (info.module == mod_filter or info.module.startswith(f"{mod_filter}.")):
            continue
        if kind is None or info.kind == kind:
            score = _score_symbol(info, q_raw, q_tokens)
            if score > 0:
                sig = info.signatures[0] if info.signatures else (info.value or info.name)
                hits.append(
                    SearchHit(
                        qualname=info.qualname,
                        name=info.name,
                        module=info.module,
                        kind=info.kind,
                        signature=sig,
                        summary=info.summary,
                        guide=info.guide,
                        aliases=info.aliases,
                        score=score,
                    )
                )
        if info.kind == "class" and (kind is None or kind in {"method", "attribute"}):
            for member in (*info.methods, *info.attributes):
                if kind is not None and member.kind != kind:
                    continue
                m_score = _score_member(info, member, q_raw, q_tokens)
                if m_score > 0:
                    sig = member.signatures[0] if member.signatures else member.name
                    hits.append(
                        SearchHit(
                            qualname=f"{info.qualname}.{member.name}",
                            name=member.name,
                            module=info.module,
                            kind=member.kind,
                            signature=sig,
                            summary=member.summary,
                            guide=info.guide,
                            aliases=(),
                            score=m_score,
                        )
                    )

    hits.sort(key=lambda h: (-h.score, len(h.qualname), h.qualname))
    return hits[: max(1, limit)]


def _score_symbol(info: SymbolInfo, q_raw: str, q_tokens: list[str]) -> int:
    name_l = info.name.lower()
    qual_l = info.qualname.lower()
    aliases_l = [a.lower() for a in info.aliases]
    summary_l = info.summary.lower()
    doc_l = info.doc.lower()
    name_tokens = set(_tokenize(info.name))
    qual_tokens = set(_tokenize(info.qualname)) | name_tokens
    summary_tokens = set(_tokenize(info.summary))
    doc_tokens = set(_tokenize(info.doc))

    score = 0
    if q_raw in (name_l, qual_l) or q_raw in aliases_l:
        score += 120
    elif name_l.startswith(q_raw) or qual_l.endswith(f".{q_raw}"):
        score += 75
    elif q_raw in name_l or q_raw in qual_l:
        score += 50
    elif q_raw in summary_l:
        score += 32
    elif q_raw in doc_l:
        score += 16

    matched_tokens = 0
    for tok in q_tokens:
        if tok in name_tokens:
            score += 24
            matched_tokens += 1
        elif any(nt.startswith(tok) for nt in name_tokens):
            score += 18
            matched_tokens += 1
        elif tok in qual_tokens:
            score += 14
            matched_tokens += 1
        elif tok in summary_tokens:
            score += 11
            matched_tokens += 1
        elif tok in doc_tokens:
            score += 5
            matched_tokens += 1
        elif tok in doc_l or tok in name_l:
            score += 3
            matched_tokens += 1

    if len(q_tokens) > 1 and matched_tokens == len(q_tokens):
        score += 25
    elif len(q_tokens) > 1 and matched_tokens == 0:
        return 0
    return score


def _score_member(
    owner: SymbolInfo, member: MemberInfo, q_raw: str, q_tokens: list[str]
) -> int:
    m_name_l = member.name.lower()
    full_l = f"{owner.name}.{member.name}".lower()
    m_tokens = set(_tokenize(member.name))
    owner_tokens = set(_tokenize(owner.name)) | {owner.module.lower()}
    summary_l = member.summary.lower()
    summary_tokens = set(_tokenize(member.summary))
    doc_l = member.doc.lower()

    score = 0
    if q_raw in (m_name_l, full_l):
        score += 95
    elif m_name_l.startswith(q_raw):
        score += 60
    elif q_raw in m_name_l or q_raw in full_l:
        score += 42
    elif q_raw in summary_l:
        score += 24

    matched = 0
    method_hit = False
    for tok in q_tokens:
        if tok in m_tokens:
            score += 20
            matched += 1
            method_hit = True
        elif any(mt.startswith(tok) for mt in m_tokens):
            score += 14
            matched += 1
            method_hit = True
        elif tok in summary_tokens:
            score += 9
            matched += 1
            method_hit = True
        elif tok in owner_tokens:
            score += 6
            matched += 1
        elif tok in doc_l:
            score += 4
            matched += 1
            method_hit = True

    # Avoid flooding method results when only the owning class name matched.
    if not method_hit and score < 40:
        return 0
    if len(q_tokens) > 1 and matched == len(q_tokens):
        score += 20
    return score


def _format_modules(entries: Iterable[ModuleEntry]) -> str:
    lines: list[str] = []
    current_section: str | None = None
    for entry in entries:
        if entry.section != current_section:
            if lines:
                lines.append("")
            lines.append(f"## {entry.section}")
            current_section = entry.section
        counts = f"{len(entry.classes)}C/{len(entry.functions)}F/{len(entry.constants)}K"
        guide = f" [{entry.guide}]" if entry.guide else ""
        lines.append(f"- symrs.{entry.name} ({counts}): {entry.description}{guide}")
    return "\n".join(lines)


def _format_hits(hits: Iterable[SearchHit]) -> str:
    lines: list[str] = []
    for hit in hits:
        summary = f" — {hit.summary}" if hit.summary else ""
        lines.append(f"- [{hit.kind}] {hit.qualname}: {hit.signature}{summary}")
    return "\n".join(lines) if lines else "No matches found."


def _format_module_list(module: str, items: Iterable[SymbolInfo]) -> str:
    lines = [f"# symrs.{_normalize_module(module)}"]
    for group_kind, heading in (("class", "Classes"), ("function", "Functions"), ("constant", "Constants")):
        group = [item for item in items if item.kind == group_kind]
        if not group:
            continue
        lines.extend(["", f"## {heading}"])
        for item in group:
            sig = item.signatures[0] if item.signatures else (item.value or item.name)
            summary = f" — {item.summary}" if item.summary else ""
            lines.append(f"- {item.name}: {sig}{summary}")
    return "\n".join(lines)


def _format_symbol(info: SymbolInfo, *, include_methods: bool = True) -> str:
    lines = [f"# {info.qualname} ({info.kind})"]
    if info.aliases:
        lines.append(f"Aliases: {', '.join(info.aliases)}")
    if info.guide:
        lines.append(f"Guide: {info.guide}")
    if info.signatures:
        lines.append("")
        lines.append("## Signatures")
        for sig in info.signatures:
            lines.append(f"  {sig}")
    elif info.value is not None:
        lines.append(f"Value: {info.value}")
    if info.doc:
        lines.append("")
        lines.append("## Docstring")
        lines.append(info.doc)
    if include_methods and info.attributes:
        lines.append("")
        lines.append("## Attributes")
        for attr in info.attributes:
            sig = attr.signatures[0] if attr.signatures else attr.name
            summary = f" — {attr.summary}" if attr.summary else ""
            lines.append(f"- {sig}{summary}")
    if include_methods and info.methods:
        lines.append("")
        lines.append("## Methods")
        for method in info.methods:
            sig = method.signatures[0] if method.signatures else f"{method.name}()"
            summary = f" — {method.summary}" if method.summary else ""
            lines.append(f"- {sig}{summary}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m symrs.api",
        description="Offline API search and introspection for symrs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_mod = sub.add_parser("modules", help="List all public symrs submodules.")
    p_mod.add_argument("--section", help="Filter by section name substring.")
    p_mod.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_list = sub.add_parser("list", help="List exported symbols of a submodule.")
    p_list.add_argument("module", help="Module name, e.g. ant or symrs.topology.")
    p_list.add_argument("--kind", choices=("class", "function", "constant"))
    p_list.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_search = sub.add_parser("search", help="Search classes, functions, constants, and methods.")
    p_search.add_argument("query", nargs="+", help="Search terms.")
    p_search.add_argument("--module", help="Restrict search to one submodule.")
    p_search.add_argument("--kind", choices=("class", "function", "constant", "method", "attribute"))
    p_search.add_argument("--limit", type=int, default=15, help="Max results (default 15).")
    p_search.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_show = sub.add_parser("show", help="List module exports or show a symbol and its methods.")
    p_show.add_argument("symbol", help="Module, qualname, bare name, or Class.method.")
    p_show.add_argument("--no-methods", action="store_true", help="Omit class method list.")
    p_show.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python -m symrs.api``."""
    args = _build_parser().parse_args(argv)
    if args.command == "modules":
        entries = list_modules(section=args.section)
        if args.json:
            print(json.dumps([asdict(e) for e in entries], indent=2))
        else:
            print(_format_modules(entries))
        return 0
    if args.command == "list":
        try:
            items = list_module(args.module, kind=args.kind)
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps([asdict(i) for i in items], indent=2))
        else:
            print(_format_module_list(args.module, items))
        return 0
    if args.command == "search":
        query = " ".join(args.query)
        hits = search(query, module=args.module, kind=args.kind, limit=args.limit)
        if args.json:
            print(json.dumps([asdict(h) for h in hits], indent=2))
        else:
            print(_format_hits(hits))
        return 0
    if args.command == "show":
        try:
            info = show(args.symbol)
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(asdict(info), indent=2))
        elif info.kind == "submodule" and info.module == "symrs":
            print(_format_module_list(info.name, list_module(info.name)))
        else:
            print(_format_symbol(info, include_methods=not args.no_methods))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
