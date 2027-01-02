"""Zero-dependency live AST builder for ``symrs.api``."""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._api_catalog import GUIDE_MAP, SECTIONS

_PACKAGE_DIR = Path(__file__).resolve().parent
_PRIVATE_PREFIX_RE = re.compile(r"\b_[A-Za-z0-9_]+\.")
_STR_QUOTED_RE = re.compile(r'"([A-Za-z_][A-Za-z0-9_\[\], |.]*)"')


@dataclass
class _ClassSpec:
    module: str
    qualpath: str
    name: str
    node: ast.ClassDef
    nested_classes: dict[str, _ClassSpec] = field(default_factory=dict)
    methods: dict[str, list[ast.FunctionDef]] = field(default_factory=dict)
    attributes: dict[str, tuple[str | None, str]] = field(default_factory=dict)
    is_protocol: bool = False


@dataclass
class _FuncSpec:
    module: str
    qualpath: str
    name: str
    nodes: list[ast.FunctionDef]
    in_module_protocol: bool = False


@dataclass
class _ModuleAST:
    name: str
    classes: dict[str, _ClassSpec] = field(default_factory=dict)
    functions: dict[str, _FuncSpec] = field(default_factory=dict)
    imports: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    var_types: dict[str, ast.expr] = field(default_factory=dict)
    assigns: dict[str, ast.expr] = field(default_factory=dict)
    docstrings: dict[str, str] = field(default_factory=dict)


def _is_type_checking_guard(test: ast.expr) -> bool:
    return isinstance(test, ast.Name) and test.id == "TYPE_CHECKING"


def _is_overload(fn: ast.FunctionDef) -> bool:
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return True
    return False


def _is_property(fn: ast.FunctionDef) -> bool:
    return any(isinstance(dec, ast.Name) and dec.id == "property" for dec in fn.decorator_list)


def _is_staticmethod(fn: ast.FunctionDef) -> bool:
    return any(isinstance(dec, ast.Name) and dec.id == "staticmethod" for dec in fn.decorator_list)

def _is_protocol_class(node: ast.ClassDef) -> bool:
    if node.name.endswith("Module"):
        return True
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id == "Protocol":
            return True
        if isinstance(base, ast.Attribute) and base.attr == "Protocol":
            return True
    return False


def _parse_class(mod_name: str, prefix: str, node: ast.ClassDef) -> _ClassSpec:
    qualpath = f"{prefix}.{node.name}" if prefix else f"{mod_name}.{node.name}"
    spec = _ClassSpec(
        module=mod_name,
        qualpath=qualpath,
        name=node.name,
        node=node,
        is_protocol=_is_protocol_class(node),
    )
    body = node.body
    for idx, stmt in enumerate(body):
        if isinstance(stmt, ast.ClassDef):
            spec.nested_classes[stmt.name] = _parse_class(mod_name, qualpath, stmt)
        elif isinstance(stmt, ast.FunctionDef):
            spec.methods.setdefault(stmt.name, []).append(stmt)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            ann = _clean_annotation(ast.unparse(stmt.annotation))
            doc = _following_docstring(body, idx)
            spec.attributes[stmt.target.id] = (ann, doc)
    return spec


def _following_docstring(body: list[ast.stmt], idx: int) -> str:
    if idx + 1 < len(body):
        nxt = body[idx + 1]
        if (
            isinstance(nxt, ast.Expr)
            and isinstance(nxt.value, ast.Constant)
            and isinstance(nxt.value.value, str)
        ):
            return inspect.cleandoc(nxt.value.value).strip()
    return ""


def _collect_stmts(mod: _ModuleAST, stmts: list[ast.stmt]) -> None:
    for idx, stmt in enumerate(stmts):
        if isinstance(stmt, ast.If):
            if _is_type_checking_guard(stmt.test):
                _collect_stmts(mod, stmt.body)
            continue
        if isinstance(stmt, ast.ClassDef):
            mod.classes[stmt.name] = _parse_class(mod.name, mod.name, stmt)
        elif isinstance(stmt, ast.FunctionDef):
            existing = mod.functions.get(stmt.name)
            if existing is None:
                mod.functions[stmt.name] = _FuncSpec(
                    module=mod.name, qualpath=f"{mod.name}.{stmt.name}", name=stmt.name, nodes=[stmt]
                )
            else:
                existing.nodes.append(stmt)
        elif isinstance(stmt, ast.ImportFrom) and stmt.level == 1:
            src_mod = stmt.module or ""
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                if src_mod:
                    mod.imports[local] = (src_mod, alias.name)
                else:
                    mod.imports[local] = (alias.name, None)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            ann = stmt.annotation
            is_alias = (
                (isinstance(ann, ast.Name) and ann.id == "TypeAlias")
                or (isinstance(ann, ast.Attribute) and ann.attr == "TypeAlias")
            )
            if is_alias and stmt.value is not None:
                mod.assigns[name] = stmt.value
            else:
                mod.var_types[name] = ann
                if stmt.value is not None:
                    mod.assigns[name] = stmt.value
            doc = _following_docstring(stmts, idx)
            if doc:
                mod.docstrings[name] = doc
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, ast.Name):
                mod.assigns[target.id] = stmt.value
                doc = _following_docstring(stmts, idx)
                if doc:
                    mod.docstrings[target.id] = doc


def _parse_package_asts() -> dict[str, _ModuleAST]:
    files: dict[str, Path] = {}
    for path in sorted(_PACKAGE_DIR.glob("*.py")):
        files[path.stem] = path
    for path in sorted(_PACKAGE_DIR.glob("*.pyi")):
        files[path.stem] = path
    parsed: dict[str, _ModuleAST] = {}
    for stem, path in files.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        mod = _ModuleAST(name=stem)
        _collect_stmts(mod, tree.body)
        parsed[stem] = mod
    return parsed


def _clean_annotation(text: str) -> str:
    cleaned = _PRIVATE_PREFIX_RE.sub("", text)
    cleaned = _STR_QUOTED_RE.sub(r"\1", cleaned)
    return cleaned


def _format_fn_node(
    display_name: str,
    node: ast.FunctionDef,
    *,
    drop_first: bool,
    include_return: bool,
) -> str:
    args = node.args
    posonly = list(args.posonlyargs)
    regular = list(args.args)
    if drop_first:
        if posonly and posonly[0].arg in {"self", "cls"}:
            posonly = posonly[1:]
        elif not posonly and regular and regular[0].arg in {"self", "cls"}:
            regular = regular[1:]

    all_pos = posonly + regular
    defaults_offset = len(all_pos) - len(args.defaults)
    parts: list[str] = []
    for i, arg in enumerate(all_pos):
        piece = arg.arg
        if arg.annotation is not None:
            piece += f": {_clean_annotation(ast.unparse(arg.annotation))}"
        if i >= defaults_offset:
            default_val = _clean_annotation(ast.unparse(args.defaults[i - defaults_offset]))
            piece += f" = {default_val}"
        parts.append(piece)
        if posonly and i == len(posonly) - 1:
            parts.append("/")

    if args.vararg is not None:
        piece = f"*{args.vararg.arg}"
        if args.vararg.annotation is not None:
            piece += f": {_clean_annotation(ast.unparse(args.vararg.annotation))}"
        parts.append(piece)
    elif args.kwonlyargs:
        parts.append("*")

    for arg, default_node in zip(args.kwonlyargs, args.kw_defaults):
        piece = arg.arg
        if arg.annotation is not None:
            piece += f": {_clean_annotation(ast.unparse(arg.annotation))}"
        if default_node is not None:
            piece += f" = {_clean_annotation(ast.unparse(default_node))}"
        parts.append(piece)

    if args.kwarg is not None:
        piece = f"**{args.kwarg.arg}"
        if args.kwarg.annotation is not None:
            piece += f": {_clean_annotation(ast.unparse(args.kwarg.annotation))}"
        parts.append(piece)

    ret = (
        f" -> {_clean_annotation(ast.unparse(node.returns))}"
        if include_return and node.returns is not None
        else ""
    )
    joined = ", ".join(parts)
    return f"{display_name}({joined}){ret}"


def _format_fn_signatures(
    display_name: str,
    nodes: list[ast.FunctionDef],
    *,
    drop_first: bool,
    include_return: bool = True,
) -> list[str]:
    overloads = [n for n in nodes if _is_overload(n)]
    variants = overloads if overloads else nodes
    out: list[str] = []
    for variant in variants:
        sig = _format_fn_node(
            display_name, variant, drop_first=drop_first, include_return=include_return
        )
        if sig not in out:
            out.append(sig)
    return out


def _node_doc(node: ast.AST | None, live: object = None) -> str:
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
        doc = ast.get_docstring(node, clean=True)
        if doc:
            return doc.strip()
    if live is not None:
        raw = getattr(live, "__doc__", None)
        if isinstance(raw, str) and raw.strip():
            return inspect.cleandoc(raw).strip()
    return ""


def _first_line(doc: str) -> str:
    return doc.splitlines()[0].strip() if doc else ""


class _Resolver:
    def __init__(self, asts: dict[str, _ModuleAST]) -> None:
        self.asts = asts

    def resolve_expr(
        self, mod_name: str, expr: ast.expr, depth: int = 0
    ) -> _ClassSpec | _FuncSpec | _ModuleAST | None:
        if depth > 12:
            return None
        if isinstance(expr, ast.Name):
            return self.resolve_name(mod_name, expr.id, depth + 1)
        if isinstance(expr, ast.Attribute):
            base = self.resolve_expr(mod_name, expr.value, depth + 1)
            return self._lookup_attr(base, expr.attr, depth + 1)
        if isinstance(expr, ast.Call):
            if (
                isinstance(expr.func, ast.Name)
                and expr.func.id == "cast"
                and len(expr.args) >= 1
            ):
                return self.resolve_expr(mod_name, expr.args[0], depth + 1)
            if (
                isinstance(expr.func, ast.Attribute)
                and expr.func.attr == "cast"
                and len(expr.args) >= 1
            ):
                return self.resolve_expr(mod_name, expr.args[0], depth + 1)
        return None

    def _lookup_attr(
        self, base: _ClassSpec | _FuncSpec | _ModuleAST | None, attr: str, depth: int
    ) -> _ClassSpec | _FuncSpec | _ModuleAST | None:
        if base is None or depth > 12:
            return None
        if isinstance(base, _ModuleAST):
            return self.resolve_name(base.name, attr, depth + 1)
        if isinstance(base, _ClassSpec):
            if attr in base.nested_classes:
                return base.nested_classes[attr]
            if attr in base.methods:
                is_mod_proto = base.is_protocol
                return _FuncSpec(
                    module=base.module,
                    qualpath=f"{base.qualpath}.{attr}",
                    name=attr,
                    nodes=base.methods[attr],
                    in_module_protocol=is_mod_proto,
                )
            if attr in base.attributes:
                ann, _ = base.attributes[attr]
                if ann:
                    mod = self.asts.get(base.module)
                    if mod is not None:
                        try:
                            ann_expr = ast.parse(ann, mode="eval").body
                        except SyntaxError:
                            ann_expr = None
                        if ann_expr is not None:
                            resolved = self.resolve_expr(base.module, ann_expr, depth + 1)
                            if resolved is not None:
                                return resolved
        return None

    def resolve_name(
        self, mod_name: str, name: str, depth: int = 0
    ) -> _ClassSpec | _FuncSpec | _ModuleAST | None:
        if depth > 12:
            return None
        mod = self.asts.get(mod_name)
        if mod is None:
            return None
        if name in mod.classes:
            return mod.classes[name]
        if name in mod.functions:
            return mod.functions[name]
        if name in mod.var_types:
            resolved = self.resolve_expr(mod_name, mod.var_types[name], depth + 1)
            if resolved is not None:
                return resolved
        if name in mod.assigns:
            resolved = self.resolve_expr(mod_name, mod.assigns[name], depth + 1)
            if resolved is not None:
                return resolved
        if name in mod.imports:
            target_mod, target_name = mod.imports[name]
            if target_name is None:
                return self.asts.get(target_mod)
            return self.resolve_name(target_mod, target_name, depth + 1)
        return None


def _inspect_live_signature(name: str, live: Any) -> str:
    try:
        sig = inspect.signature(live)
    except (TypeError, ValueError):
        return f"{name}(...)"
    return f"{name}{_clean_annotation(str(sig))}"


def _build_class_dict(
    mod_name: str,
    name: str,
    spec: _ClassSpec | None,
    live: Any,
    top_level: set[str],
    extra_doc: str,
) -> dict[str, Any]:
    aliases = [f"symrs.{name}"] if name in top_level else []
    signatures: list[str] = []
    methods: list[dict[str, Any]] = []
    attributes: list[dict[str, Any]] = []
    doc = _node_doc(spec.node if spec else None, live) or extra_doc
    if spec is not None:
        init_nodes = spec.methods.get("__init__") or spec.methods.get("__new__")
        if init_nodes:
            signatures = _format_fn_signatures(
                name, init_nodes, drop_first=True, include_return=False
            )
        for child_name, fn_nodes in spec.methods.items():
            if child_name.startswith("_"):
                continue
            live_member = getattr(live, child_name, None)
            primary = next((n for n in fn_nodes if not _is_overload(n)), fn_nodes[0])
            child_doc = _node_doc(primary, live_member)
            if _is_property(primary):
                ret_ann = (
                    _clean_annotation(ast.unparse(primary.returns))
                    if primary.returns is not None
                    else None
                )
                sig = f"{child_name}: {ret_ann}" if ret_ann else child_name
                attributes.append({
                    "name": child_name,
                    "kind": "attribute",
                    "signatures": [sig],
                    "summary": _first_line(child_doc),
                    "doc": child_doc,
                })
            else:
                sigs = _format_fn_signatures(
                    child_name, fn_nodes, drop_first=False, include_return=True
                )
                methods.append({
                    "name": child_name,
                    "kind": "method",
                    "signatures": sigs,
                    "summary": _first_line(child_doc),
                    "doc": child_doc,
                })
        for attr_name, (ann, attr_doc) in spec.attributes.items():
            if attr_name.startswith("_"):
                continue
            sig = f"{attr_name}: {ann}" if ann else attr_name
            attributes.append({
                "name": attr_name,
                "kind": "attribute",
                "signatures": [sig],
                "summary": _first_line(attr_doc),
                "doc": attr_doc,
            })
    if not signatures:
        signatures = [f"class {name}"]
    return {
        "name": name,
        "module": mod_name,
        "kind": "class",
        "signatures": signatures,
        "summary": _first_line(doc),
        "doc": doc,
        "guide": GUIDE_MAP.get(mod_name.split(".", 1)[0]),
        "aliases": aliases,
        "methods": methods,
        "attributes": attributes,
        "value": None,
    }


def _build_func_dict(
    mod_name: str,
    name: str,
    spec: _FuncSpec | None,
    live: Any,
    top_level: set[str],
    extra_doc: str,
) -> dict[str, Any]:
    aliases = [f"symrs.{name}"] if "." not in mod_name and name in top_level else []
    if spec is not None:
        primary = next((n for n in spec.nodes if not _is_overload(n)), spec.nodes[0])
        drop_first = spec.in_module_protocol and not _is_staticmethod(primary)
        signatures = _format_fn_signatures(
            name, spec.nodes, drop_first=drop_first, include_return=True
        )
        doc = _node_doc(primary, live) or extra_doc
    else:
        signatures = [_inspect_live_signature(name, live)]
        doc = _node_doc(None, live) or extra_doc
    return {
        "name": name,
        "module": mod_name,
        "kind": "function",
        "signatures": signatures,
        "summary": _first_line(doc),
        "doc": doc,
        "guide": GUIDE_MAP.get(mod_name.split(".", 1)[0]),
        "aliases": aliases,
        "methods": [],
        "attributes": [],
        "value": None,
    }


def _submodule_member_names(live_mod: Any) -> list[str]:
    raw = getattr(live_mod, "__all__", None)
    if raw is not None:
        return sorted((str(n) for n in raw if not str(n).startswith("_")), key=str.casefold)
    return sorted((n for n in dir(live_mod) if not n.startswith("_")), key=str.casefold)


def _collect_nested_items(
    resolver: _Resolver,
    parent_path: str,
    live_mod: Any,
    parent_spec: _ClassSpec | _ModuleAST | None,
    depth: int,
    out: list[tuple[str, str, Any, _ClassSpec | _FuncSpec | _ModuleAST | None]],
) -> None:
    if depth > 3:
        return
    for member_name in _submodule_member_names(live_mod):
        try:
            member_obj = getattr(live_mod, member_name)
        except AttributeError:
            continue
        resolved = resolver._lookup_attr(parent_spec, member_name, 0) if parent_spec is not None else None
        out.append((parent_path, member_name, member_obj, resolved))
        if inspect.ismodule(member_obj):
            child_spec = resolved if isinstance(resolved, (_ClassSpec, _ModuleAST)) else None
            _collect_nested_items(resolver, f"{parent_path}.{member_name}", member_obj, child_spec, depth + 1, out)


def build_live_api_index() -> dict[str, Any]:
    """Build the offline API index directly from packaged ``.py`` and ``.pyi`` files."""
    asts = _parse_package_asts()
    resolver = _Resolver(asts)
    raw_all: Any = getattr(importlib.import_module("symrs"), "__all__", ())
    top_level: set[str] = {str(item) for item in raw_all}

    # Pass 1: discover exports (including nested submodules) and primary owners for classes.
    mod_exports: list[tuple[str, str, str, list[tuple[str, str, Any, _ClassSpec | _FuncSpec | _ModuleAST | None]]]] = []
    primary_class_owner: dict[str, tuple[str, str]] = {}
    for section, entries in SECTIONS:
        for mod_name, description in entries:
            live_mod = importlib.import_module(f"symrs.{mod_name}")
            names = sorted(getattr(live_mod, "__all__", ()), key=str.casefold)
            items: list[tuple[str, str, Any, _ClassSpec | _FuncSpec | _ModuleAST | None]] = []
            for sym_name in names:
                live_obj = getattr(live_mod, sym_name)
                resolved = resolver.resolve_name(mod_name, sym_name)
                items.append((mod_name, sym_name, live_obj, resolved))
                if inspect.ismodule(live_obj):
                    sub_spec = resolved if isinstance(resolved, (_ClassSpec, _ModuleAST)) else None
                    _collect_nested_items(
                        resolver, f"{mod_name}.{sym_name}", live_obj, sub_spec, 1, items
                    )
            for owner_mod, sym_name, live_obj, resolved in items:
                if inspect.isclass(live_obj) and isinstance(resolved, _ClassSpec):
                    canon = resolved.qualpath
                    cur = primary_class_owner.get(canon)
                    if (
                        cur is None
                        or resolved.module == owner_mod.split(".", 1)[0]
                        or (sym_name == resolved.name and cur[1] != resolved.name)
                    ):
                        primary_class_owner[canon] = (owner_mod, sym_name)
            mod_exports.append((section, mod_name, description, items))

    # Pass 2: assemble module & symbol records.
    module_records: list[dict[str, Any]] = []
    symbols: dict[str, dict[str, Any]] = {}
    canonical_to_qual: dict[str, str] = {}
    pending_aliases: list[tuple[str, str]] = []

    for section, mod_name, description, items in mod_exports:
        classes: list[str] = []
        functions: list[str] = []
        constants: list[str] = []
        mod_ast = asts.get(mod_name)
        guide = GUIDE_MAP.get(mod_name)
        for owner_mod, sym_name, live_obj, resolved in items:
            qualname = f"symrs.{owner_mod}.{sym_name}"
            rel_name = sym_name if owner_mod == mod_name else f"{owner_mod[len(mod_name) + 1 :]}.{sym_name}"
            extra_doc = mod_ast.docstrings.get(sym_name, "") if (mod_ast and owner_mod == mod_name) else ""
            if inspect.ismodule(live_obj):
                constants.append(rel_name)
                doc = _node_doc(resolved.node if isinstance(resolved, _ClassSpec) else None, live_obj) or extra_doc
                member_names = _submodule_member_names(live_obj)
                summary = _first_line(doc) or f"Submodule of symrs.{owner_mod} ({len(member_names)} exports)."
                symbols[qualname] = {
                    "name": sym_name,
                    "module": owner_mod,
                    "kind": "submodule",
                    "signatures": [f"import symrs.{owner_mod}.{sym_name}"],
                    "summary": summary,
                    "doc": doc,
                    "guide": guide,
                    "aliases": [],
                    "methods": [],
                    "attributes": [],
                    "value": None,
                }
            elif inspect.isclass(live_obj):
                classes.append(rel_name)
                cls_spec = resolved if isinstance(resolved, _ClassSpec) else None
                if cls_spec is not None:
                    owner, owner_name = primary_class_owner[cls_spec.qualpath]
                    primary_qual = f"symrs.{owner}.{owner_name}"
                    if primary_qual != qualname:
                        pending_aliases.append((primary_qual, qualname))
                        continue
                symbols[qualname] = _build_class_dict(
                    owner_mod, sym_name, cls_spec, live_obj, top_level, extra_doc
                )
                if cls_spec is not None:
                    canonical_to_qual[cls_spec.qualpath] = qualname
            elif inspect.isroutine(live_obj) or callable(live_obj):
                functions.append(rel_name)
                fn_spec = resolved if isinstance(resolved, _FuncSpec) else None
                if fn_spec is not None:
                    existing_qual = canonical_to_qual.get(fn_spec.qualpath)
                    if existing_qual is not None and existing_qual != qualname:
                        pending_aliases.append((existing_qual, qualname))
                        continue
                    canonical_to_qual[fn_spec.qualpath] = qualname
                symbols[qualname] = _build_func_dict(
                    owner_mod, sym_name, fn_spec, live_obj, top_level, extra_doc
                )
            else:
                constants.append(rel_name)
                value_str = str(live_obj)
                aliases = [f"symrs.{sym_name}"] if owner_mod == mod_name and sym_name in top_level else []
                symbols[qualname] = {
                    "name": sym_name,
                    "module": owner_mod,
                    "kind": "constant",
                    "signatures": [],
                    "summary": f"Constant equal to {value_str}.",
                    "doc": extra_doc,
                    "guide": guide,
                    "aliases": aliases,
                    "methods": [],
                    "attributes": [],
                    "value": value_str,
                }
        module_records.append({
            "name": mod_name,
            "section": section,
            "description": description,
            "guide": guide,
            "classes": classes,
            "functions": functions,
            "constants": constants,
        })

    for primary_qual, alias_qual in pending_aliases:
        record = symbols.get(primary_qual)
        if record is not None and alias_qual not in record["aliases"]:
            record["aliases"].append(alias_qual)

    return {
        "version": 1,
        "modules": module_records,
        "symbols": dict(sorted(symbols.items())),
    }
