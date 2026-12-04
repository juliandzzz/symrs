"""Generate Zensical Python API reference pages, docs-index.md, and the offline AI API index."""

from __future__ import annotations

import argparse
import gzip
import importlib
import json
import posixpath
import shutil
from pathlib import Path
from typing import Any

import griffe

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_PATH = (REPO_ROOT / "python").resolve()
DOCS_ROOT = (REPO_ROOT / "docs").resolve()
REFERENCE_DIR = DOCS_ROOT / "reference"
API_INDEX_PATH = PYTHON_PATH / "symrs" / "_api_index.json.gz"
EXTENSION = Path(__file__).with_name("griffe_pyo3_docs.py")

SECTIONS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Core", [
        ("core", "Core Expressions, Symbols & Assumptions"),
        ("abc", "Predefined Latin & Greek Symbols"),
        ("api", "Offline API Search & Introspection for Users and AI Agents"),
        ("formula", "Symbolic Relations & First-Order Formulas"),
        ("algebra", "Polynomials, Matrices & Vector Calculus"),
        ("calculus", "Calculus, Series, Limits & Integration"),
        ("solvers", "Equations, Inequalities, Roots & Recurrences"),
        ("simplification", "Simplification, Rewriting & Batch Ops"),
        ("special", "Elementary & Special Functions"),
        ("logic", "Boolean SAT, Quantifier Elimination, Sequents, Rewriting, Lambda & Automata"),
        ("ntheory", "Number Theory"),
        ("sympy_bridge", "SymPy Interoperability"),
    ]),
    ("Mathematics", [
        ("commutative", "Commutative & Noncommutative Ideals"),
        ("real_geometry", "Real Algebraic Geometry (CAD, QE, SOS, Wu)"),
        ("ant", "Algebraic Number Theory, p-adics, Galois, Elliptic Curves & Modular Forms"),
        ("tensor", "Abstract-Index Tensor Algebra & Canonicalization"),
        ("diffgeom", "Differential Geometry & Exterior Calculus"),
        ("lie", "Simple Lie Algebras & Representations"),
        ("clifford", "Clifford, PGA & CGA Geometric Algebras"),
        ("topology", "Algebraic Topology, Persistent Homology, Discrete Morse & Homological Algebra"),
        ("holonomic", "Holonomic Functions & q-Hypergeometric"),
        ("ode", "Ordinary Differential Equations"),
        ("pde", "Partial Differential Equations & Discretization"),
        ("stats", "Symbolic Probability, Bayes & Information"),
        ("sde", "Stochastic Calculus (Ito/Stratonovich & Fokker-Planck)"),
    ]),
    ("Computing & HPC", [
        ("numerics", "Compiled Eval, High Precision & VEGAS+"),
        ("plotting", "Lambdify & Symbolic Plotting"),
        ("sparse_ad", "Sparse AD, Coloring, KKT & Kernel Codegen"),
        ("distributed", "Distributed MPI / TCP + Rayon"),
        ("interop", "Interoperability & External Solvers"),
    ]),
    ("Physics", [
        ("hep", "HEP (Dirac, Color, Graphs, IBP, HyperInt, Flow)"),
        ("quantum", "Quantum Many-Body, Circuits/ZX & QKD"),
        ("string", "String Theory, CFT, SUGRA, CY3 & Bootstrap"),
        ("condmat", "Condensed Matter, k.p, Topology & Lattices"),
        ("gravity", "Black Hole Perturbations, PN/EOB & Cosmology"),
        ("qft", "EFT Hilbert Series, SUSY, Instantons & Lattice"),
        ("statmech", "Integrable Models, RG & Non-Equilibrium"),
        ("continuum", "Fluids, MHD, Plasma, Integrable PDEs & Elasticity"),
        ("amo_optics", "Quantum Optics, AMO/Chemistry & Classical Optics"),
    ]),
    ("CS, Logic & AI", [
        ("tcs", "TCS & Algorithms (Boolean Fourier, Algebraic/Proof Complexity, Spectral Graphs)"),
        ("verify", "Program Verification (SMT-NRA, Hoare & Invariants)"),
        ("crypto", "Cryptography, Lattices, ECC, ZK & Coding"),
        ("ml", "Machine Learning, LLM Scaling, RL, Causal & RMT"),
    ]),
    ("Engineering & Bioscience", [
        ("mechanics", "Multibody Mechanics, Kinematics & DAE"),
        ("control", "Linear & Nonlinear Control (StateSpace, Routh, Lyapunov, LQR, Hinf)"),
        ("dsp", "Discrete-Time Signal Processing & Z-Transform"),
        ("circuits", "Analog Circuits (Modified Nodal Analysis)"),
        ("crnt", "Chemical Reaction Network Theory (CRNT)"),
        ("bio", "Computational Biology, Phylogenetics, PopGen & Systems"),
    ]),
]

GUIDE_MAP: dict[str, str] = {
    "core": "docs/math/symbolic_core.md",
    "abc": "docs/math/symbolic_core.md",
    "api": "docs/README.md",
    "formula": "docs/math/real_geometry.md",
    "algebra": "docs/math/polynomials.md",
    "calculus": "docs/math/calculus.md",
    "solvers": "docs/tutorial/solvers.md",
    "simplification": "docs/math/symbolic_core.md",
    "special": "docs/math/special_functions.md",
    "logic": "docs/cs/logic.md",
    "ntheory": "docs/math/polynomials.md",
    "sympy_bridge": "docs/compute/interoperability.md",
    "commutative": "docs/math/groebner.md",
    "real_geometry": "docs/math/real_geometry.md",
    "ant": "docs/math/ant.md",
    "tensor": "docs/math/tensor_algebra.md",
    "diffgeom": "docs/math/differential_geometry.md",
    "lie": "docs/math/lie_algebras.md",
    "clifford": "docs/math/clifford_algebras.md",
    "topology": "docs/math/topology.md",
    "holonomic": "docs/math/holonomic.md",
    "ode": "docs/math/ode.md",
    "pde": "docs/math/pde.md",
    "stats": "docs/math/probability.md",
    "sde": "docs/math/stochastic_calculus.md",
    "numerics": "docs/compute/compiled_evaluation.md",
    "plotting": "docs/tutorial/jupyter.md",
    "sparse_ad": "docs/compute/sparse_ad.md",
    "distributed": "docs/compute/distributed_hpc.md",
    "interop": "docs/compute/interoperability.md",
    "hep": "docs/physics/hep.md",
    "quantum": "docs/physics/quantum.md",
    "string": "docs/physics/string.md",
    "condmat": "docs/physics/condmat.md",
    "gravity": "docs/physics/gravity.md",
    "qft": "docs/physics/qft.md",
    "statmech": "docs/physics/statmech.md",
    "continuum": "docs/physics/continuum.md",
    "amo_optics": "docs/physics/amo_optics.md",
    "tcs": "docs/cs/tcs.md",
    "verify": "docs/cs/verification.md",
    "crypto": "docs/cs/cryptography.md",
    "ml": "docs/cs/ml.md",
    "mechanics": "docs/engineering/mechanics.md",
    "control": "docs/engineering/control.md",
    "dsp": "docs/engineering/signal_processing.md",
    "circuits": "docs/engineering/circuits.md",
    "crnt": "docs/bioscience/reaction_networks.md",
    "bio": "docs/bioscience/bio.md",
}


def load_symrs_package() -> griffe.Module:
    """Load the ``symrs`` package with the PyO3 docstring/type Griffe extension."""
    loader = griffe.GriffeLoader(
        search_paths=[PYTHON_PATH],
        extensions=griffe.load_extensions(f"{EXTENSION}:PyO3DocstringExtension"),
        docstring_parser="numpy",
        allow_inspection=False,
    )
    return loader.load("symrs")


def generate_all(*, index_only: bool = False) -> tuple[int, int]:
    """Generate ``docs/reference/``, ``docs/docs-index.md``, and ``python/symrs/_api_index.json``."""
    package = load_symrs_package()
    modules = [package.modules[name] for _, section in SECTIONS for name, _ in section]
    exports = {module.name: _public_members(module) for module in modules}
    class_pages = _class_pages(exports)

    api_index = _build_api_index(exports, class_pages)
    api_json = json.dumps(api_index, ensure_ascii=False, separators=(",", ":")) + "\n"
    API_INDEX_PATH.write_bytes(gzip.compress(api_json.encode("utf-8"), compresslevel=9, mtime=0))

    if index_only:
        return 0, len(api_index["symbols"])

    pages = _reference_pages(exports, class_pages)
    if REFERENCE_DIR.exists():
        shutil.rmtree(REFERENCE_DIR)
    for rel_path, content in pages.items():
        dest = REFERENCE_DIR / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")

    # Publish docs/README.md at /docs-index/ without colliding with docs/index.md.
    docs_index = DOCS_ROOT / "docs-index.md"
    (REFERENCE_DIR / "api-index.json").write_text(api_json, encoding="utf-8")
    from rewrite_repo_links import rewrite_markdown
    readme_text = (DOCS_ROOT / "README.md").read_text(encoding="utf-8")
    docs_index.write_text(rewrite_markdown(readme_text, "README.md"), encoding="utf-8")
    return len(pages), len(api_index["symbols"])


def _reference_pages(
    exports: dict[str, list[griffe.Object | griffe.Alias]],
    class_pages: dict[str, griffe.Object | griffe.Alias],
) -> dict[str, str]:
    pages: dict[str, str] = {}
    summary_lines = ["- [Overview](index.md)"]
    overview = [
        "# Python API Reference",
        "",
        "Find functions, constants, and class methods by module. "
        "New to SymRS? Start with the [tutorial](../tutorial/index.md).",
        "",
    ]

    for section, entries in SECTIONS:
        summary_lines.append(f"- {section}")
        overview.extend([f"## {section}", "", "| Module | What you will find |", "| --- | --- |"])
        for name, description in entries:
            summary_lines.append(f"    - symrs.{name}")
            summary_lines.append(f"        - [Overview]({name}/index.md)")
            overview.append(f"| [`symrs.{name}`]({name}/index.md) | {description} |")
            pages[f"{name}/index.md"] = _module_page(name, description, exports[name], class_pages)
            for member in exports[name]:
                if member.is_class and class_pages[member.canonical_path] is member:
                    filename = _class_filename(member.name)
                    summary_lines.append(f"        - [{member.name}]({name}/{filename})")
                    pages[f"{name}/{filename}"] = _class_page(member)
        overview.append("")

    pages["index.md"] = "\n".join(overview)
    pages["SUMMARY.md"] = "\n".join(summary_lines) + "\n"
    return pages


def _build_api_index(
    exports: dict[str, list[griffe.Object | griffe.Alias]],
    class_pages: dict[str, griffe.Object | griffe.Alias],
) -> dict[str, Any]:
    top_level = set(importlib.import_module("symrs").__all__)
    module_records: list[dict[str, Any]] = []
    symbols: dict[str, dict[str, Any]] = {}
    canonical_to_qual: dict[str, str] = {}

    for section, entries in SECTIONS:
        for mod_name, description in entries:
            live_mod = importlib.import_module(f"symrs.{mod_name}")
            members = exports[mod_name]
            classes: list[str] = []
            functions: list[str] = []
            constants: list[str] = []
            for member in members:
                if member.is_class:
                    classes.append(member.name)
                elif member.is_function:
                    functions.append(member.name)
                else:
                    constants.append(member.name)
            module_records.append({
                "name": mod_name,
                "section": section,
                "description": description,
                "guide": GUIDE_MAP.get(mod_name),
                "classes": classes,
                "functions": functions,
                "constants": constants,
            })

            for member in members:
                target = _resolve_target(member)
                qualname = f"symrs.{mod_name}.{member.name}"
                if member.is_class:
                    primary = class_pages[member.canonical_path]
                    primary_qual = f"symrs.{primary.parent.name}.{primary.name}"
                    if primary is not member:
                        record = symbols.get(primary_qual)
                        if record is not None and qualname not in record["aliases"]:
                            record["aliases"].append(qualname)
                        continue
                    record = _class_record(primary_qual, mod_name, member, target, top_level)
                    symbols[primary_qual] = record
                    canonical_to_qual[member.canonical_path] = primary_qual
                elif member.is_function:
                    existing_qual = canonical_to_qual.get(member.canonical_path)
                    if existing_qual is not None and existing_qual != qualname:
                        if qualname not in symbols[existing_qual]["aliases"]:
                            symbols[existing_qual]["aliases"].append(qualname)
                        continue
                    record = _function_record(qualname, mod_name, member, target, top_level)
                    symbols[qualname] = record
                    canonical_to_qual[member.canonical_path] = qualname
                else:
                    value_str = str(getattr(live_mod, member.name))
                    aliases = [f"symrs.{member.name}"] if member.name in top_level else []
                    symbols[qualname] = {
                        "name": member.name,
                        "module": mod_name,
                        "kind": "constant",
                        "signatures": [],
                        "summary": f"Constant equal to {value_str}.",
                        "doc": _doc_text(target),
                        "guide": GUIDE_MAP.get(mod_name),
                        "aliases": aliases,
                        "methods": [],
                        "attributes": [],
                        "value": value_str,
                    }

    # Second pass: attach aliases for classes re-exported before their primary module.
    for _, entries in SECTIONS:
        for mod_name, _ in entries:
            for member in exports[mod_name]:
                if not member.is_class:
                    continue
                primary = class_pages[member.canonical_path]
                primary_qual = f"symrs.{primary.parent.name}.{primary.name}"
                qualname = f"symrs.{mod_name}.{member.name}"
                if qualname != primary_qual and qualname not in symbols[primary_qual]["aliases"]:
                    symbols[primary_qual]["aliases"].append(qualname)

    return {
        "version": 1,
        "modules": module_records,
        "symbols": dict(sorted(symbols.items())),
    }


def _resolve_target(member: griffe.Object | griffe.Alias) -> griffe.Object:
    return member.final_target if member.is_alias else member


def _class_record(
    qualname: str,
    mod_name: str,
    member: griffe.Object | griffe.Alias,
    target: griffe.Object,
    top_level: set[str],
) -> dict[str, Any]:
    aliases = [f"symrs.{member.name}"] if member.name in top_level else []
    signatures: list[str] = []
    methods: list[dict[str, Any]] = []
    attributes: list[dict[str, Any]] = []
    if isinstance(target, griffe.Class):
        init_fn = target.members.get("__init__") or target.members.get("__new__")
        if isinstance(init_fn, griffe.Function):
            signatures = _format_function_signatures(member.name, init_fn, drop_first=True)
        for child_name, child in target.members.items():
            if child_name.startswith("_"):
                continue
            resolved = _resolve_target(child)
            if isinstance(resolved, griffe.Function):
                sigs = _format_function_signatures(child_name, resolved, drop_first=False)
                methods.append({
                    "name": child_name,
                    "kind": "method",
                    "signatures": sigs,
                    "summary": _summary_plain(resolved),
                    "doc": _doc_text(resolved),
                })
            elif isinstance(resolved, griffe.Attribute):
                ann = str(resolved.annotation) if resolved.annotation is not None else None
                sig = f"{child_name}: {ann}" if ann else child_name
                attributes.append({
                    "name": child_name,
                    "kind": "attribute",
                    "signatures": [sig],
                    "summary": _summary_plain(resolved),
                    "doc": _doc_text(resolved),
                })
    if not signatures:
        signatures = [f"class {member.name}"]
    return {
        "name": member.name,
        "module": mod_name,
        "kind": "class",
        "signatures": signatures,
        "summary": _summary_plain(target),
        "doc": _doc_text(target),
        "guide": GUIDE_MAP.get(mod_name),
        "aliases": aliases,
        "methods": methods,
        "attributes": attributes,
        "value": None,
    }


def _function_record(
    qualname: str,
    mod_name: str,
    member: griffe.Object | griffe.Alias,
    target: griffe.Object,
    top_level: set[str],
) -> dict[str, Any]:
    aliases = [f"symrs.{member.name}"] if member.name in top_level else []
    signatures = (
        _format_function_signatures(member.name, target, drop_first=False)
        if isinstance(target, griffe.Function)
        else [f"{member.name}(...)"]
    )
    return {
        "name": member.name,
        "module": mod_name,
        "kind": "function",
        "signatures": signatures,
        "summary": _summary_plain(target),
        "doc": _doc_text(target),
        "guide": GUIDE_MAP.get(mod_name),
        "aliases": aliases,
        "methods": [],
        "attributes": [],
        "value": None,
    }


def _format_function_signatures(
    display_name: str, func: griffe.Function, *, drop_first: bool
) -> list[str]:
    variants = list(func.overloads) if func.overloads else [func]
    out: list[str] = []
    for variant in variants:
        params = list(variant.parameters)
        if drop_first and params and params[0].name in {"self", "cls"}:
            params = params[1:]
        parts: list[str] = []
        seen_pos_only = False
        seen_kw_only = False
        for param in params:
            if param.kind == griffe.ParameterKind.positional_only:
                seen_pos_only = True
            elif seen_pos_only:
                parts.append("/")
                seen_pos_only = False
            if param.kind == griffe.ParameterKind.keyword_only and not seen_kw_only:
                if not any(p.startswith("*") for p in parts):
                    parts.append("*")
                seen_kw_only = True
            prefix = (
                "*" if param.kind == griffe.ParameterKind.var_positional else
                "**" if param.kind == griffe.ParameterKind.var_keyword else ""
            )
            piece = f"{prefix}{param.name}"
            if param.annotation is not None:
                piece += f": {param.annotation}"
            if param.default is not None:
                piece += f" = {param.default}"
            parts.append(piece)
        if seen_pos_only:
            parts.append("/")
        ret = f" -> {variant.returns}" if (not drop_first and variant.returns is not None) else ""
        joined = ", ".join(parts)
        sig = f"{display_name}({joined}){ret}"
        if sig not in out:
            out.append(sig)
    return out


def _doc_text(member: griffe.Object | griffe.Alias) -> str:
    if not member.docstring:
        return ""
    return member.docstring.value.strip()


def _summary_plain(member: griffe.Object | griffe.Alias) -> str:
    doc = _doc_text(member)
    if not doc:
        return ""
    return doc.splitlines()[0].strip()


def _public_members(module: griffe.Module) -> list[griffe.Object | griffe.Alias]:
    names = importlib.import_module(module.path).__all__
    return [module.members[name] for name in sorted(names, key=str.casefold)]


def _class_pages(
    exports: dict[str, list[griffe.Object | griffe.Alias]],
) -> dict[str, griffe.Object | griffe.Alias]:
    """Give re-exports a single destination, favoring the defining public name."""
    pages: dict[str, griffe.Object | griffe.Alias] = {}
    for members in exports.values():
        for member in members:
            if not member.is_class:
                continue
            path = member.canonical_path
            if (
                path not in pages
                or member.path == path
                or member.name == path.rsplit(".", 1)[-1] != pages[path].name
            ):
                pages[path] = member
    return pages


def _module_page(
    name: str,
    description: str,
    members: list[griffe.Object | griffe.Alias],
    class_pages: dict[str, griffe.Object | griffe.Alias],
) -> str:
    module = importlib.import_module(f"symrs.{name}")
    lines = [
        f"# `symrs.{name}`",
        "",
        description if not module.__doc__ else f"::: symrs.{name}",
    ]
    if module.__doc__:
        lines.extend([
            "    options:",
            "      heading_level: 2",
            "      members: false",
            "      show_root_heading: false",
            "      show_root_toc_entry: false",
        ])
    lines.append("")

    classes = [member for member in members if member.is_class]
    if classes:
        lines.extend(["## Classes", "", "| Class | Description |", "| --- | --- |"])
        for member in classes:
            target = class_pages[member.canonical_path]
            destination = f"{target.parent.name}/{_class_filename(target.name)}"
            link = posixpath.relpath(destination, start=name)
            summary = _summary(target)
            if target.path != member.path:
                summary = f"Alias of `{_display_name(target)}`. {summary}"
            lines.append(f"| [`{member.name}`]({link}) | {summary} |")
        lines.append("")

    functions = [member for member in members if member.is_function]
    if functions:
        lines.extend(["## Functions", ""])
        for member in functions:
            lines.extend([
                f"::: {member.path}",
                "    options:",
                "      heading_level: 3",
                "      show_root_full_path: false",
            ])
            if member.overloads:
                lines.extend(["      docstring_options:", "        warn_unknown_params: false"])
            lines.append("")

    constants = [member for member in members if not (member.is_class or member.is_function)]
    if constants:
        lines.extend(["## Constants", "", "| Name | Value |", "| --- | --- |"])
        for member in constants:
            value = str(getattr(module, member.name)).replace("|", "&#124;")
            lines.append(f"| `{member.name}` | `{value}` |")
        lines.append("")
    return "\n".join(lines)


def _class_page(member: griffe.Object | griffe.Alias) -> str:
    title = _display_name(member)
    lines = [
        "---",
        f"title: {title}",
        "---",
        "",
        f"::: {member.path}",
        "    options:",
        "      heading_level: 1",
        f"      heading: {title}",
        "",
    ]
    return "\n".join(lines)


def _class_filename(name: str) -> str:
    """Avoid case-insensitive filename collisions with index.md / SUMMARY.md."""
    if name.lower() in {"index", "summary"}:
        return f"{name}_class.md"
    return f"{name}.md"


def _display_name(member: griffe.Object | griffe.Alias) -> str:
    if member.path.startswith("symrs.core."):
        return f"symrs.{member.name}"
    return member.path


def _summary(member: griffe.Object | griffe.Alias) -> str:
    if not member.docstring:
        return "—"
    first_line = member.docstring.value.strip().splitlines()[0]
    return first_line.replace("|", "&#124;")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for regenerating reference pages and the offline API index."""
    parser = argparse.ArgumentParser(description="Generate SymRS Zensical reference pages and API index.")
    parser.add_argument("--index-only", action="store_true", help="Only regenerate python/symrs/_api_index.json.")
    args = parser.parse_args(argv)
    page_count, symbol_count = generate_all(index_only=args.index_only)
    if args.index_only:
        print(f"Wrote {API_INDEX_PATH} ({symbol_count} symbols).")
    else:
        print(f"Wrote {page_count} reference pages to {REFERENCE_DIR} and {symbol_count} symbols to {API_INDEX_PATH}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
