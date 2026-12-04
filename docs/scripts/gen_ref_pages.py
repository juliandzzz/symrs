"""Generate module overviews and individual class pages for the Python API."""

from __future__ import annotations

import importlib
import posixpath
from pathlib import Path

import griffe
import mkdocs_gen_files
from mkdocs.config.defaults import MkDocsConfig
from mkdocs.structure.files import File, Files, InclusionLevel

PYTHON_PATH = Path("python").resolve()
EXTENSION = Path(__file__).with_name("griffe_pyo3_docs.py")

SECTIONS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Core", [
        ("core", "Core Expressions, Symbols & Assumptions"),
        ("abc", "Predefined Latin & Greek Symbols"),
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


def on_files(files: Files, *, config: MkDocsConfig) -> None:
    """Publish the reference and keep the original Docs Index linkable."""
    # MkDocs normally treats README.md as the directory index. Keep its
    # source URI for incoming links, but give it a URL separate from Home.
    docs_index = "docs-index/index.html" if config.use_directory_urls else "docs-index.html"
    files.append(File(
        "README.md", config.docs_dir, config.site_dir, config.use_directory_urls,
        dest_uri=docs_index, inclusion=InclusionLevel.INCLUDED,
    ))
    for path, content in _reference_pages().items():
        file = File.generated(config, f"reference/{path}", content=content)
        if path == "SUMMARY.md":
            file.inclusion = InclusionLevel.EXCLUDED  # Navigation input, not a document.
        files.append(file)


def _reference_pages() -> dict[str, str]:
    loader = griffe.GriffeLoader(
        search_paths=[PYTHON_PATH],
        extensions=griffe.load_extensions(f"{EXTENSION}:PyO3DocstringExtension"),
        docstring_parser="numpy",
        allow_inspection=False,
    )
    package = loader.load("symrs")
    pages: dict[str, str] = {}
    nav = mkdocs_gen_files.Nav()
    nav["Overview"] = "index.md"
    overview = [
        "# Python API Reference",
        "",
        "Find functions, constants, and class methods by module. "
        "New to SymRS? Start with the [tutorial](../tutorial/index.md).",
        "",
    ]
    modules = [package.modules[name] for _, section in SECTIONS for name, _ in section]
    exports = {module.name: _public_members(module) for module in modules}
    class_pages = _class_pages(exports)

    for section, entries in SECTIONS:
        overview.extend([f"## {section}", "", "| Module | What you will find |", "| --- | --- |"])
        for name, description in entries:
            nav[section, f"symrs.{name}", "Overview"] = f"{name}/index.md"
            overview.append(f"| [`symrs.{name}`]({name}/index.md) | {description} |")
            pages[f"{name}/index.md"] = _module_page(name, description, exports[name], class_pages)
            for member in exports[name]:
                if member.is_class and class_pages[member.canonical_path] is member:
                    nav[section, f"symrs.{name}", member.name] = f"{name}/{member.name}.md"
                    pages[f"{name}/{member.name}.md"] = _class_page(member)
        overview.append("")

    pages["index.md"] = "\n".join(overview)
    pages["SUMMARY.md"] = "".join(nav.build_literate_nav())
    return pages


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
            destination = f"{target.parent.name}/{target.name}.md"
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
                # Parameter docs cover all overloads, not just the implementation.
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
    # Use the generated class heading as the H1 so signatures and API
    # cross-reference anchors are preserved without repeating the title.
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


def _display_name(member: griffe.Object | griffe.Alias) -> str:
    if member.path.startswith("symrs.core."):
        return f"symrs.{member.name}"
    return member.path


def _summary(member: griffe.Object | griffe.Alias) -> str:
    if not member.docstring:
        return "—"
    first_line = member.docstring.value.strip().splitlines()[0]
    return first_line.replace("|", "&#124;")