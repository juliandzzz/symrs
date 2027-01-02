"""Exchange expressions and models with other tools and file formats.

CAS and markup
--------------
Convert Mathematica input or SymPy expressions in either direction, or export
presentation MathML. SymPy is required only when calling its conversion functions.

HEP solvers
-----------
Exchange FORM expressions, import Kira and FIRE reductions, and read or write
Les Houches events. Use `hep.IntegralFamily.to_kira_yaml` to configure Kira,
`hep.IbpReductionCache` to ingest parsed tables, `hep.Model.from_ufo_dir` to
load UFO models, and `hep.FeynmanGraph.from_dot` to read Graphviz graphs.

Quantum and SDP solvers
-----------------------
Export NPA relaxations and import numerical SDPA reports. Use `quantum.SdpProblem`
for sparse SDPA problems, `quantum.Circuit` for OpenQASM 3 and Stim,
`quantum.ZxDiagram` for PyZX JSON, and `quantum.StabilizerCode` for Stim
memory experiments.

SMT and optimization solvers
----------------------------
Exchange SMT-LIB 2 scripts and MPS linear programs, or use compiled sparse
callbacks with IPOPT. Use `verify.SmtSolver.solve_smtlib2` to solve scripts
and the `compile_numeric` methods on `sparse_ad.NlpProblem` and
`sparse_ad.SparseMatrix` to build evaluators.

Polyhedral, matrix and proof formats
------------------------------------
Exchange integer rows with Normaliz, Polymake or fplll. Validate sparse
optimization descriptors, numerical reports and proof-witness records
using the same parsers as Rust. Export a witness or a `verify.ProofCertificate`
to Lean 4 source without running Lean.

Engineering formats
-------------------
Load URDF models with `UrdfModel` and use `circuits.Netlist.from_spice`
and `circuits.Netlist.to_spice` for SPICE decks.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from . import _symrs as _native
from . import verify
from ._symrs import StreamDecoder, StreamEncoder, parse_mathematica, to_mathematica, to_mathml
from .circuits import SpiceNetlist
from .hep import (
    LhefEvent,
    LhefInit,
    LhefParticle,
    LhefProcess,
    UfoModel,
    dirac_chain_to_form,
    from_form_expr,
    parse_fire_tables,
    parse_kira_tables,
    read_lhef,
    tensor_to_form,
    to_form_expr,
    write_lhef,
)
from .mechanics import UrdfJointLimits, UrdfModel, UrdfSerialChain
from .qft import lattice as _qft_lattice
from .quantum import SdpaSolution, npa_to_sdpa_sparse, parse_sdpa_solution
from .sparse_ad import (
    IpoptProblemAdapter,
    MpsLinearProgram,
    NlpEvaluator,
    SparseMatrixEvaluator,
    export_mps,
    parse_mps,
)
from .verify import SmtLib2Script, export_smtlib2, parse_smtlib2

if TYPE_CHECKING:
    from sympy import Expr as SymPyExpr

    from ._symrs import Piecewise
    from .core import Expr, _Infinity

LimeRecord = _qft_lattice.LimeRecord
decode_lime = _qft_lattice.decode_lime
encode_lime = _qft_lattice.encode_lime
IldgFormat = _qft_lattice.IldgFormat
ScidacChecksum = _qft_lattice.ScidacChecksum
ChromaConfig = _qft_lattice.ChromaConfig
LatticeExchange = _qft_lattice.LatticeExchange
ExchangeOperator = _qft_lattice.ExchangeOperator
CorrelatorSeries = _qft_lattice.CorrelatorSeries

__all__ = [  # noqa: RUF022 -- The export order follows the format categories above.
    # CAS and markup
    "parse_mathematica",
    "to_mathematica",
    "to_mathml",
    "to_sympy",
    "from_sympy",
    # HEP solvers
    "parse_kira_tables",
    "parse_fire_tables",
    "to_form_expr",
    "from_form_expr",
    "tensor_to_form",
    "dirac_chain_to_form",
    "LhefInit",
    "LhefProcess",
    "LhefParticle",
    "LhefEvent",
    "read_lhef",
    "write_lhef",
    "UfoModel",
    # Lattice QCD formats
    "LimeRecord",
    "decode_lime",
    "encode_lime",
    "IldgFormat",
    "ScidacChecksum",
    "ChromaConfig",
    "LatticeExchange",
    "ExchangeOperator",
    "CorrelatorSeries",
    # Quantum and SDP solvers
    "npa_to_sdpa_sparse",
    "parse_sdpa_solution",
    "SdpaSolution",
    # SMT and optimization solvers
    "export_smtlib2",
    "parse_smtlib2",
    "SmtLib2Script",
    "MpsLinearProgram",
    "export_mps",
    "parse_mps",
    "NlpEvaluator",
    "SparseMatrixEvaluator",
    "IpoptProblemAdapter",
    # Integer matrices, sparse descriptors and proof witnesses
    "StreamDecoder",
    "StreamEncoder",
    "parse_fplll",
    "export_fplll",
    "parse_normaliz",
    "export_normaliz",
    "parse_polymake",
    "export_polymake",
    "parse_solver_problem",
    "export_solver_problem",
    "parse_solver_solution",
    "export_proof_witness",
    "parse_proof_witness",
    "export_proof_lean4",
    # Engineering formats
    "UrdfModel",
    "UrdfJointLimits",
    "UrdfSerialChain",
    "SpiceNetlist",
]


def to_sympy(expr: Expr | Piecewise | _Infinity) -> SymPyExpr:
    """Convert an exact expression, Piecewise, or signed infinity to SymPy (optional)."""
    from .sympy_bridge import to_sympy as convert

    return convert(expr)


def from_sympy(expr: SymPyExpr) -> Expr | Piecewise | _Infinity:
    """Convert supported SymPy expressions, piecewise expressions, or signed infinities."""
    from .sympy_bridge import from_sympy as convert

    return convert(expr)


def export_fplll(rows: Sequence[Sequence[int]]) -> str:
    """Write a nonempty rectangular integer matrix in fplll bracket notation.

    >>> parse_fplll(export_fplll([[2**128, -1], [1, 0]])) == [[2**128, -1], [1, 0]]
    True
    """
    return _native.export_fplll(rows)


def parse_fplll(text: str) -> list[list[int]]:
    """Read bracketed rows of signed decimal integers, without evaluating text."""
    return _native.parse_fplll(text)


def export_normaliz(kind: str, rows: Sequence[Sequence[int]]) -> str:
    """Write one Normaliz .in block; offsets and denominators move to the end.

    Use ``vertices`` or ``inhom_inequalities`` with a leading denominator
    or constant, or ``cone`` or ``inequalities`` with ordinary coordinates.

    >>> parse_normaliz(export_normaliz("vertices", [[2, 1, 3], [1, 0, 0]]))
    ('vertices', [[2, 1, 3], [1, 0, 0]])
    """
    return _native.export_normaliz(kind, rows)


def parse_normaliz(text: str) -> tuple[str, list[list[int]]]:
    """Read one dense Normaliz block, returning kind and homogeneous-first rows."""
    return _native.parse_normaliz(text)


def export_polymake(kind: str, rows: Sequence[Sequence[int]]) -> str:
    """Write Polymake JSON using the same kind and coordinate order as export_normaliz.

    >>> parse_polymake(export_polymake("cone", [[1, -2], [0, 1]]))
    ('cone', [[1, -2], [0, 1]])
    """
    return _native.export_polymake(kind, rows)


def parse_polymake(text: str) -> tuple[str, list[list[int]]]:
    """Read a rational polytope or cone with one dense integer input property."""
    return _native.parse_polymake(text)


def export_solver_problem(problem: Mapping[str, object]) -> str:
    """Write a checked ``highs``, ``clarabel`` or ``ipopt`` JSON descriptor.

    Matrices use zero-based CSC, bounds use None for unbounded endpoints.
    This exchanges data, not a native solver input file or a convexity proof.

    >>> a = dict(m=1, n=1, colptr=[0, 1], rowval=[0], nzval=[1.0])
    >>> lp = dict(solver="highs", col_cost=[1.0], col_bounds=[[0, None]],
    ...           row_bounds=[[2, None]], A=a, Q=None)
    >>> parse_solver_problem(export_solver_problem(lp)) == lp
    True
    >>> report = dict(solver="highs", status="Optimal", col_value=[2.0], row_value=[2.0],
    ...               col_dual=[0.0], row_dual=[1.0], objective_function_value=2.0)
    >>> parse_solver_solution(lp, json.dumps(report)) == report
    True
    >>> qp = dict(solver="clarabel", P=a, q=[1.0], A=a, b=[2.0], cones=[{"ZeroConeT": 1}])
    >>> parse_solver_problem(export_solver_problem(qp)) == qp
    True
    >>> nlp = dict(solver="ipopt", variables=["x"], objective="x^2", constraints=["1-x"],
    ...            x_bounds=[[None, None]], g_bounds=[[None, 0]], x0=[2.0],
    ...            jacobian=[[0, 0]], hessian=[[0, 0]])
    >>> parse_solver_problem(export_solver_problem(nlp)) == nlp
    True
    """
    return _native._solver_problem(_encode(problem))


def parse_solver_problem(text: str) -> dict[str, object]:
    """Read a strict solver descriptor, rejecting unknown or duplicate keys."""
    return json.loads(_native._solver_problem(text))


def parse_solver_solution(problem: Mapping[str, object], text: str) -> dict[str, object]:
    """Read a matching finite numerical report; no status or objective is certified."""
    return json.loads(_native._solver_solution(_encode(problem), text))


def export_proof_witness(proof: Mapping[str, object]) -> str:
    """Encode a proof witness with the Rust witness codec."""
    return _native._proof_witness(_encode(proof))


def parse_proof_witness(text: str) -> dict[str, object]:
    """Read a proof witness through the Rust decoder before converting to Python."""
    return json.loads(_native._proof_witness(text))


def export_proof_lean4(proof: verify.ProofCertificate | Mapping[str, object]) -> str:
    """Return Lean 4 source for a certificate or a decoded proof witness.

    Native certificates use ``verify.export_lean4``. For ``ProofWitness`` JSON,
    pass the mapping returned by ``parse_proof_witness``. Neither path runs Lean.
    """
    if isinstance(proof, verify.ProofCertificate):
        return verify.export_lean4(proof)
    return _native._proof_lean4(_encode(proof))


def _encode(record: Mapping[str, object]) -> str:
    return json.dumps(dict(record), allow_nan=False, separators=(",", ":"))
