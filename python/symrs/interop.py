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

Engineering formats
-------------------
Load URDF models with `UrdfModel` and use `circuits.Netlist.from_spice`
and `circuits.Netlist.to_spice` for SPICE decks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .circuits import SpiceNetlist
from .core import parse_mathematica, to_mathematica, to_mathml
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
