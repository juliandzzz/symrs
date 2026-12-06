"""Exact symbolic computation in Python using the Rust SymRS kernel.

Create expressions with `symbols`, `S`, `E`, or `symrs.abc`, then operate
on them with algebra, calculus, and solver functions. Specialized mathematical
and application domains live in focused submodules such as `symrs.tensor`,
`symrs.diffgeom`, `symrs.pde`, `symrs.stats`, `symrs.control`, and `symrs.hep`.
Format and solver bridges are collected in `symrs.interop`.

Examples
--------
>>> from symrs import diff, symbols
>>> x = symbols("x")
>>> str(diff(x**3, x))
'3*x^2'
"""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING, Any

from . import abc, algebra, calculus, core, formula, numerics, simplification, solvers
from ._display import init_printing, latex, pprint, pretty
from ._symrs import (
    BoolExpr,
    __version__,
    all_models,
    entails,
    is_equivalent,
    is_tautology,
    pos_form,
    satisfiable,
    simplify_logic,
    sop_form,
)
from .algebra import *
from .calculus import *
from .core import *
from .formula import implies as implies
from .numerics import *
from .simplification import *
from .solvers import *

if TYPE_CHECKING:
    from . import amo_optics as amo_optics
    from . import ant as ant
    from . import api as api
    from . import bio as bio
    from . import circuits as circuits
    from . import clifford as clifford
    from . import commutative as commutative
    from . import condmat as condmat
    from . import continuum as continuum
    from . import control as control
    from . import crnt as crnt
    from . import crypto as crypto
    from . import diffgeom as diffgeom
    from . import distributed as distributed
    from . import dsp as dsp
    from . import gravity as gravity
    from . import hep as hep
    from . import holonomic as holonomic
    from . import interop as interop
    from . import lie as lie
    from . import logic as logic
    from . import mechanics as mechanics
    from . import ml as ml
    from . import ntheory as ntheory
    from . import ode as ode
    from . import pde as pde
    from . import plotting as plotting
    from . import qft as qft
    from . import quantum as quantum
    from . import real_geometry as real_geometry
    from . import sde as sde
    from . import sparse_ad as sparse_ad
    from . import special as special
    from . import statmech as statmech
    from . import stats as stats
    from . import string as string
    from . import sympy_bridge as sympy_bridge
    from . import tcs as tcs
    from . import tensor as tensor
    from . import topology as topology
    from . import verify as verify
    from .ml import BlockMatrix as BlockMatrix
    from .ml import D as D
    from .ml import MatrixExpr as MatrixExpr
    from .ml import MatrixRelation as MatrixRelation
    from .ml import MatrixSymbol as MatrixSymbol
    from .ml import dims as dims
    from .ml import find_matrix_witness as find_matrix_witness
    from .ntheory import *
    from .ode import *
    from .pde import PdeSolution as PdeSolution
    from .pde import pdsolve as pdsolve
    from .pde import solve_transport_pde as solve_transport_pde
    from .plotting import lambdify as lambdify
    from .plotting import plot as plot
    from .plotting import plot_contour as plot_contour
    from .plotting import plot_parametric as plot_parametric
    from .special import *
    from .sympy_bridge import from_sympy as from_sympy
    from .sympy_bridge import to_sympy as to_sympy

_LAZY_SUBMODULES = (
    "amo_optics",
    "ant",
    "api",
    "bio",
    "circuits",
    "clifford",
    "commutative",
    "condmat",
    "continuum",
    "control",
    "crnt",
    "crypto",
    "diffgeom",
    "distributed",
    "dsp",
    "gravity",
    "hep",
    "holonomic",
    "interop",
    "lie",
    "logic",
    "mechanics",
    "ml",
    "ntheory",
    "ode",
    "pde",
    "plotting",
    "qft",
    "quantum",
    "real_geometry",
    "sde",
    "sparse_ad",
    "special",
    "statmech",
    "stats",
    "string",
    "sympy_bridge",
    "tcs",
    "tensor",
    "topology",
    "verify",
)

# Keep the flat API without loading the domain facades at startup.
_LAZY_EXPORTS = {
    name: module
    for module, names in {
        "ml": ("BlockMatrix", "D", "MatrixExpr", "MatrixRelation", "MatrixSymbol", "dims", "find_matrix_witness"),
        "ntheory": (
            "continued_fraction",
            "crt",
            "diophantine_linear",
            "diophantine_pell",
            "discrete_log",
            "discriminant",
            "divisors",
            "factor_int",
            "factor_int_batch",
            "integer_partitions",
            "is_prime",
            "mobius",
            "mod_inverse",
            "next_prime",
            "partition_number",
            "prev_prime",
            "prime_pi",
            "primitive_root",
            "resultant",
            "sieve_primes",
            "sqrt_mod",
            "totient",
        ),
        "ode": (
            "CanonicalCoordinates",
            "KovacicResult",
            "KovacicSolution",
            "LieFirstIntegral",
            "LieQuadrature",
            "LieReduction",
            "LinearOdeSystemSolution",
            "NthOrderOdeSolution",
            "OdePowerSeriesSolution",
            "OdeSolution",
            "PointSymmetry",
            "SecondOrderOdeSolution",
            "dsolve",
            "first_integral_from_symmetry",
            "first_order_point_symmetries",
            "reduce_second_order_lie",
            "second_order_point_symmetries",
            "solve_first_order_lie",
            "solve_first_order_ode",
            "solve_kovacic",
            "solve_linear_ode_system",
            "solve_nth_order_ode",
            "solve_ode_power_series",
            "solve_second_order_ode",
            "solve_second_order_ode_ivp",
        ),
        "pde": (
            "PdeSolution",
            "pdsolve",
            "solve_transport_pde",
        ),
        "plotting": (
            "lambdify",
            "plot",
            "plot_parametric",
            "plot_contour",
        ),
        "special": (
            "acos",
            "acot",
            "acoth",
            "acsc",
            "acsch",
            "appell_f1",
            "asec",
            "asech",
            "asin",
            "associated_laguerre",
            "atan",
            "besseli",
            "besselj",
            "besselk",
            "bessely",
            "chebyshev_t",
            "chebyshev_u",
            "cos",
            "cos_integral",
            "cosh",
            "cosh_integral",
            "digamma",
            "elliptic_e",
            "elliptic_f",
            "elliptic_k",
            "elliptic_pi",
            "erf",
            "erfc",
            "eval_special",
            "eval_special_batch",
            "exp",
            "exp_integral_e",
            "exp_integral_ei",
            "fresnel_c",
            "fresnel_s",
            "gamma",
            "hermite_h",
            "hermite_he",
            "hurwitz_zeta",
            "hyper",
            "laguerre_l",
            "lambertw",
            "legendre_p",
            "ln",
            "log",
            "log_gamma",
            "log_integral",
            "polygamma",
            "polylog",
            "product_log",
            "sin",
            "sin_integral",
            "sinh",
            "sinh_integral",
            "sqrt",
            "tan",
            "tanh",
            "upper_gamma",
            "zeta",
        ),
        "sympy_bridge": (
            "from_sympy",
            "to_sympy",
        ),
    }.items()
    for name in names
}

__all__ = [
    *algebra.__all__,
    *calculus.__all__,
    *core.__all__,
    *numerics.__all__,
    *simplification.__all__,
    *solvers.__all__,
    "BoolExpr",
    "all_models",
    "entails",
    "is_equivalent",
    "is_tautology",
    "pos_form",
    "satisfiable",
    "simplify_logic",
    "sop_form",
    "__version__",
    "implies",
    "init_printing",
    "latex",
    "pprint",
    "pretty",
    "abc",
    "formula",
    "simplification",
    *_LAZY_SUBMODULES,
    *_LAZY_EXPORTS,
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        module_name = name
    elif name in _LAZY_EXPORTS:
        module_name = _LAZY_EXPORTS[name]
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    try:
        module = _import_module(f".{module_name}", __name__)
    except ModuleNotFoundError as exc:
        if module_name != "sympy_bridge" or exc.name != "sympy":
            raise
        # The optional bridge must not make star imports require SymPy.
        value = None
    else:
        value = module if name == module_name else getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()).union(_LAZY_SUBMODULES, _LAZY_EXPORTS))
