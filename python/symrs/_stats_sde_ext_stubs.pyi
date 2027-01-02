"""Native exact statistics and stochastic calculus extension contracts."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import NoReturn

from ._domain_stubs import PolynomialIdeal, _Scalar
from ._symrs import ExprLike, SymbolLike

_IndependenceStatement = tuple[Sequence[int], Sequence[int], Sequence[int]]

class IdentifiabilityResult:
    """Generic complex fiber data from :func:`latent_identifiability`."""

    def __new__(cls, _unconstructible: NoReturn, /) -> IdentifiabilityResult: ...
    @property
    def jacobian_rank(self) -> int:
        """Rank of the Jacobian over the parameter function field."""
        ...
    @property
    def fiber_dimension(self) -> int:
        """Dimension of the generic fiber; zero if finite."""
        ...
    @property
    def degree(self) -> int | None:
        """Number of points in a finite generic fiber, or None for a family."""
        ...
    def _repr_latex_(self) -> str:
        """Render the generic fiber data as LaTeX math."""
        ...
    def _repr_html_(self) -> str:
        """Render a notebook summary of the generic fiber data."""
        ...

def toric_ideal(
    design: Sequence[Sequence[int]], variables: Sequence[SymbolLike]
) -> PolynomialIdeal:
    """Return the kernel of the Laurent monomial map with exponents in design columns.

    Every row has one signed integer per variable in the supplied order.
    All declared variables are retained, even for the zero ideal.
    """
    ...

def markov_basis(
    design: Sequence[Sequence[int]], variables: Sequence[SymbolLike]
) -> list[list[int]]:
    """Return integer moves connecting every nonnegative fiber of a design matrix.

    Move coordinates follow the supplied variable order. Either sign may be
    used, and the basis need not be minimal.
    """
    ...

def conditional_independence_ideal(
    shape: Sequence[int],
    cells: Sequence[SymbolLike],
    statements: Sequence[_IndependenceStatement],
) -> PolynomialIdeal:
    """Return the homogeneous ideal of categorical independence statements.

    Supply cells in row-major order and each statement as a triple of
    zero-based axis sequences ``(left, right, given)``. Axes omitted from a
    statement are summed out before its minors are formed.
    """
    ...

def latent_identifiability(
    parameters: Sequence[SymbolLike], observables: Sequence[tuple[SymbolLike, ExprLike | str]]
) -> IdentifiabilityResult:
    """Analyze the generic complex fiber of a rational parameter-to-observable map.

    Each observable is a name and a rational expression in the declared
    parameters. Degree one is generic global identifiability.
    """
    ...

def maximum_likelihood_degree(model: PolynomialIdeal) -> int:
    """Count generic complex multinomial likelihood critical points on a model ideal.

    The count uses the smooth normalized model, omitting structural zeros
    and requiring the remaining probability coordinates to be nonzero.
    """
    ...

class PathSignature:
    """Exact sparse tensor signature of a piecewise-linear path."""

    def __init__(self, points: Sequence[Sequence[_Scalar]], order: int) -> None: ...
    @property
    def dimension(self) -> int: ...
    @property
    def order(self) -> int: ...
    def terms(self) -> dict[tuple[int, ...], Fraction]: ...
    def verify_chen(self, first: PathSignature, second: PathSignature) -> bool: ...
    def verify_shuffle(self, u: Sequence[int], v: Sequence[int]) -> bool: ...
    def levy_area(self, i: int, j: int) -> Fraction: ...
    def log_signature(self) -> dict[tuple[int, ...], Fraction]: ...
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...

class RegularityTree:
    """Canonical nonplanar symbol made from noise, products, and heat integration."""

    @staticmethod
    def noise() -> RegularityTree: ...
    def integrate(self, derivative_order: int = 0) -> RegularityTree: ...
    @staticmethod
    def product(factors: Sequence[RegularityTree]) -> RegularityTree: ...
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class RegularityStructure:
    """Zero-Taylor grading and BPHZ subtraction for parabolic white noise."""

    def __init__(self, space_dimension: int, kappa: _Scalar) -> None: ...
    def homogeneity(self, tree: RegularityTree) -> Fraction: ...
    def bphz_counterterm(
        self, tree: RegularityTree, expectations: Sequence[tuple[RegularityTree, _Scalar]]
    ) -> Fraction: ...
    def renormalize(
        self, tree: RegularityTree, expectations: Sequence[tuple[RegularityTree, _Scalar]]
    ) -> list[tuple[RegularityTree, Fraction]]: ...
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...
