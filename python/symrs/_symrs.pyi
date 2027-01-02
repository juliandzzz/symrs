"""Type stubs for the compiled Rust extension module `symrs._symrs`."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from decimal import Decimal
from fractions import Fraction
from os import PathLike
from typing import (
    Any,
    Literal,
    NoReturn,
    Protocol,
    SupportsComplex,
    SupportsFloat,
    SupportsIndex,
    TypedDict,
    TypeVar,
    overload,
)

import numpy as np
from numpy.typing import NDArray

from ._amo_optics_stubs import _AmoOpticsModule
from ._ant_stubs import _AntModule
from ._bio_stubs import _BioModule
from ._condmat_stubs import _CondmatModule
from ._continuum_stubs import _ContinuumModule
from ._domain_stubs import (
    RealAlgebraic,
    RealFormula,
    SmtLimits,
    _CliffordModule,
    _CommutativeModule,
    _CryptoModule,
    _DiffgeomModule,
    _HolonomicModule,
    _LieModule,
    _MechanicsModule,
    _PdeDiscretizeModule,
    _QuantumModule,
    _RealGeometryModule,
    _SmtFormulaInput,
    _SystemsModule,
    _TensorModule,
)
from ._gravity_stubs import _GravityModule
from ._logic_stubs import _LogicModule, _LogicQe
from ._math_ext_stubs import (
    Associahedron as Associahedron,
)
from ._math_ext_stubs import (
    BarycentricInterpolator as BarycentricInterpolator,
)
from ._math_ext_stubs import (
    BirkhoffDecomposition as BirkhoffDecomposition,
)
from ._math_ext_stubs import (
    BraidedFusionCategory as BraidedFusionCategory,
)
from ._math_ext_stubs import (
    BSeries as BSeries,
)
from ._math_ext_stubs import (
    BSpline as BSpline,
)
from ._math_ext_stubs import (
    CartanReport as CartanReport,
)
from ._math_ext_stubs import (
    CenterManifoldJet as CenterManifoldJet,
)
from ._math_ext_stubs import (
    CertifiedRoot as CertifiedRoot,
)
from ._math_ext_stubs import (
    CharacteristicSet as CharacteristicSet,
)
from ._math_ext_stubs import (
    CharacterTable as CharacterTable,
)
from ._math_ext_stubs import (
    ChebyshevIvpCertificate as ChebyshevIvpCertificate,
)
from ._math_ext_stubs import (
    ChebyshevSeries as ChebyshevSeries,
)
from ._math_ext_stubs import (
    ClassicalSymbol as ClassicalSymbol,
)
from ._math_ext_stubs import (
    ClusterLaurentPolynomial as ClusterLaurentPolynomial,
)
from ._math_ext_stubs import (
    ClusterSeed as ClusterSeed,
)
from ._math_ext_stubs import (
    ComplexBall as ComplexBall,
)
from ._math_ext_stubs import (
    Contour as Contour,
)
from ._math_ext_stubs import (
    CoxeterElement as CoxeterElement,
)
from ._math_ext_stubs import (
    CoxeterGroup as CoxeterGroup,
)
from ._math_ext_stubs import (
    CycleIndex as CycleIndex,
)
from ._math_ext_stubs import (
    DecoratedTree as DecoratedTree,
)
from ._math_ext_stubs import (
    DifferentialComponent as DifferentialComponent,
)
from ._math_ext_stubs import (
    DifferentialRing as DifferentialRing,
)
from ._math_ext_stubs import (
    Egf as Egf,
)
from ._math_ext_stubs import (
    EhrhartQuasiPolynomial as EhrhartQuasiPolynomial,
)
from ._math_ext_stubs import (
    EnvelopingAlgebra as EnvelopingAlgebra,
)
from ._math_ext_stubs import (
    ExactFloquet as ExactFloquet,
)
from ._math_ext_stubs import (
    ExchangeGraph as ExchangeGraph,
)
from ._math_ext_stubs import (
    ExchangeMatrix as ExchangeMatrix,
)
from ._math_ext_stubs import (
    ExteriorDifferentialSystem as ExteriorDifferentialSystem,
)
from ._math_ext_stubs import (
    FaceLattice as FaceLattice,
)
from ._math_ext_stubs import (
    FenchelConjugate as FenchelConjugate,
)
from ._math_ext_stubs import (
    FiniteGroup as FiniteGroup,
)
from ._math_ext_stubs import (
    FiniteRelation as FiniteRelation,
)
from ._math_ext_stubs import (
    FiniteRootCertificate as FiniteRootCertificate,
)
from ._math_ext_stubs import (
    FormalContext as FormalContext,
)
from ._math_ext_stubs import (
    FourierSeries as FourierSeries,
)
from ._math_ext_stubs import (
    FredholmKernel as FredholmKernel,
)
from ._math_ext_stubs import (
    FredholmSolution as FredholmSolution,
)
from ._math_ext_stubs import (
    FundamentalSolution as FundamentalSolution,
)
from ._math_ext_stubs import (
    FusionRing as FusionRing,
)
from ._math_ext_stubs import (
    GaloisConnection as GaloisConnection,
)
from ._math_ext_stubs import (
    GevreyTransseries as GevreyTransseries,
)
from ._math_ext_stubs import (
    Grassmann as Grassmann,
)
from ._math_ext_stubs import (
    GreenKernel as GreenKernel,
)
from ._math_ext_stubs import (
    HeckeAlgebra as HeckeAlgebra,
)
from ._math_ext_stubs import (
    HeckeElement as HeckeElement,
)
from ._math_ext_stubs import (
    HeytingAlgebra as HeytingAlgebra,
)
from ._math_ext_stubs import (
    HopfAlgebra as HopfAlgebra,
)
from ._math_ext_stubs import (
    HopfRootedTree as HopfRootedTree,
)
from ._math_ext_stubs import (
    IntegralExpansion as IntegralExpansion,
)
from ._math_ext_stubs import (
    Lattice as Lattice,
)
from ._math_ext_stubs import (
    LieSuperalgebra as LieSuperalgebra,
)
from ._math_ext_stubs import (
    MacdonaldPolynomial as MacdonaldPolynomial,
)
from ._math_ext_stubs import (
    MilpResult as MilpResult,
)
from ._math_ext_stubs import (
    MinCostFlowResult as MinCostFlowResult,
)
from ._math_ext_stubs import (
    Mobius as Mobius,
)
from ._math_ext_stubs import (
    ModularData as ModularData,
)
from ._math_ext_stubs import (
    MoserReduction as MoserReduction,
)
from ._math_ext_stubs import (
    NonElementaryCertificate as NonElementaryCertificate,
)
from ._math_ext_stubs import (
    NSym as NSym,
)
from ._math_ext_stubs import (
    Ogf as Ogf,
)
from ._math_ext_stubs import (
    PadeApproximant as PadeApproximant,
)
from ._math_ext_stubs import (
    Permutation as Permutation,
)
from ._math_ext_stubs import (
    PhaseSpace as PhaseSpace,
)
from ._math_ext_stubs import (
    PlaneCurve as PlaneCurve,
)
from ._math_ext_stubs import (
    PlaneSingularity as PlaneSingularity,
)
from ._math_ext_stubs import (
    PolarSpace as PolarSpace,
)
from ._math_ext_stubs import (
    Polyhedron as Polyhedron,
)
from ._math_ext_stubs import (
    PolynomialForm as PolynomialForm,
)
from ._math_ext_stubs import (
    PontryaginConditions as PontryaginConditions,
)
from ._math_ext_stubs import (
    Poset as Poset,
)
from ._math_ext_stubs import (
    ProjectiveIntersection as ProjectiveIntersection,
)
from ._math_ext_stubs import (
    PuiseuxBranch as PuiseuxBranch,
)
from ._math_ext_stubs import (
    QSym as QSym,
)
from ._math_ext_stubs import (
    RadiiPolynomialCertificate as RadiiPolynomialCertificate,
)
from ._math_ext_stubs import (
    RealBall as RealBall,
)
from ._math_ext_stubs import (
    RemezApproximation as RemezApproximation,
)
from ._math_ext_stubs import (
    RischResult as RischResult,
)
from ._math_ext_stubs import (
    RosenfeldGroebner as RosenfeldGroebner,
)
from ._math_ext_stubs import (
    RungeKuttaTableau as RungeKuttaTableau,
)
from ._math_ext_stubs import (
    SingularityTransfer as SingularityTransfer,
)
from ._math_ext_stubs import (
    SpeciesCycleIndex as SpeciesCycleIndex,
)
from ._math_ext_stubs import (
    Subdifferential as Subdifferential,
)
from ._math_ext_stubs import (
    SuperMatrix as SuperMatrix,
)
from ._math_ext_stubs import (
    SymmetricFunction as SymmetricFunction,
)
from ._math_ext_stubs import (
    ThomasDecomposition as ThomasDecomposition,
)
from ._math_ext_stubs import (
    TropicalMatrix as TropicalMatrix,
)
from ._math_ext_stubs import (
    TropicalPolynomial as TropicalPolynomial,
)
from ._math_ext_stubs import (
    UqSl2 as UqSl2,
)
from ._math_ext_stubs import (
    VariationalJet as VariationalJet,
)
from ._math_ext_stubs import (
    VariationalProblem as VariationalProblem,
)
from ._math_ext_stubs import (
    VolterraConvolution as VolterraConvolution,
)
from ._math_ext_stubs import (
    WkbExpansion as WkbExpansion,
)
from ._math_ext_stubs import (
    analyze_dcp as analyze_dcp,
)
from ._math_ext_stubs import (
    birkhoff_decompose as birkhoff_decompose,
)
from ._math_ext_stubs import (
    borel_pade as borel_pade,
)
from ._math_ext_stubs import (
    borel_ray_poles as borel_ray_poles,
)
from ._math_ext_stubs import (
    borel_transform as borel_transform,
)
from ._math_ext_stubs import (
    bspline_basis as bspline_basis,
)
from ._math_ext_stubs import (
    center_manifold as center_manifold,
)
from ._math_ext_stubs import (
    certify_finite_fixed_point as certify_finite_fixed_point,
)
from ._math_ext_stubs import (
    certify_polynomial_ivp as certify_polynomial_ivp,
)
from ._math_ext_stubs import (
    certify_radii_polynomial as certify_radii_polynomial,
)
from ._math_ext_stubs import (
    characteristic_set as characteristic_set,
)
from ._math_ext_stubs import (
    chebyshev_interpolant as chebyshev_interpolant,
)
from ._math_ext_stubs import (
    classify_linearization as classify_linearization,
)
from ._math_ext_stubs import (
    decompose as decompose,
)
from ._math_ext_stubs import (
    distributional_derivative as distributional_derivative,
)
from ._math_ext_stubs import (
    dominant_balances as dominant_balances,
)
from ._math_ext_stubs import (
    evaluate_ball as evaluate_ball,
)
from ._math_ext_stubs import (
    evaluate_complex_ball as evaluate_complex_ball,
)
from ._math_ext_stubs import (
    fenchel_conjugate as fenchel_conjugate,
)
from ._math_ext_stubs import (
    floquet_piecewise_constant as floquet_piecewise_constant,
)
from ._math_ext_stubs import (
    hall_littlewood_p as hall_littlewood_p,
)
from ._math_ext_stubs import (
    heat_fundamental_solution as heat_fundamental_solution,
)
from ._math_ext_stubs import (
    hermite_normal_form as hermite_normal_form,
)
from ._math_ext_stubs import (
    hilbert_transform as hilbert_transform,
)
from ._math_ext_stubs import (
    interval_newton_step as interval_newton_step,
)
from ._math_ext_stubs import (
    is_convex_polynomial as is_convex_polynomial,
)
from ._math_ext_stubs import (
    is_totally_unimodular as is_totally_unimodular,
)
from ._math_ext_stubs import (
    jordan_normal_form as jordan_normal_form,
)
from ._math_ext_stubs import (
    joukowski as joukowski,
)
from ._math_ext_stubs import (
    kantorovich_transport as kantorovich_transport,
)
from ._math_ext_stubs import (
    laplace_fundamental_solution as laplace_fundamental_solution,
)
from ._math_ext_stubs import (
    laplace_interior as laplace_interior,
)
from ._math_ext_stubs import (
    linearize_equilibrium as linearize_equilibrium,
)
from ._math_ext_stubs import (
    littlewood_richardson as littlewood_richardson,
)
from ._math_ext_stubs import (
    macdonald_p as macdonald_p,
)
from ._math_ext_stubs import (
    min_cost_flow as min_cost_flow,
)
from ._math_ext_stubs import (
    moser_reduce as moser_reduce,
)
from ._math_ext_stubs import (
    pade_approximant as pade_approximant,
)
from ._math_ext_stubs import (
    piecewise_jump_derivative as piecewise_jump_derivative,
)
from ._math_ext_stubs import (
    polyhedral_homotopy as polyhedral_homotopy,
)
from ._math_ext_stubs import (
    pontryagin_conditions as pontryagin_conditions,
)
from ._math_ext_stubs import (
    principal_value_reciprocal as principal_value_reciprocal,
)
from ._math_ext_stubs import (
    projective_curve_intersection as projective_curve_intersection,
)
from ._math_ext_stubs import (
    projective_plane_genus as projective_plane_genus,
)
from ._math_ext_stubs import (
    q_clebsch_gordan as q_clebsch_gordan,
)
from ._math_ext_stubs import (
    q_number as q_number,
)
from ._math_ext_stubs import (
    q_serre_relations as q_serre_relations,
)
from ._math_ext_stubs import (
    quantum_r_matrix as quantum_r_matrix,
)
from ._math_ext_stubs import (
    rational_canonical_form as rational_canonical_form,
)
from ._math_ext_stubs import (
    remez_minimax as remez_minimax,
)
from ._math_ext_stubs import (
    rifsimp as rifsimp,
)
from ._math_ext_stubs import (
    risch as risch,
)
from ._math_ext_stubs import (
    rosenfeld_groebner as rosenfeld_groebner,
)
from ._math_ext_stubs import (
    schwarz_christoffel_integrand as schwarz_christoffel_integrand,
)
from ._math_ext_stubs import (
    shuffle_product as shuffle_product,
)
from ._math_ext_stubs import (
    singularity_transfer as singularity_transfer,
)
from ._math_ext_stubs import (
    skew_schur as skew_schur,
)
from ._math_ext_stubs import (
    slow_manifold_expansion as slow_manifold_expansion,
)
from ._math_ext_stubs import (
    smith_normal_form as smith_normal_form,
)
from ._math_ext_stubs import (
    sokhotski_plemelj as sokhotski_plemelj,
)
from ._math_ext_stubs import (
    solve_milp as solve_milp,
)
from ._math_ext_stubs import (
    stationary_phase as stationary_phase,
)
from ._math_ext_stubs import (
    stirling_coefficients as stirling_coefficients,
)
from ._math_ext_stubs import (
    sturm_liouville_green as sturm_liouville_green,
)
from ._math_ext_stubs import (
    subdifferential as subdifferential,
)
from ._math_ext_stubs import (
    super_reduce as super_reduce,
)
from ._math_ext_stubs import (
    verify_quantum_yang_baxter as verify_quantum_yang_baxter,
)
from ._math_ext_stubs import (
    volterra_neumann_resolvent as volterra_neumann_resolvent,
)
from ._math_ext_stubs import (
    wkb_expansion as wkb_expansion,
)
from ._ml_stubs import _MlModule
from ._native import NativeEvaluator
from ._qft_stubs import _QftModule
from ._statmech_stubs import _StatmechModule
from ._string_stubs import _StringModule
from ._tcs_stubs import _TcsModule
from ._tensor_ir_stubs import _TensorIrModule
from ._topology_stubs import _TopologyModule
from ._units_stubs import _UnitsModule
from ._verify_ext_stubs import _VerifyExtModule
from .core import _Infinity
from .formula import Eq, Relational

class _IntegrationStep(TypedDict):
    """One successful integration rule application and its input and output expressions."""

    rule: str
    rank: int
    input: Expr
    output: Expr

class _SetTag(TypedDict):
    """The kind tag that identifies the structure of a symbolic set."""

    kind: Literal[
        "empty", "finite", "interval", "image", "domain", "union", "intersection", "complement"
    ]

class _SetData(_SetTag, total=False):
    """A recursive description of a symbolic set, with fields selected by its kind."""

    elements: list[Expr] | list[RealRoot]
    lower: Expr | RealRoot | None
    upper: Expr | RealRoot | None
    left_open: bool
    right_open: bool
    param: Expr
    expr: Expr
    domain: str
    sets: list[_SetData]
    universe: _SetData
    excluded: _SetData

__version__: str
I: Expr
Reals: _Reals

class AlgebraicExtension:
    """Represent a finite extension of the rational numbers generated by one algebraic element.

    The constructor checks the minimal polynomial for irreducibility. When using a symbolic label, the caller must ensure it denotes the intended root; use `from_root` for a certified real embedding.

    Parameters
    ----------
    min_poly : iterable of RationalLike
        Coefficients of the irreducible minimal polynomial in ascending degree order.
    generator : ExprLike
        Exact expression denoting a root of the polynomial.

    Examples
    --------
    >>> import symrs as sr
    >>> field = sr.AlgebraicExtension([-2, 0, 1], sr.sqrt(2))
    >>> field.degree
    2
    """

    def __init__(self, min_poly: Iterable[RationalLike], generator: ExprLike) -> None:
        """Construct a rational field extension from an irreducible minimal polynomial and a label for its generator."""

    def __eq__(self, value: object, /) -> bool:
        """Return whether another object represents the same algebraic extension."""

    def __ne__(self, value: object, /) -> bool:
        """Return whether another object represents a different algebraic extension."""

    @property
    def degree(self) -> int:
        """Return the dimension of the extension over the rational numbers."""

    @staticmethod
    def from_root(root: AlgebraicRoot) -> AlgebraicExtension:
        """Construct the field generated by a certified real algebraic root.

        Parameters
        ----------
        root : AlgebraicRoot
            Certified real root to use as the generator.

        Returns
        -------
        AlgebraicExtension
            Extension with the minimal polynomial and generator of the root.

        Examples
        --------
        >>> import symrs as sr
        >>> root = sr.AlgebraicRoot([-2, 0, 1], 1)
        >>> sr.AlgebraicExtension.from_root(root).degree
        2
        """

    @property
    def generator(self) -> Expr:
        """Return the exact expression representing the distinguished generator."""

    @property
    def minimal_polynomial(self) -> list[Fraction]:
        """Return the coefficients of the monic minimal polynomial in ascending degree order."""

    @staticmethod
    def sqrt(radicand: RationalLike) -> AlgebraicExtension:
        """Construct a quadratic field by adjoining the square root of a positive nonsquare rational.

        Parameters
        ----------
        radicand : RationalLike
            Positive rational that is not the square of a rational.

        Returns
        -------
        AlgebraicExtension
            Quadratic field generated by the square root.

        Raises
        ------
        ValueError
            The radicand is not positive or is a rational square.

        Examples
        --------
        >>> import symrs as sr
        >>> sr.AlgebraicExtension.sqrt(2).degree
        2
        """

class AlgebraicRoot:
    """Represent a certified real root of an irreducible rational polynomial.

    Parameters
    ----------
    min_poly : iterable of RationalLike
        Coefficients of the irreducible minimal polynomial in ascending degree order.
    index : int
        Zero-based position among distinct real roots in increasing order.

    Examples
    --------
    >>> import symrs as sr
    >>> root = sr.AlgebraicRoot([-2, 0, 1], 1)
    >>> round(float(root), 6)
    1.414214
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __init__(self, min_poly: Iterable[RationalLike], index: int) -> None:
        """Certify the selected real root of an irreducible rational polynomial."""

    def __float__(self, /) -> float:
        """Approximate the certified root as a Python float."""

    def approx(self, /, digits: int = 30) -> Float:
        """Approximate the certified root by refining its isolating interval.

        Parameters
        ----------
        digits : int, default 30
            Decimal precision, from 1 to 1000.

        Returns
        -------
        Float
            Midpoint of the refined interval.

        Examples
        --------
        >>> import symrs as sr
        >>> root = sr.AlgebraicRoot([-2, 0, 1], 1)
        >>> round(float(root.approx(20)), 6)
        1.414214
        """

    def evaluate(
        self,
        /,
        bindings: dict[_ExprLikeT, _NumericInputT],
        decimal_digit_precision: int | None = None,
    ) -> ComplexFloat:
        """Evaluate the certified root at the requested decimal precision.

        Parameters
        ----------
        bindings : dict
            An empty mapping because the root has no free symbols.
        decimal_digit_precision : int or None, optional
            Precision from 1 to 1000 decimal digits; None uses 32.

        Returns
        -------
        ComplexFloat
            Approximation with a zero imaginary part.

        Examples
        --------
        >>> import symrs as sr
        >>> root = sr.AlgebraicRoot([-2, 0, 1], 1)
        >>> round(complex(root.evaluate({})).real, 6)
        1.414214
        """

    @property
    def index(self) -> int:
        """Return the zero-based rank of the root among the real roots in increasing order."""

    @property
    def interval(self) -> tuple[Fraction, Fraction]:
        """Return the rational endpoints of the certified isolating interval."""

    @property
    def minimal_polynomial(self) -> list[Fraction]:
        """Return the coefficients of the monic minimal polynomial in ascending degree order."""

    def to_expr(self, /) -> Expr:
        """Convert the certified root to an exact symbolic root expression."""

class AsymptoticSeries:
    """Represent a formal Laurent series around zero with exact rational coefficients.

    Parameters
    ----------
    var : SymbolLike
        Expansion variable.
    terms : iterable of tuple[int, RationalLike]
        Pairs of integer exponent and corresponding rational coefficient.
    remainder : int or None, optional
        First unknown exponent; None denotes an exact Laurent polynomial.

    Examples
    --------
    >>> import symrs as sr
    >>> series = sr.AsymptoticSeries("x", [(-1, 2), (0, 3)])
    >>> series.to_expr() == sr.E("2/x + 3")
    True
    """

    def __init__(
        self,
        var: SymbolLike,
        terms: Iterable[tuple[int, RationalLike]],
        remainder: int | None = None,
    ) -> None:
        """Build a Laurent series from exponent-coefficient pairs and an optional first unknown exponent."""

    def __add__(self, value: AsymptoticSeries, /) -> AsymptoticSeries:
        """Add Laurent series in the same variable, propagating the remainder."""

    def __mul__(self, value: AsymptoticSeries, /) -> AsymptoticSeries:
        """Multiply Laurent series in the same variable, propagating the remainder."""

    def __sub__(self, value: AsymptoticSeries, /) -> AsymptoticSeries:
        """Subtract Laurent series in the same variable, propagating the remainder."""

    def __truediv__(self, value: AsymptoticSeries, /) -> AsymptoticSeries:
        """Divide by a Laurent series in the same variable with a known nonzero leading term."""

    @staticmethod
    def from_expr(expr: ExprLike, var: SymbolLike, order: int) -> AsymptoticSeries:
        """Expand a supported expression as a Laurent series at zero.

        Parameters
        ----------
        expr : ExprLike
            Expression to expand.
        var : SymbolLike
            Expansion variable.
        order : int
            Highest exponent requested, inclusive.

        Returns
        -------
        AsymptoticSeries
            Formal expansion with a remainder; the original domain is not retained.

        Examples
        --------
        >>> import symrs as sr
        >>> series = sr.AsymptoticSeries.from_expr(sr.E("1/(1-x)"), "x", 2)
        >>> series.remove_o().to_expr() == sr.E("1+x+x^2")
        True
        """

    def remove_o(self, /) -> AsymptoticSeries:
        """Discard the formal remainder and keep the known terms.

        Returns
        -------
        AsymptoticSeries
            Exact Laurent polynomial represented as a series.

        Examples
        --------
        >>> import symrs as sr
        >>> series = sr.AsymptoticSeries("x", [(1, 2)], remainder=2)
        >>> series.remove_o().to_expr() == sr.E("2*x")
        True
        """

    def to_expr(self, /) -> Expr:
        """Convert the series to a symbolic expression, including a big-O term when a remainder is present."""

class AtomType:
    """Identify the outermost kind of a symbolic expression.

    Attributes
    ----------
    Add : AtomType
        Sum.
    Fn : AtomType
        Function application.
    Mul : AtomType
        Product.
    Num : AtomType
        Number.
    Pow : AtomType
        Power.
    Var : AtomType
        Symbol.

    Examples
    --------
    >>> import symrs as sr
    >>> sr.S("x").atom_type == sr.AtomType.Var
    True
    """

    Add: AtomType
    Fn: AtomType
    Mul: AtomType
    Num: AtomType
    Pow: AtomType
    Var: AtomType
    def __int__(self, /) -> int:
        """Return the integer discriminant of this atom kind."""

class BoolExpr:
    """Represent a propositional formula built from Boolean variables, constants, and connectives.

    Use the bitwise operators ``&``, ``|``, ``^`` and ``~`` to build formulas; use `eval` for evaluation under an assignment.

    Examples
    --------
    >>> import symrs as sr
    >>> p, q = sr.BoolExpr.var("p"), sr.BoolExpr.var("q")
    >>> (p & ~q).eval({"p": True, "q": False})
    True
    """

    def __and__(self, value: BoolExpr, /) -> BoolExpr:
        """Construct the logical conjunction of two formulas."""

    def __bool__(self, /) -> bool:
        """Convert a Boolean constant to bool, raising TypeError for a symbolic formula."""

    def __invert__(self, /) -> BoolExpr:
        """Construct the logical negation of the formula."""

    def __or__(self, value: BoolExpr, /) -> BoolExpr:
        """Construct the logical disjunction of two formulas."""

    def __xor__(self, value: BoolExpr, /) -> BoolExpr:
        """Construct the exclusive disjunction of two formulas."""

    def equivalent(self, /, other: BoolExpr) -> BoolExpr:
        """Construct a formula that is true when both operands have the same truth value.

        Parameters
        ----------
        other : BoolExpr
            Other operand of the equivalence.

        Returns
        -------
        BoolExpr
            Resulting symbolic Boolean formula.

        Examples
        --------
        >>> import symrs as sr
        >>> p, q = sr.BoolExpr.var("p"), sr.BoolExpr.var("q")
        >>> p.equivalent(q).eval({"p": False, "q": False})
        True
        """

    def eval(self, /, assignment: dict[str, bool]) -> bool | None:
        """Evaluate the formula under a possibly partial assignment.

        Parameters
        ----------
        assignment : dict[str, bool]
            Known truth values keyed by variable name.

        Returns
        -------
        bool or None
            Truth value if determined by the assignment, otherwise None.

        Examples
        --------
        >>> import symrs as sr
        >>> p, q = sr.BoolExpr.var("p"), sr.BoolExpr.var("q")
        >>> (p & q).eval({"p": True}) is None
        True
        """

    @staticmethod
    def false_() -> BoolExpr:
        """Construct the constant false formula."""

    def implies(self, /, consequent: BoolExpr) -> BoolExpr:
        """Construct the material implication from this formula to a consequent.

        Parameters
        ----------
        consequent : BoolExpr
            Formula that must hold whenever this formula is true.

        Returns
        -------
        BoolExpr
            Resulting symbolic Boolean formula.

        Examples
        --------
        >>> import symrs as sr
        >>> p, q = sr.BoolExpr.var("p"), sr.BoolExpr.var("q")
        >>> p.implies(q).eval({"p": True, "q": False})
        False
        """

    def to_cnf(self, /) -> BoolExpr:
        """Convert the formula to equivalent conjunctive normal form.

        Returns
        -------
        BoolExpr
            Conjunction of clauses, each a disjunction of literals.

        Examples
        --------
        >>> import symrs as sr
        >>> p, q = sr.BoolExpr.var("p"), sr.BoolExpr.var("q")
        >>> sr.is_equivalent((p ^ q).to_cnf(), p ^ q)
        True
        """

    def to_dnf(self, /) -> BoolExpr:
        """Convert the formula to equivalent disjunctive normal form.

        Returns
        -------
        BoolExpr
            Disjunction of terms, each a conjunction of literals.

        Examples
        --------
        >>> import symrs as sr
        >>> p, q = sr.BoolExpr.var("p"), sr.BoolExpr.var("q")
        >>> sr.is_equivalent((p ^ q).to_dnf(), p ^ q)
        True
        """

    def to_nnf(self, /) -> BoolExpr:
        """Convert the formula to equivalent negation normal form.

        Returns
        -------
        BoolExpr
            Formula with negations applied only to variables.

        Examples
        --------
        >>> import symrs as sr
        >>> p, q = sr.BoolExpr.var("p"), sr.BoolExpr.var("q")
        >>> sr.is_equivalent((~(p | q)).to_nnf(), ~(p | q))
        True
        """

    @staticmethod
    def true_() -> BoolExpr:
        """Construct the constant true formula."""

    @staticmethod
    def var(name: str) -> BoolExpr:
        """Construct a named propositional variable.

        Parameters
        ----------
        name : str
            Name used in truth assignments.

        Returns
        -------
        BoolExpr
            Formula containing the named variable.

        Examples
        --------
        >>> import symrs as sr
        >>> sr.BoolExpr.var("ready").eval({"ready": True})
        True
        """
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __hash__(self, /) -> int: ...
    def _repr_latex_(self, /) -> str: ...

class CanonicalCoordinates:
    """Specify a local change of variables from ``(x, y)`` to ``(r, s)``.

    `reduce_second_order_lie` certifies the chart and its inverse when it
    uses them to reduce an equation.

    Parameters
    ----------
    variables : tuple[SymbolLike, SymbolLike]
        New coordinate symbols ``(r, s)``.
    forward : tuple of exact expressions
        New coordinates ``(r(x, y), s(x, y))``.
    inverse : tuple of exact expressions
        Original coordinates ``(x(r, s), y(r, s))``.
    """

    def __init__(
        self,
        /,
        variables: tuple[SymbolLike, SymbolLike],
        forward: tuple[_OdeScalar, _OdeScalar],
        inverse: tuple[_OdeScalar, _OdeScalar],
    ) -> None: ...

    @property
    def variables(self) -> tuple[Expr, Expr]:
        """The new coordinate symbols ``(r, s)``."""

    @property
    def forward(self) -> tuple[Expr, Expr]:
        """The new coordinates as expressions in ``(x, y)``."""

    @property
    def inverse(self) -> tuple[Expr, Expr]:
        """The original coordinates as expressions in ``(r, s)``."""
    def _repr_latex_(self, /) -> str: ...

class CompiledExpr:
    """A compiled scalar expression for repeated double-precision evaluation.

    Create it with ``Expr.compile(variables)``. Positional inputs follow the
    order supplied at compilation. Expressions outside the optimized subset
    use the generic evaluator and still return Python floats.
    Supported real domain guards are evaluated in binary64, and a violated
    guard raises ``ValueError`` before the result is returned.

    Examples
    --------
    >>> from symrs import E
    >>> compiled = E("x^2 + 1").compile(["x"])
    >>> compiled.eval_point([3.0])
    10.0
    """

    def _repr_html_(self, /) -> str:
        """Return HTML for notebook display."""

    def __call__(self, /, environment: dict[str, _FloatT]) -> float:
        """Call the compiled expression with inputs keyed by symbol name.

        Parameters
        ----------
        environment : dict of str to float
            Values keyed by symbol name.

        Returns
        -------
        float
            The real result as a Python float.

        Examples
        --------
        >>> from symrs import E
        >>> compiled = E("x^2 + 1").compile(["x"])
        >>> compiled({"x": 3.0})
        10.0
        """

    def eval_batch(self, /, columns: Iterable[Iterable[float]]) -> list[float]:
        """Evaluate a batch of points supplied as variable columns.

        Parameters
        ----------
        columns : iterable of iterable of float
            One column per entry of ``variables``; all columns must have equal
            lengths. For a constant compiled with no variables, no columns
            denotes one point.

        Returns
        -------
        list of float
            One result per point in input order.

        Examples
        --------
        >>> from symrs import E
        >>> compiled = E("x^2 + 1").compile(["x"])
        >>> compiled.eval_batch([[1.0, 2.0, 3.0]])
        [2.0, 5.0, 10.0]
        """

    def eval_f64(self, /, environment: dict[str, _FloatT]) -> float:
        """Evaluate the compiled expression with inputs keyed by symbol name.

        Parameters
        ----------
        environment : dict of str to float
            Values keyed by symbol name.

        Returns
        -------
        float
            The real result as a Python float.

        Examples
        --------
        >>> from symrs import E
        >>> compiled = E("x^2 + 1").compile(["x"])
        >>> compiled.eval_f64({"x": 3.0})
        10.0
        """

    def eval_point(self, /, values: Iterable[float]) -> float:
        """Evaluate one point in the declared variable order.

        Parameters
        ----------
        values : iterable of float
            One value per entry of ``variables`` in order.

        Returns
        -------
        float
            The result at the supplied point.

        Examples
        --------
        >>> from symrs import E
        >>> compiled = E("x^2 + 1").compile(["x"])
        >>> compiled.eval_point([2.0])
        5.0
        """

    def eval_rows(self, /, rows: Iterable[Iterable[float]]) -> list[float]:
        """Evaluate a batch of points supplied as rows.

        Parameters
        ----------
        rows : iterable of iterable of float
            One row per point, with one value per entry of ``variables``.

        Returns
        -------
        list of float
            One result per point in input order.

        Examples
        --------
        >>> from symrs import E
        >>> compiled = E("x^2 + 1").compile(["x"])
        >>> compiled.eval_rows([[1.0], [2.0], [3.0]])
        [2.0, 5.0, 10.0]
        """

    def eval_stream_columns(
        self, /, columns: Iterable[Iterable[float]], *, chunk_size: int | None = None
    ) -> list[list[float]]:
        """Evaluate variable columns in chunks without buffering all inputs at once.

        Parameters
        ----------
        columns : iterable of iterable of float
            One column per entry of ``variables``; all columns must have equal
            lengths. For a constant compiled with no variables, no columns
            denotes one point.
        chunk_size : int or None, optional
            Positive maximum number of points per chunk; ``None`` uses
            ``recommended_stream_chunk_size()``.

        Returns
        -------
        list of list of float
            Result chunks in input order. All results are retained; only the
            input is processed one chunk at a time.

        Examples
        --------
        >>> from symrs import E
        >>> compiled = E("x^2 + 1").compile(["x"])
        >>> compiled.eval_stream_columns([iter([1.0, 2.0, 3.0])], chunk_size=2)
        [[2.0, 5.0], [10.0]]
        """

    def eval_stream_rows(
        self, /, rows: Iterable[Iterable[float]], *, chunk_size: int | None = None
    ) -> list[list[float]]:
        """Evaluate point rows in chunks without buffering all inputs at once.

        Parameters
        ----------
        rows : iterable of iterable of float
            One row per point, with one value per entry of ``variables``.
        chunk_size : int or None, optional
            Positive maximum number of points per chunk; ``None`` uses
            ``recommended_stream_chunk_size()``.

        Returns
        -------
        list of list of float
            Result chunks in input order. All results are retained; only the
            input is processed one chunk at a time.

        Examples
        --------
        >>> from symrs import E
        >>> compiled = E("x^2 + 1").compile(["x"])
        >>> rows = ([x] for x in [1.0, 2.0, 3.0])
        >>> compiled.eval_stream_rows(rows, chunk_size=2)
        [[2.0, 5.0], [10.0]]
        """

    @property
    def instruction_count(self) -> int:
        """Number of register instructions in the compiled program."""

    def op_counts(self, /) -> dict[str, int]:
        """Return primitive operation counts for the compiled program.

        Returns
        -------
        dict of str to int
            Counts keyed by ``"muls"``, ``"adds"``, ``"calls"``, ``"pows"``, and
            ``"instructions"``. The generic evaluator reports zero for all but
            the instruction count.

        Examples
        --------
        >>> from symrs import E
        >>> compiled = E("x^2 + 1").compile(["x"])
        >>> compiled.op_counts()["instructions"] == compiled.instruction_count
        True
        """

    def recommended_point_block_width(self, /) -> int | None:
        """Return the recommended number of points per optimized evaluation block, or ``None`` for the generic evaluator."""

    def recommended_stream_chunk_size(self, /) -> int:
        """Return the recommended input chunk size in points."""

    def scratch_slots(self, /) -> int | None:
        """Return the number of scratch slots per evaluation worker, or ``None`` for the generic evaluator."""

    def to_c(self, /, fn_name: str) -> str:
        """Generate C99 source for the optimized expression.

        Parameters
        ----------
        fn_name : str
            Name of the generated function.

        Returns
        -------
        str
            Source for a function over double-precision positional inputs.

        Notes
        -----
        Code generation is unavailable for guarded programs or when ``uses_fallback`` is true.

        Examples
        --------
        >>> from symrs import E
        >>> compiled = E("x^2 + 1").compile(["x"])
        >>> "double kernel(" in compiled.to_c("kernel")
        True
        """

    def to_rust(self, /, fn_name: str) -> str:
        """Generate Rust source for the optimized expression.

        Parameters
        ----------
        fn_name : str
            Name of the generated function.

        Returns
        -------
        str
            Source for a function over ``f64`` positional inputs.

        Notes
        -----
        Code generation is unavailable for guarded programs or when ``uses_fallback`` is true.

        Examples
        --------
        >>> from symrs import E
        >>> compiled = E("x^2 + 1").compile(["x"])
        >>> "pub fn kernel(" in compiled.to_rust("kernel")
        True
        """

    @property
    def uses_fallback(self) -> bool:
        """Whether the expression uses the generic rather than optimized evaluator."""

    @property
    def variables(self) -> list[str]:
        """Names of the variables in their declared positional order."""

class ComplexFloat:
    """An immutable complex number with exact rational real and imaginary parts.

    Parameters
    ----------
    value : Expr, ComplexFloat, complex, Float, int, float, str, Decimal, or Fraction
        A closed expression to evaluate or a number to store.
    decimal_digits : int, default 16
        Evaluation and display precision from 1 to 1000 digits.
    imag : real number or real Expr, optional
        Supply separate real and imaginary components as ``ComplexFloat(real, imag=imag)``.

    Examples
    --------
    >>> from symrs import ComplexFloat
    >>> z = ComplexFloat("0.3", imag="0.4")
    >>> z.real.as_rational()
    Fraction(3, 10)
    >>> abs(z).as_rational()
    Fraction(1, 2)
    """

    def __init__(
        self,
        value: Expr | _NumericInput,
        decimal_digits: int = 16,
        *,
        imag: Expr | _RealInput | None = None,
    ) -> None:
        """Evaluate a closed expression or store the supplied components exactly."""

    def __complex__(self, /) -> complex:
        """Convert both components to double precision and return a Python complex number."""

    def __abs__(self, /) -> Float:
        """Return the exact magnitude when rational, otherwise use a double-precision approximation."""

    def __add__(self, value: ComplexFloat | complex | SupportsFloat, /) -> ComplexFloat:
        """Add a numeric operand to this complex value."""

    def __eq__(self, value: object, /) -> bool:
        """Return whether this complex value equals another numeric value exactly."""

    def __ne__(self, value: object, /) -> bool:
        """Return whether this complex value differs from another numeric value."""

    def __mul__(self, value: ComplexFloat | complex | SupportsFloat, /) -> ComplexFloat:
        """Multiply this complex value by a numeric operand."""

    def __neg__(self, /) -> ComplexFloat:
        """Return the exact additive inverse of this complex value."""

    def __pow__(self, value: int, mod: None = None, /) -> ComplexFloat:
        """Raise this complex value to a nonnegative integer power without a modulus."""

    def __radd__(self, value: ComplexFloat | complex | SupportsFloat, /) -> ComplexFloat:
        """Add this complex value to a numeric left operand."""

    def __rmul__(self, value: ComplexFloat | complex | SupportsFloat, /) -> ComplexFloat:
        """Multiply a numeric left operand by this complex value."""

    def __rsub__(self, value: ComplexFloat | complex | SupportsFloat, /) -> ComplexFloat:
        """Subtract this complex value from a numeric left operand."""

    def __sub__(self, value: ComplexFloat | complex | SupportsFloat, /) -> ComplexFloat:
        """Subtract a numeric operand from this complex value."""

    def __truediv__(self, value: ComplexFloat | complex | SupportsFloat, /) -> ComplexFloat:
        """Divide this complex value by a nonzero numeric operand."""

    @property
    def decimal_digits(self) -> int | None:
        """Requested display precision, or ``None`` if no precision was attached to the value."""

    @property
    def imag(self) -> Float:
        """Exact imaginary component as a ``Float``."""

    @property
    def real(self) -> Float:
        """Exact real component as a ``Float``."""

class CoordSystem:
    """Select the coordinate convention for vector calculus.

    Attributes
    ----------
    Cartesian : CoordSystem
        Cartesian coordinates.
    Cylindrical : CoordSystem
        Cylindrical coordinates.
    Spherical : CoordSystem
        Spherical coordinates.

    Examples
    --------
    >>> import symrs as sr
    >>> r = sr.S("r")
    >>> values = sr.curl([0, r, 0], [r, "theta", "z"], sr.CoordSystem.Cylindrical)
    >>> tuple(v.eval_f64({r: 2}) for v in values) == (0, 0, 2)
    True
    """

    Cartesian: CoordSystem
    Cylindrical: CoordSystem
    Spherical: CoordSystem
    def __int__(self, /) -> int:
        """Return the integer discriminant of this coordinate system."""

class CreativeTelescopingCertificate:
    """Certify a recurrence for the partial sums of a geometric sequence.

    Obtain a certificate from `creative_telescoping_geometric`.

    Examples
    --------
    >>> import symrs as sr
    >>> cert = sr.creative_telescoping_geometric(2)
    >>> cert.first_valid_index, cert.verify()
    (0, True)
    """

    @property
    def first_valid_index(self) -> int:
        """Return the lowest integer starting index for which the recurrence is certified."""

    @property
    def geometric_ratio(self) -> Expr:
        """Return the exact common ratio of the geometric summands."""

    @property
    def gosper_certificate(self) -> GosperCertificate | None:
        """Return the certificate of the Gosper difference identity, or None for the unit-ratio case."""

    @property
    def polynomial_antidifference(self) -> Expr | None:
        """Return the polynomial antidifference for unit ratio, or None when a Gosper certificate is used."""

    @property
    def recurrence_coefficients(self) -> tuple[Expr, Expr, Expr]:
        """Return the coefficients multiplying the partial sums at n, n + 1 and n + 2, in that order."""

    def verify(self, /) -> bool:
        """Recheck the symbolic recurrence identity and its summand certificate.

        Returns
        -------
        bool
            Whether the exact checks pass.

        Examples
        --------
        >>> import symrs as sr
        >>> cert = sr.creative_telescoping_geometric(2)
        >>> cert.verify()
        True
        """

    def verify_at(self, /, n: ExprLike) -> bool:
        """Check the recurrence at a concrete nonnegative integer index.

        Parameters
        ----------
        n : ExprLike
            Starting index for the three consecutive partial sums, as an exact nonnegative integer.

        Returns
        -------
        bool
            Whether the recurrence holds at the given index.

        Examples
        --------
        >>> import symrs as sr
        >>> cert = sr.creative_telescoping_geometric(2)
        >>> cert.verify_at(5)
        True
        """

class Evaluator:
    """A register-program evaluator for one or more symbolic expressions.

    Pass one expression or an iterable of outputs sharing common subexpressions.
    Inputs follow the declared variable order. Outputs follow expression order.
    For a single expression, ``expr.evaluator(variables)`` is equivalent.

    Examples
    --------
    >>> from symrs import Evaluator, S
    >>> x = S("x")
    >>> evaluator = Evaluator([x + 1, x**2], [x])
    >>> [float(value) for value in evaluator.evaluate([[3.0]])[0]]
    [4.0, 9.0]
    """

    def __init__(
        self,
        expressions: ExprLike | Iterable[ExprLike],
        variables: Iterable[SymbolLike],
        functions: Iterable[FunctionDefinition] | None = None,
    ) -> None:
        """Compile the outputs with optional definitions of user-supplied functions."""

    def __call__(
        self, /, values: Iterable[_NumericInput], decimal_digits: int = 16
    ) -> list[Float | ComplexFloat]:
        """Evaluate a point at the requested decimal precision, which defaults to 16 digits.

        Parameters
        ----------
        values : iterable of real or complex numbers
            One input per declared variable, in order; decimal strings are
            accepted for real inputs.
        decimal_digits : int, optional
            Requested precision from 1 to 1000 decimal digits (default 16).

        Returns
        -------
        list of Float or ComplexFloat
            One value per output expression, in output order.

        Examples
        --------
        >>> from symrs import E
        >>> evaluator = E("x^2 + 1").evaluator(["x"])
        >>> result, = evaluator(["0.5"])
        >>> result.as_rational()
        Fraction(5, 4)
        """

    def compile(
        self,
        /,
        function_name: str,
        c_path: str | PathLike[str],
        so_path: str | PathLike[str],
        mode: _NativeMode = "real",
        opt_level: int = 3,
        domain_checks: _DomainChecks = "strict",
    ) -> NativeEvaluator:
        """Emit C99 source, compile it to a shared library, and load the evaluator.

        Parameters
        ----------
        function_name : str
            Name of the generated function.
        c_path : str or path-like
            Destination path for the generated C source.
        so_path : str or path-like
            Destination path for the compiled shared library.
        mode : {"real", "complex"}, optional
            Select real or complex double-precision inputs and outputs.
        opt_level : int, optional
            C compiler optimization level, from 0 to 3; defaults to 3.
        domain_checks : {"strict", "runtime", "unchecked"}, optional
            By default, require exact input checks. ``"runtime"`` evaluates
            compound guards in binary64. Use ``"unchecked"`` only when all
            inputs are known to satisfy the source domain.

        Returns
        -------
        NativeEvaluator
            Evaluator backed by the compiled shared library.

        Notes
        -----
        Requires an available C compiler (``CC``, or ``cc`` by default);
        dualized evaluators and evaluators that use Python callbacks cannot be
        compiled.

        Examples
        --------
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> from symrs import E
        >>> evaluator = E("x^2 + 1").evaluator(["x"])
        >>> with TemporaryDirectory() as directory:
        ...     base = Path(directory)
        ...     native = evaluator.compile("kernel", base / "kernel.c", base / "kernel.so")
        ...     result = native.evaluate([[2.0]])
        ...     float(result[0][0])
        5.0
        """

    @property
    def constants(self) -> list[float]:
        """Double-precision values in the program constant pool."""

    def dualize(self, /, multi_indices: Sequence[Sequence[int]]) -> Evaluator:
        """Return an evaluator that propagates truncated multivariate Taylor coefficients.

        Parameters
        ----------
        multi_indices : sequence of sequences of int
            Distinct multi-indices with the same dimension and nonnegative
            entries, including the zero multi-index. The sequence sets the
            order of coefficients within each input or output.

        Returns
        -------
        Evaluator
            Evaluator using real double-precision Taylor arithmetic.

        Notes
        -----
        Use ``evaluate`` with one coefficient block per variable, supplying
        a constant coefficient and any higher coefficients for that variable.
        The output contains one coefficient block per expression; Taylor
        coefficients are derivatives divided by the multi-index factorial.

        Examples
        --------
        >>> from symrs import E
        >>> evaluator = E("x^2 + 1").evaluator(["x"])
        >>> dual = evaluator.dualize([[0], [1], [2]])
        >>> result = dual.evaluate([[3.0, 1.0, 0.0]])
        >>> list(map(float, result[0]))
        [10.0, 6.0, 1.0]
        """

    @overload
    def evaluate(
        self, /, points: NDArray[np.number], *, mode: Literal["real"] = "real"
    ) -> NDArray[np.float64]: ...
    @overload
    def evaluate(
        self, /, points: NDArray[np.number], *, mode: Literal["complex"]
    ) -> NDArray[np.complex128]: ...
    @overload
    def evaluate(
        self,
        /,
        points: Sequence[complex] | Sequence[Sequence[complex]] | NDArray[np.number],
        *,
        mode: _NativeMode = "real",
    ) -> list[list[float]] | list[list[complex]] | NDArray[np.float64] | NDArray[np.complex128]:
        """Evaluate one point or a batch in double precision.

        Parameters
        ----------
        points : sequence or numpy.ndarray
            A one-dimensional point or a two-dimensional batch with one row per
            point and ``input_count`` entries per row.
        mode : {"real", "complex"}, optional
            Select real or complex double-precision inputs and outputs.

        Returns
        -------
        numpy.ndarray or list of list
            One row per point and ``output_count`` entries per row. The array
            dtype is ``float64`` in real mode or ``complex128`` in complex
            mode; nested lists are returned when NumPy is unavailable.

        Examples
        --------
        >>> from symrs import E
        >>> evaluator = E("x^2 + 1").evaluator(["x"])
        >>> result = evaluator.evaluate([3.0])
        >>> float(result[0][0])
        10.0
        """

    @overload
    def evaluate_complex(self, /, points: NDArray[np.number]) -> NDArray[np.complex128]: ...
    @overload
    def evaluate_complex(
        self,
        /,
        points: Sequence[complex] | Sequence[Sequence[complex]] | NDArray[np.number],
    ) -> list[list[complex]] | NDArray[np.complex128]:
        """Evaluate one point or a batch in complex double precision (``mode="complex"``)."""

    def evaluate_with_prec(
        self, /, values: Iterable[_NumericInput], decimal_digits: int
    ) -> list[Float | ComplexFloat]:
        """Evaluate one point at a caller-selected decimal precision.

        Parameters
        ----------
        values : iterable of real or complex numbers
            One input per declared variable, in order; decimal strings are
            accepted for real inputs.
        decimal_digits : int
            Requested precision from 1 to 1000 decimal digits.

        Returns
        -------
        list of Float or ComplexFloat
            One value per output expression, in output order.

        Examples
        --------
        >>> from symrs import E
        >>> evaluator = E("x^2 + 1").evaluator(["x"])
        >>> result, = evaluator.evaluate_with_prec(["0.5"], 40)
        >>> result.as_rational()
        Fraction(5, 4)
        """

    @staticmethod
    def from_instructions(program: InstructionProgram) -> Evaluator:
        """Reconstruct a runnable evaluator from an instruction program.

        Parameters
        ----------
        program : InstructionProgram
            Program obtained from ``Evaluator.get_instructions()``.

        Returns
        -------
        Evaluator
            An evaluator using the stored program and input order.

        Examples
        --------
        >>> from symrs import E
        >>> evaluator = E("x^2 + 1").evaluator(["x"])
        >>> from symrs import Evaluator
        >>> restored = Evaluator.from_instructions(evaluator.get_instructions())
        >>> result = restored.evaluate([[2.0]])
        >>> float(result[0][0])
        5.0
        """

    def get_instructions(self, /) -> InstructionProgram:
        """Return an inspectable snapshot of the evaluation program.

        Returns
        -------
        InstructionProgram
            Program with register instructions, constants, and output indices.

        Examples
        --------
        >>> from symrs import E
        >>> evaluator = E("x^2 + 1").evaluator(["x"])
        >>> program = evaluator.get_instructions()
        >>> program.variables
        ['x']
        """

    @property
    def input_count(self) -> int:
        """Number of scalar inputs per point, including all coefficients for a dualized program."""

    @property
    def instruction_count(self) -> int:
        """Number of instructions in the underlying evaluation program."""

    @property
    def instructions(self) -> list[Instruction]:
        """Register instructions in program order."""

    def native_compile(
        self,
        /,
        opt_level: int = 3,
        mode: _NativeMode = "real",
        function_name: str = "symrs_native",
        domain_checks: _DomainChecks = "strict",
    ) -> NativeEvaluator:
        """Compile and load the evaluator using a temporary shared library.

        Parameters
        ----------
        opt_level : int, optional
            C compiler optimization level, from 0 to 3; defaults to 3.
        mode : {"real", "complex"}, optional
            Select real or complex double-precision inputs and outputs.
        function_name : str, optional
            Name of the generated function; defaults to ``"symrs_native"``.
        domain_checks : {"strict", "runtime", "unchecked"}, optional
            By default, require exact input checks. ``"runtime"`` evaluates
            compound guards in binary64. Use ``"unchecked"`` only when all
            inputs are known to satisfy the source domain.

        Returns
        -------
        NativeEvaluator
            Evaluator backed by the compiled shared library.

        Notes
        -----
        Requires an available C compiler (``CC``, or ``cc`` by default);
        dualized evaluators and evaluators that use Python callbacks cannot be
        compiled.

        Examples
        --------
        >>> from symrs import E
        >>> evaluator = E("x^2 + 1").evaluator(["x"])
        >>> native = evaluator.native_compile()
        >>> result = native.evaluate([[2.0]])
        >>> float(result[0][0])
        5.0
        """

    @property
    def output_count(self) -> int:
        """Number of scalar outputs per point, including all coefficients for a dualized program."""

    @property
    def outputs(self) -> list[int]:
        """Indices of the registers supplying the underlying program outputs."""

    @property
    def sub_evaluators(self) -> list[SubEvaluator]:
        """Sub-functions lowered to separate evaluation programs."""

    @property
    def temporary_count(self) -> int:
        """Number of intermediate registers in the underlying program."""

    @property
    def variables(self) -> list[str]:
        """Names of the input variables in their declared order."""

    def without_domain_checks(self, /) -> Evaluator:
        """Return a new evaluator that skips all source-domain checks.

        Returns
        -------
        Evaluator
            A copy with guards removed from the program and its sub-functions.
            Supported straight-line programs can use packed batch evaluation.

        Notes
        -----
        The original evaluator is unchanged. Only use the copy on inputs known
        to satisfy the original domain, including after native compilation.
        """

class Expr:
    """Represent an immutable symbolic expression.

    Arithmetic builds new expressions with exact rational constants.
    Use structural equality to compare expressions; use an explicit
    transformation such as ``expand()`` to test a particular algebraic form.

    Parameters
    ----------
    value : Expr, int, fractions.Fraction, or str
        Existing expression, exact number, or text in the strict expression grammar.
        Use ``E`` for ergonomic text syntax such as division by a symbol.

    Examples
    --------
    >>> from symrs import Expr
    >>> x = Expr("x")
    >>> ((x + 1)**2).expand() == x**2 + 2*x + 1
    True
    >>> (x**3).diff(x) == 3*x**2
    True
    """

    def __new__(cls: type[_ExprT], value: ExprLike | str) -> _ExprT:
        """Create an expression from an exact value or parse expression source."""

    def __abs__(self, /) -> Expr:
        """Return the symbolic magnitude ``Abs(self)`` (evaluated on exact rationals)."""

    def __add__(self, value: ExprLike, /) -> Expr:
        """Return the sum of this expression and another value."""

    def __bool__(self, /) -> bool:
        """Return true for every expression, including exact zero."""

    def __eq__(self, value: object, /) -> bool:
        """Return whether this expression is structurally equal to another expression or exact rational."""

    def __ne__(self, value: object, /) -> bool:
        """Return whether this expression differs from another expression or exact rational."""

    def __hash__(self, /) -> int:
        """Return a structural hash consistent with exact expression equality."""

    def __float__(self, /) -> float:
        """Convert a real constant expression to a binary64 Python float."""

    def __complex__(self, /) -> complex:
        """Convert a constant expression to a Python complex number."""

    def __ge__(self, value: ExprLike | str, /) -> Relational:
        """Build the symbolic relation ``self >= value``."""

    def __getitem__(self, key: int, /) -> Expr:
        """Return an immediate child by index, allowing negative indices."""

    def __gt__(self, value: ExprLike | str, /) -> Relational:
        """Build the symbolic relation ``self > value``."""

    def __iter__(self, /) -> Iterator[Expr]:
        """Iterate over immediate children in canonical order."""

    def __le__(self, value: ExprLike | str, /) -> Relational:
        """Build the symbolic relation ``self <= value``."""

    def __len__(self, /) -> int:
        """Return the number of immediate children, with zero for leaves and two for powers."""

    def __lt__(self, value: ExprLike | str, /) -> Relational:
        """Build the symbolic relation ``self < value``."""

    def __mul__(self, value: ExprLike, /) -> Expr:
        """Return the product of this expression and another value."""

    def __neg__(self, /) -> Expr:
        """Return the additive inverse of this expression."""

    def __pow__(self, value: ExprLike | float, mod: None = None, /) -> Expr:
        """Raise the expression to a power without modular reduction."""

    def __radd__(self, value: ExprLike, /) -> Expr:
        """Return the sum with the other value as the left operand."""

    def __rmul__(self, value: ExprLike, /) -> Expr:
        """Return the product with the other value as the left operand."""

    def __rsub__(self, value: ExprLike, /) -> Expr:
        """Subtract this expression from the other value."""

    def __rtruediv__(self, value: ExprLike, /) -> Expr:
        """Divide the other value by this expression."""

    def __sub__(self, value: ExprLike, /) -> Expr:
        """Subtract the other value from this expression."""

    def __truediv__(self, value: ExprLike, /) -> Expr:
        """Divide this expression by the other value."""

    def _display_size(self, /) -> int | None: ...
    def _repr_html_(self, /) -> str | None: ...
    def latex(self, /) -> str: ...
    def _repr_latex_(self, /) -> str:
        """Return a LaTeX inline-math representation for notebook display."""

    def _symbol_assumptions(self, /) -> dict[str, dict[str, bool]]:
        """Return the symbol declarations retained in the expression."""

    def apart(self, /, variable: SymbolLike | Iterable[SymbolLike]) -> Expr:
        """Decompose a rational expression into partial fractions in one or more variables.

        For a univariate rational expression, denominators use square-free
        factors, which need not be irreducible.

        Parameters
        ----------
        variable : SymbolLike or iterable of SymbolLike
            A symbol, its name, or an iterable in decomposition order.

        Returns
        -------
        Expr

        Examples
        --------
        >>> from symrs import Expr
        >>> x = Expr("x")
        >>> parts = (1/(x*(x + 1)**2)).apart(x)
        >>> parts == x**-1 - (x + 1)**-1 - (x + 1)**-2
        True
        """

    def as_numer_denom(self, /) -> tuple[Expr, Expr]:
        """Return ``(numerator, denominator)`` of this expression over a common denominator."""

    def as_rational(self, /) -> Fraction | None:
        """Return a rational atom as a ``fractions.Fraction``, or ``None`` for other nodes."""

    @property
    def atom_type(self) -> AtomType:
        """The coarse structural atom type, such as ``AtomType.Pow`` for a power."""

    def cancel(self, /, *, conditions: bool = True) -> Expr:
        """Cancel common polynomial factors between the numerator and denominator.

        Returns
        -------
        Expr

        Examples
        --------
        >>> from symrs import Expr
        >>> x = Expr("x")
        >>> ((x**2 - 1)/(x - 1)).cancel().without_conditions() == x + 1
        True
        """

    def collect(self, /, variable: SymbolLike) -> Expr:
        """Group terms by powers of a variable.

        Parameters
        ----------
        variable : Expr or str
            Symbol or symbol name.

        Returns
        -------
        Expr

        Examples
        --------
        >>> from symrs import Expr
        >>> Expr("x*y + x + 1").collect("x") == Expr("x*(y+1) + 1")
        True
        """

    def compile(
        self, /, variables: Iterable[SymbolLike], *, strict_domain: bool = True
    ) -> CompiledExpr:
        """Compile an expression for repeated binary64 evaluation.

        Parameters
        ----------
        variables : iterable of Expr or str
            Input symbols in the order to use for positional values.
        strict_domain : bool, default True
            Enforce domain conditions and intrinsic restrictions. False requires a
            binary64 kernel that returns IEEE values instead of checking guards.

        Returns
        -------
        CompiledExpr
            Evaluator accepting named or positional inputs.

        Examples
        --------
        >>> from symrs import Expr
        >>> compiled = Expr("x^2 + 1").compile(["x"])
        >>> compiled.eval_point([3.0])
        10.0
        """

    @property
    def conditions(self) -> list[str]:
        """The domain constraints carried by the expression, formatted as predicate strings."""

    def contains(self, /, needle: ExprLike) -> PatternRestriction:
        """Restrict this wildcard to bindings containing a given subexpression.

        Parameters
        ----------
        needle : Expr, int, or fractions.Fraction
            Required subexpression.

        Returns
        -------
        PatternRestriction

        Examples
        --------
        >>> from symrs import Expr
        >>> a = Expr("a_")
        >>> Expr("f(x+1)").replace(Expr("f(a_)"), 0, cond=a.contains(Expr("x"))) == 0
        True
        """

    def coeff(self, /, variable: SymbolLike, power: int = 1) -> Expr:
        """Extract the exact polynomial coefficient of ``variable**power``."""

    def diff(self, /, *args: SymbolLike | int, order: int | None = None) -> Expr:
        """Differentiate with respect to one or more symbols, honoring derivative hooks.

        Parameters
        ----------
        *args : SymbolLike or int
            Symbols or names, each optionally followed by its derivative order.
        order : int, optional
            Nonnegative order for a single symbol; zero returns the original expression.

        Returns
        -------
        Expr

        Examples
        --------
        >>> from symrs import Expr
        >>> Expr("x^3").diff("x") == Expr("3*x^2")
        True
        >>> Expr("x^4").diff("x", 2) == Expr("12*x^2")
        True
        """

    def eq(self, /, other: ExprLike) -> PatternRestriction:
        """Restrict this wildcard to bindings equal to a value or another wildcard.

        Parameters
        ----------
        other : Expr, int, or fractions.Fraction
            Literal comparison value or another wildcard to compare with.

        Returns
        -------
        PatternRestriction
        """

    def equals(self, /, other: ExprLike, assumptions: _Assumptions | None = None) -> bool:
        """Test symbolic equivalence by simplifying the difference under assumptions."""

    def eval_f64(self, /, environment: dict[_SymbolT, _FloatT]) -> float:
        """Evaluate a real expression and return a binary64 float.

        Parameters
        ----------
        environment : dict
            Bindings from symbol names or symbol expressions to real numbers.

        Returns
        -------
        float
            Finite result.

        Examples
        --------
        >>> from symrs import Expr
        >>> Expr("x^2 + 1").eval_f64({"x": 3})
        10.0
        """

    def evaluator(
        self,
        /,
        variables: Iterable[SymbolLike],
        functions: Iterable[FunctionDefinition] | None = None,
    ) -> Evaluator:
        """Build a reusable evaluator for this expression.

        Parameters
        ----------
        variables : iterable of Expr or str
            Input symbols in the order to use for positional values.
        functions : iterable of FunctionDefinition, optional
            Definitions for user-supplied functions that appear in the expressions.

        Returns
        -------
        Evaluator
            Evaluation program with one output.

        Examples
        --------
        >>> from symrs import Expr
        >>> evaluator = Expr("x^2 + 1").evaluator(["x"])
        >>> float(evaluator.evaluate([[3.0]])[0][0])
        10.0
        """

    def expand(self, /) -> Expr:
        """Distribute products and nonnegative integer powers.

        Returns
        -------
        Expr

        Examples
        --------
        >>> from symrs import Expr
        >>> Expr("(x+1)^2").expand() == Expr("x^2 + 2*x + 1")
        True
        """

    def factor(
        self, /, variable: SymbolLike | None = None, extension: ExtensionLike | None = None
    ) -> Expr:
        """Factor a polynomial over the rationals or a supplied algebraic extension.

        Parameters
        ----------
        variable : Expr or str, optional
            Select a variable and require the polynomial to be univariate in it.
        extension : AlgebraicExtension, AlgebraicRoot, Expr, or iterable, optional
            Algebraic extension or generators of the coefficient field.

        Returns
        -------
        Expr

        Examples
        --------
        >>> from symrs import Expr
        >>> Expr("x^2-1").factor() == Expr("(x-1)*(x+1)")
        True
        """

    def format(
        self,
        /,
        mode: _PrintModeLike | None = None,
        *,
        format_options: FormatOptions | None = None,
        show_namespaces: bool | None = None,
        multiplication_operator: str | None = None,
        num_exp_as_superscript: bool | None = None,
        number_thousands_separator: str | None = None,
    ) -> str:
        """Render the expression in a selected printer mode.

        Parameters
        ----------
        mode : PrintMode or str, optional
            One of ``"symrs"`` (default), ``"latex"``, ``"mathematica"``, or ``"mathml"``.
        format_options : FormatOptions, optional
            Base display settings; available only in SymRS mode.
        show_namespaces : bool, optional
            Whether to print namespace prefixes in SymRS mode.
        multiplication_operator : str, optional
            Operator to insert between factors in SymRS mode.
        num_exp_as_superscript : bool, optional
            Whether to render numeric exponents as Unicode superscripts in SymRS mode.
        number_thousands_separator : str, optional
            Single character to group digits in SymRS mode.

        Returns
        -------
        str
            Rendered expression.

        Examples
        --------
        >>> from symrs import Expr
        >>> Expr("x^2").format("latex") == Expr("x^2").to_latex()
        True
        """

    def free_symbols(self, /) -> list[Expr]:
        """Return the free symbols as expressions in name order.

        Returns
        -------
        list of Expr

        Examples
        --------
        >>> from symrs import Expr
        >>> [symbol.name for symbol in Expr("y + x^2").free_symbols()] == ["x", "y"]
        True
        """

    def function_args(self, /) -> list[Expr]:
        """Return the immediate arguments of a function application, or an empty list for other nodes."""

    def function_name(self, /) -> str | None:
        """Return the function head name for an application, or ``None`` for other nodes."""

    def gcd(self, /, other: ExprLike) -> Expr:
        """Compute the monic polynomial greatest common divisor over the rationals.

        Parameters
        ----------
        other : Expr, int, or fractions.Fraction
            Other polynomial expression.

        Returns
        -------
        Expr

        Examples
        --------
        >>> from symrs import Expr
        >>> Expr("x^2-1").gcd(Expr("x^2-2*x+1")) == Expr("x-1")
        True
        """

    def get_symbol_data(self, /, key: object) -> object:
        """Return registered user data for the symbol or function head, or ``None`` if absent.

        Parameters
        ----------
        key : object
            Key in the data mapping used when registering the symbol.

        Returns
        -------
        object

        Examples
        --------
        >>> from symrs import S
        >>> mass = S("doc_mass", data={"unit": "kg"})
        >>> mass.get_symbol_data("unit")
        'kg'
        """

    def get_tags(self, /) -> list[str]:
        """Return the registered tags of this symbol or function head in sorted order."""

    def integrate(self, /, variable: SymbolLike) -> Expr:
        """Find an exact antiderivative with the available integration algorithms.

        Parameters
        ----------
        variable : Expr or str
            Symbol or symbol name.

        Returns
        -------
        Expr
            Antiderivative without an arbitrary constant of integration.

        Examples
        --------
        >>> from symrs import Expr
        >>> x = Expr("x")
        >>> (x**2).integrate(x) == x**3/3
        True
        """

    def integrate_with_steps(
        self, /, variable: SymbolLike
    ) -> tuple[Expr, StepOverview, list[str]]:
        """Return an exact antiderivative and its integration trace.

        Parameters
        ----------
        variable : Expr or str
            Symbol or symbol name.

        Returns
        -------
        tuple of (Expr, StepOverview, list of str)
            The antiderivative, structured trace overview, and rendered step descriptions.

        Examples
        --------
        >>> from symrs import Expr
        >>> x = Expr("x")
        >>> result, overview, steps = (x/(x + 1)).integrate_with_steps(x)
        >>> bool(steps) and overview.steps == steps
        True
        """

    def is_integer(self, /) -> bool | None:
        """Return whether the expression is known to be an integer, or ``None`` if undecided."""

    def is_nonnegative(self, /) -> bool | None:
        """Return whether the expression is known to be nonnegative, or ``None`` if undecided."""

    def is_positive(self, /) -> bool | None:
        """Return whether the expression is known to be positive, or ``None`` if undecided."""

    def is_real(self, /) -> bool | None:
        """Return whether the expression is known to be real, or ``None`` if undecided."""

    def is_zero(self, /) -> bool:
        """Return whether the expression is a rational atom with exact value zero."""

    def kind(self, /) -> str:
        """Return the structural node kind, distinguishing integer powers from rational powers."""

    def limit(self, /, variable: SymbolLike, target: LimitTarget) -> LimitResult:
        """Compute a real limit at a finite point or signed infinity.

        Parameters
        ----------
        variable : Expr or str
            Symbol or symbol name.
        target : Expr, int, fractions.Fraction, float, or str
            Exact finite point independent of the variable, or signed infinity such as ``"-oo"``.

        Returns
        -------
        LimitResult
            Certified finite expression or signed infinity.

        Raises
        ------
        ValueError
            If the limit does not exist or cannot be certified.

        Examples
        --------
        >>> from symrs import Expr
        >>> x = Expr("x")
        >>> (Expr("sin(x)")/x).limit(x, 0).value == 1
        True
        """

    def match(
        self,
        /,
        pattern: ExprLike,
        cond: PatternRestriction | None = None,
        min_level: int = 0,
        max_level: int | None = None,
        non_greedy_wildcards: Iterable[SymbolLike] | None = None,
    ) -> Iterator[dict[Expr, Expr]]:
        """Iterate over wildcard bindings for pattern matches in the expression.

        Parameters
        ----------
        pattern : Expr, int, or fractions.Fraction
            Pattern to match; a symbol ending in an underscore is a wildcard.
        cond : PatternRestriction, optional
            An additional condition on the wildcard bindings.
        min_level : int, default 0
            Minimum search depth, with the whole expression at level zero.
        max_level : int, optional
            Maximum search depth, inclusive; ``None`` leaves it unbounded.
        non_greedy_wildcards : iterable of Expr or str, optional
            Sequence wildcards that try shorter matches first.

        Returns
        -------
        Iterator of dict
            One dictionary from wildcard expressions to matched values for each match.

        Examples
        --------
        >>> from symrs import Expr
        >>> a = Expr("a_")
        >>> next(Expr("f(3)").match(Expr("f(a_)")))[a].as_rational()
        Fraction(3, 1)
        """

    def match_all(self, /, pattern: ExprLike) -> list[_MatchRow]:
        """Find all pattern matches with their locations and wildcard bindings.

        Parameters
        ----------
        pattern : Expr, int, or fractions.Fraction
            Pattern to match; a symbol ending in an underscore is a wildcard.

        Returns
        -------
        list of dict
            Each row contains ``expression``, ``path`` (child indices from the root),
            and ``bindings`` (wildcard names to expression values); nonreserved
            wildcard names also appear as row keys.

        Examples
        --------
        >>> from symrs import Expr
        >>> row = Expr("f(3)").match_all(Expr("f(a_)"))[0]
        >>> row["path"], row["bindings"]["a_"].as_rational()
        ((), Fraction(3, 1))
        """

    @property
    def name(self) -> str | None:
        """The name of a symbol node, or ``None`` for other nodes."""

    def ne(self, /, other: ExprLike) -> PatternRestriction:
        """Restrict this wildcard to bindings different from a value or another wildcard.

        Parameters
        ----------
        other : Expr, int, or fractions.Fraction
            Literal comparison value or another wildcard to compare with.

        Returns
        -------
        PatternRestriction
        """

    def operands(self, /) -> list[Expr]:
        """Return the immediate terms or factors of a sum or product, or an empty list for other nodes."""

    def opt(self, /) -> Expr:
        """Make this wildcard optional in a pattern.

        Returns
        -------
        Expr
            Pattern expression that supplies zero for a missing additive term
            and one in other contexts.

        Examples
        --------
        >>> from symrs import Expr
        >>> a = Expr("a_")
        >>> pattern = Expr("x") + a.opt()
        >>> next(Expr("x").match(pattern, max_level=0))[a].as_rational()
        Fraction(0, 1)
        """

    def power(self, /) -> tuple[Expr, int] | None:
        """Return the base and exponent of an integer power node, or ``None`` for other nodes."""

    def rational_power(self, /) -> tuple[Expr, int, int] | None:
        """Return ``(base, numerator, denominator)`` for a rational power, or ``None`` otherwise."""

    def replace(
        self,
        /,
        pattern: ExprLike,
        replacement: ExprLike,
        cond: PatternRestriction | None = None,
        repeat: bool = False,
        **options: int | Iterable[SymbolLike] | None,
    ) -> Expr:
        """Rewrite accepted matches using a single replacement pattern.

        Parameters
        ----------
        pattern : Expr, int, or fractions.Fraction
            Pattern to match; a symbol ending in an underscore is a wildcard.
        replacement : Expr, int, or fractions.Fraction
            Template in which wildcard symbols are filled with their matched values.
        cond : PatternRestriction, optional
            An additional condition on the wildcard bindings.
        repeat : bool, default False
            Repeat until the expression stops changing, subject to a pass limit.
        **options
            Traversal settings: ``min_level``, ``max_level``, and ``non_greedy_wildcards``
            have the same meanings as in ``match``.

        Returns
        -------
        Expr
            Rewritten expression, or the original value if no match was accepted.

        Examples
        --------
        >>> from symrs import Expr
        >>> Expr("f(2) + f(3)").replace(Expr("f(a_)"), Expr("a_^2")) == 13
        True
        """

    def replace_iter(
        self,
        /,
        pattern: ExprLike,
        replacement: ExprLike,
        cond: PatternRestriction | None = None,
        **options: int | Iterable[SymbolLike] | None,
    ) -> Iterator[Expr]:
        """Iterate over expressions obtained by rewriting one match at a time.

        Parameters
        ----------
        pattern : Expr, int, or fractions.Fraction
            Pattern to match; a symbol ending in an underscore is a wildcard.
        replacement : Expr, int, or fractions.Fraction
            Template in which wildcard symbols are filled with their matched values.
        cond : PatternRestriction, optional
            An additional condition on the wildcard bindings.
        **options
            Traversal settings: ``min_level``, ``max_level``, and ``non_greedy_wildcards``
            have the same meanings as in ``match``.

        Returns
        -------
        Iterator of Expr
            Distinct results of individual replacements in the original expression.

        Examples
        --------
        >>> from symrs import Expr
        >>> values = list(Expr("f(2) + f(3)").replace_iter(Expr("f(a_)"), 0))
        >>> len(values) == 2 and Expr("f(2)") in values and Expr("f(3)") in values
        True
        """

    def replace_multiple(
        self,
        /,
        replacements: Mapping[_ExprLikeT, ExprLike] | Iterable[Replacement | tuple[ExprLike, ExprLike]],
        repeat: bool = False,
        min_level: int = 0,
        max_level: int | None = None,
        non_greedy_wildcards: Iterable[SymbolLike] | None = None,
    ) -> Expr:
        """Apply several replacement rules simultaneously in each pass.

        Parameters
        ----------
        replacements : iterable of Replacement
            Pattern and replacement template for each rule.
        repeat : bool, default False
            Repeat until the expression stops changing, subject to a pass limit.
        min_level : int, default 0
            Minimum search depth, with the whole expression at level zero.
        max_level : int, optional
            Maximum search depth, inclusive; ``None`` leaves it unbounded.
        non_greedy_wildcards : iterable of Expr or str, optional
            Sequence wildcards that try shorter matches first.

        Returns
        -------
        Expr
            Rewritten expression.

        Examples
        --------
        >>> from symrs import Expr, Replacement
        >>> x, y = Expr("x"), Expr("y")
        >>> (x + 2*y).replace_multiple([Replacement(x, y), Replacement(y, x)]) == y + 2*x
        True
        """

    def req(self, /, filter: ExprLike | Callable[[Expr], bool | None]) -> PatternRestriction:
        """Restrict this wildcard to a literal value or to values accepted by a callback.

        Parameters
        ----------
        filter : Expr, int, fractions.Fraction, or callable
            Required value, or a one-argument callback returning true to accept a match.

        Returns
        -------
        PatternRestriction

        Examples
        --------
        >>> from symrs import Expr
        >>> a = Expr("a_")
        >>> Expr("f(2)").replace(Expr("f(a_)"), 1, cond=a.req(lambda value: value == 2)) == 1
        True
        """

    def req_cmp(
        self, /, other: Expr, comparator: _Comparison | Callable[[Expr, Expr], bool | None]
    ) -> PatternRestriction:
        """Restrict this wildcard by comparing its binding with another wildcard's binding.

        Parameters
        ----------
        other : Expr
            Wildcard supplying the second value.
        comparator : str or callable
            One of ``<``, ``<=``, ``>``, ``>=``, ``==``, or ``!=``, or a
            two-argument predicate returning true to accept a match.

        Returns
        -------
        PatternRestriction

        Examples
        --------
        >>> from symrs import Expr
        >>> a, b = Expr("a_"), Expr("b_")
        >>> Expr("f(1,2)").replace(Expr("f(a_,b_)"), 0, cond=a.req_cmp(b, "<")) == 0
        True
        """

    def req_ge(self, /, value: ExprLike, cmp_any_atom: bool = False) -> PatternRestriction:
        """Restrict this wildcard to values greater than or equal to the given expression.

        Parameters
        ----------
        value : Expr, int, or fractions.Fraction
            Comparison value.
        cmp_any_atom : bool, default False
            Use structural ordering for arbitrary expressions instead of requiring exact rational operands.

        Returns
        -------
        PatternRestriction
        """

    def req_gt(self, /, value: ExprLike, cmp_any_atom: bool = False) -> PatternRestriction:
        """Restrict this wildcard to values greater than the given expression.

        Parameters
        ----------
        value : Expr, int, or fractions.Fraction
            Comparison value.
        cmp_any_atom : bool, default False
            Use structural ordering for arbitrary expressions instead of requiring exact rational operands.

        Returns
        -------
        PatternRestriction
        """

    def req_le(self, /, value: ExprLike, cmp_any_atom: bool = False) -> PatternRestriction:
        """Restrict this wildcard to values less than or equal to the given expression.

        Parameters
        ----------
        value : Expr, int, or fractions.Fraction
            Comparison value.
        cmp_any_atom : bool, default False
            Use structural ordering for arbitrary expressions instead of requiring exact rational operands.

        Returns
        -------
        PatternRestriction
        """

    def req_len(self, /, min_len: int, max_len: int | None = None) -> PatternRestriction:
        """Restrict this wildcard to an inclusive range of matched lengths.

        Sums, products, and ``Sequence`` use their term, factor, or item count;
        all other values count as one.

        Parameters
        ----------
        min_len : int
            Minimum acceptable length.
        max_len : int, optional
            Maximum acceptable length, or ``None`` for no upper bound.

        Returns
        -------
        PatternRestriction

        Examples
        --------
        >>> from symrs import Expr
        >>> a = Expr("a_")
        >>> bool(list(Expr("x+y").match(a, cond=a.req_len(2), max_level=0)))
        True
        """

    def req_lt(self, /, value: ExprLike, cmp_any_atom: bool = False) -> PatternRestriction:
        """Restrict this wildcard to values less than the given expression.

        Parameters
        ----------
        value : Expr, int, or fractions.Fraction
            Comparison value.
        cmp_any_atom : bool, default False
            Use structural ordering for arbitrary expressions instead of requiring exact rational operands.

        Returns
        -------
        PatternRestriction
        """

    def req_tag(self, /, tag: str) -> PatternRestriction:
        """Restrict this wildcard to symbols or function heads carrying a tag.

        Parameters
        ----------
        tag : str
            Exact registered tag to require.

        Returns
        -------
        PatternRestriction
        """

    def req_type(self, /, atom_type: AtomType) -> PatternRestriction:
        """Restrict this wildcard's binding to a structural atom type.

        Parameters
        ----------
        atom_type : AtomType
            Required atom type.

        Returns
        -------
        PatternRestriction

        Examples
        --------
        >>> from symrs import AtomType, Expr
        >>> a = Expr("a_")
        >>> Expr("f(x)").replace(Expr("f(a_)"), 0, cond=a.req_type(AtomType.Var)) == 0
        True
        """

    def root(self, /, index: int, variable: SymbolLike | None = None) -> AlgebraicRoot:
        """Certify one of the real roots of an irreducible univariate polynomial over the rationals.

        Parameters
        ----------
        index : int
            Zero-based index among distinct real roots in increasing order.
        variable : Expr or str, optional
            Polynomial variable; inferred when the expression has exactly one free symbol.

        Returns
        -------
        AlgebraicRoot
            Exact root represented by its polynomial and isolating interval.

        Examples
        --------
        >>> from symrs import Expr
        >>> round(float(Expr("x^2-2").root(1)), 6)
        1.414214
        """

    @overload
    def series(self, /, variable: SymbolLike, second: int, third: None = None) -> Expr:
        """Compute a Taylor polynomial about zero or a specified rational point.

        Call as ``series(variable, order)`` or ``series(variable, point, order)``.

        Parameters
        ----------
        variable : Expr or str
            Symbol or symbol name.
        second : int or fractions.Fraction
            The truncation order in the two-argument form or the center in the
            three-argument form.
        third : int, optional
            The truncation order when a center is supplied.

        Returns
        -------
        Expr
            Taylor polynomial through the requested degree, without a remainder term.

        Examples
        --------
        >>> from symrs import Expr
        >>> x = Expr("x")
        >>> Expr("exp(x)").series(x, 2) == 1 + x + x**2/2
        True
        >>> (x**3).series(x, 1, 1) == 1 + 3*(x - 1)
        True
        """

    @overload
    def series(self, /, variable: SymbolLike, second: ExprLike, third: int) -> Expr:
        """Expand about an exact point through the requested degree.

        Call as ``series(variable, order)`` or ``series(variable, point, order)``.
        The three-argument form at zero also supports selected Puiseux expansions.

        Parameters
        ----------
        variable : Expr or str
            Symbol or symbol name.
        second : int or fractions.Fraction
            The truncation order in the two-argument form or the center in the
            three-argument form.
        third : int, optional
            The truncation order when a center is supplied.

        Returns
        -------
        Expr
            Truncated expansion through the requested degree, without a remainder term.

        Examples
        --------
        >>> from symrs import Expr
        >>> x = Expr("x")
        >>> Expr("exp(x)").series(x, 2) == 1 + x + x**2/2
        True
        >>> (x**3).series(x, 1, 1) == 1 + 3*(x - 1)
        True
        """

    def simplify(self, /, assumptions: _Assumptions | None = None, *, full: bool = False) -> Expr:
        """Apply canonical simplifications and branch reductions justified by assumptions.

        Parameters
        ----------
        assumptions : Assumptions, optional
            Additional facts; symbol declarations already carried by the expression still apply.
        full : bool, default=False
            Try a broader, cost-guided search over equivalent expressions.

        Returns
        -------
        Expr

        Examples
        --------
        >>> from symrs import Assumptions, Expr, sqrt
        >>> x = Expr("x")
        >>> assumptions = Assumptions()
        >>> assumptions.positive(x)
        >>> sqrt(x**2).simplify(assumptions).name == "x"
        True
        """

    @property
    def numerator(self) -> int:
        """Exact integer numerator of a rational atom; raises AttributeError otherwise."""

    @property
    def denominator(self) -> int:
        """Exact positive integer denominator of a rational atom; raises AttributeError otherwise."""

    @staticmethod
    def solve(
        equations: _SolveEquations,
        vars: _SolveVariables | None = None,
        domain: SolveDomain = None,
        *,
        variables: _SolveVariables | None = None,
    ) -> SolveResult:
        """Solve supported linear or polynomial equations for the given variables.

        Parameters
        ----------
        equations : Expr, Eq, or iterable
            Expressions treated as equal to zero, or explicit equations.
        vars : Expr, str, or iterable
            One symbol or an iterable of symbols or symbol names.
        domain : Reals or None, optional
            Pass ``Reals`` to request only certified real solutions.
        variables : Expr, str, or iterable, optional
            Keyword alias for ``vars``; supply one or the other.

        Returns
        -------
        list of dict
            Each solution maps variable expressions to exact expressions or real
            root certificates.

        Examples
        --------
        >>> from symrs import Expr
        >>> x = Expr("x")
        >>> Expr.solve(2*x - 6, x) == [{x: 3}]
        True
        """

    def without_conditions(self, /) -> Expr:
        """Return the expression value with its domain constraints removed.

        Returns
        -------
        Expr

        Examples
        --------
        >>> from symrs import Expr
        >>> x = Expr("x")
        >>> (x/x).without_conditions() == 1
        True
        """

    @overload
    def subs(self, /, mapping_or_old: Mapping[_SymbolT, ExprLike], **kwargs: ExprLike) -> Expr: ...
    @overload
    def subs(self, /, mapping_or_old: SymbolLike, new: ExprLike, **kwargs: ExprLike) -> Expr: ...
    @overload
    def subs(self, /, **kwargs: ExprLike) -> Expr: ...
    def subs(
        self,
        /,
        mapping_or_old: Mapping[_SymbolT, ExprLike] | SymbolLike | None = None,
        new: ExprLike | None = None,
        **kwargs: ExprLike,
    ) -> Expr:
        """Substitute symbols or symbol names with expressions or exact values.

        Parameters
        ----------
        mapping_or_old : mapping or SymbolLike, optional
            Substitutions by symbol or name, or a single symbol to replace.
        new : ExprLike, optional
            Replacement for a single symbol.
        **kwargs : ExprLike
            Additional substitutions by symbol name.

        Returns
        -------
        Expr

        Examples
        --------
        >>> from symrs import Expr
        >>> Expr("x^2 + y").subs({"x": 3, "y": Expr("z")}) == Expr("9 + z")
        True
        """

    @overload
    def evalf(self, /, digits: int = 16) -> Expr:
        """Fold constant subexpressions at the requested precision, retaining free symbols."""

    @overload
    def evalf(
        self, /, bindings: Mapping[_ExprLikeT, _NumericInput], digits: int
    ) -> ComplexFloat:
        """Evaluate with numeric bindings at the requested decimal precision."""

    @overload
    def evalf(
        self, /, bindings: Mapping[_ExprLikeT, _NumericInput], digits: int | None = None
    ) -> NumericValue:
        """Evaluate with bindings for symbols or subexpressions.

        Binary inputs yield a Python float or complex number. Supplying digits
        or a multiprecision input selects ComplexFloat, also for real results.

        >>> from symrs import Expr
        >>> Expr("sin(x) + 2").evalf({Expr("sin(x)"): 3})
        5.0
        """

    def to_latex(self, /) -> str:
        """Render the expression as LaTeX without surrounding math delimiters."""

    def to_mathematica(self, /) -> str:
        """Serialize the expression to Mathematica syntax, including contexts and domain guards."""

    def to_mathml(self, /) -> str:
        """Serialize the expression value as standalone Presentation MathML."""

    def to_polynomial(self, /, vars: Iterable[SymbolLike] | None = None) -> Polynomial:
        """Expand and convert a polynomial expression to a polynomial over the rationals.

        Parameters
        ----------
        vars : iterable of Expr or str, optional
            Variable order; an omitted or empty order uses the polynomial's variables.

        Returns
        -------
        Polynomial

        Examples
        --------
        >>> from symrs import Expr
        >>> Expr("(x+1)^2").to_polynomial().degree("x")
        2
        """

    def to_rational_polynomial(
        self, /, vars: Iterable[SymbolLike] | None = None
    ) -> RationalPolynomial:
        """Convert an expression to a quotient of polynomials over the rationals.

        Parameters
        ----------
        vars : iterable of Expr or str, optional
            Variable order, containing every free symbol; defaults to free symbols in name order.

        Returns
        -------
        RationalPolynomial

        Examples
        --------
        >>> from symrs import Expr
        >>> x = Expr("x")
        >>> ratio = ((x + 1)/(x**2 + 1)).to_rational_polynomial()
        >>> ratio.denominator.degree("x")
        2
        """

    def together(self, /, *, conditions: bool = True) -> Expr:
        """Combine rational terms over a common denominator.

        Returns
        -------
        Expr

        Examples
        --------
        >>> from symrs import Expr
        >>> x, y = Expr("x"), Expr("y")
        >>> (1/x + 1/y).together() == (x + y)/(x*y)
        True
        """

    def _nonzero_guards(self, /) -> list[Expr]: ...
    def _with_nonzero_guards(self, /, arguments: Sequence[Expr]) -> Expr: ...

class FirstOrderRecurrenceSolution:
    """Represent the exact solution of a first-order recurrence from `rsolve`.

    Examples
    --------
    >>> import symrs as sr
    >>> sol = sr.rsolve(1, -2, 0, "n", a0=3)
    >>> sol.value_at(4) == 48
    True
    """

    @property
    def expr(self) -> Expr:
        """Return the closed form, including exact products and an inclusive finite sum when needed."""

    @property
    def uses_gosper(self) -> bool:
        """Report whether Gosper telescoping eliminated a nonzero forcing sum."""

    def value_at(self, /, index: int) -> Expr:
        """Evaluate the recurrence solution exactly after checking all preceding steps.

        Parameters
        ----------
        index : int
            Nonnegative integer index.

        Returns
        -------
        Expr
            Exact value at the specified index.

        Examples
        --------
        >>> import symrs as sr
        >>> sol = sr.rsolve(1, -2, 0, "n", a0=3)
        >>> sol.value_at(4) == 48
        True
        """

class Float:
    """An immutable real number stored as an exact rational.

    Parameters
    ----------
    value : Expr, Float, int, float, str, Decimal, or Fraction
        Evaluate a closed real expression or store a number exactly. A decimal
        string preserves the given decimal; a Python float preserves its binary value.
    decimal_digits : int, default 16
        Evaluation and display precision from 1 to 1000 digits.

    Examples
    --------
    >>> from symrs import Float
    >>> (Float("0.1") + Float("0.2")).as_rational()
    Fraction(3, 10)
    """

    def __init__(self, value: Expr | _RealInput, decimal_digits: int = 16) -> None:
        """Raise ValueError for expressions with free variables or a non-real value."""

    def __abs__(self, /) -> Float:
        """Return the exact absolute value."""

    def __add__(self, value: _RealInput, /) -> Float:
        """Return the exact sum with another real value."""

    def __eq__(self, value: object, /) -> bool:
        """Return whether the stored rational equals another numeric value."""

    def __ne__(self, value: object, /) -> bool:
        """Return whether the stored rational differs from another numeric value."""

    def __hash__(self, /) -> int:
        """Return a hash of the exact rational value."""

    def __lt__(self, value: _RealInput, /) -> bool:
        """Return whether the stored rational is strictly less than another real value."""

    def __le__(self, value: _RealInput, /) -> bool:
        """Return whether the stored rational is less than or equal to another real value."""

    def __gt__(self, value: _RealInput, /) -> bool:
        """Return whether the stored rational is strictly greater than another real value."""

    def __ge__(self, value: _RealInput, /) -> bool:
        """Return whether the stored rational is greater than or equal to another real value."""

    def __float__(self, /) -> float:
        """Convert the stored rational to a Python float."""

    def __format__(self, format_spec: str, /) -> str:
        """Format the stored rational using a standard Python numeric format specifier."""

    def __mul__(self, value: _RealInput, /) -> Float:
        """Return the exact product with another real value."""

    def __neg__(self, /) -> Float:
        """Return the exact additive inverse."""

    def __pow__(self, value: int, mod: None = None, /) -> Float:
        """Raise the stored rational to an integer power without a modulus."""

    def __radd__(self, value: _RealInput, /) -> Float:
        """Return the exact sum with a real left operand."""

    def __rmul__(self, value: _RealInput, /) -> Float:
        """Return the exact product with a real left operand."""

    def __rsub__(self, value: _RealInput, /) -> Float:
        """Subtract this value from a real left operand exactly."""

    def __rtruediv__(self, value: _RealInput, /) -> Float:
        """Divide a real left operand by this value exactly."""

    def __sub__(self, value: _RealInput, /) -> Float:
        """Subtract another real value exactly."""

    def __truediv__(self, value: _RealInput, /) -> Float:
        """Divide by another real value exactly."""

    def as_rational(self, /) -> Fraction:
        """Return the exact stored value as a ``fractions.Fraction``.

        Examples
        --------
        >>> from symrs import Float
        >>> Float("1.25").as_rational()
        Fraction(5, 4)
        """

    def decimal(self, /, digits: int = 24) -> str:
        """Render the stored value as a decimal string without rounding.

        Parameters
        ----------
        digits : int, optional
            Maximum number of digits after the decimal point; defaults to 24.

        Returns
        -------
        str
            Decimal text with trailing fractional zeros removed.

        Examples
        --------
        >>> from symrs import Float
        >>> (Float(2) / 3).decimal(4)
        '0.6666'
        """

    @property
    def decimal_digits(self) -> int | None:
        """Requested display precision, or ``None`` if no precision was attached to the value."""

    @property
    def denominator(self) -> int:
        """Positive denominator of the reduced rational value."""

    @property
    def numerator(self) -> int:
        """Numerator of the reduced rational value."""

class FormatOptions:
    """Formatting options for plain SymRS expression output.

    Pass these options to ``Expr.format`` in SymRS mode. Configured output
    omits domain conditions.

    Parameters
    ----------
    show_namespaces : bool, optional
        Include namespace prefixes in symbol names; defaults to true.
    multiplication_operator : str, optional
        Text between multiplied factors; defaults to ``"*"``.
    num_exp_as_superscript : bool, optional
        Print numeric exponents as Unicode superscripts where supported;
        defaults to false.
    number_thousands_separator : str or None, optional
        Single character separating groups of three digits, or ``None`` to
        disable grouping.

    Examples
    --------
    >>> from symrs import FormatOptions, Symbol
    >>> expr = 1234567 * Symbol("demo::display_amount_symbol") ** 2
    >>> options = FormatOptions(show_namespaces=False, multiplication_operator=" · ",
    ...                         num_exp_as_superscript=True, number_thousands_separator="_")
    >>> expr.format(format_options=options)
    '1_234_567 · display_amount_symbol²'
    """

    def __init__(
        self,
        show_namespaces: bool = True,
        multiplication_operator: str = "*",
        num_exp_as_superscript: bool = False,
        number_thousands_separator: str | None = None,
    ) -> None:
        """Create display settings for plain SymRS expression formatting."""

    @property
    def multiplication_operator(self) -> str:
        """Text used to display multiplication between factors."""

    @property
    def num_exp_as_superscript(self) -> bool:
        """Whether supported numeric exponents are rendered with Unicode superscripts."""

    @property
    def number_thousands_separator(self) -> str | None:
        """The digit grouping character, or ``None`` if grouping is disabled."""

    @property
    def show_namespaces(self) -> bool:
        """Whether symbol names include namespace prefixes."""

class FunctionDefinition:
    """A symbolic sub-function definition supplied when building an evaluator.

    Parameters
    ----------
    symbol : str or Expr
        Name or symbol identifying the sub-function.
    params : iterable of str or Expr
        Formal parameter symbols in argument order.
    body : ExprLike
        Symbolic expression for the sub-function body.
    inlining : {"auto", "always", "never"}, optional
        Use ``"auto"`` (the default) or ``"always"`` to inline the body,
        or ``"never"`` to retain a separate sub-evaluator.

    Examples
    --------
    >>> from symrs import E, FunctionDefinition
    >>> definition = FunctionDefinition("f", ["t"], E("2*t + 1"), inlining="never")
    >>> evaluator = E("f(x)").evaluator(["x"], functions=[definition])
    >>> result = evaluator.evaluate([[3.0]])
    >>> float(result[0][0])
    7.0
    """

    def __init__(
        self,
        symbol: SymbolLike,
        params: Iterable[SymbolLike],
        body: ExprLike,
        inlining: _Inlining = "auto",
    ) -> None:
        """Define a symbolic sub-function with ordered parameters and an inlining policy."""

    @property
    def body(self) -> Expr:
        """Symbolic expression for the sub-function body."""

    @property
    def inlining(self) -> _Inlining:
        """Policy controlling whether the sub-function body is inlined."""

    @property
    def name(self) -> str:
        """Declared name of the sub-function."""

    @property
    def params(self) -> list[str]:
        """Formal parameter names in argument order."""

class GosperCertificate:
    """Certify a rational solution to the difference equation used in Gosper summation.

    Obtain a certificate from `gosper_sum` for a hypergeometric term or its shift quotient.

    Examples
    --------
    >>> import symrs as sr
    >>> k = sr.S("k")
    >>> cert = sr.gosper_sum(k / (k + 2), k)
    >>> cert.verify()
    True
    """

    @property
    def antidifference(self) -> Expr | None:
        """Return the symbolic antidifference when a summand was supplied, or None when only the shift quotient was given."""

    @property
    def multiplier(self) -> Expr:
        """Return the rational factor multiplying the summand to give its antidifference."""

    @property
    def polynomial_degree_bound(self) -> int:
        """Return the degree bound used for the polynomial part of the Gosper solution."""

    @property
    def shift_quotient(self) -> Expr:
        """Return the rational ratio of successive summands, f(k + 1) / f(k)."""

    @property
    def variable(self) -> Expr:
        """Return the symbolic summation index."""

    def verify(self, /) -> bool:
        """Recheck the exact normal form and rational difference identity.

        Returns
        -------
        bool
            Whether the certificate satisfies both checks.

        Examples
        --------
        >>> import symrs as sr
        >>> k = sr.S("k")
        >>> cert = sr.gosper_sum(k / (k + 2), k)
        >>> cert.verify()
        True
        """

class Instruction:
    """One register instruction in a lowered evaluation program.

    Examples
    --------
    >>> from symrs import E
    >>> evaluator = E("x^2 + 1").evaluator(["x"])
    >>> evaluator.instructions[-1].opcode
    'add'
    """

    @property
    def destination(self) -> int:
        """Index of the register written by this instruction."""

    @property
    def opcode(self) -> str:
        """Operation name, such as ``"add"``, ``"sin"``, or ``"call:f"``."""

    @property
    def operands(self) -> list[int]:
        """Indices of the registers read by this instruction."""

    @property
    def value(self) -> float | None:
        """Literal for a constant or pooled-exponent power instruction, or ``None`` otherwise."""

class InstructionProgram:
    """An immutable, inspectable snapshot of a lowered evaluator.

    Obtain it from ``Evaluator.get_instructions()`` and rebuild a runnable
    evaluator with ``Evaluator.from_instructions()``.

    Examples
    --------
    >>> from symrs import E
    >>> evaluator = E("x^2 + 1").evaluator(["x"])
    >>> program = evaluator.get_instructions()
    >>> program.input_count, program.output_count
    (1, 1)
    """

    @property
    def constants(self) -> list[float]:
        """Double-precision values in the program constant pool."""

    @property
    def input_count(self) -> int:
        """Number of scalar inputs per point, including all coefficients for a dualized program."""

    @property
    def instructions(self) -> list[Instruction]:
        """Register instructions in program order."""

    @property
    def output_count(self) -> int:
        """Number of scalar outputs per point, including all coefficients for a dualized program."""

    @property
    def outputs(self) -> list[int]:
        """Indices of the registers supplying the underlying program outputs."""

    @property
    def sub_evaluators(self) -> list[SubEvaluator]:
        """Sub-functions lowered to separate evaluation programs."""

    @property
    def temporary_count(self) -> int:
        """Number of intermediate registers in the underlying program."""

    @property
    def variables(self) -> list[str]:
        """Names of the input variables in their declared order."""

class IterationEstimate:
    """An integral estimate from one batch of samples drawn from a fixed VEGAS map.

    Examples
    --------
    >>> from symrs import NumericalIntegrator
    >>> grid = NumericalIntegrator.unit()
    >>> samples = grid.sample(2)
    >>> estimate = grid.add_training_samples(samples, [3.0, 3.0])
    >>> estimate.avg, estimate.err, estimate.evaluations
    (3.0, 0.0, 2)
    """

    @property
    def avg(self) -> float:
        """Mean of the integrand values after applying sampling weights."""

    @property
    def err(self) -> float:
        """Estimated standard error of the weighted mean."""

    @property
    def evaluations(self) -> int:
        """Number of integrand values in this batch."""

class KovacicResult:
    """The exact Liouvillian classification of a homogeneous linear ODE."""

    def _repr_html_(self, /) -> str:
        """Return HTML for notebook display."""

    def __new__(cls, _unconstructible: NoReturn, /) -> KovacicResult:
        """Obtain a classification from `kovacic`."""

    @property
    def is_liouvillian(self) -> bool:
        """Whether the equation admits a Liouvillian solution."""

    @property
    def solution(self) -> KovacicSolution | None:
        """The certified witness, or ``None`` if all Liouvillian cases were excluded."""

class KovacicSolution:
    """A certified local solution by quadrature.

    If ``w`` is a local root of the Riccati polynomial and ``g`` is the
    logarithmic derivative of the gauge factor, the solution is
    ``exp(integral(w + g, x))`` wherever the domain conditions hold.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> KovacicSolution:
        """Obtain the witness from `KovacicResult.solution`."""

    @property
    def case(self) -> Literal[1, 2, 3]:
        """The first applicable case: rational (1), quadratic (2), or finite group (3)."""

    @property
    def symmetric_power(self) -> Literal[4, 6, 12] | None:
        """The symmetric power for case 3, or ``None`` for cases 1 and 2."""

    @property
    def variable(self) -> Expr:
        """The independent variable."""

    @property
    def gauge_logarithmic_derivative(self) -> Expr:
        """The gauge contribution ``g = -a/2`` to the logarithmic derivative."""

    @property
    def domain_conditions(self) -> list[str]:
        """The formatted domain conditions on the local solution."""

    def riccati_polynomial(self, /) -> list[Expr]:
        """Get the monic, square-free Riccati polynomial.

        Returns
        -------
        list[Expr]
            Coefficients in ascending powers of the Riccati root ``w``.
        """

    def verify(self, /) -> bool:
        """Recheck the Riccati certificate using exact arithmetic.

        Returns
        -------
        bool
            Whether the exact Riccati identity holds.

        Raises
        ------
        ValueError
            If the exact verification cannot be completed.
        """
    def _repr_latex_(self, /) -> str: ...

class LieFirstIntegral:
    """A local implicit first integral ``H(x, y) = C`` from a point symmetry."""

    def __new__(cls, _unconstructible: NoReturn, /) -> LieFirstIntegral:
        """Obtain a first integral from a first-order Lie solver."""

    @property
    def symmetry(self) -> PointSymmetry:
        """The generator used to construct the first integral."""

    @property
    def primitive(self) -> Expr | None:
        """An explicit ``H``, or ``None`` if symbolic integration did not find one."""

    @property
    def primitive_error(self) -> str | None:
        """Why no explicit primitive was found, or ``None`` if one was found."""

    @property
    def quadrature(self) -> LieQuadrature:
        """The certified quadrature, available even without an explicit primitive."""
    def _repr_latex_(self, /) -> str: ...

class LieQuadrature:
    """The path integral of a certified closed one-form ``A dx + B dy``.

    Integrate from a fixed base point in a simply connected subset where
    the coefficients are smooth and their domain conditions hold.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> LieQuadrature:
        """Obtain the quadrature from `LieFirstIntegral.quadrature`."""

    @property
    def variables(self) -> tuple[Expr, Expr]:
        """The two coordinate symbols ``(x, y)`` in differential order."""

    @property
    def coefficients(self) -> tuple[Expr, Expr]:
        """The domain-guarded coefficients ``(A, B)`` of ``dx`` and ``dy``."""
    def _repr_latex_(self, /) -> str: ...

class LieReduction:
    """The reduced equation ``dv/dr = rhs`` and reconstruction ``ds/dr = v``."""

    def __new__(cls, _unconstructible: NoReturn, /) -> LieReduction:
        """Obtain the reduced equation from `reduce_second_order_lie`."""

    @property
    def coordinates(self) -> CanonicalCoordinates:
        """The certified local chart for reduction and reconstruction."""

    @property
    def velocity(self) -> Expr:
        """The new dependent symbol ``v = ds/dr``."""

    @property
    def right_hand_side(self) -> Expr:
        """The expression for ``dv/dr``, subject to `domain_conditions`."""

    @property
    def domain_conditions(self) -> list[str]:
        """Formatted local chart conditions in ``(r, s, v)`` and any parameters."""
    def _repr_latex_(self, /) -> str: ...

class LinearOdeSystemSolution:
    """Represent an exact solution of a linear ODE system from `dsolve_system`.

    Examples
    --------
    >>> import symrs as sr
    >>> sol = sr.dsolve_system([[0, 2], [1, 0]], "x", 0, [2, 3])
    >>> len(sol.exprs), sol.verify()
    (2, True)
    """

    @property
    def exprs(self) -> list[Expr]:
        """Return the solution components in input matrix row order."""

    @property
    def residuals(self) -> list[Expr]:
        """Return the exact components of the residual Y' - AY in input matrix row order."""

    def verify(self, /) -> bool:
        """Check that every stored exact residual for the linear system is zero.

        Returns
        -------
        bool
            Whether the exact checks pass.

        Examples
        --------
        >>> import symrs as sr
        >>> sol = sr.dsolve_system([[0, 2], [1, 0]], "x", 0, [2, 3])
        >>> sol.verify()
        True
        """

class LimitResult:
    """Certified value of a symbolic real limit (finite expression or signed infinity)."""

    @property
    def is_finite(self) -> bool:
        """Whether the certified limit is finite."""

    @property
    def is_infinite(self) -> bool:
        """Whether the certified limit diverges to +oo or -oo."""

    @property
    def is_positive_infinity(self) -> bool:
        """Whether the certified limit is +oo."""

    @property
    def is_negative_infinity(self) -> bool:
        """Whether the certified limit is -oo."""

    @property
    def sign(self) -> Literal[1, -1] | None:
        """Sign of an infinite limit (+1 or -1), or None when finite."""

    @property
    def value(self) -> Expr:
        """Exact finite expression; raises ValueError if the limit is infinite."""

    @property
    def expr(self) -> Expr | None:
        """Exact finite expression, or None when the limit is infinite."""

    def to_float(self, /) -> float:
        """Convert a constant finite limit or signed infinity to a Python float."""

    def __float__(self, /) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __lt__(self, other: object, /) -> bool: ...
    def __le__(self, other: object, /) -> bool: ...
    def __gt__(self, other: object, /) -> bool: ...
    def __ge__(self, other: object, /) -> bool: ...
    def __str__(self, /) -> str: ...
    def __repr__(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...

class PiecewiseLimitResult:
    """Outcome of an opt-in conditional real limit split over real parameters."""

    @property
    def is_conditional(self) -> bool: ...
    @property
    def result(self) -> LimitResult | None: ...
    @property
    def branches(self) -> list[tuple[Expr, str]]: ...
    @property
    def default(self) -> Expr | None: ...
    def __str__(self, /) -> str: ...
    def __repr__(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...
    def _repr_html_(self, /) -> str: ...

class ComplexLimitResult:
    """Certified real and imaginary limits along a single complex ray."""

    @property
    def real(self) -> LimitResult | None: ...
    @property
    def imaginary(self) -> LimitResult | None: ...
    @property
    def real_status(self) -> str: ...
    @property
    def imaginary_status(self) -> str: ...
    @property
    def is_finite(self) -> bool: ...
    @property
    def value(self) -> Expr: ...
    @property
    def expr(self) -> Expr | None: ...
    def __str__(self, /) -> str: ...
    def __repr__(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...
    def _repr_html_(self, /) -> str: ...


class LinearProgramSolution:
    """Certified outcome of a standard-form exact rational linear program."""

    @property
    def status(self) -> Literal["optimal", "infeasible", "unbounded"]:
        """Outcome status: 'optimal', 'infeasible', or 'unbounded'."""

    @property
    def is_optimal(self) -> bool:
        """Whether the linear program reached a certified finite optimum."""

    @property
    def is_infeasible(self) -> bool:
        """Whether the linear program is certified infeasible."""

    @property
    def is_unbounded(self) -> bool:
        """Whether the linear program is certified unbounded."""

    @property
    def primal(self) -> list[Fraction]:
        """Optimal primal vector (empty unless optimal)."""

    @property
    def objective_value(self) -> Fraction | None:
        """Optimal objective value, or None unless optimal."""

    @property
    def dual_multipliers(self) -> list[Fraction]:
        """Dual certificate multipliers for an optimal solution (empty otherwise)."""

    @property
    def objective_upper_bound(self) -> Fraction | None:
        """Certified dual upper bound on the objective, or None unless optimal."""

    @property
    def multipliers(self) -> list[Fraction]:
        """Farkas infeasibility multipliers (empty unless infeasible)."""

    @property
    def feasible_point(self) -> list[Fraction]:
        """Feasible base point for an unbounded ray certificate (empty otherwise)."""

    @property
    def improving_ray(self) -> list[Fraction]:
        """Improving feasible ray for an unbounded certificate (empty otherwise)."""

    @property
    def initial_objective(self) -> Fraction | None:
        """Objective value at the unbounded certificate base point, or None unless unbounded."""

    @property
    def objective_improvement(self) -> Fraction | None:
        """Positive objective improvement along the unbounded ray, or None unless unbounded."""

    @property
    def basis(self) -> list[int]:
        """Optimal zero-based decision column indices, or empty if not optimal."""

    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __repr__(self, /) -> str: ...
    def _repr_html_(self, /) -> str: ...

class ParametricLpLimits:
    """Input, chamber, and per-solve simplex budgets for parametric linear programming."""

    def __init__(
        self,
        *,
        max_chambers: int | None = None,
        max_variables: int | None = None,
        max_constraints: int | None = None,
        max_polynomial_degree: int | None = None,
        max_coefficient_bits: int | None = None,
        lp_max_variables: int | None = None,
        lp_max_constraints: int | None = None,
        lp_max_pivots: int | None = None,
        lp_max_tableau_cells: int | None = None,
        lp_max_coefficient_bits: int | None = None,
    ) -> None: ...
    @property
    def max_chambers(self) -> int: ...
    @property
    def max_variables(self) -> int: ...
    @property
    def max_constraints(self) -> int: ...
    @property
    def max_polynomial_degree(self) -> int: ...
    @property
    def max_coefficient_bits(self) -> int: ...
    @property
    def lp_max_variables(self) -> int: ...
    @property
    def lp_max_constraints(self) -> int: ...
    @property
    def lp_max_pivots(self) -> int: ...
    @property
    def lp_max_tableau_cells(self) -> int: ...
    @property
    def lp_max_coefficient_bits(self) -> int: ...
    def _repr_html_(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...

class ParametricBasisCertificate:
    """Symbolic primal/dual basis solution and optimality conditions for a parametric LP."""

    def __new__(cls, _unconstructible: NoReturn, /) -> ParametricBasisCertificate: ...
    @property
    def basis(self) -> list[int]: ...
    @property
    def rows(self) -> list[int]: ...
    @property
    def primal(self) -> list[Expr]: ...
    @property
    def dual(self) -> list[Expr]: ...
    @property
    def reduced_costs(self) -> list[Expr]: ...
    @property
    def objective(self) -> Expr: ...
    @property
    def determinant(self) -> Expr: ...
    @property
    def conditions(self) -> list[tuple[Expr, Expr, str]]: ...
    @property
    def certified(self) -> bool | None: ...
    def _repr_html_(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...

class ParametricLpChamber:
    """Exact parameter interval or point chamber with its certified LP outcome."""

    def __new__(cls, _unconstructible: NoReturn, /) -> ParametricLpChamber: ...
    @property
    def lower(self) -> RealAlgebraic | None: ...
    @property
    def upper(self) -> RealAlgebraic | None: ...
    @property
    def is_point(self) -> bool: ...
    @property
    def status(self) -> Literal["optimal", "infeasible", "unbounded"]: ...
    @property
    def certificate(self) -> ParametricBasisCertificate | None: ...
    @property
    def basis(self) -> list[int]: ...
    @property
    def rows(self) -> list[int]: ...
    @property
    def primal(self) -> list[Expr]: ...
    @property
    def dual(self) -> list[Expr]: ...
    @property
    def reduced_costs(self) -> list[Expr]: ...
    @property
    def objective(self) -> Expr | None: ...
    @property
    def determinant(self) -> Expr | None: ...
    @property
    def multipliers(self) -> list[Expr]: ...
    @property
    def feasible_point(self) -> list[Expr]: ...
    @property
    def improving_ray(self) -> list[Expr]: ...
    def _repr_html_(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...

class ParametricLpSolution:
    """Exact chamber decomposition of a single-parameter standard-form linear program."""

    def __new__(cls, _unconstructible: NoReturn, /) -> ParametricLpSolution: ...
    @property
    def parameter(self) -> Expr: ...
    @property
    def chambers(self) -> list[ParametricLpChamber]: ...
    @property
    def poles(self) -> list[RealAlgebraic]: ...
    def _repr_html_(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...


class LinearRecurrenceSolution:
    """Represent an exact constant-coefficient recurrence solution from `rsolve`.

    Examples
    --------
    >>> import symrs as sr
    >>> sol = sr.rsolve([-2, 1], 0, "n", initial_conditions={0: 3})
    >>> sol.value_at(4) == 48
    True
    """

    @property
    def arbitrary_constants(self) -> list[Expr]:
        """Return the symbols representing independent initial values not fixed by the supplied conditions."""

    @property
    def expr(self) -> Expr:
        """Return the closed form in the recurrence index, including any free constants."""

    def value_at(self, /, index: int) -> Expr:
        """Evaluate the recurrence solution exactly at an integer index.

        Parameters
        ----------
        index : int
            Evaluation index; negative indices require a nonzero coefficient at shift zero.

        Returns
        -------
        Expr
            Exact value, which may contain free constants.

        Examples
        --------
        >>> import symrs as sr
        >>> sol = sr.rsolve([-2, 1], 0, "n", initial_conditions={0: 3})
        >>> sol.value_at(4) == 48
        True
        """

class Matrix:
    """Represent a rectangular matrix of exact symbolic scalars.

    Use ``@`` for matrix multiplication; ``*`` accepts either a matrix or a scalar. Index a single entry by ``[row, col]`` or a flat row-major index.

    Parameters
    ----------
    rows : iterable of iterable of ExprLike
        Rectangular nested rows with equally many entries.

    Examples
    --------
    >>> import symrs as sr
    >>> a = sr.Matrix([[1, 2], [3, 4]])
    >>> a.shape, a.determinant() == -2
    ((2, 2), True)
    """

    def __init__(self, rows: Iterable[Iterable[ExprLike]]) -> None:
        """Construct a matrix from rectangular nested rows of exact symbolic scalars."""

    @property
    def T(self) -> Matrix:
        """Alias for `transpose` that returns the transposed matrix."""

    def __add__(self, value: Matrix | int, /) -> Matrix:
        """Add two matrices of the same shape, or add the identity integer ``0``."""

    def __radd__(self, value: int, /) -> Matrix:
        """Support ``0 + M`` (for Python ``sum([M1, M2, ...])``)."""

    def __eq__(self, value: object, /) -> bool:
        """Return whether another matrix has the same shape and structurally equal entries."""

    def __ne__(self, value: object, /) -> bool:
        """Return whether another matrix differs in shape or entries."""

    @overload
    def __getitem__(self, key: int | tuple[int, int], /) -> Expr: ...
    @overload
    def __getitem__(self, key: slice, /) -> list[Expr]: ...
    @overload
    def __getitem__(self, key: tuple[int | slice, slice] | tuple[slice, int | slice], /) -> Matrix: ...
    def __getitem__(
        self,
        key: int | slice | tuple[int | slice, int | slice],
        /,
    ) -> Expr | list[Expr] | Matrix:
        """Return an entry by integer index or a submatrix/list by slice indexing."""

    def __matmul__(self, other: Matrix, /) -> Matrix:
        """Compute the matrix product of two conformable matrices."""

    def __mul__(self, value: Matrix | ExprLike, /) -> Matrix:
        """Multiply by another matrix or scale the entries by a symbolic scalar."""

    def __neg__(self, /) -> Matrix:
        """Negate every matrix entry."""

    def __pow__(self, value: int, mod: None = None, /) -> Matrix:
        """Raise a square matrix to an integer power. Negative powers require an inverse."""

    def __rmul__(self, value: ExprLike, /) -> Matrix:
        """Scale every entry by the scalar on the left."""

    def __sub__(self, value: Matrix, /) -> Matrix:
        """Subtract corresponding entries of two matrices of the same shape."""

    def __truediv__(self, value: ExprLike, /) -> Matrix:
        """Divide every matrix entry by a nonzero symbolic scalar."""

    def adjugate(self, /) -> Matrix:
        """Compute the adjugate of a square matrix.

        Returns
        -------
        Matrix
            Transpose of the cofactor matrix.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[1, 2], [3, 4]])
        >>> a.adjugate().to_list() == [[4, -2], [-3, 1]]
        True
        """

    def applyfunc(self, /, func: Callable[[Expr], ExprLike]) -> Matrix:
        """Apply a callable to every matrix entry and return a new matrix."""

    def cancel(self, /) -> Matrix:
        """Cancel common polynomial factors in every matrix entry."""

    def charpoly(self, /, variable: SymbolLike, max_dimension: int | None = None) -> Expr:
        """Compute the characteristic polynomial as det(variable * I - self).

        Parameters
        ----------
        variable : SymbolLike
            Indeterminate that does not occur in the matrix.

        Returns
        -------
        Expr
            Exact characteristic polynomial.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix.diag(2, 3)
        >>> a.charpoly("t") == sr.E("t^2 - 5*t + 6")
        True
        """

    def cholesky(self, /) -> Matrix:
        """Compute the Cholesky decomposition of a real symmetric positive definite matrix.

        Returns
        -------
        Matrix
            Lower-triangular factor ``L`` satisfying ``self = L @ L.T``.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[4, 2], [2, 2]])
        >>> lower = a.cholesky()
        >>> (lower @ lower.T).to_list() == a.to_list()
        True
        """

    def col(self, /, index: int) -> Matrix:
        """Extract a column as a one-column matrix.

        Parameters
        ----------
        index : int
            Zero-based column index; negative indices count from the end.

        Returns
        -------
        Matrix
            Selected column, with the original row order.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[1, 2], [3, 4]])
        >>> a.col(-1).to_list() == [[2], [4]]
        True
        """

    @property
    def cols(self) -> int:
        """Return the number of columns."""

    def determinant(self, /, max_dimension: int | None = None) -> Expr:
        """Compute the exact determinant of a bounded square rational-function matrix over Q(I).

        Returns
        -------
        Expr
            Determinant of the matrix.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[1, 2], [3, 4]])
        >>> a.determinant() == -2
        True
        """

    def determinant_jet(self, /, variable: SymbolLike, order: int) -> Expr:
        """Compute the exact determinant truncated modulo ``variable**order`` at zero.

        Entries must be Taylor-regular at ``variable = 0`` (polynomials or
        rational functions with nonvanishing denominator at zero).
        """

    def dot(self, /, other: Matrix) -> Expr:
        """Return the inner product of two row or column vectors of equal length."""

    def expand(self, /) -> Matrix:
        """Expand products and integer powers in every matrix entry."""

    def factor(self, /) -> Matrix:
        """Factor polynomial entries over the rationals."""

    def norm(self, /) -> Expr:
        """Return the Frobenius norm of the matrix."""

    @staticmethod
    def ones(rows: int, cols: int | None = None) -> Matrix:
        """Construct an all-one matrix."""

    def together(self, /) -> Matrix:
        """Combine additive terms over a common denominator in every entry."""

    @staticmethod
    def diag(*values: ExprLike) -> Matrix:
        """Construct a square matrix with the supplied diagonal entries.

        Parameters
        ----------
        *values : ExprLike
            Successive diagonal entries; all other entries are zero.

        Returns
        -------
        Matrix
            Square diagonal matrix.

        Examples
        --------
        >>> import symrs as sr
        >>> sr.Matrix.diag(2, 3).to_list() == [[2, 0], [0, 3]]
        True
        """

    def eigenvalues(self, /, var: SymbolLike | None = None) -> dict[Expr, int]:
        """Compute exact eigenvalues and their algebraic multiplicities.

        Parameters
        ----------
        var : SymbolLike or None, optional
            Fresh characteristic indeterminate; None uses an internal symbol.

        Returns
        -------
        dict[Expr, int]
            Eigenvalue-to-multiplicity mapping.

        Examples
        --------
        >>> import symrs as sr
        >>> sr.Matrix.diag(2, 2, 3).eigenvalues()[sr.E(2)]
        2
        """

    def eigenvects(self, /) -> list[tuple[Expr, int, list[Matrix]]]:
        """Compute exact eigenvalues, algebraic multiplicities, and eigenvector bases."""

    def exp(self, /, param: SymbolLike | None = None) -> Matrix:
        """Compute the matrix exponential, optionally scaled by a symbolic parameter.

        Parameters
        ----------
        param : SymbolLike or None, optional
            Fresh scalar parameter; None computes the exponential of the matrix itself.

        Returns
        -------
        Matrix
            Exact exponential of the matrix, or of its product with the parameter.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[0, 1], [0, 0]])
        >>> a.exp("t").to_list() == [[1, sr.S("t")], [0, 1]]
        True
        """

    @staticmethod
    def identity(size: int) -> Matrix:
        """Construct a square identity matrix.

        Parameters
        ----------
        size : int
            Number of rows and columns.

        Returns
        -------
        Matrix
            Identity matrix of the requested size.

        Examples
        --------
        >>> import symrs as sr
        >>> sr.Matrix.identity(2).to_list() == [[1, 0], [0, 1]]
        True
        """

    @staticmethod
    def from_sympy(source: Any) -> Matrix:
        """Convert a concrete SymPy matrix with supported exact scalar entries.

        Parameters
        ----------
        source : sympy.MatrixBase
            Concrete SymPy matrix whose entries can be converted to SymRS expressions.

        Returns
        -------
        Matrix
            SymRS matrix containing the converted entries.

        Examples
        --------
        >>> import symrs as sr
        >>> import sympy as sp
        >>> sr.Matrix.from_sympy(sp.eye(2)).to_list() == [[1, 0], [0, 1]]
        True
        """

    def inverse(self, /) -> Matrix:
        """Invert a square matrix on its nonsingular domain, including rational functions over Q(i).

        Returns
        -------
        Matrix
            Matrix inverse carrying any required nonsingularity conditions.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix.diag(2, 3)
        >>> (a @ a.inverse()).to_list() == sr.Matrix.identity(2).to_list()
        True
        """

    def jordan_form(self, /) -> tuple[Matrix, Matrix]:
        """Compute the Jordan form of a matrix whose spectrum splits over the coefficient field.

        Returns
        -------
        tuple[Matrix, Matrix]
            Change-of-basis matrix ``P`` and Jordan form ``J``, with ``self @ P = P @ J``.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[2, 1], [0, 2]])
        >>> p, j = a.jordan_form()
        >>> (a @ p).to_list() == (p @ j).to_list()
        True
        """

    def lu(self, /) -> tuple[Matrix, Matrix, tuple[int, ...]]:
        """Compute an exact LU factorization with row pivoting.

        Returns
        -------
        tuple[Matrix, Matrix, tuple[int, ...]]
            Factors ``L`` and ``U`` and a zero-based row permutation, where row ``i`` of ``L @ U`` comes from row ``permutation[i]`` of the input.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[0, 1], [2, 3]])
        >>> lower, upper, permutation = a.lu()
        >>> (lower @ upper).to_list() == [a.to_list()[i] for i in permutation]
        True
        """

    def nullspace(self, /) -> list[Matrix]:
        """Compute a generic nullspace basis over rational functions with coefficients in Q(i).

        Returns
        -------
        list[Matrix]
            Basis vectors as column matrices.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[1, 1]])
        >>> (v,) = a.nullspace()
        >>> (a @ v).to_list() == [[0]]
        True
        """

    def qr(self, /) -> tuple[Matrix, Matrix]:
        """Compute the exact thin QR decomposition over the reals.

        Returns
        -------
        tuple[Matrix, Matrix]
            Orthonormal-column factor ``Q`` and upper-triangular factor ``R``, with ``self = Q @ R``.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[3, 0], [4, 1]])
        >>> q, r = a.qr()
        >>> (q @ r).to_list() == a.to_list()
        True
        """

    def rank(self, /) -> int:
        """Compute the generic rank over rational functions with coefficients in Q(i).

        Returns
        -------
        int
            Number of pivots.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[1, 2], [2, 4]])
        >>> a.rank()
        1
        """

    def row(self, /, index: int) -> Matrix:
        """Extract a row as a one-row matrix.

        Parameters
        ----------
        index : int
            Zero-based row index; negative indices count from the end.

        Returns
        -------
        Matrix
            Selected row, with the original column order.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[1, 2], [3, 4]])
        >>> a.row(-1).to_list() == [[3, 4]]
        True
        """

    @property
    def rows(self) -> int:
        """Return the number of rows."""

    def rref(self, /) -> tuple[Matrix, tuple[int, ...]]:
        """Reduce over rational functions with coefficients in Q(i) and return the RREF and pivot columns.

        Returns
        -------
        tuple[Matrix, tuple[int, ...]]
            Reduced matrix and the zero-based pivot column indices.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[1, 2], [2, 4]])
        >>> reduced, pivots = a.rref()
        >>> pivots, reduced.to_list() == [[1, 2], [0, 0]]
        ((0,), True)
        """

    @property
    def shape(self) -> tuple[int, int]:
        """Return the number of rows and columns as a tuple."""

    def simplify(self, /, assumptions: _Assumptions | None = None, *, full: bool = False) -> Matrix:
        """Simplify the entries while retaining the matrix source domain.

        Parameters
        ----------
        assumptions : Assumptions, optional
            Additional facts available for all entries.
        full : bool, default=False
            Apply the full simplifier instead of elementary and rational simplification.

        Returns
        -------
        Matrix
            Simplified matrix with the same shape.
        """

    def is_zero(self, /) -> bool:
        """Test whether all entries simplify to zero.

        Returns
        -------
        bool
            Whether all entries are algebraically zero on the source domain.
        """

    @overload
    def subs(self, /, mapping_or_old: Mapping[_SymbolT, ExprLike], **kwargs: ExprLike) -> Matrix: ...
    @overload
    def subs(self, /, mapping_or_old: SymbolLike, new: ExprLike, **kwargs: ExprLike) -> Matrix: ...
    @overload
    def subs(self, /, **kwargs: ExprLike) -> Matrix: ...
    def subs(
        self,
        /,
        mapping_or_old: Mapping[_SymbolT, ExprLike] | SymbolLike | None = None,
        new: ExprLike | None = None,
        **kwargs: ExprLike,
    ) -> Matrix:
        """Substitute symbols in every matrix entry (mapping, pair, or keyword arguments)."""

    def smith_normal_form(self, /) -> tuple[Matrix, Matrix, Matrix]:
        """Compute the Smith normal form of an integer matrix.

        Returns
        -------
        tuple[Matrix, Matrix, Matrix]
            Unimodular factors ``U`` and ``V`` around the diagonal Smith form ``S``, returned as ``(U, S, V)`` with ``U @ self @ V = S``.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[2, 4], [4, 10]])
        >>> u, s, v = a.smith_normal_form()
        >>> (u @ a @ v).to_list() == s.to_list()
        True
        """

    def solve(self, /, rhs: Matrix) -> Matrix:
        """Solve for a unique exact solution over rational functions with coefficients in Q(i).

        Parameters
        ----------
        rhs : Matrix
            Right-hand side with one column per right-hand vector and as many rows as the coefficient matrix.

        Returns
        -------
        Matrix
            Solution ``x`` such that ``self @ x = rhs``.

        Examples
        --------
        >>> import symrs as sr
        >>> a, b = sr.Matrix.diag(2, 3), sr.Matrix([[4], [9]])
        >>> a.solve(b).to_list() == [[2], [3]]
        True
        """

    def to_list(self, /) -> list[list[Expr]]:
        """Return the entries as nested lists in row-major order."""

    def to_latex(self, /) -> str:
        """Render the matrix as a LaTeX ``bmatrix`` environment."""

    def _display_size(self, /) -> int | None: ...
    def _repr_html_(self, /) -> str | None: ...
    def latex(self, /) -> str: ...
    def _repr_latex_(self, /) -> str:
        """Return inline LaTeX math for Jupyter rich display."""

    def __str__(self, /) -> str:
        """Return a readable string representation of the matrix."""

    def __repr__(self, /) -> str:
        """Return a readable representation of the matrix."""

    def to_sympy(self, /) -> Any:
        """Convert the entries to a SymPy matrix without exporting matrix-wide domain restrictions.

        Returns
        -------
        sympy.Matrix
            Matrix with the converted entries.

        Examples
        --------
        >>> import symrs as sr
        >>> import sympy as sp
        >>> sr.Matrix.identity(2).to_sympy() == sp.eye(2)
        True
        """

    def trace(self, /) -> Expr:
        """Sum the diagonal entries of a square matrix.

        Returns
        -------
        Expr
            Trace with the matrix domain restrictions.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[1, 2], [3, 4]])
        >>> a.trace() == 5
        True
        """

    def transpose(self, /) -> Matrix:
        """Transpose the matrix by interchanging its rows and columns.

        Returns
        -------
        Matrix
            Transposed matrix.

        Examples
        --------
        >>> import symrs as sr
        >>> a = sr.Matrix([[1, 2]])
        >>> a.transpose().to_list() == [[1], [2]]
        True
        """

    @staticmethod
    def zeros(rows: int, cols: int | None = None) -> Matrix:
        """Construct an all-zero matrix.

        Parameters
        ----------
        rows : int
            Number of rows.
        cols : int or None, optional
            Number of columns; None produces a square matrix.

        Returns
        -------
        Matrix
            Zero matrix of the requested shape.

        Examples
        --------
        >>> import symrs as sr
        >>> sr.Matrix.zeros(2, 3).shape
        (2, 3)
        """

    def log(self, /) -> Matrix:
        """Compute the exact principal matrix logarithm when supported."""

    def svd(self, /) -> tuple[Matrix, Matrix, Matrix]:
        """Compute the exact singular value decomposition ``(U, Sigma, V)``."""

class NthOrderOdeSolution:
    """Represent the general solution of a constant-coefficient ODE from `dsolve`.

    Examples
    --------
    >>> import symrs as sr
    >>> sol = sr.dsolve([0, 0, 1], 0, "y", "x")
    >>> sol.homogeneous_basis == [1, sr.S("x")]
    True
    """

    @property
    def expr(self) -> Expr:
        """Return the particular solution plus an arbitrary linear combination of the homogeneous basis."""

    @property
    def homogeneous_basis(self) -> list[Expr]:
        """Return a fundamental real basis of the homogeneous equation."""

    @property
    def integration_constants(self) -> list[Expr]:
        """Return fresh arbitrary constant symbols in the same order as the homogeneous basis."""

    @property
    def particular_solution(self) -> Expr:
        """Return one particular solution to the forced equation, or zero for zero forcing."""

class NumericalIntegrator:
    """An adaptive VEGAS importance sampler and integrator for unit cubes or discrete channel trees.

    Construct a grid with ``continuous``, ``discrete``, or ``unit``. A
    discrete selector integrates the sum of its child integrals, not their
    mean. Return unweighted values from callbacks; the integrator applies
    the sampling weights.

    Examples
    --------
    >>> from symrs import NumericalIntegrator
    >>> grid = NumericalIntegrator.unit()
    >>> result = grid.integrate(lambda sample: 3.0, n_iter=2, n_samples=4)
    >>> result.avg, result.err, result.evaluations
    (3.0, 0.0, 8)
    """

    def add_training_samples(
        self, /, samples: Iterable[Sample], values: Iterable[float]
    ) -> IterationEstimate:
        """Accumulate training from a sample batch and estimate its integral.

        Parameters
        ----------
        samples : iterable of Sample
            Samples drawn from the current sampling map.
        values : iterable of float
            One unweighted integrand value per sample, in the same order.

        Returns
        -------
        IterationEstimate
            Mean and estimated standard error after applying sampling weights.

        Notes
        -----
        Call ``update`` to refine the map using the accumulated training.

        Examples
        --------
        >>> from symrs import NumericalIntegrator
        >>> grid = NumericalIntegrator.unit()
        >>> samples = grid.sample(2)
        >>> estimate = grid.add_training_samples(samples, [3.0, 3.0])
        >>> estimate.avg, estimate.err, estimate.evaluations
        (3.0, 0.0, 2)
        """

    @staticmethod
    def continuous(dims: int, bins: int = 64) -> NumericalIntegrator:
        """Create a uniformly initialized importance map on a unit cube.

        Parameters
        ----------
        dims : int
            Positive number of continuous dimensions.
        bins : int, optional
            Positive initial bin count per dimension; defaults to 64.

        Returns
        -------
        NumericalIntegrator
            The new sampling grid.

        Examples
        --------
        >>> from symrs import NumericalIntegrator
        >>> grid = NumericalIntegrator.continuous(1)
        >>> sample, = grid.sample(1, seed=7)
        >>> len(sample.c), sample.d, sample.weight
        (1, [], 1.0)
        """

    @staticmethod
    def discrete(bins: int | Iterable[NumericalIntegrator]) -> NumericalIntegrator:
        """Create a discrete selector with initially uniform channel probabilities.

        Parameters
        ----------
        bins : int or iterable of NumericalIntegrator
            Positive channel count, creating unit leaves, or child integrators
            in channel order. Child maps are copied without pending training.

        Returns
        -------
        NumericalIntegrator
            The new sampling grid.

        Notes
        -----
        The integral is the sum of the integrals of the channels.

        Examples
        --------
        >>> from symrs import NumericalIntegrator
        >>> grid = NumericalIntegrator.discrete(3)
        >>> result = grid.integrate(lambda sample: 2.0, n_iter=1, n_samples=30)
        >>> result.avg
        6.0
        """

    def export_grid(self, /) -> bytes:
        """Serialize the current grid and integration state to a versioned snapshot.

        Returns
        -------
        bytes
            A snapshot accepted by ``NumericalIntegrator.import_grid()``.

        Notes
        -----
        The snapshot includes pending training and the integration RNG state,
        but not the separate manual sampling stream or past results.

        Examples
        --------
        >>> from symrs import NumericalIntegrator
        >>> grid = NumericalIntegrator.continuous(1)
        >>> snapshot = grid.export_grid()
        >>> isinstance(snapshot, bytes)
        True
        """

    @staticmethod
    def import_grid(data: Sequence[int]) -> NumericalIntegrator:
        """Restore a VEGAS grid from an exported snapshot.

        Parameters
        ----------
        data : sequence of int
            Snapshot bytes from ``export_grid``.

        Returns
        -------
        NumericalIntegrator
            Restored grid with its pending training and integration RNG state.

        Examples
        --------
        >>> from symrs import NumericalIntegrator
        >>> grid = NumericalIntegrator.continuous(1)
        >>> restored = NumericalIntegrator.import_grid(grid.export_grid())
        >>> restored.export_grid() == grid.export_grid()
        True
        """

    def integrate(
        self,
        /,
        integrand: Callable[[Sample], float],
        n_iter: int = 8,
        n_samples: int = 10000,
        damping: float = 1.5,
    ) -> VegasResult:
        """Estimate an integral and refine the importance map between iterations.

        Parameters
        ----------
        integrand : callable
            Function accepting a ``Sample`` and returning an unweighted value.
        n_iter : int, optional
            Positive number of iterations; defaults to 8.
        n_samples : int, optional
            Number of samples per iteration, at least two; defaults to 10000.
        damping : float, optional
            Nonnegative, finite adaptation strength; zero clears training
            without changing the map. Defaults to 1.5.

        Returns
        -------
        VegasResult
            Combined integral estimate, standard error, and chi-squared statistics.

        Examples
        --------
        >>> from symrs import NumericalIntegrator
        >>> grid = NumericalIntegrator.unit()
        >>> result = grid.integrate(lambda sample: 3.0, n_iter=2, n_samples=4)
        >>> result.avg, result.err, result.evaluations
        (3.0, 0.0, 8)
        """

    def merge(self, /, other: NumericalIntegrator) -> None:
        """Merge pending training from another grid without changing the sampling map.

        Parameters
        ----------
        other : NumericalIntegrator
            Grid with the same sampling map and independent pending training.

        Returns
        -------
        None
            This method modifies the current integrator in place.

        Notes
        -----
        Neither grid's random stream is advanced. Start workers from a
        snapshot with no pending training so observations are not counted twice.

        Examples
        --------
        >>> from symrs import NumericalIntegrator
        >>> grid = NumericalIntegrator.continuous(1)
        >>> worker = grid.with_seed(7)
        >>> samples = worker.sample(2)
        >>> _ = worker.add_training_samples(samples, [sample.c[0] for sample in samples])
        >>> grid.merge(worker)
        >>> grid.update()
        """

    def sample(self, /, n_samples: int, seed: int | None = None) -> list[Sample]:
        """Draw samples from the current map without training it.

        Parameters
        ----------
        n_samples : int
            Number of samples to draw.
        seed : int or None, optional
            An explicit unsigned 64-bit seed starts a repeatable local draw;
            ``None`` advances this integrator's manual sampling stream.

        Returns
        -------
        list of Sample
            Draws containing coordinates, channel paths, and sampling weights.

        Examples
        --------
        >>> from symrs import NumericalIntegrator
        >>> grid = NumericalIntegrator.continuous(1)
        >>> first, = grid.sample(1, seed=7)
        >>> second, = grid.sample(1, seed=7)
        >>> first.c == second.c
        True
        """

    @staticmethod
    def unit() -> NumericalIntegrator:
        """Create a leaf with no coordinates and unit sampling weight.

        Returns
        -------
        NumericalIntegrator
            The new sampling grid.

        Examples
        --------
        >>> from symrs import NumericalIntegrator
        >>> grid = NumericalIntegrator.unit()
        >>> sample, = grid.sample(1)
        >>> sample.c, sample.d, sample.weight
        ([], [], 1.0)
        """

    def update(self, /, damping: float = 1.5) -> None:
        """Refine the importance map from pending training and clear that training.

        Parameters
        ----------
        damping : float, optional
            Nonnegative, finite adaptation strength; zero clears training
            without changing the map. Defaults to 1.5.

        Returns
        -------
        None
            This method modifies the current integrator in place.

        Examples
        --------
        >>> from symrs import NumericalIntegrator
        >>> grid = NumericalIntegrator.continuous(1)
        >>> samples = grid.sample(32, seed=7)
        >>> _ = grid.add_training_samples(samples, [sample.c[0] for sample in samples])
        >>> grid.update()
        """

    def with_seed(self, /, seed: int) -> NumericalIntegrator:
        """Copy the grid and reseed both integration and default manual sampling.

        Parameters
        ----------
        seed : int
            Unsigned 64-bit random seed.

        Returns
        -------
        NumericalIntegrator
            A seeded copy with the same sampling map and pending training.

        Examples
        --------
        >>> from symrs import NumericalIntegrator
        >>> grid = NumericalIntegrator.continuous(1)
        >>> a, = grid.with_seed(7).sample(1)
        >>> b, = grid.with_seed(7).sample(1)
        >>> a.c == b.c
        True
        """

class OdePowerSeriesSolution:
    """Represent a truncated power-series basis for a second-order ODE from `ode_series`.

    Examples
    --------
    >>> import symrs as sr
    >>> sol = sr.ode_series([0, 0, 1], "x", 0, 4)
    >>> sol.basis == [1, sr.S("x")]
    True
    """

    @property
    def base_exponents(self) -> list[Expr]:
        """Return the indicial exponents in basis order, with the upper and lower nonreal root labeling the real and imaginary modes respectively when applicable."""

    @property
    def basis(self) -> list[Expr]:
        """Return the two truncated basis expressions without a remainder term."""

class OdeSolution:
    """Represent a first-order ODE solution with its residual and domain information.

    Obtain a solution from `dsolve`.

    Examples
    --------
    >>> import symrs as sr
    >>> x, y = sr.S("x"), sr.S("y")
    >>> sol = sr.dsolve(x, y, x, y)
    >>> sol.verify(), sol.singular_points == [0]
    (True, True)
    """

    @property
    def domain_conditions(self) -> list[str]:
        """Return human-readable restrictions on the solution domain."""

    @property
    def expr(self) -> Expr:
        """Return the explicit symbolic solution for the dependent variable."""

    @property
    def initial_condition(self) -> tuple[Expr, Expr] | None:
        """Return the initial point and value, or None for a general solution."""

    @property
    def residual(self) -> Expr:
        """Return the exact residual of the differential equation on the solution."""

    @property
    def singular_points(self) -> list[Expr]:
        """Return the singular points identified by the solver."""

    def verify(self, /) -> bool:
        """Recompute the first-order ODE residual and check that it vanishes on the solution domain.

        Returns
        -------
        bool
            Whether the residual vanishes.

        Examples
        --------
        >>> import symrs as sr
        >>> x, y = sr.S("x"), sr.S("y")
        >>> sol = sr.dsolve(x, y, x, y)
        >>> sol.verify()
        True
        """

class ParseMode:
    """Select the input notation used to parse a symbolic expression.

    Attributes
    ----------
    Mathematica : ParseMode
        Mathematica input syntax.
    Standard : ParseMode
        SymRS standard input syntax.

    Examples
    --------
    >>> import symrs as sr
    >>> sr.parse("Sin[x]", mode=sr.ParseMode.Mathematica) == sr.sin(sr.S("x"))
    True
    """

    Mathematica: ParseMode
    Standard: ParseMode
    def __int__(self, /) -> int:
        """Return the integer discriminant of this parse mode."""

class PatternRestriction:
    """Constrain which wildcard bindings a symbolic pattern may accept.

    Combine restrictions with ``&`` for conjunction, ``|`` for disjunction, or ``~`` for negation.

    Examples
    --------
    >>> import symrs as sr
    >>> wild = sr.S("item_")
    >>> only_two = sr.PatternRestriction.req_matches(lambda m: m[wild] == 2)
    >>> sr.E("f(1,2)").replace(wild, 0, only_two) == sr.E("f(1,0)")
    True
    """

    def __and__(self, value: PatternRestriction, /) -> PatternRestriction:
        """Require both restrictions to accept a match."""

    def __invert__(self, /) -> PatternRestriction:
        """Negate this restriction."""

    def __or__(self, value: PatternRestriction, /) -> PatternRestriction:
        """Require at least one of the restrictions to accept a match."""

    @staticmethod
    def req_matches(callback: Callable[[dict[Expr, Expr]], bool | None]) -> PatternRestriction:
        """Create a restriction that calls a predicate with the current wildcard bindings.

        Parameters
        ----------
        callback : callable
            Receives a dict from wildcard expressions to bound expressions; a match is accepted only when the callback returns True.

        Returns
        -------
        PatternRestriction
            Deferred restriction evaluated during matching.

        Examples
        --------
        >>> import symrs as sr
        >>> wild = sr.S("item_")
        >>> only_two = sr.PatternRestriction.req_matches(lambda m: m[wild] == 2)
        >>> sr.E("f(1,2)").replace(wild, 0, only_two) == sr.E("f(1,0)")
        True
        """

class PdeSolution:
    """Represent a first-order transport PDE solution with its residual and certified initial profile.

    Obtain a solution from `pdsolve`.

    Examples
    --------
    >>> import symrs as sr
    >>> x, t, u = sr.S("x"), sr.S("t"), sr.S("u")
    >>> sol = sr.pdsolve(x, t, u, 2, 1, 3*u, 5, 7)
    >>> sol.initial_condition[0] == 0, sol.verify()
    (True, True)
    """

    @property
    def domain_conditions(self) -> list[str]:
        """Return human-readable restrictions on the solution domain."""

    @property
    def expr(self) -> Expr:
        """Return the explicit symbolic solution in the spatial and temporal variables."""

    @property
    def initial_condition(self) -> tuple[Expr, Expr]:
        """Return the initial time and spatial profile as a tuple."""

    @property
    def initial_velocity(self) -> Expr | None:
        """Return the initial time-derivative profile for second-order PDEs, if present."""

    @property
    def residual(self) -> Expr:
        """Return the exact residual of the PDE on the solution."""

    def verify(self, /) -> bool:
        """Recompute the PDE residual and check that it vanishes.

        Returns
        -------
        bool
            Whether the residual vanishes.

        Examples
        --------
        >>> import symrs as sr
        >>> x, t, u = sr.S("x"), sr.S("t"), sr.S("u")
        >>> sol = sr.pdsolve(x, t, u, 2, 1, 3*u, 5, 7)
        >>> sol.verify()
        True
        """

class Piecewise:
    """Represent an ordered real piecewise expression with optional default branch."""

    def __new__(
        cls,
        branches: Sequence[tuple[Expr, str, Expr, Expr]],
        default: Expr | None = None,
    ) -> Piecewise: ...
    def eval_f64(self, /, environment: Mapping[str, float]) -> float: ...
    def _sympy_branches(self, /) -> list[tuple[Expr, str, Expr, Expr]]: ...
    def _sympy_default(self, /) -> Expr | None: ...
    def _repr_latex_(self, /) -> str: ...

class PointSymmetry:
    """Represent the ODE point generator ``xi*d/dx + eta*d/dy``.

    Parameters
    ----------
    xi, eta : exact expression
        Infinitesimals in the independent and dependent directions.
    """

    def __init__(self, /, xi: _OdeScalar, eta: _OdeScalar) -> None: ...

    @property
    def xi(self) -> Expr:
        """The coefficient of ``d/dx``."""

    @property
    def eta(self) -> Expr:
        """The coefficient of ``d/dy``."""
    def _repr_latex_(self, /) -> str: ...

class Polynomial:
    """Represent a sparse polynomial with exact rational coefficients in a declared variable ring.

    Create instances with `polynomial` or `Expr.to_polynomial`.

    Examples
    --------
    >>> import symrs as sr
    >>> p = sr.polynomial("x^2 + 3*x + 1", ["x"])
    >>> p.degree("x"), p.term_count
    (2, 3)
    """

    def __add__(self, value: Polynomial, /) -> Polynomial:
        """Add the exact coefficients of like monomials."""

    def __eq__(self, value: object, /) -> bool:
        """Return whether another polynomial has identical coefficients and ring."""

    def __hash__(self, /) -> int:
        """Return a hash consistent with exact polynomial equality."""

    def __ne__(self, value: object, /) -> bool:
        """Return whether another polynomial differs."""

    def __mul__(self, value: Polynomial, /) -> Polynomial:
        """Multiply two exact rational-coefficient polynomials."""

    def __neg__(self, /) -> Polynomial:
        """Negate each polynomial coefficient."""

    def __sub__(self, value: Polynomial, /) -> Polynomial:
        """Subtract the exact coefficients of like monomials."""

    def _display_size(self, /) -> int | None: ...
    def _repr_html_(self, /) -> str | None: ...
    def latex(self, /) -> str: ...
    def to_latex(self, /) -> str: ...
    def _repr_latex_(self, /) -> str:
        """Render the polynomial as LaTeX for rich display."""

    def as_dict(self, /) -> dict[tuple[int, ...], Expr]:
        """Return a mapping from exponent tuples (in ring order) to exact coefficients."""

    def coeff(self, /, variable: SymbolLike, power: int = 1) -> Expr:
        """Extract the exact polynomial coefficient of ``variable**power``."""

    def degree(self, /, variable: SymbolLike | None = None) -> int | None:
        """Return the degree in a specified variable.

        Parameters
        ----------
        variable : SymbolLike
            Variable to measure.

        Returns
        -------
        int or None
            Largest exponent, or None for the zero polynomial or a variable outside the declared ring.

        Examples
        --------
        >>> import symrs as sr
        >>> p = sr.polynomial("x^2 + x*y^3", ["y", "x"])
        >>> p.degree("x"), p.degree("y"), p.degree("z")
        (2, 3, None)
        """

    def diff(self, /, variable: SymbolLike, order: int = 1) -> Polynomial:
        """Differentiate the polynomial with respect to a variable.

        Parameters
        ----------
        variable : SymbolLike
            Variable of differentiation.

        Returns
        -------
        Polynomial
            Exact derivative in the same declared ring.

        Examples
        --------
        >>> import symrs as sr
        >>> p = sr.polynomial("x^3 + 2*x", ["x"])
        >>> p.diff("x").to_expr() == sr.E("3*x^2 + 2")
        True
        """

    def terms(self, /) -> list[tuple[tuple[int, ...], Expr]]:
        """Return ``(exponents, coefficient)`` pairs in declared ring variable order."""

    def div_exact(self, /, other: Polynomial) -> Polynomial:
        """Divide by another polynomial exactly.

        Parameters
        ----------
        other : Polynomial
            Nonzero divisor.

        Returns
        -------
        Polynomial
            Exact quotient in the dividend's declared ring.

        Raises
        ------
        ValueError
            The divisor is zero or the division has a nonzero remainder.

        Examples
        --------
        >>> import symrs as sr
        >>> p = sr.polynomial("x^2 - 1", ["x"])
        >>> d = sr.polynomial("x-1", ["x"])
        >>> p.div_exact(d).to_expr() == sr.E("x+1")
        True
        """

    def factor(self, /, extension: ExtensionLike | None = None) -> Expr:
        """Factor the polynomial over the rationals or supplied algebraic extensions.

        Parameters
        ----------
        extension : ExtensionLike or None, optional
            Algebraic extension description; None factors over the rationals.

        Returns
        -------
        Expr
            Exact symbolic product of factors.

        Examples
        --------
        >>> import symrs as sr
        >>> p = sr.polynomial("x^2 - 1", ["x"])
        >>> p.factor() == sr.E("(x - 1)*(x + 1)")
        True
        """

    def gcd(self, /, other: Polynomial) -> Polynomial:
        """Compute the monic greatest common divisor.

        Parameters
        ----------
        other : Polynomial
            Second polynomial.

        Returns
        -------
        Polynomial
            Monic greatest common divisor, or zero when both inputs are zero.

        Examples
        --------
        >>> import symrs as sr
        >>> p = sr.polynomial("x^2 - 1", ["x"])
        >>> q = sr.polynomial("(x-1)^2", ["x"])
        >>> p.gcd(q).to_expr() == sr.E("x-1")
        True
        """

    @property
    def term_count(self) -> int:
        """Return the number of terms with nonzero coefficients."""

    def to_expr(self, /) -> Expr:
        """Convert the polynomial to an exact symbolic expression.

        Returns
        -------
        Expr
            Expression equal to the polynomial.

        Examples
        --------
        >>> import symrs as sr
        >>> p = sr.polynomial("x^2 - 1", ["x"])
        >>> p.to_expr() == sr.E("x^2 - 1")
        True
        """

    @property
    def variables(self) -> list[str]:
        """Return the declared variable names in ring order."""

class PrintMode:
    """Select the output notation used to format a symbolic expression.

    Attributes
    ----------
    Latex : PrintMode
        LaTeX notation.
    MathML : PrintMode
        MathML markup.
    Mathematica : PrintMode
        Mathematica syntax.
    Symrs : PrintMode
        SymRS standard notation.

    Examples
    --------
    >>> import symrs as sr
    >>> sr.E("x^2").format(mode=sr.PrintMode.MathML).startswith("<math")
    True
    """

    Latex: PrintMode
    MathML: PrintMode
    Mathematica: PrintMode
    Symrs: PrintMode
    def __int__(self, /) -> int:
        """Return the integer discriminant of this print mode."""

class RationalPolynomial:
    """Represent an exact quotient of polynomials normalized to a monic denominator.

    Construction cancels common factors; arithmetic also returns normalized rational polynomials.

    Parameters
    ----------
    numerator : Polynomial
        Polynomial dividend.
    denominator : Polynomial
        Nonzero polynomial divisor.

    Examples
    --------
    >>> import symrs as sr
    >>> p, q = sr.polynomial("x^2-1"), sr.polynomial("x-1")
    >>> r = sr.RationalPolynomial(p, q)
    >>> r.numerator.to_expr() == sr.E("x+1"), r.denominator.to_expr() == 1
    (True, True)
    """

    def __init__(self, numerator: Polynomial, denominator: Polynomial) -> None:
        """Construct a normalized rational polynomial from a numerator and a nonzero denominator."""

    def __add__(self, value: RationalPolynomial | RationalLike, /) -> RationalPolynomial:
        """Add a rational polynomial or exact rational scalar to this quotient."""

    def __eq__(self, value: object, /) -> bool:
        """Return whether another rational polynomial represents the same normalized quotient."""

    def __ne__(self, value: object, /) -> bool:
        """Return whether another rational polynomial differs."""

    def __hash__(self, /) -> int:
        """Return a hash consistent with normalized rational-polynomial equality."""

    def __mul__(self, value: RationalPolynomial | RationalLike, /) -> RationalPolynomial:
        """Multiply this quotient by a rational polynomial or exact rational scalar."""

    def __neg__(self, /) -> RationalPolynomial:
        """Negate the rational polynomial."""

    def __pow__(self, value: int, mod: None = None, /) -> RationalPolynomial:
        """Raise the rational polynomial to an integer power, including negative powers for nonzero values."""

    def __radd__(self, value: RationalPolynomial | RationalLike, /) -> RationalPolynomial:
        """Add this quotient to a rational polynomial or exact scalar on the left."""

    def __rmul__(self, value: RationalPolynomial | RationalLike, /) -> RationalPolynomial:
        """Multiply a rational polynomial or exact scalar on the left by this quotient."""

    def __rsub__(self, value: RationalPolynomial | RationalLike, /) -> RationalPolynomial:
        """Subtract this quotient from a rational polynomial or exact scalar on the left."""

    def __rtruediv__(self, value: RationalPolynomial | RationalLike, /) -> RationalPolynomial:
        """Divide a rational polynomial or exact scalar on the left by this nonzero quotient."""

    def __sub__(self, value: RationalPolynomial | RationalLike, /) -> RationalPolynomial:
        """Subtract a rational polynomial or exact scalar from this quotient."""

    def __truediv__(self, value: RationalPolynomial | RationalLike, /) -> RationalPolynomial:
        """Divide this quotient by a nonzero rational polynomial or exact scalar."""

    def _display_size(self, /) -> int | None: ...
    def _repr_html_(self, /) -> str | None: ...
    def latex(self, /) -> str: ...
    def to_latex(self, /) -> str: ...
    def _repr_latex_(self, /) -> str:
        """Render the rational polynomial as LaTeX for rich display."""

    def cancel(self, /) -> RationalPolynomial:
        """Return the normalized rational polynomial with common factors canceled.

        Returns
        -------
        RationalPolynomial
            Normalized value, unchanged if it is already reduced.

        Examples
        --------
        >>> import symrs as sr
        >>> r = sr.RationalPolynomial.parse("(x^2-1)/(x-1)", ["x"])
        >>> r.cancel().denominator.to_expr() == 1
        True
        """

    @property
    def denominator(self) -> Polynomial:
        """Return the canonical monic denominator."""

    @property
    def numerator(self) -> Polynomial:
        """Return the canonical numerator."""

    @staticmethod
    def parse(text: str, vars: Iterable[SymbolLike]) -> RationalPolynomial:
        """Parse a rational polynomial from SymRS expression syntax.

        Parameters
        ----------
        text : str
            Expression to parse.
        vars : iterable of SymbolLike
            Declared variables, covering all symbols in the expression.

        Returns
        -------
        RationalPolynomial
            Normalized exact quotient.

        Examples
        --------
        >>> import symrs as sr
        >>> r = sr.RationalPolynomial.parse("1/(x+1)", ["x"])
        >>> r.denominator.to_expr() == sr.E("x+1")
        True
        """

    @staticmethod
    def parse_batch(texts: Iterable[str], vars: Iterable[SymbolLike]) -> list[RationalPolynomial]:
        """Parse and reduce rational functions in input order without holding the GIL.

        Parameters
        ----------
        texts : iterable of str
            Expressions in the same syntax as `parse`.
        vars : iterable of SymbolLike
            Distinct variables covering all input expressions, in the desired order.

        Returns
        -------
        list of RationalPolynomial
            Normalized quotients in input order, or an empty list for no inputs.

        Raises
        ------
        TypeError
            An item is not a string.
        ValueError
            Variables are duplicated, or parsing or reduction fails. Errors for
            individual expressions include the zero-based index in ``texts``.

        Examples
        --------
        >>> import symrs as sr
        >>> a, b = sr.RationalPolynomial.parse_batch(["(x^2-1)/(x-1)", "1/x"], ["x"])
        >>> a.to_expr() == sr.E("x+1") and b.denominator.to_expr() == sr.E("x")
        True
        """

    def to_expr(self, /) -> Expr:
        """Convert the canonical quotient to an exact symbolic expression.

        Returns
        -------
        Expr
            Expression representing the normalized rational polynomial.

        Examples
        --------
        >>> import symrs as sr
        >>> r = sr.RationalPolynomial.parse("1/(x+1)", ["x"])
        >>> r.to_expr() == sr.E("1/(x+1)")
        True
        """

    @property
    def variables(self) -> list[str]:
        """Return the declared variable names in order."""

class RealRoot:
    """Represent an exact real algebraic root together with a certified rational interval.

    Use `real_roots` to isolate the distinct real roots of a rational polynomial.

    Examples
    --------
    >>> import symrs as sr
    >>> root = sr.real_roots(sr.E("(x-2)^3"), "x")[0]
    >>> float(root), root.multiplicity
    (2.0, 3)
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __float__(self, /) -> float:
        """Approximate the root as a Python float, raising OverflowError if it is outside the float range."""

    def approx(self, /, digits: int = 15) -> Float:
        """Approximate the real root at the requested decimal precision.

        Parameters
        ----------
        digits : int, default 15
            Decimal precision, from 1 to 1000.

        Returns
        -------
        Float
            Decimal approximation of the root.

        Examples
        --------
        >>> import symrs as sr
        >>> root = sr.real_roots(sr.E("x^2 - 2"), "x")[1]
        >>> round(float(root.approx(20)), 6)
        1.414214
        """

    @property
    def interval(self) -> tuple[Fraction, Fraction]:
        """Return the rational endpoints of the certified isolating interval."""

    @property
    def multiplicity(self) -> int | None:
        """Return the root multiplicity in the input polynomial when known."""

class Replacement:
    """Store a pattern and its replacement for a symbolic rewrite.

    Parameters
    ----------
    pattern : object
        Pattern object to match.
    replacement : object
        Replacement object to use for a match.

    Examples
    --------
    >>> import symrs as sr
    >>> rule = sr.Replacement(sr.S("x"), sr.S("y"))
    >>> rule.replacement == sr.S("y")
    True
    """

    def __init__(self, pattern: object, replacement: object) -> None:
        """Store the supplied pattern and replacement objects without converting them."""

    @property
    def pattern(self) -> object:
        """Return the stored pattern object."""

    @property
    def replacement(self) -> object:
        """Return the stored replacement object."""

class Sample:
    """A draw from a VEGAS importance map with coordinates, a channel path, and a weight.

    Examples
    --------
    >>> from symrs import NumericalIntegrator
    >>> grid = NumericalIntegrator.unit()
    >>> draw, = grid.sample(1)
    >>> draw.c, draw.d, draw.weight
    ([], [], 1.0)
    """

    @property
    def c(self) -> list[float]:
        """Continuous coordinates in the selected leaf's unit cube."""

    @property
    def d(self) -> list[int]:
        """Zero-based channel indices along the path from the root to the selected leaf."""

    @property
    def weight(self) -> float:
        """Inverse sampling density at this draw, relative to Lebesgue and counting measure."""

class SecondOrderOdeSolution:
    """Represent a certified solution of a second-order ODE with optional initial data.

    Obtain a result from `dsolve`.

    Examples
    --------
    >>> import symrs as sr
    >>> sol = sr.dsolve("x", 1, 0, -2, point=0, value=3, derivative=1)
    >>> len(sol.residuals), sol.verify()
    (3, True)
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    @property
    def domain_conditions(self) -> list[str]:
        """Return human-readable restrictions on the solution domain."""

    @property
    def expr(self) -> Expr:
        """Return the certified solution expression in the independent variable."""

    @property
    def initial_residuals(self) -> list[Expr] | None:
        """Return the exact residuals of the initial value and first derivative, or None for a general solution."""

    @property
    def residual(self) -> Expr:
        """Return the exact residual of the differential equation on the solution."""

    @property
    def residuals(self) -> list[Expr]:
        """Return the equation residual followed by any initial value and derivative residuals."""

    def verify(self, /) -> bool:
        """Check that the exact equation residual and any initial-condition residuals vanish.

        Returns
        -------
        bool
            Whether every applicable residual is zero.

        Examples
        --------
        >>> import symrs as sr
        >>> sol = sr.dsolve("x", 1, 0, -2, point=0, value=3, derivative=1)
        >>> sol.verify()
        True
        """

class StepOverview:
    """A human-readable account of how an antiderivative was obtained.

    Examples
    --------
    >>> from symrs import E
    >>> _, overview, steps = E("x/(x + 1)").integrate_with_steps("x")
    >>> len(overview) == len(steps) and overview.steps == steps
    True
    """

    def __len__(self, /) -> int:
        """Return the number of recorded derivation steps."""

    def _repr_latex_(self, /) -> str:
        """Return a LaTeX rendering of the derivation for notebook display."""

    @property
    def steps(self) -> list[str]:
        """Derivation steps in the order they were recorded."""

    @property
    def summary(self) -> str:
        """One-line description of the integration method used."""

    @property
    def title(self) -> str:
        """Short title of the derivation."""

class SubEvaluator:
    """A separately lowered sub-function retained by an evaluator.

    Examples
    --------
    >>> from symrs import E, FunctionDefinition
    >>> definition = FunctionDefinition("f", ["t"], E("2*t + 1"), inlining="never")
    >>> evaluator = E("f(x)").evaluator(["x"], functions=[definition])
    >>> sub = evaluator.sub_evaluators[0]
    >>> sub.function
    'f'
    >>> result = sub.evaluator.evaluate([[3.0]])
    >>> float(result[0][0])
    7.0
    """

    @property
    def evaluator(self) -> Evaluator:
        """A runnable evaluator for the sub-function body in parameter order."""

    @property
    def function(self) -> str:
        """Declared name of the sub-function."""

    @property
    def tags(self) -> list[str]:
        """Free-form tags attached to the sub-function."""

class SymbolAttribute:
    """Identify a built-in property of a symbol or function head.

    Attributes
    ----------
    Antisymmetric : SymbolAttribute
        Permuting arguments contributes the sign of the permutation; repeated arguments give zero.
    Cyclesymmetric : SymbolAttribute
        Cyclic rotations of the argument list are equivalent.
    Flat : SymbolAttribute
        Nested calls with the same head are flattened.
    Integer : SymbolAttribute
        Marks the symbol as integral.
    Linear : SymbolAttribute
        The function is linear in each argument.
    Positive : SymbolAttribute
        Marks the symbol as positive.
    Real : SymbolAttribute
        Marks the symbol as real.
    Scalar : SymbolAttribute
        The symbol can be factored out of linear function arguments.
    Symmetric : SymbolAttribute
        Permuting arguments leaves the function value unchanged.

    Examples
    --------
    >>> from symrs import SymbolAttribute, SymbolAttributes
    >>> SymbolAttribute.Symmetric in SymbolAttributes("symmetric")
    True
    """

    Antisymmetric: SymbolAttribute
    Cyclesymmetric: SymbolAttribute
    Flat: SymbolAttribute
    Integer: SymbolAttribute
    Linear: SymbolAttribute
    Positive: SymbolAttribute
    Real: SymbolAttribute
    Scalar: SymbolAttribute
    Symmetric: SymbolAttribute
    def __int__(self, /) -> int:
        """Return the integer value of the attribute enumerator."""

class SymbolAttributes:
    """Represent a set of built-in symbol attributes.

    Use ``|`` and ``&`` to make a union or intersection without modifying either
    operand.

    Parameters
    ----------
    attributes : SymbolAttributes, SymbolAttribute, str, or iterable, optional
        An existing set, one attribute or name, or an iterable of either.
        Defaults to the empty set.

    Examples
    --------
    >>> from symrs import SymbolAttribute, SymbolAttributes
    >>> attributes = SymbolAttributes(["real", "positive"])
    >>> len(attributes & "real")
    1
    >>> SymbolAttribute.Positive in attributes
    True
    """

    def __init__(self, attributes: _AttributesLike | None = None) -> None:
        """Initialize the set from attribute values or names, or start empty."""

    def __and__(self, value: _AttributesLike, /) -> SymbolAttributes:
        """Return the intersection with another set of attributes."""

    def __contains__(self, key: _AttributeLike, /) -> bool:
        """Test whether the attribute value or name is in the set."""

    def __eq__(self, value: object, /) -> bool:
        """Return whether another attribute set contains the same attributes."""

    def __ne__(self, value: object, /) -> bool:
        """Return whether another attribute set contains different attributes."""

    def __iter__(self, /) -> Iterator[SymbolAttribute]:
        """Iterate over attribute values in declaration order."""

    def __len__(self, /) -> int:
        """Return the number of distinct attributes in the set."""

    def __or__(self, value: _AttributesLike, /) -> SymbolAttributes:
        """Return the union with another set of attributes."""

    @staticmethod
    def all() -> SymbolAttributes:
        """Return the set containing every built-in symbol attribute."""

    def contains(self, /, attribute: _AttributeLike) -> bool:
        """Test whether the set includes a specified attribute.

        Parameters
        ----------
        attribute : SymbolAttribute or str
            Enum value or attribute name.

        Returns
        -------
        bool

        Examples
        --------
        >>> from symrs import SymbolAttributes
        >>> SymbolAttributes("real").contains("integer")
        False
        """

    @staticmethod
    def empty() -> SymbolAttributes:
        """Return an empty attribute set."""

    def is_empty(self, /) -> bool:
        """Return whether the set has no attributes."""

class SymbolRegistry:
    """Manage symbol attributes, aliases, tags, and namespace lookup.

    A registry is independent of the package's global symbol metadata.
    Use ``canonicalize`` to apply its naming and structural rules to an expression.

    Parameters
    ----------
    namespaces : iterable of str, optional
        Default namespaces in search order; the first qualifies new unqualified names.

    Examples
    --------
    >>> from symrs import S, SymbolRegistry
    >>> registry = SymbolRegistry(["physics"])
    >>> registry.register("mass", positive=True, aliases="m")
    >>> registry.canonical_name("m")
    'physics::mass'
    >>> registry.canonicalize(S("m")) == S("physics::mass")
    True
    """

    def __init__(self, namespaces: Iterable[str] | None = None) -> None:
        """Create an empty registry with optional default namespaces in lookup order."""

    def __len__(self, /) -> int:
        """Return the number of canonical entries, excluding aliases."""

    def add_default_namespace(self, /, namespace: str) -> None:
        """Append a nonempty namespace to the lookup order if it is not already present."""

    def add_tag(self, /, name: str, tag: str) -> None:
        """Attach an exact tag, registering the symbol if necessary.

        Parameters
        ----------
        name : str
            Qualified or unqualified symbol or function name.
        tag : str
            Exact, case-sensitive tag.
        """

    def add_tags(self, /, name: str, tags: str | Iterable[str]) -> None:
        """Attach one or more exact tags, registering the symbol if necessary.

        Parameters
        ----------
        name : str
            Qualified or unqualified symbol or function name.
        tags : str or iterable of str
            One tag or a collection of case-sensitive tags.

        Examples
        --------
        >>> from symrs import SymbolRegistry
        >>> registry = SymbolRegistry()
        >>> registry.add_tags("mass", ["parameter", "kinematic"])
        >>> registry.has_tag("mass", "kinematic")
        True
        """

    def alias(self, /, alias: str, canonical: str) -> None:
        """Add an alternate name for a canonical symbol.

        Parameters
        ----------
        alias : str
            Alternate name; if unqualified it takes the canonical symbol's namespace.
        canonical : str
            Target name, resolved through existing entries and aliases where possible.

        Examples
        --------
        >>> from symrs import SymbolRegistry
        >>> registry = SymbolRegistry(["physics"])
        >>> registry.register("mass")
        >>> registry.alias("m", "mass")
        >>> registry.canonical_name("m")
        'physics::mass'
        """

    def attributes(self, /, name: str) -> SymbolAttributes:
        """Return the attribute set for a resolved name, or an empty set for an unknown name.

        Parameters
        ----------
        name : str
            Qualified or unqualified symbol or function name.

        Returns
        -------
        SymbolAttributes

        Examples
        --------
        >>> from symrs import SymbolRegistry
        >>> registry = SymbolRegistry()
        >>> registry.register("f", linear=True)
        >>> registry.attributes("f").contains("linear")
        True
        """

    def canonical_name(self, /, name: str) -> str:
        """Resolve aliases and namespace lookup to a canonical name.

        Parameters
        ----------
        name : str
            Qualified or unqualified symbol or function name.

        Returns
        -------
        str
            Canonical name, or the input unchanged if it cannot be resolved.

        Examples
        --------
        >>> from symrs import SymbolRegistry
        >>> registry = SymbolRegistry(["geometry"])
        >>> registry.register("metric")
        >>> registry.canonical_name("metric")
        'geometry::metric'
        """

    def canonicalize(self, /, expression: ExprLike) -> Expr:
        """Resolve symbol and function names and apply registered structural attributes.

        Parameters
        ----------
        expression : Expr, int, or fractions.Fraction
            Expression to canonicalize with this registry.

        Returns
        -------
        Expr
            Rewritten expression with its domain constraints preserved.

        Examples
        --------
        >>> from symrs import Expr, SymbolRegistry
        >>> registry = SymbolRegistry()
        >>> registry.register("f", symmetric=True)
        >>> registry.canonicalize(Expr("f(y,x)")) == Expr("f(x,y)")
        True
        """

    def clear_default_namespace(self, /) -> None:
        """Clear the default namespace search list without changing registered names."""

    @property
    def default_namespace(self) -> str | None:
        """The first default namespace, or ``None`` if none are configured."""

    @property
    def default_namespaces(self) -> list[str]:
        """A list of the configured default namespaces in lookup order."""

    def has_tag(self, /, name: str, tag: str) -> bool:
        """Test whether the resolved symbol carries an exact tag.

        Parameters
        ----------
        name : str
            Qualified or unqualified symbol or function name.
        tag : str
            Exact, case-sensitive tag.

        Returns
        -------
        bool
        """

    def is_empty(self, /) -> bool:
        """Return whether there are neither canonical entries nor aliases."""

    def register(
        self,
        /,
        name: str,
        attributes: _AttributesLike | None = None,
        **flags: bool | str | Iterable[str],
    ) -> None:
        """Register a canonical name or replace its attributes without removing existing tags.

        Parameters
        ----------
        name : str
            Name to register; the first default namespace qualifies a bare name.
        attributes : SymbolAttributes, SymbolAttribute, str, or iterable, optional
            An existing set, one attribute or name, or an iterable of attributes or names.
        **flags : bool or str or iterable of str
            True attribute flags add attributes; ``tags`` and ``aliases`` accept a
            string or an iterable of strings.

        Examples
        --------
        >>> from symrs import SymbolRegistry
        >>> registry = SymbolRegistry()
        >>> registry.register("f", symmetric=True, tags="tensor", aliases="F")
        >>> registry.attributes("F").contains("symmetric") and registry.has_tag("F", "tensor")
        True
        """

    def set_default_namespace(self, /, namespace: str) -> None:
        """Replace the namespace search list with one namespace, or clear it with an empty string."""

class SymbolicSet:
    """Represent exact solution sets with membership that may be undecidable for symbolic inputs.

    Examples
    --------
    >>> import symrs as sr
    >>> solutions = sr.solve_transcendental(sr.interop.parse_mathematica("Equal[Exp[x], 1]"), "x")
    >>> solutions.contains(0), solutions.contains(1)
    (True, False)
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def as_dict(self, /) -> _SetData:
        """Describe the symbolic set using a recursive dictionary with a kind tag.

        Returns
        -------
        dict
            Set description with fields appropriate to its kind, such as elements for a finite set or nested sets for a union.

        Examples
        --------
        >>> import symrs as sr
        >>> solutions = sr.solve_transcendental(sr.interop.parse_mathematica("Equal[Exp[x], 1]"), "x")
        >>> data = solutions.as_dict()
        >>> data["kind"], data["elements"] == [0]
        ('finite', True)
        """

    def contains(self, /, value: ExprLike | RealRoot) -> bool | None:
        """Test whether a value is a member of the set.

        Parameters
        ----------
        value : ExprLike or RealRoot
            Value to test, including an exact real algebraic root.

        Returns
        -------
        bool or None
            True for proven membership, False for proven exclusion, or None if unresolved.

        Examples
        --------
        >>> import symrs as sr
        >>> solutions = sr.solve_transcendental(sr.interop.parse_mathematica("Equal[Exp[x], 1]"), "x")
        >>> solutions.contains(sr.S("a")) is None
        True
        """

class Transformer:
    """Build a reusable symbolic transformation pipeline whose stages run in order.

    Builder methods return a new pipeline, leaving the original unchanged.

    Examples
    --------
    >>> import symrs as sr
    >>> x, y, z = sr.S("x"), sr.S("y"), sr.S("z")
    >>> pipeline = sr.Transformer().replace(x, y).expand()
    >>> pipeline.apply((x + 1)**2) == y**2 + 2*y + 1
    True
    """

    def __init__(self) -> None:
        """Create an identity pipeline with no transformation stages."""

    def __call__(self, /, *args: ExprLike, **kwargs: SymbolRegistry) -> Expr:
        """Alias for `apply` that executes the pipeline on an expression."""

    def __or__(self, value: Transformer, /) -> Transformer:
        """Compose two transformation pipelines from left to right."""

    def apply(self, /, expression: ExprLike, registry: SymbolRegistry | None = None) -> Expr:
        """Execute the pipeline on a symbolic expression.

        Parameters
        ----------
        expression : ExprLike
            Input expression.
        registry : SymbolRegistry or None, optional
            Registry for the execution context; None uses the default empty registry.

        Returns
        -------
        Expr
            Transformed symbolic expression.

        Examples
        --------
        >>> import symrs as sr
        >>> x, y, z = sr.S("x"), sr.S("y"), sr.S("z")
        >>> sr.Transformer().replace(x, y).apply(x + 1) == y + 1
        True
        """

    def canonicalize(self, /, registry: SymbolRegistry) -> Transformer:
        """Append canonicalization using a snapshot of a symbol registry.

        Parameters
        ----------
        registry : SymbolRegistry
            Registry whose structural attributes determine canonicalization.

        Returns
        -------
        Transformer
            Pipeline with the canonicalization stage appended.

        Examples
        --------
        >>> import symrs as sr
        >>> x, y, z = sr.S("x"), sr.S("y"), sr.S("z")
        >>> registry = sr.SymbolRegistry()
        >>> registry.register("f", symmetric=True)
        >>> pipe = sr.Transformer().canonicalize(registry)
        >>> pipe.apply(sr.func("f", y, x)) == sr.func("f", x, y)
        True
        """

    def expand(self, /) -> Transformer:
        """Append a stage that expands products and powers.

        Returns
        -------
        Transformer
            Pipeline with the expansion stage appended.

        Examples
        --------
        >>> import symrs as sr
        >>> x, y, z = sr.S("x"), sr.S("y"), sr.S("z")
        >>> sr.Transformer().expand().apply((x + 1)**2) == x**2 + 2*x + 1
        True
        """

    def if_changed(self, /, on_changed: Transformer) -> Transformer:
        """Run a follow-up pipeline only when the current pipeline changes its input.

        Parameters
        ----------
        on_changed : Transformer
            Pipeline to apply to the output of the current pipeline when that output differs from the input.

        Returns
        -------
        Transformer
            Pipeline wrapping the current pipeline and its conditional follow-up.

        Examples
        --------
        >>> import symrs as sr
        >>> x, y, z = sr.S("x"), sr.S("y"), sr.S("z")
        >>> pipe = sr.Transformer().replace(x, y).if_changed(sr.Transformer().replace(y, z))
        >>> pipe.apply(x) == z, pipe.apply(y) == y
        (True, True)
        """

    def if_then(
        self, /, condition: Expr | Callable[[Expr], bool], body: Transformer
    ) -> Transformer:
        """Append a stage that runs a body when a condition holds.

        Parameters
        ----------
        condition : Expr or callable
            An expression to find, a wildcard pattern to match, or a callable taking the stage input and returning bool.
        body : Transformer
            Pipeline to run when the condition holds.

        Returns
        -------
        Transformer
            Pipeline with the conditional stage appended.

        Examples
        --------
        >>> import symrs as sr
        >>> x, y, z = sr.S("x"), sr.S("y"), sr.S("z")
        >>> pipe = sr.Transformer().if_then(x, sr.Transformer().replace(x, y))
        >>> pipe.apply(x + 1) == y + 1, pipe.apply(z) == z
        (True, True)
        """

    def map_terms(self, /, body: Transformer) -> Transformer:
        """Append a stage that transforms each summand separately.

        Parameters
        ----------
        body : Transformer
            Pipeline applied to each summand, or to the whole input when it is not a sum.

        Returns
        -------
        Transformer
            Pipeline with the per-term stage appended.

        Examples
        --------
        >>> import symrs as sr
        >>> x, y, z = sr.S("x"), sr.S("y"), sr.S("z")
        >>> pipe = sr.Transformer().map_terms(sr.Transformer().replace(x, y))
        >>> pipe.apply(x + z) == y + z
        True
        """

    def repeat(self, /, max_iters: int = 64) -> Transformer:
        """Repeat this pipeline until it stops changing the expression or reaches the iteration limit.

        Parameters
        ----------
        max_iters : int, default 64
            Maximum number of applications of the current pipeline.

        Returns
        -------
        Transformer
            Pipeline wrapping the current stages in a bounded repetition.

        Examples
        --------
        >>> import symrs as sr
        >>> x, y, z = sr.S("x"), sr.S("y"), sr.S("z")
        >>> pipe = sr.Transformer().replace(x, x + y).repeat(3)
        >>> pipe.apply(x) == x + 3*y
        True
        """

    def replace(self, /, pattern: ExprLike, replacement: ExprLike) -> Transformer:
        """Append a stage that rewrites matches of a symbolic pattern.

        Parameters
        ----------
        pattern : ExprLike
            Expression pattern, optionally containing wildcards.
        replacement : ExprLike
            Replacement expression that may refer to wildcards bound by the pattern.

        Returns
        -------
        Transformer
            Pipeline with the replacement stage appended.

        Examples
        --------
        >>> import symrs as sr
        >>> x, y, z = sr.S("x"), sr.S("y"), sr.S("z")
        >>> wild = sr.S("item_")
        >>> pipe = sr.Transformer().replace(sr.func("f", wild), sr.func("g", wild))
        >>> pipe.apply(sr.func("f", x) + y) == sr.func("g", x) + y
        True
        """

    def replace_multiple(
        self,
        /,
        rules: Mapping[_ExprLikeT, ExprLike] | Iterable[Replacement | tuple[ExprLike, ExprLike]],
    ) -> Transformer:
        """Append a stage that applies multiple rewrite rules simultaneously.

        Parameters
        ----------
        rules : iterable of tuple[ExprLike, ExprLike]
            Pattern and replacement pairs; one replacement is not fed into another rule in this stage.

        Returns
        -------
        Transformer
            Pipeline with the simultaneous replacement stage appended.

        Examples
        --------
        >>> import symrs as sr
        >>> x, y, z = sr.S("x"), sr.S("y"), sr.S("z")
        >>> pipe = sr.Transformer().replace_multiple([(x, y), (y, z)])
        >>> pipe.apply(x + y) == y + z
        True
        """

    @staticmethod
    def seq(transformers: Iterable[Transformer]) -> Transformer:
        """Compose an iterable of pipelines in execution order.

        Parameters
        ----------
        transformers : iterable of Transformer
            Pipelines to execute from first to last.

        Returns
        -------
        Transformer
            New pipeline combining the supplied stages.

        Examples
        --------
        >>> import symrs as sr
        >>> x, y, z = sr.S("x"), sr.S("y"), sr.S("z")
        >>> first, second = sr.Transformer().replace(x, y), sr.Transformer().replace(y, z)
        >>> sr.Transformer.seq([first, second]).apply(x) == z
        True
        """

    def then(self, /, next: Transformer) -> Transformer:
        """Append another pipeline after this one.

        Parameters
        ----------
        next : Transformer
            Pipeline to run on the output of the current pipeline.

        Returns
        -------
        Transformer
            Pipeline whose stages run in left-to-right order.

        Examples
        --------
        >>> import symrs as sr
        >>> x, y, z = sr.S("x"), sr.S("y"), sr.S("z")
        >>> first, second = sr.Transformer().replace(x, y), sr.Transformer().replace(y, z)
        >>> first.then(second).apply(x) == z
        True
        """

T = Transformer

class VegasResult:
    """An integral estimate combining the results of several VEGAS iterations.

    Iterations with positive estimated error are combined by inverse
    variance. If every estimated error is zero, the iteration means are
    averaged instead.

    Examples
    --------
    >>> from symrs import NumericalIntegrator
    >>> grid = NumericalIntegrator.unit()
    >>> result = grid.integrate(lambda sample: 3.0, n_iter=2, n_samples=4)
    >>> result.avg, result.err, result.evaluations
    (3.0, 0.0, 8)
    """

    def _repr_html_(self, /) -> str:
        """Return HTML for notebook display."""

    @property
    def avg(self) -> float:
        """Combined integral estimate."""

    @property
    def chi_sq(self) -> float:
        """Chi-squared statistic for consistency among iterations with positive estimated error."""

    @property
    def chi_sq_per_dof(self) -> float:
        """Chi-squared per degree of freedom, or zero when there is no degree of freedom."""

    @property
    def err(self) -> float:
        """Estimated standard error of the combined integral."""

    @property
    def evaluations(self) -> int:
        """Total number of integrand evaluations, including zero-variance iterations."""

class _Assumptions:
    def __init__(self, parent: _Assumptions | None = None) -> None: ...

class _Reals: ...

def _apply_symbol(head: Expr, *args: ExprLike) -> Expr: ...
def _assume(
    assumptions: _Assumptions, predicate: str, left: ExprLike, right: ExprLike | None = None
) -> None: ...
def _assumption_decide(
    assumptions: _Assumptions, predicate: str, left: ExprLike, right: ExprLike | None = None
) -> bool | None: ...
def _linear_de_coefficients(
    residual: Expr, function: Expr
) -> tuple[Expr, dict[tuple[int, int], Expr], Expr]: ...
def _native_eval_parallel() -> int: ...
def _parse_equation(source: str) -> Expr: ...
def _register_symbol(
    name: str,
    flags: dict[_AttributeT, bool],
    aliases: Sequence[str],
    tags: Sequence[str],
    data: dict[_KeyT, _ValueT] | None,
    hooks: dict[str, Callable[..., Any]],
) -> None: ...
def _req_matches(callback: Callable[[dict[Expr, Expr]], bool | None]) -> PatternRestriction: ...
def _solve_rational_set(expr: ExprLike, var: SymbolLike, op: _Comparison) -> SymbolicSet: ...
def _symbol_name(name: str) -> str: ...
def _apart_over_extension(expression: Expr, variable: SymbolLike, extension: ExtensionLike) -> Expr: ...
def _directional_limit(expr: ExprLike, var: SymbolLike, target: LimitTarget, direction: Literal["both", "+", "-"]) -> LimitResult: ...
def _piecewise_limit(expr: ExprLike, var: SymbolLike, target: LimitTarget, direction: Literal["both", "+", "-"]) -> PiecewiseLimitResult: ...
def _complex_limit(expr: ExprLike, var: SymbolLike, point: ExprLike | tuple[RationalLike, RationalLike] | float | str, direction: ExprLike | tuple[RationalLike, RationalLike] | None = None, angle: ExprLike | None = None) -> ComplexLimitResult: ...
def _factor_mod_prime(expression: Expr, variable: SymbolLike | None, modulus: int) -> Expr: ...
def _series_at_positive_infinity(expr: ExprLike, var: SymbolLike, order: int) -> Expr: ...
def _solve_heat_initial_value(
    coordinates: Sequence[SymbolLike],
    diffusivity: Expr,
    profile: Expr,
    zero_boundaries: tuple[Expr, Expr] | None = None,
) -> PdeSolution: ...
def _dsolve_equation(
    equation: Expr,
    function: Expr,
    *,
    ics: Sequence[tuple[Expr, Expr]] | None = None,
    constant: str | None = None,
) -> OdeSolution | SecondOrderOdeSolution | NthOrderOdeSolution: ...
def _solve_transport_initial_value(
    coordinates: Sequence[SymbolLike],
    spatial: Expr,
    temporal: Expr,
    remainder: Expr,
    profile: Expr,
) -> PdeSolution: ...
def _solve_wave_initial_value(
    coordinates: Sequence[SymbolLike],
    squared_speed: Expr,
    displacement: Expr,
    velocity: Expr,
) -> PdeSolution: ...
def Max(*args: ExprLike) -> Expr:
    """Return the symbolic maximum of one or more real expressions."""

def Min(*args: ExprLike) -> Expr:
    """Return the symbolic minimum of one or more real expressions."""

def enable_tracing(filter: str = "symrs=debug,symrs_python=debug") -> None:
    """Enable structured Rust debug tracing to stderr using an EnvFilter directive."""

def disable_tracing() -> None:
    """Silence structured Rust debug tracing."""

def abs(argument: ExprLike) -> Expr:
    """Return the symbolic magnitude of an expression.

    Exact rational arguments and the imaginary unit are evaluated exactly.

    Parameters
    ----------
    argument : ExprLike
        Expression whose magnitude is needed.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import abs
    >>> print(abs(-7))
    7
    """

def acot(z: ExprLike) -> Expr:
    """Construct the principal real arccotangent.

    Parameters
    ----------
    z : ExprLike
        Real input.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import acot
    >>> acot(1).function_name()
    'ArcCot'
    """

def acoth(z: ExprLike) -> Expr:
    """Construct the principal real inverse hyperbolic cotangent.

    Parameters
    ----------
    z : ExprLike
        Real input with absolute value greater than one.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import acoth
    >>> acoth(2).function_name()
    'ArcCoth'
    """

def acsc(z: ExprLike) -> Expr:
    """Construct the principal real arccosecant.

    Parameters
    ----------
    z : ExprLike
        Real input with absolute value at least one.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import acsc
    >>> acsc(2).function_name()
    'ArcCsc'
    """

def acsch(z: ExprLike) -> Expr:
    """Construct the principal real inverse hyperbolic cosecant.

    Parameters
    ----------
    z : ExprLike
        Nonzero real input.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import acsch
    >>> acsch(2).function_name()
    'ArcCsch'
    """

def all_models(expr: BoolExpr, limit: int | None = None) -> list[dict[str, bool]]:
    """Enumerate satisfying assignments of a Boolean formula.

    Parameters
    ----------
    expr : BoolExpr
        Formula to satisfy.
    limit : int or None, optional
        Maximum number of assignments to return; ``None`` requests all.

    Returns
    -------
    list of dict
        Assignments in solver order, mapping variable names to Boolean values.

    Examples
    --------
    >>> from symrs import BoolExpr, all_models
    >>> p = BoolExpr.var("p")
    >>> all_models(p)
    [{'p': True}]
    """

def appell_f1(
    a: ExprLike, b1: ExprLike, b2: ExprLike, c: ExprLike, x: ExprLike, y: ExprLike
) -> Expr:
    """Construct Appell's two-variable hypergeometric function on its double-series domain.

    Parameters
    ----------
    a : ExprLike
        Shared upper parameter.
    b1 : ExprLike
        Upper parameter for the first variable.
    b2 : ExprLike
        Upper parameter for the second variable.
    c : ExprLike
        Lower parameter, which cannot be a nonpositive integer.
    x, y : ExprLike
        Two real series arguments with absolute values less than one.

    Returns
    -------
    Expr
        Symbolic Appell F1 expression.

    Examples
    --------
    >>> from symrs import appell_f1
    >>> appell_f1(1, 1, 1, 2, 0, 0).function_name()
    'AppellF1'
    """

def asec(z: ExprLike) -> Expr:
    """Construct the principal real arcsecant.

    Parameters
    ----------
    z : ExprLike
        Real input with absolute value at least one.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import asec
    >>> asec(2).function_name()
    'ArcSec'
    """

def asech(z: ExprLike) -> Expr:
    """Construct the principal real inverse hyperbolic secant.

    Parameters
    ----------
    z : ExprLike
        Real input greater than zero and at most one.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import asech
    >>> asech(1).function_name()
    'ArcSech'
    """

def atanh(value: ExprLike) -> Expr:
    """Construct the principal real inverse hyperbolic tangent."""

def associated_laguerre(degree: int, alpha: ExprLike, argument: ExprLike) -> Expr:
    """Evaluate an associated Laguerre polynomial at an exact argument.

    Parameters
    ----------
    degree : int
        Nonnegative polynomial degree.
    alpha : ExprLike
        Associated Laguerre parameter, which may be symbolic.
    argument : ExprLike
        Value at which to evaluate the polynomial.

    Returns
    -------
    Expr
        Polynomial evaluated at the given argument.

    Examples
    --------
    >>> from symrs import associated_laguerre
    >>> associated_laguerre(1, 2, 1) == 2
    True
    """

def batch_diff(expressions: Iterable[ExprLike], variable: SymbolLike) -> list[Expr]:
    """Differentiate each expression with respect to the same variable.

    Parameters
    ----------
    expressions : iterable of ExprLike
        Expressions to process.
    variable : SymbolLike
        Variable of differentiation.

    Returns
    -------
    list of Expr
        Derivatives in input order.

    Examples
    --------
    >>> from symrs import Symbol, batch_diff
    >>> x = Symbol("x")
    >>> [str(item) for item in batch_diff([x, x**2], x)]
    ['1', '2*x']
    """

def batch_expand(expressions: Iterable[ExprLike]) -> list[Expr]:
    """Expand each expression and preserve the input order.

    Parameters
    ----------
    expressions : iterable of ExprLike
        Expressions to process.

    Returns
    -------
    list of Expr
        Expanded expressions in input order.

    Examples
    --------
    >>> from symrs import Symbol, batch_expand
    >>> x = Symbol("x")
    >>> batch_expand([(x + 1)**2]) == [x**2 + 2*x + 1]
    True
    """

def batch_factor(
    expressions: Iterable[ExprLike], variable: SymbolLike | None = None
) -> list[Expr]:
    """Factor each expression over the rationals and preserve the input order.

    Parameters
    ----------
    expressions : iterable of ExprLike
        Expressions to process.
    variable : SymbolLike or None, optional
        Factor in this variable if supplied; otherwise use the expression variables.

    Returns
    -------
    list of Expr
        Factored expressions in input order.

    Examples
    --------
    >>> from symrs import Symbol, batch_factor
    >>> x = Symbol("x")
    >>> batch_factor([x**2 - 1]) == [(x - 1)*(x + 1)]
    True
    """

def batch_integrate(expressions: Iterable[ExprLike], var: SymbolLike) -> list[RischResult]:
    """Return elementary or special-function primitives and explicit obstructions in input order."""

def batch_parse_rational_polynomial(
    texts: Iterable[str], vars: Iterable[SymbolLike]
) -> list[RationalPolynomial]:
    """Parse and reduce rational functions with `RationalPolynomial.parse_batch`.

    Parameters
    ----------
    texts : iterable of str
        Expressions to parse in input order.
    vars : iterable of SymbolLike
        Shared, ordered list of distinct variables.

    Returns
    -------
    list of RationalPolynomial
        Normalized quotients in input order.

    Raises
    ------
    TypeError
        An input item is not a string.
    ValueError
        Duplicate variables or an invalid expression. Errors for individual
        expressions include the zero-based index in ``texts``.

    Examples
    --------
    >>> import symrs as sr
    >>> [r.numerator.to_expr() == 1 for r in sr.batch_parse_rational_polynomial(["1/x"], ["x"])]
    [True]
    """

def batch_simplify(
    expressions: Iterable[ExprLike], assumptions: _Assumptions | None = None
) -> list[Expr]:
    """Simplify each input under the same optional assumptions.

    Parameters
    ----------
    expressions : iterable of ExprLike
        Expressions to process.
    assumptions : Assumptions, optional
        Additional facts about symbols used to simplify the result.

    Returns
    -------
    list of Expr
        Simplified expressions in input order.

    Examples
    --------
    >>> from symrs import Symbol, batch_simplify, cos, sin
    >>> x = Symbol("x")
    >>> batch_simplify([sin(x)**2 + cos(x)**2]) == [1]
    True
    """

def besseli(order: int, argument: ExprLike) -> Expr:
    """Construct the real integer-order modified Bessel function of the first kind.

    Parameters
    ----------
    order : int
        Integer order between -1,024 and 1,024, inclusive.
    argument : ExprLike
        Real argument.

    Returns
    -------
    Expr
        Exact symbolic value.

    Examples
    --------
    >>> from symrs import besseli
    >>> besseli(-1, 1) == besseli(1, 1)
    True
    """

def besselj(order: ExprLike, argument: ExprLike) -> Expr:
    """Construct the real integer-order Bessel function of the first kind.

    Parameters
    ----------
    order : int
        Integer order between -1,024 and 1,024, inclusive.
    argument : ExprLike
        Real argument.

    Returns
    -------
    Expr
        Exact symbolic value.

    Examples
    --------
    >>> from symrs import besselj
    >>> besselj(-1, 1) == -besselj(1, 1)
    True
    """

def besselk(order: int, argument: ExprLike) -> Expr:
    """Construct the real integer-order modified Bessel function of the second kind.

    Parameters
    ----------
    order : int
        Integer order between -1,024 and 1,024, inclusive.
    argument : ExprLike
        Positive real argument.

    Returns
    -------
    Expr
        Exact symbolic value.

    Examples
    --------
    >>> from symrs import besselk
    >>> besselk(-1, 1) == besselk(1, 1)
    True
    """

def bessely(order: int, argument: ExprLike) -> Expr:
    """Construct the real integer-order Bessel function of the second kind.

    Parameters
    ----------
    order : int
        Integer order between -1,024 and 1,024, inclusive.
    argument : ExprLike
        Positive real argument.

    Returns
    -------
    Expr
        Exact symbolic value.

    Examples
    --------
    >>> from symrs import bessely
    >>> bessely(-1, 1) == -bessely(1, 1)
    True
    """

def chebyshev_t(degree: int, argument: ExprLike) -> Expr:
    """Evaluate the first-kind Chebyshev polynomial of a given degree at an exact argument.

    Parameters
    ----------
    degree : int
        Nonnegative polynomial degree.
    argument : ExprLike
        Value at which to evaluate the polynomial.

    Returns
    -------
    Expr
        Polynomial evaluated at the given argument.

    Examples
    --------
    >>> from symrs import chebyshev_t
    >>> chebyshev_t(3, 0) == 0
    True
    """

def chebyshev_u(degree: int, argument: ExprLike) -> Expr:
    """Evaluate the second-kind Chebyshev polynomial of a given degree at an exact argument.

    Parameters
    ----------
    degree : int
        Nonnegative polynomial degree.
    argument : ExprLike
        Value at which to evaluate the polynomial.

    Returns
    -------
    Expr
        Polynomial evaluated at the given argument.

    Examples
    --------
    >>> from symrs import chebyshev_u
    >>> chebyshev_u(2, 0) == -1
    True
    """

def combsimp(expr: ExprLike) -> Expr:
    """Simplify products and quotients involving factorials and gamma functions.

    Parameters
    ----------
    expr : ExprLike
        Expression containing combinatorial factors.

    Returns
    -------
    Expr
        Simplified expression.

    Examples
    --------
    >>> from symrs import combsimp, func
    >>> print(combsimp(func("factorial", 5)))
    120
    """

def complex_expand(expr: ExprLike, assumptions: _Assumptions | None = None) -> Expr:
    """Expand supported expressions into real and imaginary parts.

    Parameters
    ----------
    expr : ExprLike
        Input expression.
    assumptions : Assumptions, optional
        Additional real or complex symbol facts used in the expansion.

    Returns
    -------
    Expr
        Expression in terms of real and imaginary parts.

    Examples
    --------
    >>> from symrs import I, complex_expand
    >>> complex_expand((1 + I)**2) == 2*I
    True
    """

def conjugate(argument: ExprLike, assumptions: _Assumptions | None = None) -> Expr:
    """Return the symbolic complex conjugate under the available assumptions.

    Parameters
    ----------
    argument : ExprLike
        Expression to conjugate.
    assumptions : Assumptions, optional
        Additional facts about symbols used to simplify the result.

    Returns
    -------
    Expr
        Complex conjugate of the argument.

    Examples
    --------
    >>> from symrs import I, conjugate
    >>> conjugate(2 + I) == 2 - I
    True
    """

@overload
def continued_fraction(value: RationalLike) -> list[int]: ...
@overload
def continued_fraction(value: Expr) -> list[int] | list[int | list[int]]:
    """Return the exact simple continued fraction of a rational or quadratic surd.

    Rational numbers return a finite list of integer partial quotients.
    Nonnegative integer square roots with 32-bit radicands return either a
    finite list (for exact squares) or ``[a0, [a1, ..., ak]]`` where the
    nested list is the minimal repeating period.
    """

def cos_integral(z: ExprLike) -> Expr:
    """Construct the real cosine integral Ci on the positive real axis.

    Parameters
    ----------
    z : ExprLike
        Positive real argument.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import cos_integral
    >>> cos_integral(1).function_name()
    'CosIntegral'
    """

def cosh_integral(z: ExprLike) -> Expr:
    """Construct the real hyperbolic cosine integral Chi on the positive real axis.

    Parameters
    ----------
    z : ExprLike
        Positive real argument.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import cosh_integral
    >>> cosh_integral(1).function_name()
    'CoshIntegral'
    """

def creative_telescoping_geometric(ratio: ExprLike) -> CreativeTelescopingCertificate:
    """Certify an order-two recurrence for the partial sums of a geometric sequence.

    Parameters
    ----------
    ratio : ExprLike
        Nonzero exact rational common ratio, without domain conditions.

    Returns
    -------
    CreativeTelescopingCertificate
        Certificate for the sum of ``ratio**k`` from ``k=0`` through ``n``,
        valid for integer ``n >= 0``.

    Examples
    --------
    >>> from symrs import creative_telescoping_geometric
    >>> creative_telescoping_geometric(2).verify()
    True
    """

def crt(congruences: Sequence[tuple[int, int]]) -> tuple[int, int] | None:
    """Solve integer congruences, including compatible systems with non-coprime moduli.

    Parameters
    ----------
    congruences : sequence of tuple of int
        Pairs ``(residue, modulus)`` with positive moduli.

    Returns
    -------
    tuple of int or None
        Least nonnegative solution and least common multiple of the moduli.
        Return ``None`` for incompatible congruences or a nonpositive modulus,
        and ``(0, 1)`` for an empty system.

    Examples
    --------
    >>> from symrs import crt
    >>> crt([(2, 3), (3, 5)])
    (8, 15)
    """

def cse(
    expressions: Iterable[ExprLike], prefix: str = "x"
) -> tuple[list[tuple[Expr, Expr]], list[Expr]]:
    """Extract common subexpressions into fresh symbol bindings.

    Parameters
    ----------
    expressions : iterable of ExprLike
        Expressions to process.
    prefix : str, optional
        Prefix for generated symbol names. Defaults to ``"x"``.

    Returns
    -------
    tuple
        Ordered ``(symbol, expression)`` bindings and the reduced expressions
        in input order. Each binding can refer only to earlier bindings.

    Examples
    --------
    >>> from symrs import Symbol, cos, cse, sin
    >>> x, y = Symbol("x"), Symbol("y")
    >>> bindings, reduced = cse([sin(x + y), cos(x + y)], prefix="t")
    >>> len(bindings), len(reduced)
    (1, 2)
    """

def curl(
    field: Iterable[ExprLike], coords: Iterable[SymbolLike], system: CoordSystem = ...
) -> tuple[Expr, Expr, Expr]:
    """Compute the curl of a three-dimensional vector field.

    Parameters
    ----------
    field : iterable of ExprLike
        Three vector components in the local orthonormal basis.
    coords : iterable of SymbolLike
        Three coordinate symbols in chart order: ``(x, y, z)``,
        ``(r, theta, z)``, or ``(r, theta, phi)``. In spherical coordinates,
        ``theta`` is the polar angle and ``phi`` is the azimuth.
    system : CoordSystem, optional
        Cartesian (default), cylindrical, or spherical coordinate system.

    Returns
    -------
    tuple of Expr
        Three curl components in the local orthonormal basis.

    Examples
    --------
    >>> from symrs import Symbol, curl
    >>> x, y = Symbol("x"), Symbol("y")
    >>> tuple(map(str, curl([-y, x, 0], [x, y, "z"])))
    ('0', '0', '2')
    """

def decode_expr_batch(frame_bytes: bytes) -> list[Expr]:
    """Decode exact expressions from a SYMR frame.

    Parameters
    ----------
    frame_bytes : bytes
        Complete expression batch frame from ``encode_expr_batch``.

    Returns
    -------
    list of Expr
        Decoded expressions in their original order, with domain conditions.

    Raises
    ------
    ValueError
        If the frame is malformed, incompatible, or not an expression batch.
    """

def decode_f64_batch(frame_bytes: bytes) -> list[float]:
    """Decode a SYMR frame containing a sequence of binary64 numbers.

    An invalid frame or misaligned payload raises ``ValueError``.

    Parameters
    ----------
    frame_bytes : bytes
        Complete frame of the matching batch kind.

    Returns
    -------
    list of float
        Decoded values in their original order, preserving signed zeros
        and NaN bits.

    Examples
    --------
    >>> from symrs.distributed import decode_f64_batch, encode_f64_batch
    >>> decode_f64_batch(encode_f64_batch([1.25, -2.0]))
    [1.25, -2.0]
    """

def decode_frame(frame_bytes: bytes, expected_kind: int | None = None) -> tuple[int, bytes]:
    """Validate a SYMR frame and return its kind and uninterpreted payload.

    Invalid frames and kind mismatches raise ``ValueError``.

    Parameters
    ----------
    frame_bytes : bytes
        Complete frame to decode.
    expected_kind : int or None, optional
        Unsigned 16-bit kind to require, or ``None`` to accept any kind.

    Returns
    -------
    tuple of (int, bytes)
        Frame kind and opaque payload.

    Examples
    --------
    >>> from symrs.distributed import decode_frame, encode_frame
    >>> decode_frame(encode_frame(17, b"sample"), expected_kind=17)
    (17, b'sample')
    """

def decode_string_batch(frame_bytes: bytes) -> list[str]:
    """Decode a SYMR frame containing a sequence of UTF-8 strings.

    Invalid frames, lengths, or UTF-8 data raise ``ValueError``.

    Parameters
    ----------
    frame_bytes : bytes
        Complete frame of the matching batch kind.

    Returns
    -------
    list of str
        Decoded strings in their original order.

    Examples
    --------
    >>> from symrs.distributed import decode_string_batch, encode_string_batch
    >>> decode_string_batch(encode_string_batch(["alpha", "β"]))
    ['alpha', 'β']
    """

def _definite_integrate(
    expr: ExprLike,
    var: SymbolLike,
    lower: RationalLike | Expr | Literal["-oo", "oo"],
    upper: RationalLike | Expr | Literal["-oo", "oo"],
) -> Expr: ...

def digamma(argument: ExprLike) -> Expr:
    """Construct the real digamma function, the logarithmic derivative of gamma.

    Parameters
    ----------
    argument : ExprLike
        Real argument away from the poles at nonpositive integers.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import digamma
    >>> digamma(1).function_name()
    'digamma'
    """

def diophantine(
    equation: ExprLike | Eq,
) -> tuple[tuple[Expr, Expr, Expr], tuple[Expr, Expr, Expr], tuple[tuple[Expr, Expr, Expr], tuple[Expr, Expr, Expr]]]:
    """Parameterize supported exact integer Diophantine solution families."""

def diophantine_linear(
    a: int, b: int, c: int
) -> tuple[tuple[int, int], list[tuple[int, int]]] | None:
    """Solve the linear equation ``a*x + b*y = c`` over the integers.

    Parameters
    ----------
    a, b : int
        Coefficients of the unknowns ``x`` and ``y``.
    c : int
        Right-hand side.

    Returns
    -------
    tuple or None
        An origin ``(x, y)`` and a list of basis vectors. Add any integer
        linear combination of the basis vectors to the origin to obtain a
        solution. If no solution exists, return ``None``.

    Examples
    --------
    >>> from symrs import diophantine_linear
    >>> diophantine_linear(2, 4, 3) is None
    True
    >>> diophantine_linear(0, 0, 0)
    ((0, 0), [(1, 0), (0, 1)])
    """

def diophantine_pell(d: int) -> tuple[int, int] | None:
    """Find the fundamental positive solution to ``x**2 - d*y**2 = 1``.

    Parameters
    ----------
    d : int
        Nonnegative 64-bit radicand.

    Returns
    -------
    tuple of int or None
        Smallest positive solution ``(x, y)`` with ``y > 0``, or ``None``
        for a perfect-square radicand.

    Examples
    --------
    >>> from symrs import diophantine_pell
    >>> diophantine_pell(2)
    (3, 2)
    """

def dirac_delta(arg: ExprLike) -> Expr:
    """Construct the Dirac delta distribution.

    An exact nonzero rational argument reduces to zero.

    Parameters
    ----------
    arg : ExprLike
        Argument of the distribution.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import dirac_delta
    >>> print(dirac_delta(3))
    0
    """

def discrete_log(target: int, base: int, modulus: int) -> int | None:
    """Find the least nonnegative exponent that maps a base to a target modulo an integer.

    Parameters
    ----------
    target : int
        Nonnegative target residue.
    base : int
        Nonnegative base residue.
    modulus : int
        Nonnegative modulus.

    Returns
    -------
    int or None
        Least ``k >= 0`` with ``base**k == target`` modulo ``modulus``.
        Return ``None`` if the modulus is at most one or no nonnegative
        exponent satisfies the congruence.

    Examples
    --------
    >>> from symrs import discrete_log
    >>> discrete_log(8, 2, 13)
    3
    """

def discriminant(value: ExprLike, variable: SymbolLike) -> Expr:
    """Compute the discriminant of an exact polynomial in a specified variable.

    Parameters
    ----------
    value : ExprLike
        Exact polynomial expression.
    variable : SymbolLike
        Variable with respect to which the discriminant is taken.

    Returns
    -------
    Expr
        Discriminant, retaining other symbols as polynomial parameters.

    Examples
    --------
    >>> from symrs import Symbol, discriminant
    >>> x = Symbol("x")
    >>> print(discriminant(x**2 - 3*x + 2, x))
    1
    """

def distributed_diff_batch(
    exprs: Iterable[ExprLike], var: SymbolLike, *, ranks: int = 2, chunk_size: int = 16
) -> list[Expr]:
    """Differentiate a batch with respect to the same symbol.

    Parameters
    ----------
    exprs : iterable of ExprLike
        Exact expressions to differentiate.
    var : SymbolLike
        Differentiation symbol or its name.
    ranks : int, optional
        Number of in-process ranks (default 2; 1 runs on a single rank).
    chunk_size : int, optional
        Maximum number of expressions per scheduled chunk (default 16).

    Returns
    -------
    list of Expr
        Derivatives in input order.

    Raises
    ------
    ValueError
        If a rank or chunk count is zero or the workload fails.
    """

def distributed_eval_grid(
    expr: ExprLike,
    variables: Iterable[SymbolLike],
    points: Iterable[Iterable[float]],
    *,
    ranks: int = 2,
    chunk_size: int = 64,
) -> list[float]:
    """Evaluate an expression at a grid of real points.

    Parameters
    ----------
    expr : ExprLike
        Expression supported by the real-valued compiled evaluator, without
        domain conditions.
    variables : iterable of SymbolLike
        Distinct variable symbols or names, in coordinate order.
        Must include every free symbol in the expression.
    points : iterable of iterable of float
        One row per evaluation point, with one coordinate per variable.
    ranks : int, optional
        Number of in-process ranks (default 2; 1 runs on a single rank).
    chunk_size : int, optional
        Maximum number of points per scheduled chunk (default 64).

    Returns
    -------
    list of float
        Binary64 values in point order.
        IEEE 754 infinities and NaNs are not rejected.

    Raises
    ------
    ValueError
        If a rank or chunk count is zero or the workload fails.
    """

def distributed_expand_batch(
    exprs: Iterable[ExprLike], *, ranks: int = 2, chunk_size: int = 16
) -> list[Expr]:
    """Algebraically expand each expression in a batch.

    Parameters
    ----------
    exprs : iterable of ExprLike
        Exact expressions to expand.
    ranks : int, optional
        Number of in-process ranks (default 2; 1 runs on a single rank).
    chunk_size : int, optional
        Maximum number of expressions per scheduled chunk (default 16).

    Returns
    -------
    list of Expr
        Expanded expressions in input order.

    Raises
    ------
    ValueError
        If a rank or chunk count is zero or the workload fails.
    """

def distributed_factor_batch(
    exprs: Iterable[ExprLike], *, ranks: int = 2, chunk_size: int = 16
) -> list[Expr]:
    """Factor each polynomial in a batch over the rationals.

    Parameters
    ----------
    exprs : iterable of ExprLike
        Rational polynomials to factor.
    ranks : int, optional
        Number of in-process ranks (default 2; 1 runs on a single rank).
    chunk_size : int, optional
        Maximum number of expressions per scheduled chunk (default 16).

    Returns
    -------
    list of Expr
        Factored expressions in input order.

    Raises
    ------
    ValueError
        If a rank or chunk count is zero or the workload fails.
    """

def distributed_integrate_batch(
    exprs: Iterable[ExprLike], var: SymbolLike, *, ranks: int = 2, chunk_size: int = 16
) -> list[Expr | None]:
    """Return elementary or special-function primitives in input order, or None when unavailable."""

def distributed_presburger_batch(
    formulas: Iterable[_LogicQe.PresburgerFormula], *, ranks: int = 2, chunk_size: int = 16
) -> list[bool]:
    """Decide closed Presburger formulas independently, in input order.

    Open formulas and exhausted solver budgets raise ValueError.
    """

def distributed_simplify_batch(
    exprs: Iterable[ExprLike], *, ranks: int = 2, chunk_size: int = 16
) -> list[Expr]:
    """Simplify a batch using exact elementary rewrites.

    Parameters
    ----------
    exprs : iterable of ExprLike
        Exact expressions to simplify, without additional assumptions.
    ranks : int, optional
        Number of in-process ranks (default 2; 1 runs on a single rank).
    chunk_size : int, optional
        Maximum number of expressions per scheduled chunk (default 16).

    Returns
    -------
    list of Expr
        Simplified expressions in input order.

    Raises
    ------
    ValueError
        If a rank or chunk count is zero or the workload fails.
    """

def distributed_smt_batch(
    formulas: Iterable[_SmtFormulaInput],
    *,
    ranks: int = 2,
    chunk_size: int = 16,
    limits: SmtLimits | None = None,
) -> list[Literal["sat", "unsat", "unknown"]]:
    """Return exact CAD solver statuses in input order, without models."""

def distributed_smt_portfolio(
    formula: _SmtFormulaInput,
    *,
    ranks: int = 2,
    limits: SmtLimits | None = None,
) -> tuple[Literal["sat", "unsat"], Literal["cad", "nlsat"]] | None:
    """Return the certified (status, backend), preferring CAD over NLSAT.

    Return None if neither strategy certifies a decision.
    """

def distributed_tutte_batch(
    edge_lists: Iterable[Iterable[tuple[int, int]]], *, ranks: int = 2, chunk_size: int = 16
) -> list[Polynomial]:
    """Return exact Tutte polynomials in input order for undirected edge lists.

    Vertex indices must be nonnegative. Loops and repeated edges are retained.
    """

def divergence(
    field: Iterable[ExprLike], coords: Iterable[SymbolLike], system: CoordSystem = ...
) -> Expr:
    """Compute the divergence of a three-dimensional vector field.

    Parameters
    ----------
    field : iterable of ExprLike
        Three vector components in the local orthonormal basis.
    coords : iterable of SymbolLike
        Three coordinate symbols in chart order: ``(x, y, z)``,
        ``(r, theta, z)``, or ``(r, theta, phi)``. In spherical coordinates,
        ``theta`` is the polar angle and ``phi`` is the azimuth.
    system : CoordSystem, optional
        Cartesian (default), cylindrical, or spherical coordinate system.

    Returns
    -------
    Expr
        Scalar divergence.

    Examples
    --------
    >>> from symrs import Symbol, divergence
    >>> x, y, z = [Symbol(name) for name in ("x", "y", "z")]
    >>> print(divergence([x, y, z], [x, y, z]))
    3
    """

def divisors(n: int) -> list[int]:
    """List the positive divisors of a nonnegative integer in ascending order.

    Parameters
    ----------
    n : int
        Nonnegative integer.

    Returns
    -------
    list of int
        Positive divisors, or an empty list for zero.

    Examples
    --------
    >>> from symrs import divisors
    >>> divisors(12)
    [1, 2, 3, 4, 6, 12]
    """

def elliptic_e(m: ExprLike) -> Expr:
    """Construct the complete elliptic integral of the second kind.

    Parameters
    ----------
    m : ExprLike
        Real parameter ``m = k**2`` for modulus ``k``, with ``0 <= m < 1``.

    Returns
    -------
    Expr
        Exact symbolic elliptic integral.

    Examples
    --------
    >>> from fractions import Fraction
    >>> from symrs import elliptic_e
    >>> elliptic_e(Fraction(1, 4)).function_args()[1] == Fraction(1, 2)
    True
    """

def elliptic_f(phi: ExprLike, m: ExprLike) -> Expr:
    """Construct the incomplete elliptic integral of the first kind.

    Parameters
    ----------
    phi : ExprLike
        Amplitude in radians.
    m : ExprLike
        Parameter ``m = k**2`` for modulus ``k``.

    Returns
    -------
    Expr
        Exact symbolic elliptic integral.

    Examples
    --------
    >>> from symrs import elliptic_f
    >>> elliptic_f(0, 0).function_args() == [0, 0]
    True
    """

def elliptic_k(m: ExprLike) -> Expr:
    """Construct the complete elliptic integral of the first kind.

    Parameters
    ----------
    m : ExprLike
        Real parameter ``m = k**2`` for modulus ``k``, with ``0 <= m < 1``.

    Returns
    -------
    Expr
        Exact symbolic elliptic integral.

    Examples
    --------
    >>> from fractions import Fraction
    >>> from symrs import elliptic_k
    >>> elliptic_k(Fraction(1, 4)).function_args()[1] == Fraction(1, 2)
    True
    """

def elliptic_pi(n: ExprLike, phi: ExprLike, m: ExprLike) -> Expr:
    """Construct the incomplete elliptic integral of the third kind.

    Parameters
    ----------
    n : ExprLike
        Characteristic.
    phi : ExprLike
        Amplitude in radians.
    m : ExprLike
        Parameter ``m = k**2`` for modulus ``k``.

    Returns
    -------
    Expr
        Exact symbolic elliptic integral.

    Examples
    --------
    >>> from symrs import elliptic_pi
    >>> elliptic_pi(0, 0, 0).function_args() == [0, 0, 0]
    True
    """

def encode_expr_batch(exprs: Iterable[ExprLike]) -> bytes:
    """Encode exact expressions in a versioned, checksummed SYMR frame.

    Parameters
    ----------
    exprs : iterable of ExprLike
        Expressions, integers, or fractions, in their original order.

    Returns
    -------
    bytes
        Complete SYMR frame preserving exact expressions and domain conditions.

    Raises
    ------
    ValueError
        If a value cannot be encoded within the wire format limits.
    """

def encode_f64_batch(values: Sequence[float]) -> bytes:
    """Encode a sequence of binary64 numbers as a SYMR frame.

    Parameters
    ----------
    values : sequence of float
        Values to encode, in their original order.

    Returns
    -------
    bytes
        Frame containing little-endian IEEE 754 binary64 values.

    Examples
    --------
    >>> from symrs.distributed import decode_f64_batch, encode_f64_batch
    >>> decode_f64_batch(encode_f64_batch([1.25, -2.0]))
    [1.25, -2.0]
    """

def encode_frame(kind: int, payload_bytes: bytes) -> bytes:
    """Wrap an opaque payload in a versioned, checksummed SYMR frame.

    Parameters
    ----------
    kind : int
        Unsigned 16-bit frame kind.
    payload_bytes : bytes
        Payload bytes to wrap without interpretation.

    Returns
    -------
    bytes
        Complete encoded frame.

    Examples
    --------
    >>> from symrs.distributed import decode_frame, encode_frame
    >>> decode_frame(encode_frame(17, b"sample"))
    (17, b'sample')
    """

def encode_string_batch(values: Sequence[str]) -> bytes:
    """Encode a sequence of UTF-8 strings as a SYMR frame.

    Parameters
    ----------
    values : sequence of str
        Values to encode, in their original order.

    Returns
    -------
    bytes
        Frame containing a count and length-prefixed UTF-8 strings.

    Examples
    --------
    >>> from symrs.distributed import decode_string_batch, encode_string_batch
    >>> decode_string_batch(encode_string_batch(["alpha", "β"]))
    ['alpha', 'β']
    """

def entails(premise: BoolExpr, conclusion: BoolExpr) -> bool:
    """Test whether every satisfying assignment of the premise also satisfies the conclusion.

    Parameters
    ----------
    premise : BoolExpr
        Formula assumed true.
    conclusion : BoolExpr
        Formula to test under that assumption.

    Returns
    -------
    bool
        Whether the entailment holds.

    Examples
    --------
    >>> from symrs import BoolExpr, entails
    >>> p, q = map(BoolExpr.var, ("p", "q"))
    >>> entails(p & q, p)
    True
    """

def erf(argument: ExprLike | _Infinity) -> Expr:
    """Construct the real Gaussian error function.

    Parameters
    ----------
    argument : ExprLike
        Real argument.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import erf
    >>> print(erf(0))
    0
    """

def erfc(argument: ExprLike) -> Expr:
    """Construct the real complementary error function, equal to one minus erf.

    Parameters
    ----------
    argument : ExprLike
        Real argument.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import erfc
    >>> erfc(0).function_name()
    'Erfc'
    """

def eval_special(name: str, x: float, order: int | None = None) -> float:
    """Evaluate a named real special function in binary64 arithmetic.

    Parameters
    ----------
    name : str
        Supported real special function name, such as ``"gamma"``, ``"besselj"``,
        or ``"log_integral"`` (aliases ``"logintegral"`` and ``"li"``).
    x : float
        Real evaluation point.
    order : int or None, optional
        Required for ``polygamma``, ``exp_integral_e`` and ``polylog`` (order 2
        only); defaults to zero for Bessel functions and ``product_log``,
        which also supports branch -1. Omit for functions that do not take an order.

    Returns
    -------
    float
        Function value at the evaluation point.

    Examples
    --------
    >>> from symrs import eval_special
    >>> eval_special("erf", 0.0)
    0.0
    """

def eval_special_batch(
    name: str, points: Sequence[float], order: int | None = None
) -> list[float]:
    """Evaluate a named real special function at multiple binary64 points.

    If evaluation fails at a point, ``ValueError`` identifies the first
    failing index in input order.

    Parameters
    ----------
    name : str
        Supported real special function name, such as ``"gamma"``, ``"besselj"``,
        or ``"log_integral"`` (aliases ``"logintegral"`` and ``"li"``).
    points : sequence of float
        Real evaluation points in the order to process them.
    order : int or None, optional
        Required for ``polygamma``, ``exp_integral_e`` and ``polylog`` (order 2
        only); defaults to zero for Bessel functions and ``product_log``,
        which also supports branch -1. Omit for functions that do not take an order.

    Returns
    -------
    list of float
        Function values in input order.

    Examples
    --------
    >>> from symrs import eval_special_batch
    >>> eval_special_batch("erf", [0.0, 1.0])[0]
    0.0
    """

def exp_integral_e(n: ExprLike, z: ExprLike) -> Expr:
    """Construct the generalized real exponential integral Eₙ on the positive real axis.

    Parameters
    ----------
    n : ExprLike
        Order of the integral. Numerical evaluation requires a nonnegative integer.
    z : ExprLike
        Positive real argument.

    Returns
    -------
    Expr
        Symbolic generalized exponential integral.

    Examples
    --------
    >>> from symrs import exp_integral_e
    >>> exp_integral_e(1, 1).function_name()
    'ExpIntegralE'
    """

def exp_integral_ei(z: ExprLike) -> Expr:
    """Construct the real exponential integral Ei with a nonzero argument.

    Parameters
    ----------
    z : ExprLike
        Nonzero real argument.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import exp_integral_ei
    >>> exp_integral_ei(1).function_name()
    'ExpIntegralEi'
    """

def factor_int(n: int) -> dict[int, int]:
    """Factor a nonnegative integer into prime powers.

    Parameters
    ----------
    n : int
        Nonnegative integer to factor.

    Returns
    -------
    dict of int to int
        Mapping from prime factors to exponents, ordered by prime.
        For one, the result is ``{}``; for zero, ``{0: 1}``. Factors above
        ``2**64 - 1`` are probable primes.

    Examples
    --------
    >>> from symrs import factor_int
    >>> factor_int(72)
    {2: 3, 3: 2}
    """

def factor_int_batch(values: Sequence[int]) -> list[dict[int, int]]:
    """Factor a sequence of nonnegative integers and preserve input order.

    Parameters
    ----------
    values : sequence of int
        Nonnegative integers to factor.

    Returns
    -------
    list of dict
        One prime-to-exponent mapping per input, as in ``factor_int``.

    Examples
    --------
    >>> from symrs import factor_int_batch
    >>> factor_int_batch([12, 25, 1])
    [{2: 2, 3: 1}, {5: 2}, {}]
    """

def minimal_polynomial(expr: ExprLike | str, var: SymbolLike) -> Expr: ...
def integrate_by_parts(u: ExprLike | str, dv: ExprLike | str, var: SymbolLike) -> Expr: ...
def substitute_integral(integrand: ExprLike | str, var: SymbolLike, u_expr: ExprLike | str, u_sym: SymbolLike) -> Expr: ...

def first_integral_from_symmetry(
    omega: _OdeScalar, x: SymbolLike, y: SymbolLike, xi: _OdeScalar, eta: _OdeScalar
) -> LieFirstIntegral:
    """Certify a supplied point generator and integrate ``y' = omega`` locally.

    Parameters
    ----------
    omega : exact expression
        Right-hand side of the solved first-order equation.
    x, y : SymbolLike
        Distinct independent and dependent variable symbols.
    xi, eta : exact expression
        Coefficients of ``d/dx`` and ``d/dy`` in the point generator.

    Returns
    -------
    LieFirstIntegral
        A certified quadrature on a regular local chart and an explicit
        primitive when available.

    Raises
    ------
    ValueError
        If the generator is tangent to the ODE or certification fails.
    """

def first_order_point_symmetries(
    omega: _OdeScalar,
    x: SymbolLike,
    y: SymbolLike,
    degree: SupportsIndex = 2,
    denominator: _OdeScalar | None = None,
) -> list[PointSymmetry]:
    """Find a certified basis of Lie point generators for ``y' = omega``.

    Parameters
    ----------
    omega : exact expression
        Rational right-hand side in ``x`` and ``y``.
        The right-hand side and denominator may together contain at most
        two generic constant parameters.
    x, y : SymbolLike
        Distinct independent and dependent variable symbols.
    degree : int or SupportsIndex, optional
        Maximum total degree of the infinitesimal numerators, from 0 to 3.
    denominator : exact expression or None, optional
        A fixed nonzero polynomial shared by both infinitesimals.
        Its zeros are excluded. ``None`` searches polynomial generators.

    Returns
    -------
    list[PointSymmetry]
        Basis in the selected ansatz. An empty list does not exclude
        symmetries outside it.

    Raises
    ------
    ValueError
        If the equation or ansatz is unsupported, the search exceeds its
        limits, or certification fails.
    OverflowError
        If ``degree`` is outside the unsigned 8-bit range.
    """

def fourier_transform(expr: ExprLike, x: SymbolLike, k: SymbolLike) -> Expr | None:
    """Compute the ordinary-frequency Fourier transform on the real line.

    Parameters
    ----------
    expr : ExprLike
        Expression to transform.
    x : SymbolLike
        Original variable.
    k : SymbolLike
        Ordinary frequency variable.

    Returns
    -------
    Expr or None
        Transform with kernel ``exp(-2*pi*i*k*x)``, or ``None`` for an
        unsupported form.

    Examples
    --------
    >>> from symrs import Symbol, dirac_delta, fourier_transform
    >>> print(fourier_transform(dirac_delta(Symbol("x")), "x", "k"))
    1
    """

def fresnel_c(z: ExprLike) -> Expr:
    """Construct the real Fresnel cosine integral.

    Parameters
    ----------
    z : ExprLike
        Real argument.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import fresnel_c
    >>> fresnel_c(0).function_name()
    'FresnelC'
    """

def fresnel_s(z: ExprLike) -> Expr:
    """Construct the real Fresnel sine integral.

    Parameters
    ----------
    z : ExprLike
        Real argument.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import fresnel_s
    >>> fresnel_s(0).function_name()
    'FresnelS'
    """

def func(name: str, *args: ExprLike) -> Expr:
    """Construct an uninterpreted symbolic function application.

    Parameters
    ----------
    name : str
        Function name.
    *args : ExprLike
        Positional function arguments.

    Returns
    -------
    Expr
        Symbolic application of the named function.

    Examples
    --------
    >>> from symrs import func
    >>> print(func("f", 2))
    f(2)
    """

def gamma(argument: ExprLike) -> Expr:
    """Construct the real gamma function.

    Supported integer and half-integer values simplify exactly.

    Parameters
    ----------
    argument : ExprLike
        Real argument away from the poles at nonpositive integers.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import gamma
    >>> print(gamma(5))
    24
    """

def gammasimp(expr: ExprLike) -> Expr:
    """Simplify expressions using identities of the gamma function.

    Uses exact values, shifts, reflection, and duplication identities.

    Parameters
    ----------
    expr : ExprLike
        Expression containing gamma functions.

    Returns
    -------
    Expr
        Simplified expression.

    Examples
    --------
    >>> from symrs import func, gammasimp
    >>> print(gammasimp(func("gamma", 5)))
    24
    """

def gosper_sum(
    ratio_or_term: ExprLike, k: SymbolLike, *, term: bool = False
) -> GosperCertificate | None:
    """Find a rational Gosper multiplier that certifies a discrete antidifference.

    Reduction is algebraic; any canceled domain restrictions from the
    input are not part of the certificate.

    Parameters
    ----------
    ratio_or_term : ExprLike
        Shift quotient ``f(k+1)/f(k)`` by default, or the nonzero summand
        when ``term=True``.
    k : SymbolLike
        Summation index.
    term : bool, optional
        Pass a summand instead of its shift quotient. Supported summands
        are ``A(k)*q**k`` with rational function ``A`` over the rationals
        and positive rational ``q``.

    Returns
    -------
    GosperCertificate or None
        Certificate containing the multiplier and, in term mode, the
        antidifference. Return ``None`` if no rational multiplier exists.

    Examples
    --------
    >>> from symrs import Symbol, gosper_sum
    >>> k = Symbol("k")
    >>> gosper_sum(2, k).verify()
    True
    """

def gradient(
    expr: ExprLike, coords: Iterable[SymbolLike], system: CoordSystem = ...
) -> tuple[Expr, Expr, Expr]:
    """Compute the gradient of a scalar expression in three dimensions.

    Parameters
    ----------
    expr : ExprLike
        Scalar expression to differentiate.
    coords : iterable of SymbolLike
        Three coordinate symbols in chart order: ``(x, y, z)``,
        ``(r, theta, z)``, or ``(r, theta, phi)``. In spherical coordinates,
        ``theta`` is the polar angle and ``phi`` is the azimuth.
    system : CoordSystem, optional
        Cartesian (default), cylindrical, or spherical coordinate system.

    Returns
    -------
    tuple of Expr
        Three gradient components in the local orthonormal basis.

    Examples
    --------
    >>> from symrs import Symbol, gradient
    >>> x, y = Symbol("x"), Symbol("y")
    >>> gradient(x*y, [x, y, "z"]) == (y, x, 0)
    True
    """

def groebner(
    polynomials: Iterable[ExprLike | str],
    vars: Iterable[SymbolLike] | None = None,
    order: Literal["lex", "grevlex", "grlex"] = "lex",
    *,
    parameters: Iterable[SymbolLike] | None = None,
    domain: str | None = None,
    max_basis_terms: int | None = None,
    max_matrix_terms: int | None = None,
    max_critical_pairs: int | None = None,
    max_steps: int | None = None,
    max_coefficient_bits: int | None = None,
) -> list[Expr]:
    """Compute a reduced Gröbner basis over the rational numbers.

    Parameters
    ----------
    polynomials : iterable of ExprLike or str
        Exact polynomial generators; strings can contain expressions or
        equations.
    vars : iterable of SymbolLike or None, optional
        Variable order. If omitted, use canonical name order.
    order : {"lex", "grlex", "grevlex"}, optional
        Lexicographic (default), graded lexicographic, or graded reverse lexicographic order.

    Returns
    -------
    list of Expr
        Polynomial generators of the reduced Gröbner basis.

    Examples
    --------
    >>> from symrs import Symbol, groebner
    >>> x = Symbol("x")
    >>> groebner([2*x + 2], [x]) == [x + 1]
    True
    """

def heaviside(arg: ExprLike) -> Expr:
    """Construct the real Heaviside step function, using one half at the origin.

    Parameters
    ----------
    arg : ExprLike
        Real argument.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import heaviside
    >>> print(heaviside(0))
    1/2
    """

def hermite_h(degree: int, argument: ExprLike) -> Expr:
    """Evaluate the physicists' Hermite polynomial of a given degree at an exact argument.

    Parameters
    ----------
    degree : int
        Nonnegative polynomial degree.
    argument : ExprLike
        Value at which to evaluate the polynomial.

    Returns
    -------
    Expr
        Polynomial evaluated at the given argument.

    Examples
    --------
    >>> from symrs import hermite_h
    >>> hermite_h(2, 0) == -2
    True
    """

def hermite_he(degree: int, argument: ExprLike) -> Expr:
    """Evaluate the probabilists' Hermite polynomial of a given degree at an exact argument.

    Parameters
    ----------
    degree : int
        Nonnegative polynomial degree.
    argument : ExprLike
        Value at which to evaluate the polynomial.

    Returns
    -------
    Expr
        Polynomial evaluated at the given argument.

    Examples
    --------
    >>> from symrs import hermite_he
    >>> hermite_he(2, 0) == -1
    True
    """

def hessian(expr: ExprLike, vars: Iterable[SymbolLike]) -> Matrix:
    """Compute the matrix of second partial derivatives of a scalar expression.

    Parameters
    ----------
    expr : ExprLike
        Scalar expression to differentiate.
    vars : iterable of SymbolLike
        Variables in row and column order.

    Returns
    -------
    Matrix
        Hessian matrix with entry ``(i, j)`` given by the derivative in
        variables ``i`` and ``j``.

    Examples
    --------
    >>> from symrs import Symbol, hessian
    >>> x, y = Symbol("x"), Symbol("y")
    >>> print(hessian(x*y, [x, y])[0, 1])
    1
    """

def hurwitz_zeta(s: ExprLike, a: ExprLike) -> Expr:
    """Construct the real Hurwitz zeta function with its domain conditions.

    Parameters
    ----------
    s : ExprLike
        Real exponent different from one.
    a : ExprLike
        Positive real shift parameter.

    Returns
    -------
    Expr
        Symbolic Hurwitz zeta expression.

    Examples
    --------
    >>> from symrs import hurwitz_zeta
    >>> hurwitz_zeta(2, 1).function_name()
    'Zeta'
    """

def hyper(upper: Iterable[ExprLike], lower: Iterable[ExprLike], argument: ExprLike) -> Expr:
    """Construct a real generalized hypergeometric pFq expression.

    For p upper and q lower parameters, supports p <= q for real arguments
    and p = q + 1 for arguments of absolute value less than one. The
    result does not imply analytic continuation or convergence on the boundary.

    Parameters
    ----------
    upper : iterable of ExprLike
        The p upper parameters (at most 16).
    lower : iterable of ExprLike
        The q lower parameters (at most 16); none may be a nonpositive integer.
    argument : ExprLike
        Power-series argument.

    Returns
    -------
    Expr
        Symbolic generalized hypergeometric expression.

    Examples
    --------
    >>> from symrs import hyper
    >>> hyper([], [], 0).function_name()
    'HypergeometricPFQ'
    """

def im(argument: ExprLike, assumptions: _Assumptions | None = None) -> Expr:
    """Extract the symbolic imaginary part under the available assumptions.

    Parameters
    ----------
    argument : ExprLike
        Expression to project.
    assumptions : Assumptions, optional
        Additional facts about symbols used to simplify the result.

    Returns
    -------
    Expr
        Imaginary part of the argument.

    Examples
    --------
    >>> from symrs import I, im
    >>> print(im(2 + 3*I))
    3
    """

def integer(value: int) -> Expr:
    """Construct an exact symbolic integer.

    Parameters
    ----------
    value : int
        Signed integer of arbitrary precision.

    Returns
    -------
    Expr
        Exact integer expression.

    Examples
    --------
    >>> from symrs import integer
    >>> print(integer(-17))
    -17
    """

def integer_partitions(
    n: int, *, max_n: int | None = None, max_partitions: int | None = None
) -> list[list[int]]:
    """List the unrestricted integer partitions of a nonnegative integer.

    Parameters
    ----------
    n : int
        Nonnegative integer to partition.
    max_n : int, optional
        Inclusive limit on n. No degree limit by default.
    max_partitions : int, optional
        Inclusive limit on the number of results. Checked before enumeration.

    Returns
    -------
    list of list of int
        Partitions in descending lexicographic order, with parts in
        nonincreasing order. Zero has the single empty partition.

    Examples
    --------
    >>> from symrs import integer_partitions
    >>> integer_partitions(4)
    [[4], [3, 1], [2, 2], [2, 1, 1], [1, 1, 1, 1]]
    """

def inverse_fourier_transform(expr: ExprLike, k: SymbolLike, x: SymbolLike) -> Expr | None:
    """Invert the ordinary-frequency Fourier transform on the real line.

    Parameters
    ----------
    expr : ExprLike
        Frequency-domain expression.
    k : SymbolLike
        Ordinary frequency variable.
    x : SymbolLike
        Output variable.

    Returns
    -------
    Expr or None
        Inverse with kernel ``exp(2*pi*i*k*x)``, or ``None`` for an
        unsupported form.

    Examples
    --------
    >>> from symrs import Symbol, dirac_delta, inverse_fourier_transform
    >>> inverse_fourier_transform(1, "k", "x") == dirac_delta(Symbol("x"))
    True
    """

def inverse_laplace_transform(
    expr: ExprLike, frequency: SymbolLike, time: SymbolLike
) -> Expr | None:
    """Invert a supported one-sided Laplace transform for nonnegative time.

    Parameters
    ----------
    expr : ExprLike
        Laplace-domain expression.
    frequency : SymbolLike
        Laplace frequency variable.
    time : SymbolLike
        Time variable.

    Returns
    -------
    Expr or None
        Inverse with a nonnegative-time condition, or ``None`` if unsupported.

    Examples
    --------
    >>> from symrs import Symbol, dirac_delta, laplace_transform
    >>> from symrs import inverse_laplace_transform
    >>> t, s = Symbol("t"), Symbol("s")
    >>> image = laplace_transform(dirac_delta(t - 2), t, s)
    >>> result = inverse_laplace_transform(image, s, t)
    >>> result.function_name(), result.function_args() == [t - 2]
    ('DiracDelta', True)
    """

def inverse_mellin_transform(
    expr: ExprLike,
    s: SymbolLike,
    x: SymbolLike,
    *,
    strip: tuple[ExprLike | None, ExprLike | None] | None = None,
) -> Expr | None:
    """Invert a supported Mellin transform on its default contour or on a specified strip.

    Invalid bounds raise ``ValueError``.

    Parameters
    ----------
    expr : ExprLike
        Mellin-domain expression.
    s : SymbolLike
        Mellin variable.
    x : SymbolLike
        Output variable on the positive real axis.
    strip : tuple of ExprLike or None, optional
        Open strip ``(lower, upper)`` containing the real part of the
        contour; either endpoint may be ``None`` for an unbounded side.
        Omit to use the default contour.

    Returns
    -------
    Expr or None
        Certified inverse Mellin transform, or ``None`` if inversion
        cannot be certified.

    Examples
    --------
    >>> from symrs import Symbol, exp, inverse_mellin_transform, mellin_transform
    >>> s, x = Symbol("s"), Symbol("x")
    >>> image, strip = mellin_transform(exp(-x), x, s)
    >>> inverse_mellin_transform(image, s, x, strip=strip) == exp(-x)
    True
    """

def is_equivalent(left: BoolExpr, right: BoolExpr) -> bool:
    """Test whether two Boolean formulas agree under every assignment.

    Parameters
    ----------
    left, right : BoolExpr
        Formulas to compare.

    Returns
    -------
    bool
        Whether the formulas are logically equivalent.

    Examples
    --------
    >>> from symrs import BoolExpr, is_equivalent
    >>> p, q = map(BoolExpr.var, ("p", "q"))
    >>> is_equivalent(~(p & q), ~p | ~q)
    True
    """

def is_prime(n: int) -> bool:
    """Test primality of a nonnegative integer.

    Parameters
    ----------
    n : int
        Nonnegative integer to test.

    Returns
    -------
    bool
        Exact primality through ``2**64 - 1``. For larger integers,
        ``True`` indicates a probable prime.

    Examples
    --------
    >>> from symrs import is_prime
    >>> is_prime(97), is_prime(99)
    (True, False)
    """

def is_tautology(expr: BoolExpr) -> bool:
    """Test whether a Boolean formula is true under every assignment.

    Parameters
    ----------
    expr : BoolExpr
        Formula to test.

    Returns
    -------
    bool
        Whether the formula is a tautology.

    Examples
    --------
    >>> from symrs import BoolExpr, is_tautology
    >>> p = BoolExpr.var("p")
    >>> is_tautology(p | ~p)
    True
    """

def jacobian(exprs: Iterable[ExprLike], vars: Iterable[SymbolLike]) -> Matrix:
    """Compute the matrix of first partial derivatives of a list of expressions.

    Parameters
    ----------
    exprs : iterable of ExprLike
        Expressions in row order.
    vars : iterable of SymbolLike
        Variables in column order.

    Returns
    -------
    Matrix
        Jacobian with entry ``(i, j)`` given by the derivative of
        expression ``i`` with respect to variable ``j``.

    Examples
    --------
    >>> from symrs import Symbol, jacobian
    >>> x, y = Symbol("x"), Symbol("y")
    >>> print(jacobian([x*y, y**2], [x, y])[1, 1])
    2*y
    """

def laguerre_l(degree: int, argument: ExprLike) -> Expr:
    """Evaluate the ordinary Laguerre polynomial of a given degree at an exact argument.

    Parameters
    ----------
    degree : int
        Nonnegative polynomial degree.
    argument : ExprLike
        Value at which to evaluate the polynomial.

    Returns
    -------
    Expr
        Polynomial evaluated at the given argument.

    Examples
    --------
    >>> from symrs import laguerre_l
    >>> laguerre_l(1, 2) == -1
    True
    """

def laplace_transform(expr: ExprLike, time: SymbolLike, frequency: SymbolLike) -> Expr | None:
    """Compute the one-sided Laplace transform of a supported expression.

    Parameters
    ----------
    expr : ExprLike
        Time-domain expression; supported forms include affine impulses
        and causal delays.
    time : SymbolLike
        Time variable.
    frequency : SymbolLike
        Laplace frequency variable.

    Returns
    -------
    Expr or None
        Laplace transform with its convergence condition, or ``None`` for
        an unsupported form.

    Examples
    --------
    >>> from symrs import Symbol, dirac_delta, laplace_transform
    >>> t = Symbol("t")
    >>> print(laplace_transform(dirac_delta(t - 2), t, "s"))
    exp(-2*s)
    """

def laplacian(expr: ExprLike, coords: Iterable[SymbolLike], system: CoordSystem = ...) -> Expr:
    """Compute the scalar Laplacian in a three-dimensional coordinate chart.

    Parameters
    ----------
    expr : ExprLike
        Scalar expression to differentiate.
    coords : iterable of SymbolLike
        Three coordinate symbols in chart order: ``(x, y, z)``,
        ``(r, theta, z)``, or ``(r, theta, phi)``. In spherical coordinates,
        ``theta`` is the polar angle and ``phi`` is the azimuth.
    system : CoordSystem, optional
        Cartesian (default), cylindrical, or spherical coordinate system.

    Returns
    -------
    Expr
        Scalar Laplacian.

    Examples
    --------
    >>> from symrs import Symbol, laplacian
    >>> x, y = Symbol("x"), Symbol("y")
    >>> print(laplacian(x**2 + y**2, [x, y, "z"]))
    4
    """

def gegenbauer_c(n: int, lam: ExprLike, x: ExprLike) -> Expr:
    """Evaluate the Gegenbauer (ultraspherical) polynomial C_n^{(lam)}(x)."""

def jacobi_p(n: int, alpha: ExprLike, beta: ExprLike, x: ExprLike) -> Expr:
    """Evaluate the Jacobi polynomial P_n^{(alpha, beta)}(x)."""

def wigner_d(twice_j: int, twice_m_prime: int, twice_m: int, beta: ExprLike) -> Expr:
    """Evaluate Wigner's small d-matrix element d^j_{m',m}(beta) using doubled integer spins."""

def legendre_p(degree: ExprLike, argument: ExprLike) -> Expr:
    """Evaluate the Legendre polynomial of a given degree at an exact argument.

    Parameters
    ----------
    degree : int
        Nonnegative polynomial degree.
    argument : ExprLike
        Value at which to evaluate the polynomial.

    Returns
    -------
    Expr
        Polynomial evaluated at the given argument.

    Examples
    --------
    >>> from symrs import legendre_p
    >>> legendre_p(2, 1) == 1
    True
    """

def log_gamma(z: ExprLike) -> Expr:
    """Construct the real logarithm of the gamma function on the positive real axis.

    Parameters
    ----------
    z : ExprLike
        Positive real argument.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import log_gamma
    >>> log_gamma(1).function_name()
    'LogGamma'
    """

def log_integral(z: ExprLike) -> Expr:
    """Construct the real logarithmic integral for a positive argument other than one.

    Parameters
    ----------
    z : ExprLike
        Positive real argument different from one.

    Returns
    -------
    Expr
        Exact symbolic result.

    Examples
    --------
    >>> from symrs import log_integral
    >>> log_integral(2).function_name()
    'LogIntegral'
    """

def expand_log(expr: ExprLike, assumptions: _Assumptions | None = None) -> Expr:
    """Expand logarithms of products, quotients, and powers justified by positivity assumptions."""

def logcombine(expr: ExprLike, assumptions: _Assumptions | None = None) -> Expr:
    """Combine real logarithms when their arguments can be proved positive.

    Parameters
    ----------
    expr : ExprLike
        Expression containing logarithms.
    assumptions : Assumptions, optional
        Additional facts used along with declared symbol assumptions;
        positivity is never forced.

    Returns
    -------
    Expr
        Expression after supported logarithm combinations.

    Examples
    --------
    >>> from symrs import Assumptions, Symbol, log, logcombine
    >>> x, y = Symbol("x"), Symbol("y")
    >>> facts = Assumptions()
    >>> _ = facts.positive(x)
    >>> _ = facts.positive(y)
    >>> logcombine(log(x) + log(y), assumptions=facts).function_args() == [x*y]
    True
    """

def macaulay_resultant(
    polys: Iterable[Polynomial | ExprLike | str], vars: Iterable[SymbolLike]
) -> Expr:
    """Compute the exact projective resultant of a square system of homogeneous forms.

    Parameters
    ----------
    polys : iterable of Polynomial, ExprLike or str
        Nonzero polynomials homogeneous of positive degree in `vars` only.
        Different forms may have different degrees.
    vars : iterable of SymbolLike
        Distinct ordered coordinates, one per form. Other symbols are polynomial parameters.

    Returns
    -------
    Expr
        An exact polynomial in the parameters, normalized to one for matching pure powers of the
        ordered variables. It vanishes exactly when the forms share a projective
        root over the algebraic closure, including roots at infinity.

    Raises
    ------
    ValueError
        If the system is empty or not square, the coordinates repeat, or a
        form is zero, constant, nonhomogeneous, domain-restricted, not a
        polynomial in the coordinates and parameters.

    Examples
    --------
    >>> from symrs import macaulay_resultant, symbols
    >>> x, y, z = symbols("x y z")
    >>> f = x**3 + y**3 + z**3
    >>> macaulay_resultant([f.diff(v) for v in (x, y, z)], [x, y, z]) == 3**12
    True
    """

def mellin_transform(
    expr: ExprLike, x: SymbolLike, s: SymbolLike
) -> tuple[Expr, tuple[Expr | None, Expr | None]] | None:
    """Compute the Mellin transform on the positive real axis.

    Parameters
    ----------
    expr : ExprLike
        Integrand before multiplication by x**(s - 1).
    x : SymbolLike
        Integration variable.
    s : SymbolLike
        Transform variable.

    Returns
    -------
    tuple or None
        Pair (image, (lower, upper)), with the open strip lower < Re(s) < upper.
        A None endpoint is unbounded; a None result indicates an unsupported form.

    Examples
    --------
    >>> from symrs import mellin_transform
    >>> from symrs import exp, parse, S
    >>> x = S("x")
    >>> image, strip = mellin_transform(exp(-x), x, "s")
    >>> image == parse("Gamma(s)") and strip == (0, None)
    True
    """

def mobius(n: int) -> int:
    """Evaluate the Möbius function of a positive integer.

    Parameters
    ----------
    n : int
        Positive integer.

    Returns
    -------
    int
        Zero if n has a repeated prime factor, otherwise (-1)**k for k distinct
        prime factors.

    Examples
    --------
    >>> from symrs import mobius
    >>> [mobius(1), mobius(6), mobius(12)]
    [1, 1, 0]
    """

def mod_inverse(value: int, modulus: int) -> int | None:
    """Find the least nonnegative multiplicative inverse modulo an integer.

    Parameters
    ----------
    value : int
        Integer to invert.
    modulus : int
        Modulus.

    Returns
    -------
    int or None
        The inverse, or None if the modulus is nonpositive or no inverse exists.

    Examples
    --------
    >>> from symrs import mod_inverse
    >>> mod_inverse(3, 11)
    4
    >>> mod_inverse(6, 9) is None
    True
    """

def multivariate_taylor(
    expr: ExprLike, point: Iterable[tuple[SymbolLike, ExprLike]], order: int
) -> tuple[Expr, int]:
    """Expand an expression through a given total degree about multiple centers.

    Parameters
    ----------
    expr : ExprLike
        Input expression.
    point : iterable of (SymbolLike, ExprLike)
        Expansion variables and their centers.
    order : int
        Inclusive nonnegative total degree.

    Returns
    -------
    tuple of (Expr, int)
        Taylor polynomial and remainder order.

    Examples
    --------
    >>> from symrs import multivariate_taylor
    >>> from symrs import symbols
    >>> from symrs import exp
    >>> x, y = symbols("x y")
    >>> poly, remainder = multivariate_taylor(exp(x+y), [(x, 0), (y, 0)], 1)
    >>> poly == 1 + x + y and remainder == 2
    True
    """

def next_prime(n: int) -> int:
    """Find the smallest prime strictly greater than a nonnegative integer.

    Parameters
    ----------
    n : int
        Nonnegative lower bound.

    Returns
    -------
    int
        Next prime; candidates above 2**64 - 1 are tested for probable primality.

    Examples
    --------
    >>> from symrs import next_prime
    >>> next_prime(11)
    13
    """

def nsimplify(
    value: float, constants: Iterable[str] | None = None, tolerance: float = 1e-12
) -> Expr | None:
    """Recognize a floating-point value as an exact rational or rational linear combination.

    Parameters
    ----------
    value : float
        Finite value to recognize.
    constants : iterable of str or None, optional
        Allowed constants: pi, e, sqrt2, sqrt3, sqrt5, ln2, and pi_squared.
        The constant 1 is always available.
    tolerance : float, optional
        Positive finite absolute tolerance (default 1e-12).

    Returns
    -------
    Expr or None
        A candidate within tolerance, or None if the bounded search finds none.

    Examples
    --------
    >>> from symrs import nsimplify
    >>> from symrs import rational
    >>> nsimplify(0.3333333333333333) == rational(1, 3)
    True
    """

def nsolve(
    expr: ExprLike | Eq, var: SymbolLike, x0: float, tol: float = 1e-12, max_iter: int = 100
) -> float:
    """Find a real zero near an initial guess using Newton iteration.

    Parameters
    ----------
    expr : ExprLike or Eq
        Expression to set to zero, or equation.
    var : SymbolLike
        Independent variable or its name.
    x0 : float
        Finite initial guess.
    tol : float, optional
        Positive finite tolerance for the residual and scaled Newton correction.
    max_iter : int, optional
        Maximum number of Newton updates (1 to 10,000).

    Returns
    -------
    float
        Approximate root; raises ValueError when evaluation fails or iteration
        does not converge.

    Examples
    --------
    >>> from symrs import nsolve
    >>> from symrs import S
    >>> x = S("x")
    >>> round(nsolve(x**2 - 2, x, 1.0), 8)
    1.41421356
    """

def parse(text: str, mode: ParseMode = ParseMode.Standard) -> Expr:
    """Parse an exact expression in standard or Mathematica syntax.

    Parameters
    ----------
    text : str
        Expression text.
    mode : ParseMode, optional
        Standard (default) accepts explicit operators, including ``^`` and ``**``
        for powers. Mathematica accepts bracketed function applications.

    Returns
    -------
    Expr
        Parsed exact expression.

    Examples
    --------
    >>> from symrs import ParseMode, parse
    >>> from symrs.interop import parse_mathematica
    >>> parse("x**2 + x^2") == parse("2*x^2")
    True
    >>> parse("Sin[x]", ParseMode.Mathematica) == parse_mathematica("Sin[x]")
    True
    """

def parse_mathematica(text: str) -> Expr:
    """Parse exact Mathematica expression syntax without evaluating applications.

    Parameters
    ----------
    text : str
        Mathematica expression text, with square brackets for arguments.

    Returns
    -------
    Expr
        Parsed symbolic expression.

    Examples
    --------
    >>> from symrs.interop import parse_mathematica, to_mathematica
    >>> to_mathematica(parse_mathematica("f[x]"))
    'f[x]'
    """

def partition_number(n: int, *, max_n: int | None = None) -> int:
    """Count the unordered partitions of a nonnegative integer.

    Parameters
    ----------
    n : int
        Nonnegative integer to partition.
    max_n : int, optional
        Inclusive limit on n. No degree limit by default.

    Returns
    -------
    int
        Number of partitions into positive integers, including one empty partition
        for n = 0.

    Examples
    --------
    >>> from symrs import partition_number
    >>> partition_number(5)
    7
    """

def polygamma(order: int, argument: ExprLike) -> Expr:
    """Construct the real polygamma function of a nonnegative integer order.

    Parameters
    ----------
    order : int
        Nonnegative derivative order; zero selects the digamma function.
    argument : ExprLike
        Argument of the real polygamma function.

    Returns
    -------
    Expr
        The resulting symbolic expression.

    Examples
    --------
    >>> from symrs import polygamma
    >>> from symrs import digamma
    >>> polygamma(0, 1) == digamma(1)
    True
    """

def polylog(order: ExprLike, argument: ExprLike) -> Expr:
    """Construct the exact polylogarithm with a numeric or symbolic order.

    Parameters
    ----------
    order : ExprLike
        Polylogarithm order.
    argument : ExprLike
        Argument of the polylogarithm.

    Returns
    -------
    Expr
        The resulting symbolic expression.

    Examples
    --------
    >>> from symrs import polylog
    >>> polylog(2, 0) == 0
    True
    """

def polynomial(
    expression: ExprLike | str, vars: Iterable[SymbolLike] | None = None
) -> Polynomial:
    """Build a polynomial over the rationals from an expression or a source string.

    Parameters
    ----------
    expression : ExprLike or str
        Input to expand and convert to polynomial form.
    vars : iterable of SymbolLike or None, optional
        Ordered ring variables; if omitted or empty, infer them from the expression.

    Returns
    -------
    Polynomial
        Polynomial in the selected variables.

    Examples
    --------
    >>> from symrs import polynomial
    >>> from symrs import parse
    >>> polynomial("(x + 1)^2", ["x"]).to_expr() == parse("x^2 + 2*x + 1")
    True
    """

def pos_form(
    variables: Sequence[str], minterms: Sequence[int], dont_cares: Sequence[int] | None = None
) -> BoolExpr:
    """Minimize a Boolean truth table as a product of sums.

    Parameters
    ----------
    variables : sequence of str
        Ordered variable names, beginning with the most significant row-index bit.
    minterms : sequence of int
        Zero-based truth-table row indices where the formula must be true.
    dont_cares : sequence of int or None, optional
        Row indices where either truth value is allowed.

    Returns
    -------
    BoolExpr
        Conjunction of disjunctions consistent with the specified rows.

    Examples
    --------
    >>> from symrs import pos_form
    >>> from symrs import BoolExpr
    >>> pos_form(["a", "b"], [1, 3]) == BoolExpr.var("b")
    True
    """

def pow_rational(base: ExprLike, numerator: int, denominator: int) -> Expr:
    """Raise an expression to an exact rational power.

    Parameters
    ----------
    base : ExprLike
        Base expression.
    numerator, denominator : int
        Exponent numerator and nonzero denominator.

    Returns
    -------
    Expr
        The resulting symbolic expression.

    Examples
    --------
    >>> from symrs import pow_rational
    >>> pow_rational(16, 3, 4) == 8
    True
    """

def powdenest(
    expr: ExprLike, assumptions: _Assumptions | None = None, *, force: bool = False
) -> Expr:
    """Denest powers where doing so is valid on the real branch.

    Parameters
    ----------
    expr : ExprLike
        Input expression.
    assumptions : Assumptions or None, optional
        Local facts used to establish when denesting is valid.
    force : bool, optional
        Allow denesting by attaching inferred positivity as a guard.

    Returns
    -------
    Expr
        The resulting symbolic expression.

    Examples
    --------
    >>> from symrs import powdenest
    >>> from symrs import sqrt, S
    >>> x = S("x")
    >>> expr = sqrt(x**2)
    >>> powdenest(expr) == expr
    True
    >>> "real_positive(x)" in str(powdenest(expr, force=True))
    True
    """

def prev_prime(n: int) -> int | None:
    """Find the largest prime strictly smaller than a nonnegative integer.

    Parameters
    ----------
    n : int
        Nonnegative upper bound.

    Returns
    -------
    int or None
        Previous prime, or None for n <= 2; candidates above 2**64 - 1 are
        tested for probable primality.

    Examples
    --------
    >>> from symrs import prev_prime
    >>> prev_prime(11)
    7
    """

def prime_pi(limit: int) -> int:
    """Count the primes no greater than a given integer.

    Parameters
    ----------
    limit : int
        Inclusive nonnegative 64-bit bound.

    Returns
    -------
    int
        Number of primes through limit.

    Examples
    --------
    >>> from symrs import prime_pi
    >>> prime_pi(10)
    4
    """

def primitive_root(modulus: int) -> int | None:
    """Find the least positive primitive root of a modulus.

    Parameters
    ----------
    modulus : int
        Nonnegative modulus.

    Returns
    -------
    int or None
        Least positive generator of the units modulo modulus, or None if
        no primitive root exists for the modulus.

    Examples
    --------
    >>> from symrs import primitive_root
    >>> primitive_root(7)
    3
    >>> primitive_root(8) is None
    True
    """

def product_log(z: ExprLike, branch: int | None = None) -> Expr:
    """Construct the Lambert W function on the selected branch.

    Parameters
    ----------
    z : ExprLike
        Argument of Lambert W.
    branch : int or None, optional
        None or 0 selects the principal real branch; other integers produce
        formal applications without numeric evaluation or domain validation.

    Returns
    -------
    Expr
        The resulting symbolic expression.

    Examples
    --------
    >>> from symrs import product_log
    >>> product_log(0) == 0
    True
    """

def _radical_roots(
    polynomial: Iterable[Expr] | Expr,
    var: SymbolLike | None = None,
    assumptions: _Assumptions | None = None,
) -> list[tuple[Expr, int]] | None: ...

def radsimp(expr: ExprLike) -> Expr:
    """Rationalize denominators containing one or two real square-root terms.

    Parameters
    ----------
    expr : ExprLike
        Input expression.

    Returns
    -------
    Expr
        The resulting symbolic expression.

    Examples
    --------
    >>> from symrs import radsimp
    >>> from symrs import sqrt
    >>> str(radsimp(1 / sqrt(2)))
    '1/2*2^(1/2) where nonzero(2^(1/2))'
    """

def rational(numerator: int, denominator: int) -> Expr:
    """Construct an exact rational number.

    Parameters
    ----------
    numerator, denominator : int
        Numerator and nonzero denominator.

    Returns
    -------
    Expr
        Exact fraction reduced to lowest terms.

    Examples
    --------
    >>> from symrs import rational
    >>> str(rational(6, 8))
    '3/4'
    """

def re(argument: ExprLike, assumptions: _Assumptions | None = None) -> Expr:
    """Extract the real part of an expression under optional assumptions.

    Parameters
    ----------
    argument : ExprLike
        Expression to project onto its real part.
    assumptions : Assumptions or None, optional
        Local facts for simplifying the projection.

    Returns
    -------
    Expr
        The resulting symbolic expression.

    Examples
    --------
    >>> from symrs import re
    >>> from symrs import I
    >>> re(3 + 2*I) == 3
    True
    """

def real_roots(poly_or_expr: Polynomial | ExprLike | Eq, var: SymbolLike) -> list[RealRoot]:
    """Isolate and sort the distinct real roots of an exact rational polynomial.

    Parameters
    ----------
    poly_or_expr : Polynomial or ExprLike or Eq
        Univariate polynomial or equation in var.
    var : SymbolLike
        Independent variable or its name.

    Returns
    -------
    list of RealRoot
        Roots in increasing order with their multiplicities.

    Examples
    --------
    >>> from symrs import real_roots
    >>> from symrs import S
    >>> x = S("x")
    >>> roots = real_roots((x - 1)**2 * (x + 2), x)
    >>> [(float(root), root.multiplicity) for root in roots]
    [(-2.0, 1), (1.0, 2)]
    """

def reduce_second_order_lie(
    rhs: _OdeScalar,
    x: SymbolLike,
    y: SymbolLike,
    p: SymbolLike,
    xi: _OdeScalar,
    eta: _OdeScalar,
    coordinates: CanonicalCoordinates | None = None,
) -> LieReduction:
    """Reduce ``y'' = rhs`` to first order using a certified point generator.

    Parameters
    ----------
    rhs : exact expression
        Right-hand side written in terms of ``x``, ``y``, and ``p``.
    x, y, p : SymbolLike
        Distinct independent variable, dependent variable, and first
        derivative symbols.
    xi, eta : exact expression
        Coefficients of ``d/dx`` and ``d/dy``; neither may depend on ``p``.
    coordinates : CanonicalCoordinates or None, optional
        Chart to certify for the generator. A nonzero constant translation
        supplies its own chart when this argument is omitted.

    Returns
    -------
    LieReduction
        The reduced equation and chart for reconstruction, valid where
        the chart is smooth and invertible and ``dr/dx`` is nonzero.

    Raises
    ------
    ValueError
        If a required chart is missing or the reduction cannot be certified.
    """

def register_numeric_callback(name: str, specification: dict[str, Callable[..., Any]]) -> None:
    """Register Python implementations for numeric calls to a symbolic function.

    Parameters
    ----------
    name : str
        Symbolic function name.
    specification : dict of str to callable
        Callbacks keyed by float, complex, decimal, or decimal_complex;
        each accepts the function arguments in the selected numeric type.

    Returns
    -------
    None
        Replaces any existing callback table for the name.

    Notes
    -----
    The registration is process-wide.

    Examples
    --------
    >>> from symrs._symrs import register_numeric_callback
    >>> from symrs import E, symbols
    >>> register_numeric_callback("doc_twice", {"float": lambda x: 2*x})
    >>> x = S("x")
    >>> E("doc_twice(x)").evalf({x: 3.0})
    6.0
    """

def _residue(expr: Expr, var: SymbolLike, point: Expr | None) -> Expr: ...

def resultant(left: ExprLike, right: ExprLike, variable: SymbolLike) -> Expr:
    """Eliminate one variable from two exact polynomials by taking their resultant.

    Parameters
    ----------
    left, right : ExprLike
        Exact polynomials in the elimination variable; other symbols remain
        polynomial parameters.
    variable : SymbolLike
        Elimination variable or its name.

    Returns
    -------
    Expr
        The resulting symbolic expression.

    Examples
    --------
    >>> from symrs import resultant
    >>> from symrs import S
    >>> x = S("x")
    >>> resultant(x**2 - 1, x - 2, x) == 3
    True
    """

def _rsolve_first_order(
    p_next: ExprLike, p_curr: ExprLike, rhs: ExprLike, var: SymbolLike, a0: ExprLike | None = None
) -> FirstOrderRecurrenceSolution: ...
def _rsolve_linear(
    coeffs: Iterable[ExprLike],
    forcing: ExprLike,
    var: SymbolLike,
    initial_conditions: Iterable[tuple[int, ExprLike]] | dict[int, ExprLike] | None = None,
) -> LinearRecurrenceSolution: ...

def satisfiable(expr: BoolExpr) -> dict[str, bool] | None:
    """Find an assignment that makes a Boolean expression true.

    Parameters
    ----------
    expr : BoolExpr
        Boolean formula.

    Returns
    -------
    dict of str to bool or None
        One satisfying assignment, or None if the formula is unsatisfiable.

    Examples
    --------
    >>> from symrs import satisfiable
    >>> from symrs import BoolExpr
    >>> a = BoolExpr.var("a")
    >>> satisfiable(a)
    {'a': True}
    >>> satisfiable(a & ~a) is None
    True
    """

def second_order_point_symmetries(
    rhs: _OdeScalar,
    x: SymbolLike,
    y: SymbolLike,
    p: SymbolLike,
    degree: SupportsIndex = 2,
    denominator: _OdeScalar | None = None,
) -> list[PointSymmetry]:
    """Find a certified basis of Lie point generators for ``y'' = rhs``.

    Parameters
    ----------
    rhs : exact expression
        Rational right-hand side in ``x``, ``y``, and ``p``.
        The right-hand side and denominator may together contain at most
        two generic constant parameters.
    x, y, p : SymbolLike
        Distinct independent variable, dependent variable, and first
        derivative symbols.
    degree : int or SupportsIndex, optional
        Maximum total degree of the infinitesimal numerators, from 0 to 3.
    denominator : exact expression or None, optional
        A fixed nonzero polynomial, independent of ``p``, shared by both
        infinitesimals. Its zeros are excluded. ``None`` searches polynomial
        generators.

    Returns
    -------
    list[PointSymmetry]
        Basis in the selected ansatz. The infinitesimals do not depend on
        ``p``, and an empty basis does not rule out symmetries outside it.

    Raises
    ------
    ValueError
        If the equation or ansatz is unsupported, the search exceeds its
        limits, or certification fails.
    OverflowError
        If ``degree`` is outside the unsigned 8-bit range.
    """

def set_namespace(namespace: str | None) -> str | None:
    """Set the calling thread's default namespace for symbol construction.

    Parameters
    ----------
    namespace : str or None
        Namespace for subsequent unqualified names created with S or symbols;
        a None or empty string clears it.

    Returns
    -------
    str or None
        Previous namespace, which can be passed back to restore it.

    Examples
    --------
    >>> from symrs import set_namespace
    >>> from symrs import S
    >>> previous = set_namespace("doc_ns")
    >>> try:
    ...     str(S("x"))
    ... finally:
    ...     _ = set_namespace(previous)
    'doc_ns::x'
    """

def sieve_primes(limit: int) -> list[int]:
    """List the primes no greater than a given integer.

    Parameters
    ----------
    limit : int
        Inclusive nonnegative 64-bit bound.

    Returns
    -------
    list of int
        Primes in increasing order.

    Examples
    --------
    >>> from symrs import sieve_primes
    >>> sieve_primes(10)
    [2, 3, 5, 7]
    """

def simplify_logic(expr: BoolExpr) -> BoolExpr:
    """Minimize a Boolean expression as a sum of products or product of sums.

    Parameters
    ----------
    expr : BoolExpr
        Input formula.

    Returns
    -------
    BoolExpr
        An equivalent simplified formula, or the input unchanged when it uses
        more than eight variables.

    Examples
    --------
    >>> from symrs import simplify_logic
    >>> from symrs import BoolExpr
    >>> a, b = BoolExpr.var("a"), BoolExpr.var("b")
    >>> simplify_logic(a & (a | b)) == a
    True
    """

def sin_integral(z: ExprLike) -> Expr:
    """Construct the real sine integral Si(z).

    Parameters
    ----------
    z : ExprLike
        Upper limit of the integral of sin(t)/t from zero.

    Returns
    -------
    Expr
        The resulting symbolic expression.

    Examples
    --------
    >>> from symrs import sin_integral
    >>> from symrs import S
    >>> x = S("x")
    >>> str(sin_integral(x))
    'SinIntegral(x)'
    """

def sinh_integral(z: ExprLike) -> Expr:
    """Construct the real hyperbolic sine integral Shi(z).

    Parameters
    ----------
    z : ExprLike
        Upper limit of the integral of sinh(t)/t from zero.

    Returns
    -------
    Expr
        The resulting symbolic expression.

    Examples
    --------
    >>> from symrs import sinh_integral
    >>> from symrs import S
    >>> x = S("x")
    >>> str(sinh_integral(x))
    'SinhIntegral(x)'
    """

def lie_solve(
    omega: _OdeScalar,
    x: SymbolLike,
    y: SymbolLike,
    degree: SupportsIndex = 2,
    denominator: _OdeScalar | None = None,
) -> LieFirstIntegral:
    """Find a transverse point symmetry and integrate ``y' = omega`` locally.

    Parameters
    ----------
    omega : exact expression
        Rational right-hand side in ``x`` and ``y``, as in
        `first_order_point_symmetries`.
    x, y : SymbolLike
        Distinct independent and dependent variable symbols.
    degree : int or SupportsIndex, optional
        Maximum total degree of the infinitesimal numerators, from 0 to 3.
    denominator : exact expression or None, optional
        A fixed nonzero polynomial shared by both infinitesimals.
        Its zeros are excluded. ``None`` searches polynomial generators.

    Returns
    -------
    LieFirstIntegral
        A certified quadrature from the first transverse generator in the
        basis and an explicit primitive when available.

    Raises
    ------
    ValueError
        If the search or certification fails, or the selected ansatz
        contains no transverse generator.
    OverflowError
        If ``degree`` is outside the unsigned 8-bit range.
    """

def _solve_first_order_ode(
    x: SymbolLike,
    y: SymbolLike,
    deriv_coeff: ExprLike,
    remainder: ExprLike | Eq,
    constant: str = "C1",
    ic: tuple[ExprLike, ExprLike] | None = None,
) -> OdeSolution: ...

def kovacic(a: _OdeScalar, b: _OdeScalar, x: SymbolLike) -> KovacicResult:
    """Classify the homogeneous linear equation ``y'' + a*y' + b*y = 0``.

    Parameters
    ----------
    a, b : exact expression
        Rational functions of ``x`` alone, given as expressions, parseable
        strings, integers, or rational values.
    x : SymbolLike
        Independent variable, as a symbol expression or a name.

    Returns
    -------
    KovacicResult
        A certified Liouvillian witness by quadrature or an exact
        classification excluding all Liouvillian cases.

    Raises
    ------
    ValueError
        If the coefficients are invalid or the computation cannot establish
        a classification.

    Examples
    --------
    >>> from symrs.ode import kovacic
    >>> kovacic("2", 0, "x").is_liouvillian
    True
    >>> kovacic(0, "-x", "x").solution is None
    True
    """

def dsolve_system(
    matrix: Iterable[Iterable[RationalLike]],
    x: SymbolLike,
    point: RationalLike,
    values: Iterable[RationalLike],
) -> LinearOdeSystemSolution:
    """Solve a homogeneous linear ODE system with a constant rational matrix and initial values.

    Parameters
    ----------
    matrix : iterable of iterable of RationalLike
        Square coefficient matrix A in Y' = A Y.
    x : SymbolLike
        Independent variable.
    point : RationalLike
        Exact rational initial point.
    values : iterable of RationalLike
        Exact vector Y(point), in matrix row order.

    Returns
    -------
    LinearOdeSystemSolution
        Component expressions and residuals with verification.

    Examples
    --------
    >>> from symrs import dsolve_system
    >>> sol = dsolve_system([[2]], "x", 0, [3])
    >>> sol.verify()
    True
    """

def solve_linear_program(
    matrix: Iterable[Iterable[RationalLike]],
    rhs: Iterable[RationalLike],
    objective: Iterable[RationalLike],
    *,
    max_vars: int | None = None,
    max_rows: int | None = None,
    max_iterations: int | None = None,
    max_coefficient_bits: int | None = None,
    initial_basis: Sequence[int] | None = None,
) -> LinearProgramSolution:
    """Maximize a linear objective over nonnegative variables subject to exact equality constraints.

    Parameters
    ----------
    matrix : iterable of iterable of RationalLike
        Equality constraint matrix A in A*x = rhs.
    rhs : iterable of RationalLike
        Right-hand sides of the equality constraints.
    objective : iterable of RationalLike
        Coefficients of the objective to maximize.

    Returns
    -------
    LinearProgramSolution
        Certified optimal, infeasible, or unbounded LP solution with exact Fraction certificates.

    Examples
    --------
    >>> from symrs import solve_linear_program
    >>> result = solve_linear_program([[1, 1]], [3], [2, 1])
    >>> result.status, result.objective_value
    ('optimal', Fraction(6, 1))
    """

def solve_parametric_lp(
    matrix: Iterable[Iterable[ExprLike]],
    rhs: Iterable[ExprLike],
    objective: Iterable[ExprLike],
    parameter: SymbolLike,
    *,
    lower: RationalLike | Expr | str | None = None,
    upper: RationalLike | Expr | str | None = None,
    lower_closed: bool = False,
    upper_closed: bool = False,
    limits: ParametricLpLimits | None = None,
) -> ParametricLpSolution:
    """Solve max objective·x subject to matrix·x = rhs and x >= 0 over one real parameter."""

def certify_parametric_basis(
    matrix: Iterable[Iterable[ExprLike]],
    rhs: Iterable[ExprLike],
    objective: Iterable[ExprLike],
    basis: Iterable[int],
    *,
    domain: RealFormula | None = None,
    limits: ParametricLpLimits | None = None,
) -> ParametricBasisCertificate:
    """Derive and optionally certify optimality conditions for a zero-based column basis.

    Supply one column per independent row, as returned by ``solve_linear_program``.
    The certificate checks every original equation and returns dual multipliers in
    input row order. Without a domain, ``certified`` is None unless a constant
    contradiction in the equations already rules out the basis.
    """

def _solve_nth_order_ode(
    coeffs: Iterable[ExprLike], forcing: ExprLike, func: SymbolLike, var: SymbolLike
) -> NthOrderOdeSolution: ...

def ode_series(
    ode_coeffs: Iterable[ExprLike], var: SymbolLike, x0: ExprLike, order: int
) -> OdePowerSeriesSolution:
    """Compute local power-series solutions of a homogeneous second-order linear ODE.

    Parameters
    ----------
    ode_coeffs : iterable of ExprLike
        Coefficients (p0, p1, p2) of y, y', and y'', respectively, as rational
        functions over Q in var.
    var : SymbolLike
        Independent variable or its name.
    x0 : ExprLike
        Exact rational expansion center.
    order : int
        Number of terms retained from each base exponent, not an absolute cutoff.

    Returns
    -------
    OdePowerSeriesSolution
        Truncated solution basis and corresponding base exponents.

    Notes
    -----
    Fractional, oscillatory, and logarithmic forms are valid on the side var > x0.

    Examples
    --------
    >>> from symrs import ode_series
    >>> from symrs import parse
    >>> sol = ode_series([0, 0, 1], "x", 0, 3)
    >>> sol.basis == [1, parse("x")]
    True
    """

def linsolve(
    equations: ExprLike | Eq | Iterable[ExprLike | Eq],
    variables: SymbolLike | Iterable[SymbolLike],
) -> list[dict[Expr, Expr]]:
    """Solve a linear system with exact rational or rational-parameter coefficients."""

def solve_polynomial(
    equations: Iterable[ExprLike | Eq], variables: Iterable[SymbolLike]
) -> list[dict[Expr, Expr]]:
    """Find rational solutions of a zero-dimensional polynomial system over Q.

    Parameters
    ----------
    equations : iterable of ExprLike or Eq
        Polynomial expressions to set to zero, or equations.
    variables : iterable of SymbolLike
        Variables to solve for.

    Returns
    -------
    list of dict
        One mapping from variable expressions to exact rational values per solution.

    Examples
    --------
    >>> from symrs import solve_polynomial
    >>> from symrs import symbols
    >>> x, y = symbols("x y")
    >>> solve_polynomial([x + y - 3, x - y - 1], [x, y]) == [{x: 2, y: 1}]
    True
    """

def solve_rational_inequality(
    expr: ExprLike, var: SymbolLike, op: _Comparison = ">"
) -> tuple[list[tuple[RealRoot | None, RealRoot | None]], list[RealRoot]]:
    """Solve a univariate rational inequality or equality over the reals.

    Parameters
    ----------
    expr : ExprLike
        Rational expression to compare with zero.
    var : SymbolLike
        Independent variable or its name.
    op : str, optional
        One of >, >=, <, <=, ==, or !=; defaults to >.

    Returns
    -------
    tuple of (list, list)
        Open intervals as (lower, upper) pairs, and individual included points
        (including closed endpoints). Finite bounds and points are RealRoot objects;
        None marks an unbounded endpoint. Poles and source holes are excluded.

    Examples
    --------
    >>> from symrs import solve_rational_inequality
    >>> from symrs import S
    >>> x = S("x")
    >>> intervals, points = solve_rational_inequality(x**2 - 1, x, ">=")
    >>> len(intervals), [float(point) for point in points]
    (2, [-1.0, 1.0])
    """

def solve_real_system(
    polys: Iterable[Polynomial | ExprLike | Eq],
    vars: Iterable[SymbolLike],
    *,
    method: Literal["auto", "rur", "triangular"] = "auto",
) -> list[tuple[RealRoot, ...]]:
    """Isolate the real solutions of a finite rational polynomial system.

    Parameters
    ----------
    polys : iterable of Polynomial or ExprLike or Eq
        Polynomial expressions to set to zero, or equations.
    vars : iterable of SymbolLike
        Variables in the desired coordinate order.
    method : {"rur", "triangular"}, optional
        Use rational univariate representation for radical ideals (default), or
        triangular solving for supported systems that need not define radical ideals.

    Returns
    -------
    list of tuple of RealRoot
        One tuple of exact real algebraic coordinates per solution.

    Examples
    --------
    >>> from symrs import solve_real_system
    >>> from symrs import symbols
    >>> x, y = symbols("x y")
    >>> sols = solve_real_system([x**2 - 1, y - x - 2], [y, x])
    >>> sorted(tuple(map(float, row)) for row in sols)
    [(1.0, -1.0), (3.0, 1.0)]
    """

def _solve_second_order_ode(
    x: SymbolLike,
    a: ExprLike,
    b: ExprLike,
    c: ExprLike,
    *,
    kind: _SecondOrderKind = "constant",
    forcing: Iterable[Mapping[str, Any]] | None = None,
    constants: tuple[str, str] | None = None,
) -> SecondOrderOdeSolution: ...
def _solve_second_order_ode_ivp(
    x: SymbolLike,
    a: ExprLike,
    b: ExprLike,
    c: ExprLike,
    *,
    point: RationalLike,
    value: RationalLike,
    derivative: RationalLike,
    kind: _SecondOrderKind = "constant",
    forcing: Iterable[Mapping[str, Any]] | None = None,
) -> SecondOrderOdeSolution: ...

def solve_transcendental(equation: ExprLike | Eq, var: SymbolLike) -> SymbolicSet:
    """Solve a supported equation on the real branches of its functions.

    Parameters
    ----------
    equation : ExprLike or Eq
        Equation, or expression to set to zero.
    var : SymbolLike
        Independent variable or its name.

    Returns
    -------
    SymbolicSet
        Real solution set; unresolved conditions can remain attached to its
        expressions. Unsupported equations raise NotImplementedError.

    Notes
    -----
    Symbols are treated as real, and variable-exponent powers use the
    positive-base real branch.

    Examples
    --------
    >>> from symrs import solve_transcendental
    >>> from symrs import exp, S
    >>> x = S("x")
    >>> solve_transcendental(exp(x) - 1, x).contains(0)
    True
    """

def _solve_transport_pde(
    x: SymbolLike,
    t: SymbolLike,
    u: SymbolLike,
    spatial_coeff: ExprLike,
    temporal_coeff: ExprLike,
    remainder: ExprLike,
    initial_amplitude: ExprLike,
    spatial_rate: ExprLike,
) -> PdeSolution: ...

def sop_form(
    variables: Sequence[str], minterms: Sequence[int], dont_cares: Sequence[int] | None = None
) -> BoolExpr:
    """Minimize a Boolean truth table as a sum of products.

    Parameters
    ----------
    variables : sequence of str
        Ordered variable names, beginning with the most significant row-index bit.
    minterms : sequence of int
        Zero-based truth-table row indices where the formula must be true.
    dont_cares : sequence of int or None, optional
        Row indices where either truth value is allowed.

    Returns
    -------
    BoolExpr
        Disjunction of conjunctions consistent with the specified rows.

    Examples
    --------
    >>> from symrs import sop_form
    >>> from symrs import BoolExpr
    >>> sop_form(["a", "b"], [2, 3]) == BoolExpr.var("a")
    True
    """

def sqrt_mod(value: int, modulus: int) -> int | None:
    """Find a square root of an integer modulo a given modulus.

    Parameters
    ----------
    value, modulus : int
        Nonnegative radicand and modulus.

    Returns
    -------
    int or None
        A root in [0, modulus//2], not necessarily the smallest root, or None
        when no root exists or the modulus is zero.

    Examples
    --------
    >>> from symrs import sqrt_mod
    >>> root = sqrt_mod(10, 13)
    >>> root**2 % 13
    10
    """

def sqrtdenest(expr: ExprLike) -> Expr:
    """Denest principal square roots of expressions of the form a + b*sqrt(c).

    Parameters
    ----------
    expr : ExprLike
        Expression to denest, with exact rational a, b, and c in the nested form.

    Returns
    -------
    Expr
        The resulting symbolic expression.

    Examples
    --------
    >>> from symrs import sqrtdenest
    >>> from symrs import sqrt
    >>> str(sqrtdenest(sqrt(3 + 2*sqrt(2)))).split(" where ")[0]
    '1 + 2^(1/2)'
    """

def summation(expr: ExprLike, limits: tuple[SymbolLike, ExprLike, ExprLike | _Infinity]) -> Expr:
    """Sum a supported exact expression over inclusive integer bounds.

    Parameters
    ----------
    expr : ExprLike
        Summand. With concrete bounds, supports A(k) * q**k with A a rational
        function over Q and q a positive rational; symbolic bounds require a
        polynomial summand.
    limits : tuple of (SymbolLike, ExprLike, ExprLike)
        Summation index, lower bound, and upper bound. Symbolic bound names
        are treated as integer-valued.

    Returns
    -------
    Expr
        Exact sum or its polynomial extension for symbolic bounds.

    Notes
    -----
    Descending bounds follow Karr's convention: the sum from lower to upper
    is minus the sum from upper + 1 to lower - 1. Concrete sums reject poles of
    the reduced summand but ignore removable source-domain holes.

    Examples
    --------
    >>> from symrs import summation
    >>> from symrs import S
    >>> k = S("k")
    >>> summation(k**2, (k, 1, 3)) == 14
    True
    """

def symbol(name: str, **assumptions: bool) -> Expr:
    """Construct a symbolic variable with optional Boolean assumption declarations.

    Parameters
    ----------
    name : str
        Symbol name.
    **assumptions : bool
        Recognized assumption flags such as integer, real, or positive and
        the Boolean values to declare.

    Returns
    -------
    Expr
        Symbol expression carrying the supplied declarations.

    Examples
    --------
    >>> from symrs._symrs import symbol
    >>> k = symbol("k", integer=True)
    >>> k.is_integer()
    True
    """

def _set_display_limits(chars: int | None, dimension: int | None, /) -> None: ...
def _display_limit() -> int | None: ...
def to_mathematica(expr: Expr) -> str:
    """Serialize an expression in canonical Mathematica syntax.

    Parameters
    ----------
    expr : Expr
        Expression to serialize.

    Returns
    -------
    str
        Mathematica source, including contexts and SymRS-specific guards.

    Examples
    --------
    >>> from symrs.interop import to_mathematica
    >>> from symrs import S
    >>> x = S("x")
    >>> to_mathematica(x**2)
    'x^2'
    """

def to_mathml(expr: Expr) -> str:
    """Serialize the value of an expression as standalone Presentation MathML.

    Parameters
    ----------
    expr : Expr
        Expression to serialize.

    Returns
    -------
    str
        Presentation MathML markup.

    Examples
    --------
    >>> from symrs.interop import to_mathml
    >>> from symrs import S
    >>> x = S("x")
    >>> "<msup>" in to_mathml(x**2)
    True
    """

def totient(n: int) -> int:
    """Count the invertible residue classes modulo a positive integer.

    Parameters
    ----------
    n : int
        Positive modulus.

    Returns
    -------
    int
        Euler's totient at n.

    Examples
    --------
    >>> from symrs import totient
    >>> totient(12)
    4
    """

def trigsimp(expression: ExprLike) -> Expr:
    """Simplify expressions using Pythagorean trigonometric and hyperbolic identities.

    Parameters
    ----------
    expression : ExprLike
        Expression to simplify.

    Returns
    -------
    Expr
        The resulting symbolic expression.

    Examples
    --------
    >>> from symrs import trigsimp
    >>> from symrs import cos, sin, S
    >>> x = S("x")
    >>> trigsimp(sin(x)**2 + cos(x)**2) == 1
    True
    """

def upper_gamma(a: ExprLike, z: ExprLike) -> Expr:
    """Construct the real upper incomplete gamma function.

    Parameters
    ----------
    a : ExprLike
        Shape parameter.
    z : ExprLike
        Positive lower integration limit.

    Returns
    -------
    Expr
        A symbolic upper incomplete gamma expression with a positive-z guard.

    Examples
    --------
    >>> from symrs import upper_gamma
    >>> str(upper_gamma(1, 2)).startswith("Gamma(1, 2)")
    True
    """

class StreamEncoder:
    def encode_expr(self, value: Expr) -> bytes: ...
    def encode_polynomial(self, value: Polynomial) -> bytes: ...
    def encode_proof(self, text: str) -> bytes: ...
    def _repr_html_(self) -> str: ...

class StreamDecoder:
    def __init__(self, *, max_json_bytes: int | None = None) -> None: ...
    def decode_expr(self, frame: bytes) -> Expr: ...
    def decode_polynomial(self, frame: bytes) -> Polynomial: ...
    def decode_proof(self, frame: bytes) -> str: ...
    def _repr_html_(self) -> str: ...

def export_fplll(rows: Sequence[Sequence[int]]) -> str: ...
def parse_fplll(text: str) -> list[list[int]]: ...
def export_normaliz(kind: str, rows: Sequence[Sequence[int]]) -> str: ...
def parse_normaliz(text: str) -> tuple[str, list[list[int]]]: ...
def export_polymake(kind: str, rows: Sequence[Sequence[int]]) -> str: ...
def parse_polymake(text: str) -> tuple[str, list[list[int]]]: ...
def _solver_problem(text: str) -> str: ...
def _solver_solution(problem: str, text: str) -> str: ...
def _proof_witness(text: str) -> str: ...
def _proof_lean4(text: str) -> str: ...

def wire_max_payload() -> int:
    """Return the maximum payload size of a distributed wire frame.

    Returns
    -------
    int
        Payload limit in bytes.

    Examples
    --------
    >>> from symrs.distributed import wire_max_payload
    >>> wire_max_payload() > 0
    True
    """

def wronskian(exprs: Iterable[ExprLike], var: SymbolLike) -> Matrix:
    """Build the Wronskian derivative matrix for a sequence of expressions.

    Parameters
    ----------
    exprs : iterable of ExprLike
        Functions in column order.
    var : SymbolLike
        Independent variable or its name.

    Returns
    -------
    Matrix
        Matrix whose zero-based row i contains derivatives of order i, not the
        determinant of that matrix.

    Examples
    --------
    >>> from symrs import wronskian
    >>> from symrs import S
    >>> x = S("x")
    >>> wronskian([1, x, x**2], x).to_list() == [[1, x, x**2], [0, 1, 2*x], [0, 0, 2]]
    True
    """

def zeta(order: int) -> Expr:
    """Construct the Riemann zeta function at an integer order.

    Parameters
    ----------
    order : int
        Signed 32-bit integer order.

    Returns
    -------
    Expr
        Exact rational value for supported nonpositive orders or a symbolic zeta
        expression for orders greater than one. Order one is a pole.

    Examples
    --------
    >>> from symrs import zeta
    >>> from symrs import rational
    >>> zeta(0) == rational(-1, 2)
    True
    """

_DecimalScalar = str | int | Fraction | Expr
_DecimalInput = _DecimalScalar | tuple[_DecimalScalar, _DecimalScalar]
_Threshold = Literal["straight", "upper"]
_IndexPosition = Literal["up", "upper", "down", "lower"]
_Gamma5Scheme = Literal["strict", "four_dim", "ndr", "larin", "bmhv"]
_LorentzSpace = Literal["lorentz", "Lorentz", "lorentz4", "lorentz_eps"]
_IntegralPowersInput = Iterable[int]
_IntegralPowers = tuple[int, ...]
_IbpRelation = dict[_IntegralPowers, Expr]
_IbpSolutions = dict[_IntegralPowers, _IbpRelation]

class _CacheStats(TypedDict):
    """Count how a cache-assisted IBP reduction resolved its distinct canonical targets.

    Attributes
    ----------
    hits : int
        Targets resolved by an exact cache hit or a known zero sector.
    recurrence_hits : int
        Targets expanded by a symbolic recurrence.
    misses : int
        Targets sent directly to the Laporta solver.
    laporta_targets : int
        Total unresolved targets and recurrence leaves sent to the Laporta solver.
    """

    hits: int
    recurrence_hits: int
    misses: int
    laporta_targets: int

class _CachedIbpReduction(TypedDict):
    """Hold target expansions, their master integrals, and cache usage statistics.

    Attributes
    ----------
    solutions : dict
        Map each original target power tuple to its master expansion.
    masters : list of tuple of int
        Ordered union of the canonical master power tuples in the expansions.
    stats : dict
        Counts of cache hits, recurrence hits, misses, and Laporta targets.
    """

    solutions: _IbpSolutions
    masters: list[_IntegralPowers]
    stats: _CacheStats

class _HepModule:
    """Native high-energy physics and Feynman-integral routines exported by `symrs.hep`."""

    class AngleBracket:
        """Represent an oriented angle bracket ``<ij>``.

        Parameters
        ----------
        i, j : int
            Ordered zero-based external leg labels.
        """

        def __init__(self, i: int, j: int) -> None:
            """Construct the oriented angle bracket.

            Parameters
            ----------
            i, j : int
                Ordered zero-based external leg labels.
            """

        @property
        def legs(self) -> tuple[int, int]:
            """Ordered pair of zero-based leg labels."""

        def conjugate(self, /) -> _HepModule.SquareBracket:
            """Exchange chirality and reverse the leg order."""

        def as_polynomial(self, /) -> _HepModule.BracketPolynomial:
            """Convert to the canonical polynomial, applying bracket antisymmetry."""

        def __add__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical sum as a bracket polynomial."""

        def __radd__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical sum as a bracket polynomial."""

        def __sub__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical difference as a bracket polynomial."""

        def __rsub__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical difference as a bracket polynomial."""

        def __mul__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical product as a bracket polynomial."""

        def __rmul__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical product as a bracket polynomial."""

        def __neg__(self, /) -> _HepModule.BracketPolynomial:
            """Negate and return the canonical polynomial."""

        def __pow__(self, value: int, mod: None = None, /) -> _HepModule.BracketPolynomial:
            """Raise to a nonnegative integer power.

            Parameters
            ----------
            value : int
                Exponent in the inclusive range 0 to ``2**32 - 1``.
            mod : None, optional
                Only ``None`` is supported; modular exponentiation is not available.

            Returns
            -------
            BracketPolynomial
                Canonical polynomial power.
            """
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class AuxiliaryMassFlow:
        """Derive and solve a flow in a shared auxiliary squared-mass shift.

        Use ``equal_mass_bubble`` for the built-in tadpole-and-bubble basis or
        ``from_shifted_family`` if the family already contains the mass shift.

        Examples
        --------
        >>> from symrs import hep
        >>> flow = hep.AuxiliaryMassFlow.equal_mass_bubble(
        ...     1, 1, "z", "eps", r_max=1, s_max=0
        ... )
        >>> flow.system.basis
        [[1, 0], [1, 1]]
        """

        @staticmethod
        def equal_mass_bubble(
            rho: ExprLike,
            mass_squared: ExprLike,
            z: SymbolLike,
            epsilon: SymbolLike,
            r_max: int = 3,
            s_max: int = 1,
        ) -> _HepModule.AuxiliaryMassFlow:
            """Derive the auxiliary-mass equation for an equal-mass bubble and its tadpole.

            Parameters
            ----------
            rho : ExprLike
                Fixed rational Euclidean invariant ``-p**2``.
            mass_squared : ExprLike
                Fixed rational squared mass before adding the shift.
            z : SymbolLike
                Symbol added to both squared masses.
            epsilon : SymbolLike
                Dimensional regulator, with the dimension specialized to ``4 - 2*epsilon``.
            r_max : int, optional
                Default upper bound on the positive power of each propagator in Laporta seeds.
            s_max : int, optional
                Default upper bound on the number of numerator insertions per line in seeds.

            Returns
            -------
            AuxiliaryMassFlow
                Flow in the basis ``[[1, 0], [1, 1]]`` (tadpole, then bubble).

            Examples
            --------
            >>> from symrs import hep
            >>> flow = hep.AuxiliaryMassFlow.equal_mass_bubble(
            ...     1, 1, "z", "eps", r_max=1, s_max=0
            ... )
            >>> flow.system.basis
            [[1, 0], [1, 1]]
            """

        @staticmethod
        def from_shifted_family(
            family: _HepModule.IntegralFamily,
            basis: Iterable[_IntegralPowersInput],
            z: SymbolLike,
            epsilon: SymbolLike,
            r_max: int = 3,
            s_max: int = 1,
        ) -> _HepModule.AuxiliaryMassFlow:
            """Derive the auxiliary-mass equation of a family that already contains the shift.

            Parameters
            ----------
            family : IntegralFamily
                Family constructed with squared masses shifted by ``z`` on physical
                propagators and unchanged on auxiliary numerator lines.
            basis : iterable of iterable of int
                Master-integral power vectors in the desired matrix and value order.
            z : SymbolLike
                Auxiliary squared-mass shift symbol.
            epsilon : SymbolLike
                Dimensional regulator, with the dimension specialized to ``4 - 2*epsilon``.
            r_max : int, optional
                Default upper bound on the positive power of each propagator in Laporta seeds.
            s_max : int, optional
                Default upper bound on the number of numerator insertions per line in seeds.

            Returns
            -------
            AuxiliaryMassFlow
                Flow in the supplied basis order.

            Examples
            --------
            >>> from symrs import S, hep
            >>> z = S("z")
            >>> family = hep.IntegralFamily.equal_mass_bubble(1 + z, -1)
            >>> flow = hep.AuxiliaryMassFlow.from_shifted_family(
            ...     family, [(1, 0), (1, 1)], z, "eps", r_max=1, s_max=0
            ... )
            >>> flow.system.parameter
            'z'
            """

        def physical_boundary(
            self,
            /,
            auxiliary_seed: _HepModule.BoundarySeed,
            rho: complex,
            options: _HepModule.EvaluationOptions | None = None,
        ) -> tuple[_HepModule.BoundarySeed, list[float]]:
            """Transport a large-mass boundary seed to zero shift for subsequent kinematic flow.

            Parameters
            ----------
            auxiliary_seed : BoundarySeed
                Analytic seed at the starting auxiliary coordinate, in system basis order.
            rho : complex
                Fixed finite kinematic coordinate to assign to the transported seed.
            options : EvaluationOptions or None, optional
                Transport settings; ``None`` uses the default options.

            Returns
            -------
            seed : BoundarySeed
                Values at ``z = 0`` tagged with ``rho``; ``abs_error`` stores the
                maximum of the component error estimates.
            errors : list of float
                Absolute error estimates in basis order.

            Notes
            -----
            The transport does not take a singular endpoint limit when ``z = 0`` is a pole.

            Examples
            --------
            >>> from symrs import hep
            >>> flow = hep.AuxiliaryMassFlow.equal_mass_bubble(
            ...     1, 1, "z", "eps", r_max=1, s_max=0
            ... )
            >>> large_mass = hep.equal_mass_bubble_seed(1, 1, 8, 1)
            >>> seed, errors = flow.physical_boundary(large_mass, 1)
            >>> (seed.coordinate, len(errors))
            ((1+0j), 2)
            """

        @property
        def system(self) -> _HepModule.DifferentialEquationSystem:
            """Return the differential equation in the auxiliary squared-mass parameter."""

    class BaikovRepresentation:
        """Represent an integral family in independent Baikov coordinates.

        Notes
        -----
        The algebraic measure includes the absolute inverse Jacobian and the given
        Gram determinant powers. It omits angular constants, phases, contours, and
        propagator powers, and assumes a nondegenerate external Gram determinant.
        """

        @staticmethod
        def from_family(family: _HepModule.IntegralFamily) -> _HepModule.BaikovRepresentation:
            """Construct the Baikov representation of an integral family.

            Parameters
            ----------
            family : IntegralFamily
                Family whose independent base denominators define the coordinates.

            Returns
            -------
            BaikovRepresentation
                Gram determinants and their exponents in the family coordinates.
            """

        @staticmethod
        def from_graph(
            graph: _HepModule.FeynmanGraph,
            gram: Iterable[Iterable[ExprLike]],
            completion: Iterable[_HepModule.Propagator] | None = None,
            dimension: SymbolLike | None = None,
        ) -> _HepModule.BaikovRepresentation | None:
            """Route a graph and construct its Baikov representation.

            Parameters
            ----------
            graph : FeynmanGraph
                Graph supplying the routed denominators.
            gram : iterable of iterable of ExprLike
                Exact external-momentum Gram matrix in the graph routing order.
            completion : iterable of Propagator or None, optional
                Additional lines completing the scalar-product basis, after the routed graph lines.
            dimension : SymbolLike or None, optional
                Dimension symbol or name. None selects ``d``.

            Returns
            -------
            BaikovRepresentation or None
                Representation of the routed family, or None for a scaleless graph.
            """

        @property
        def coordinates(self) -> list[Expr]:
            """Return coordinate symbols in family base-line order."""

        @property
        def polynomial(self) -> Expr:
            """Return the Gram determinant of all loop and external momenta."""

        @property
        def external_gram(self) -> Expr:
            """Return the Gram determinant of the external momenta."""

        @property
        def inverse_jacobian(self) -> Expr:
            """Return the signed determinant of the inverse coordinate change."""

        @property
        def polynomial_exponent(self) -> Expr:
            """Return the exponent of the full Gram determinant."""

        @property
        def external_gram_exponent(self) -> Expr:
            """Return the exponent of the external Gram determinant."""

        def maximal_cut(self, /, sector: int) -> _HepModule.MaximalCut:
            """Restrict the Baikov polynomial to the specified cut.

            Parameters
            ----------
            sector : int
                Bit mask selecting base coordinates to set to zero.

            Returns
            -------
            MaximalCut
                Restricted polynomial and metadata about the active and remaining coordinates.
            """

        def loop_by_loop(
            self,
            /,
            loop_order: Sequence[int] | None = None,
        ) -> _HepModule.LoopByLoopRepresentation:
            """Form one-loop projections in innermost-first order.

            Parameters
            ----------
            loop_order : sequence of int or None, optional
                Permutation of zero-based family loop indices. None selects the next loop
                by minimal projection rank, breaking ties by family index.

            Returns
            -------
            LoopByLoopRepresentation
                Projection stages and their propagator and supplementary coordinates.
            """

    class BoundaryCache:
        """Store and serialize named binary64 and multiprecision boundary seeds.

        The two precisions have independent key namespaces.

        Examples
        --------
        >>> from symrs import hep
        >>> seed = hep.BoundarySeed(1j, [hep.LaurentSeries(0, [2])])
        >>> cache = hep.BoundaryCache()
        >>> cache.insert("bubble", seed)
        >>> hep.BoundaryCache.from_bytes(cache.to_bytes()).get("bubble").coordinate
        1j
        """

        def __init__(self) -> None:
            """Create an empty boundary cache."""

        def __bool__(self, /) -> bool:
            """Return whether either precision has any cached seeds."""

        def __contains__(self, key: str, /) -> bool:
            """Return whether the key has a seed in either precision."""

        def __len__(self, /) -> int:
            """Return the total number of entries across both precisions."""

        @staticmethod
        def from_bytes(data: bytes) -> _HepModule.BoundaryCache:
            """Decode a versioned boundary cache from bytes.

            Parameters
            ----------
            data : bytes
                Version 1 or 2 cache data, such as the output of ``to_bytes``.

            Returns
            -------
            BoundaryCache
                Decoded seeds in their respective precision namespaces.

            Examples
            --------
            >>> from symrs import hep
            >>> seed = hep.BoundarySeed(1j, [hep.LaurentSeries(0, [2])])
            >>> cache = hep.BoundaryCache()
            >>> cache.insert("bubble", seed)
            >>> hep.BoundaryCache.from_bytes(cache.to_bytes()).get("bubble").coordinate
            1j
            """

        def get(self, /, key: str) -> _HepModule.BoundarySeed | None:
            """Return the binary64 seed for a key, or ``None`` if it is absent.

            Parameters
            ----------
            key : str
                Key in the binary64 namespace.

            Returns
            -------
            BoundarySeed or None
                Stored seed, or ``None`` for a missing key.

            Examples
            --------
            >>> from symrs import hep
            >>> hep.BoundaryCache().get("missing") is None
            True
            """

        def get_mp(self, /, key: str) -> _HepModule.MpBoundarySeed | None:
            """Return the multiprecision seed for a key, or ``None`` if it is absent."""

        def insert(
            self, /, key: str, seed: _HepModule.BoundarySeed
        ) -> _HepModule.BoundarySeed | None:
            """Store a binary64 seed and return the previous binary64 seed, if any.

            Parameters
            ----------
            key : str
                Key in the binary64 namespace.
            seed : BoundarySeed
                Seed to store at the key.

            Returns
            -------
            BoundarySeed or None
                Replaced seed, or ``None`` when the key was not already present.

            Examples
            --------
            >>> from symrs import hep
            >>> seed = hep.BoundarySeed(1j, [hep.LaurentSeries(0, [2])])
            >>> cache = hep.BoundaryCache()
            >>> cache.insert("bubble", seed) is None
            True
            >>> "bubble" in cache
            True
            """

        def insert_mp(
            self, /, key: str, seed: _HepModule.MpBoundarySeed
        ) -> _HepModule.MpBoundarySeed | None:
            """Store a multiprecision seed and return the previous multiprecision seed, if any."""

        @staticmethod
        def load(path: str | PathLike[str]) -> _HepModule.BoundaryCache:
            """Read a versioned cache file, rejecting invalid or incompatible data."""

        def save(self, /, path: str | PathLike[str]) -> None:
            """Write both precision namespaces to a versioned cache file in deterministic order."""

        def to_bytes(self, /) -> bytes:
            """Encode the cache as deterministic versioned bytes.

            Returns
            -------
            bytes
                The same stream as ``save``; caches with multiprecision entries use version 2.

            Examples
            --------
            >>> from symrs import hep
            >>> seed = hep.BoundarySeed(1j, [hep.LaurentSeries(0, [2])])
            >>> cache = hep.BoundaryCache()
            >>> cache.insert("bubble", seed)
            >>> hep.BoundaryCache.from_bytes(cache.to_bytes()).get("bubble").coordinate
            1j
            """

    class BoundarySeed:
        """Store Laurent-series boundary values at one complex flow coordinate.

        Parameters
        ----------
        coordinate : complex
            Flow coordinate at which the values are known.
        values : iterable of LaurentSeries
            One series per master integral in the system basis order.

        Examples
        --------
        >>> from symrs import hep
        >>> seed = hep.BoundarySeed(1j, [hep.LaurentSeries(0, [2])])
        >>> (seed.coordinate, seed.values[0].coefficient(0))
        (1j, (2+0j))
        """

        def __init__(
            self, coordinate: complex | Fraction, values: Iterable[_HepModule.LaurentSeries]
        ) -> None:
            """Create a boundary seed without an error estimate."""

        @property
        def abs_error(self) -> float | None:
            """Return the stored absolute error estimate, or ``None`` if no estimate was attached."""

        @property
        def coordinate(self) -> complex:
            """Return the complex flow coordinate of the boundary data."""

        @property
        def values(self) -> list[_HepModule.LaurentSeries]:
            """Return the Laurent series in basis order."""

        def with_abs_error(self, /, abs_error: float) -> _HepModule.BoundarySeed:
            """Copy the seed with an attached absolute error estimate.

            Parameters
            ----------
            abs_error : float
                Absolute error estimate for the boundary data.

            Returns
            -------
            BoundarySeed
                Copy carrying the supplied error estimate.

            Examples
            --------
            >>> from symrs import hep
            >>> seed = hep.BoundarySeed(1j, [hep.LaurentSeries(0, [2])])
            >>> seed.with_abs_error(1e-8).abs_error
            1e-08
            >>> seed.abs_error is None
            True
            """

    class BracketPolynomial:
        """Represent an exact bracket polynomial in Schouten-canonical form.

        Parameters
        ----------
        value : bracket, BracketPolynomial, rational-like, or None, optional
            Value to lift to a polynomial. ``None`` constructs zero.
        """

        def __init__(self, value: _BracketOperand | None = None) -> None:
            """Construct a canonical polynomial from a bracket or exact scalar.

            Parameters
            ----------
            value : bracket, BracketPolynomial, rational-like, or None, optional
                Bracket, existing polynomial, or scalar with integer numerator and denominator.
                ``None`` constructs zero.
            """

        def terms(self, /) -> list[
            tuple[Fraction, list[_HepModule.AngleBracket], list[_HepModule.SquareBracket]]
        ]:
            """Return the nonzero canonical terms.

            Returns
            -------
            list of tuple
                Each term holds the exact fraction coefficient, angle factors, and square factors.
                Factors are repeated according to their multiplicities.
            """

        def is_zero(self, /) -> bool:
            """Return whether the polynomial has no nonzero terms."""

        def reduce_momentum_conservation(
            self, /, legs: Sequence[int], pivot: int
        ) -> _HepModule.BracketPolynomial:
            """Eliminate mixed angle and square factors involving one pivot leg.

            Parameters
            ----------
            legs : sequence of int
                Distinct zero-based leg labels in the conserved momentum sum.
            pivot : int
                Leg to eliminate from mixed products. It must occur in ``legs``.

            Returns
            -------
            BracketPolynomial
                Reduced polynomial straightened using the Schouten relations.

            Notes
            -----
            This elimination does not produce a canonical quotient by the combined
            Schouten and momentum-conservation relations.
            """

        def __add__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical sum as a bracket polynomial."""

        def __radd__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical sum as a bracket polynomial."""

        def __sub__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical difference as a bracket polynomial."""

        def __rsub__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical difference as a bracket polynomial."""

        def __mul__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical product as a bracket polynomial."""

        def __rmul__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical product as a bracket polynomial."""

        def __neg__(self, /) -> _HepModule.BracketPolynomial:
            """Negate and return the canonical polynomial."""

        def __pow__(self, value: int, mod: None = None, /) -> _HepModule.BracketPolynomial:
            """Raise to a nonnegative integer power.

            Parameters
            ----------
            value : int
                Exponent in the inclusive range 0 to ``2**32 - 1``.
            mod : None, optional
                Only ``None`` is supported; modular exponentiation is not available.

            Returns
            -------
            BracketPolynomial
                Canonical polynomial power.
            """
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_latex_(self, /) -> str: ...

    class BreitWignerChannel:
        """Sample a final-state pair through a Breit-Wigner resonance.

        The first coordinate samples the truncated distribution in invariant mass
        squared; the rest generate resonance production and decay. The event
        weight includes the phase-space Jacobian, not the matrix-element propagator.
        """

        def __init__(
            self,
            center_of_mass_energy: _HepRealInput,
            masses: Sequence[_HepRealInput],
            pair_index: tuple[int, int],
            mass: _HepRealInput,
            width: _HepRealInput,
        ) -> None:
            """Construct a resonant phase-space channel.

            Parameters
            ----------
            center_of_mass_energy : float
                Positive finite total energy, at least the sum of the final-state masses.
            masses : sequence of float
                Finite nonnegative masses in output leg order, including at least one spectator.
            pair_index : tuple of int
                Two distinct zero-based indices of the resonance daughters in ``masses``.
            mass : float
                Positive finite resonance pole mass.
            width : float
                Positive finite resonance width.
            """

        @property
        def center_of_mass_energy(self) -> float:
            """Center-of-mass energy used to generate events."""

        @property
        def dimensions(self) -> int:
            """Number of coordinates per event, including one for the resonance mass squared."""

        def generate(
            self, /, coordinates: Sequence[_HepRealInput]
        ) -> _HepModule.PhaseSpacePoint:
            """Generate one weighted phase-space event.

            Parameters
            ----------
            coordinates : sequence of float
                Exactly ``dimensions`` coordinates, each strictly between zero and one.

            Returns
            -------
            PhaseSpacePoint
                Event with outgoing momenta ordered as in the original ``masses``.
            """

        def generate_batch(
            self, /, points: Sequence[Sequence[_HepRealInput]]
        ) -> list[_HepModule.PhaseSpacePoint]:
            """Generate weighted phase-space events without holding the GIL.

            Parameters
            ----------
            points : sequence of sequence of float
                One open-unit-cube coordinate vector per event, each of length ``dimensions``.

            Returns
            -------
            list of PhaseSpacePoint
                Events in input order; momenta in each event follow the original ``masses``.
            """

    class CanonicalSystem:
        """Represent a certified canonical differential equation.

        In canonical form, ``dJ/dx = epsilon * sum_a R_a / (x - a) * J``.
        """

        @property
        def parameter(self) -> str:
            """Return the flow parameter name."""

        @property
        def epsilon(self) -> str:
            """Return the regulator name."""

        @property
        def variable_map(self) -> Expr | None:
            """Rationalizing change-of-variables expression when a quadratic cover was applied."""

        @property
        def spectator_map(self) -> dict[str, Expr]:
            """Original spectator names mapped to their rational chart expressions, if needed."""

        @property
        def spectator_symbols(self) -> list[str]:
            """Return inert coefficient symbol names in alphabetical order."""

        @property
        def gauge(self) -> list[list[Expr]]:
            """Return the rational gauge ``T`` mapping canonical solutions ``J`` to ``I = T J``."""

        @property
        def residues(self) -> dict[Fraction | Expr, list[list[Fraction | Expr]]]:
            """Return finite residues. Only spectator-dependent entries or poles use Expr."""

        @property
        def infinity_residue(self) -> list[list[Fraction | Expr]]:
            """Return the residue matrix in the local coordinate ``1/x``."""

        def dlog_letters(self, /) -> list[Expr]:
            """Return the finite dlog letters.

            Returns
            -------
            list[Expr]
                Letters ``x - a`` in residue order.
            """

        def expand_hyperlogs(
            self,
            /,
            x0: RationalLike,
            boundary_at_x0: Iterable[Iterable[RationalLike]],
            max_eps_order: int,
        ) -> list[list[_HepModule.HyperlogExpr]]:
            """Expand the canonical solution in hyperlogarithms.

            Parameters
            ----------
            x0 : RationalLike
                Ordinary base point, not at a pole.
            boundary_at_x0 : iterable of iterable of RationalLike
                Exact boundary coefficients by epsilon order, then by component. Orders
                start at zero; omitted trailing orders are treated as zero.
            max_eps_order : int
                Highest epsilon order to return, inclusive.

            Returns
            -------
            list[list[HyperlogExpr]]
                Coefficients by epsilon order and component, with letters and endpoints
                shifted by ``x0``.
            """

    class Color:
        """Represent exact SU(N_c) color factors with symbolic dimensions.

        Build factors from generators, traces, structure constants, or Kronecker
        deltas, then add, multiply, and contract them before extracting a scalar.

        Examples
        --------
        >>> from symrs import hep
        >>> color = hep.Color.trace(["a", "a"])
        >>> color.contract().scalar_value() == (hep.t_f() * (hep.c_a()**2 - 1)).expand()
        True
        """

        def __add__(self, value: _HepModule.Color, /) -> _HepModule.Color:
            """Add two color expressions."""

        def __eq__(self, value: object, /) -> bool:
            """Return whether this color expression equals another color or scalar expression."""

        def __ne__(self, value: object, /) -> bool:
            """Return whether this color expression differs from another color or scalar expression."""

        def __mul__(self, value: _HepModule.Color, /) -> _HepModule.Color:
            """Multiply two color expressions."""

        def contract(self, /) -> _HepModule.Color:
            """Contract repeated adjoint or fundamental indices using color-algebra identities.

            Returns
            -------
            Color
                Contracted expression, which can still contain free indices.

            Examples
            --------
            >>> from symrs import hep
            >>> color = hep.Color.trace(["a", "a"])
            >>> color.contract().scalar_value() == (hep.t_f() * (hep.c_a()**2 - 1)).expand()
            True
            """

        def contract_with_group(self, group: _HepModule.GaugeGroup) -> _HepModule.Color:
            """Contract the color expression in a specified classical gauge group.

            Parameters
            ----------
            group : GaugeGroup
                Gauge group and defining-representation normalization.

            Returns
            -------
            Color
                Contracted expression retaining the chosen group.
            """

        @staticmethod
        def delta(
            space: str, left: _ColorIndexLike, right: _ColorIndexLike
        ) -> _HepModule.Color:
            """Construct a Kronecker delta in the specified index space.

            Parameters
            ----------
            space : str
                Index space: ``"adjoint"`` (``"color_adj"``), ``"fundamental"``
                (``"fund"``), or ``"lorentz"``.
            left : str, Index, or tuple of str
                The first index; strings use the implied index space.
            right : str, Index, or tuple of str
                The second index; strings use the implied index space.

            Returns
            -------
            Color
                Two-index delta in the requested space.

            Examples
            --------
            >>> from symrs import hep
            >>> hep.Color.delta("fundamental", "i", "i").scalar_value() == hep.c_a()
            True
            """

        @staticmethod
        def generator(
            adjoint: _ColorIndexLike, row: _ColorIndexLike, col: _ColorIndexLike
        ) -> _HepModule.Color:
            """Construct the fundamental generator with one adjoint and two fundamental indices.

            Parameters
            ----------
            adjoint : str, Index, or tuple of str
                The adjoint generator index; strings use the implied index space.
            row : str, Index, or tuple of str
                The fundamental row index; strings use the implied index space.
            col : str, Index, or tuple of str
                The fundamental column index; strings use the implied index space.

            Returns
            -------
            Color
                Generator factor.

            Examples
            --------
            >>> from symrs import hep
            >>> t = hep.Color.generator("a", "i", "j")
            >>> t.contract().is_zero()
            False
            """

        def is_zero(self, /) -> bool:
            """Return whether the current color expression is identically zero without contracting it."""

        def scalar_value(self, /) -> Expr:
            """Contract the expression and return its exact scalar value if no free indices remain.

            Returns
            -------
            Expr
                Exact color scalar.

            Raises
            ------
            ValueError
                If free indices remain after contraction.

            Examples
            --------
            >>> from symrs import hep
            >>> color = hep.Color.trace(["a", "a"])
            >>> color.contract().scalar_value() == (hep.t_f() * (hep.c_a()**2 - 1)).expand()
            True
            """

        @staticmethod
        def structure_constant(
            first: _ColorIndexLike, second: _ColorIndexLike, third: _ColorIndexLike
        ) -> _HepModule.Color:
            """Construct the antisymmetric structure constant for three adjoint indices.

            Parameters
            ----------
            first : str, Index, or tuple of str
                The first adjoint index; strings use the implied index space.
            second : str, Index, or tuple of str
                The second adjoint index; strings use the implied index space.
            third : str, Index, or tuple of str
                The third adjoint index; strings use the implied index space.

            Returns
            -------
            Color
                Structure-constant factor.

            Examples
            --------
            >>> from symrs import hep
            >>> hep.Color.structure_constant("a", "b", "a").is_zero()
            True
            """

        def to_expr(self, /) -> Expr:
            """Convert the current color factor to a symbolic expression without contracting it."""

        @staticmethod
        def trace(indices: Iterable[_ColorIndexLike]) -> _HepModule.Color:
            """Construct the trace of an ordered product of fundamental generators.

            Parameters
            ----------
            indices : iterable of str, Index, or tuple of str
                Generator indices in trace order; strings denote adjoint indices.

            Returns
            -------
            Color
                Color trace factor.

            Examples
            --------
            >>> from symrs import hep
            >>> color = hep.Color.trace(["a", "a"])
            >>> color.contract().scalar_value() == (hep.t_f() * (hep.c_a()**2 - 1)).expand()
            True
            """
        def _repr_latex_(self, /) -> str: ...

    class CriticalPointSystem:
        """Represent the saturated critical equations at exact rational kinematics.

        Notes
        -----
        For a polynomial ``P``, the system consists of its partial derivatives and
        ``w P - 1`` for an auxiliary variable ``w``. This excludes ``P = 0``, but
        does not exclude zero coordinates.
        """

        @staticmethod
        def from_polynomial(
            poly: Polynomial | ExprLike | str,
            variables: Sequence[SymbolLike],
            point: dict[str, _KinematicPointValueT],
        ) -> _HepModule.CriticalPointSystem:
            """Build the saturated critical system of a polynomial.

            Parameters
            ----------
            poly : Polynomial, ExprLike or str
                Polynomial or exact expression for a polynomial. Strings are parsed.
            variables : sequence of SymbolLike
                Ordered integration coordinates as symbol expressions or names.
            point : dict[str, ExprLike or str]
                Kinematic symbol names mapped to unconditional exact rational values.
                String values are parsed as expressions; floating-point values are not accepted.

            Returns
            -------
            CriticalPointSystem
                Critical equations after specialization of the non-coordinate symbols.
            """

        @staticmethod
        def from_lee_pomeransky(
            symanzik: _HepModule.SymanzikPolynomials,
            sector: int,
            point: dict[str, _KinematicPointValueT],
        ) -> _HepModule.CriticalPointSystem:
            """Build the critical system for a Lee-Pomeransky sector.

            Parameters
            ----------
            symanzik : SymanzikPolynomials
                Graph polynomials defining ``G = U + F``.
            sector : int
                Bit mask in Symanzik parameter order; bit ``i`` selects parameter ``i``.
            point : dict[str, ExprLike or str]
                Kinematic symbol names mapped to unconditional exact rational values.
                String values are parsed as expressions; floating-point values are not accepted.

            Returns
            -------
            CriticalPointSystem
                Critical equations after setting inactive parameters to zero and
                specializing the kinematics.
            """

        @staticmethod
        def from_baikov(
            cut: _HepModule.MaximalCut,
            point: dict[str, _KinematicPointValueT],
        ) -> _HepModule.CriticalPointSystem:
            """Build the critical system in the uncut Baikov coordinates.

            Parameters
            ----------
            cut : MaximalCut
                Restricted Baikov polynomial and its coordinate sets.
            point : dict[str, ExprLike or str]
                Kinematic symbol names mapped to unconditional exact rational values.
                String values are parsed as expressions; floating-point values are not accepted.

            Returns
            -------
            CriticalPointSystem
                Specialized critical system, or the empty critical scheme for a zero cut.
            """

        def dimension(self, /) -> int | None:
            """Krull dimension of the critical ideal (None if empty, 0 if zero-dimensional)."""

        def count(self, /) -> int:
            """Count the critical points with multiplicity.

            Returns
            -------
            int
                Dimension of the zero-dimensional critical algebra over the rationals.

            Raises
            ------
            ValueError
                The critical scheme is positive-dimensional.
            """

        def count_symmetry_invariants(self, /, permutations: Sequence[Sequence[int]]) -> int:
            """Count the invariant dimension of the critical algebra.

            Parameters
            ----------
            permutations : sequence of sequences of int
                Generators preserving the specialized polynomial. Each permutation lists
                the zero-based image of each coordinate slot.

            Returns
            -------
            int
                Dimension of the invariant algebra; for simple critical points, the number
                of orbits.
            """

    class CrossSection:
        """Hold the result of Monte Carlo cross-section integration.

        Obtain these objects from ``integrate_cross_section``.
        """

        @property
        def value(self) -> float:
            """Estimated total cross section."""

        @property
        def standard_error(self) -> float:
            """Monte Carlo standard error of the estimated total."""

        @property
        def histograms(self) -> list[_HepModule.Histogram1D]:
            """Copies of the weighted histograms, in the supplied observable order."""

    class DdmColorMetric:
        """Represent the exact DDM half-ladder Gram matrix for a gauge group.

        The half ladders fix endpoint legs 0 and ``n - 1``. Matrix entries sum
        over external adjoint indices.
        """

        def __init__(self, n: int, group: _HepModule.GaugeGroup) -> None:
            """Construct the color orders and exact Gram matrix.

            Parameters
            ----------
            n : int
                Number of gluon legs, at least three.
            group : GaugeGroup
                Gauge group for the exact color contractions.
            """

        def orders(self, /) -> list[list[int]]:
            """Return the cyclic color orders labeling both Gram matrix axes."""

        def entry(self, /, i: int, j: int) -> Expr | None:
            """Retrieve a Gram entry without vertex normalization.

            Parameters
            ----------
            i, j : int
                Zero-based row and column indices in ``orders()``.

            Returns
            -------
            Expr or None
                Exact Gram entry, or ``None`` if either index is outside the matrix.
            """

        def gluon_squared(
            self,
            /,
            kinematics: _HepModule.SpinorKinematics,
            helicities: Sequence[_HelicityLike],
            references: Sequence[_SpinorPairInput[_HepComplexInput]] | None = None,
        ) -> float:
            """Compute the color-summed squared amplitude at a complex kinematic point.

            Parameters
            ----------
            kinematics : SpinorKinematics
                Complex kinematic point with the matrix's number of external legs.
            helicities : sequence of int or str
                One helicity per leg: ``+1`` or ``"+"`` for plus, ``-1`` or ``"-"`` for minus.
            references : sequence of spinor pairs or None, optional
                Optional reference spinor pair for every leg, in leg-label order and in
                the same scalar domain as the point. ``None`` selects nonsingular references.

            Returns
            -------
            float
                Fixed-helicity color sum without initial-state averaging or coupling factors.
            """

    class DifferentialEquationSystem:
        """Represent an exact first-order matrix differential equation in one flow parameter.

        Construct the coefficient matrix directly or derive it from a prescribed
        integral basis by integration-by-parts reduction.

        Examples
        --------
        >>> from symrs import S, hep
        >>> x, eps = S("x", "eps")
        >>> system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[1 / x]])
        >>> system.dimension
        1
        """

        @property
        def basis(self) -> list[list[int]] | None:
            """Return the master power vectors in matrix order, or ``None`` for a raw matrix."""

        @property
        def cache_stats(self) -> _CacheStats | None:
            """Return IBP cache usage statistics, or ``None`` if no cache was used to build the system."""

        @property
        def dimension(self) -> int:
            """Return the coefficient matrix order, equal to the number of components."""
        def canonicalize(self) -> _HepModule.CanonicalSystem:
            """Find an exact gauge to an epsilon-factorized dlog system.

            Returns
            -------
            CanonicalSystem
                Gauge, finite residues and any required variable and spectator maps.

            Notes
            -----
            Inspect ``variable_map`` and ``spectator_map`` before matching boundaries.
            Raises an error if no supported exact canonical form can be found.
            """


        @property
        def epsilon(self) -> str:
            """Return the name of the dimensional regulator."""

        @staticmethod
        def from_family(
            family: _HepModule.IntegralFamily,
            basis: Iterable[_IntegralPowersInput],
            parameter: SymbolLike,
            epsilon: SymbolLike,
            r_max: int = 3,
            s_max: int = 1,
            *,
            cache: _HepModule.IbpReductionCache | None = None,
        ) -> _HepModule.DifferentialEquationSystem:
            """Derive a closed flow matrix for a master-integral basis by IBP reduction.

            Parameters
            ----------
            family : IntegralFamily
                Integral family that defines the propagator order and kinematics.
            basis : iterable of iterable of int
                Master-integral power vectors in the desired matrix and value order.
            parameter : SymbolLike
                Kinematic symbol with respect to which the basis integrals are differentiated.
            epsilon : SymbolLike
                Dimensional regulator, with the dimension specialized to ``4 - 2*epsilon``.
            r_max : int, optional
                Default upper bound on the positive power of each propagator in Laporta seeds.
            s_max : int, optional
                Default upper bound on the number of numerator insertions per line in seeds.
            cache : IbpReductionCache or None, optional
                Optional cache for the reductions needed to assemble the matrix.

            Returns
            -------
            DifferentialEquationSystem
                Exact flow equation with the supplied basis.

            Examples
            --------
            >>> from symrs import S, hep
            >>> x = S("x")
            >>> family = hep.IntegralFamily.equal_mass_bubble(1, -x)
            >>> system = hep.DifferentialEquationSystem.from_family(
            ...     family, [(1, 0), (1, 1)], x, "eps"
            ... )
            >>> system.basis
            [[1, 0], [1, 1]]
            """

        @staticmethod
        def from_matrix(
            parameter: SymbolLike, epsilon: SymbolLike, matrix: _FlowMatrix
        ) -> _HepModule.DifferentialEquationSystem:
            """Construct a flow equation from an already assembled rational-function matrix.

            Parameters
            ----------
            parameter : SymbolLike
                Independent flow variable.
            epsilon : SymbolLike
                Dimensional-regulator symbol, distinct from the flow variable.
            matrix : Matrix or iterable of rows
                Square matrix ``A`` of rational coefficients in ``dI/dx = A I``.
                Symbols other than the flow coordinate and regulator are inert spectators.

            Returns
            -------
            DifferentialEquationSystem
                Exact system without an attached integral basis.

            Examples
            --------
            >>> from symrs import S, hep
            >>> x, eps = S("x", "eps")
            >>> system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[1 / x]])
            >>> system.basis is None
            True
            >>> system.matrix == [[1 / x]]
            True
            """

        @property
        def imaginary_matrix(self) -> list[list[Expr]] | None:
            """Return the exact imaginary coefficient matrix, or ``None`` for a real connection."""

        @property
        def matrix(self) -> list[list[Expr]]:
            """Return the exact real coefficient matrix, with one row per component."""

        @property
        def parameter(self) -> str:
            """Return the name of the flow parameter."""

        @property
        def spectator_symbols(self) -> list[str]:
            """Return inert coefficient symbol names in alphabetical order."""

        def substitute(
            self, /, replacements: dict[SymbolLike, ExprLike | float]
        ) -> _HepModule.DifferentialEquationSystem:
            """Substitute inert symbols simultaneously without specializing active coordinates."""

        def gauge_transform(
            self, /, gauge: _FlowMatrix
        ) -> _HepModule.DifferentialEquationSystem:
            """For ``I = T J``, return the connection ``T^-1 (A T - T')`` of ``J``."""

        def is_epsilon_form(self, /) -> bool:
            """Check whether dividing by epsilon removes all regulator dependence."""

        def singular_points(self, /) -> list[Expr]:
            """Return exact finite poles, raising if a denominator does not split into linear factors."""

        def residue_matrix(self, /, point: ExprLike | float) -> list[list[Expr]]:
            """Return the Laurent residue of a real connection at an exact finite point."""

        def singular_poles(self, /) -> list[complex]:
            """Find the finite candidate poles of the regulator-expanded connection matrix.

            Specialize spectators before numerical pole finding or transport.

            Returns
            -------
            list of complex
                Roots of the leading regulator-order denominators, sorted by real then
                imaginary part; complex connections can include reflected poles.

            Examples
            --------
            >>> from symrs import S, hep
            >>> x, eps = S("x", "eps")
            >>> system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[1 / x]])
            >>> system.singular_poles() == [0j]
            True
            """

    class DimensionShiftTerm:
        """Represent a scalar integral in shifted dimension with its external tensor coefficient."""

        @property
        def tensor(self) -> _HepModule.Tensor:
            """Return the external tensor coefficient multiplying the scalar integral."""

        @property
        def dimension_shift(self) -> int:
            """Return the additive even dimension offset relative to the original integral."""

        @property
        def propagator_powers(self) -> list[int]:
            """Return the shifted powers in the supplied propagator order."""

    class EvaluationOptions:
        """Configure numerical continuation of a Feynman-integral differential equation.

        Parameters
        ----------
        series_order : int, optional
            Highest local Taylor or Frobenius degree, from 4 to 1024.
        epsilon_order : int, optional
            Highest regulator power to retain, inclusive.
        step_safety : float, optional
            Maximum regular step as a fraction of the distance to the nearest pole;
            must lie strictly between zero and one.
        threads : int, optional
            Worker count: zero uses the global Rayon pool, and one runs serially.
        thresholds : {"straight", "upper"}, optional
            Use a straight path, or pass above crossed real poles to select the
            upper-sheet prescription.

        Examples
        --------
        >>> from symrs import hep
        >>> options = hep.EvaluationOptions(epsilon_order=2, thresholds="upper")
        >>> (options.epsilon_order, options.thresholds)
        (2, 'upper')
        """

        def __init__(
            self,
            series_order: int = 48,
            epsilon_order: int = 1,
            step_safety: float = 0.4,
            threads: int = 0,
            thresholds: str = "straight",
        ) -> None:
            """Create continuation settings with the requested truncation and path prescription."""

        @property
        def epsilon_order(self) -> int:
            """Return the highest retained power of the dimensional regulator."""

        @property
        def series_order(self) -> int:
            """Return the maximum Taylor or Frobenius degree per local expansion."""

        @property
        def step_safety(self) -> float:
            """Return the regular step limit as a fraction of the distance to the nearest pole."""

        @property
        def threads(self) -> int:
            """Return the worker setting, with zero denoting the global pool and one serial execution."""

        @property
        def thresholds(self) -> _Threshold:
            """Return the normalized prescription for crossing real thresholds."""

    class FeynmanGraph:
        """Represent a Feynman topology with labeled external legs and internal squared masses.

        Use a topology constructor, ``from_edges``, or ``from_dot`` to build a graph.
        The graph supports momentum routing, Symanzik polynomials, and loop integration.

        Examples
        --------
        >>> from symrs import hep
        >>> graph = hep.FeynmanGraph.massless_bubble(-1)
        >>> (graph.loop_number(), graph.internal_edge_count())
        (1, 2)
        """

        def _repr_svg_(self, /) -> str:
            """Return SVG for notebook display."""

        def __init__(self) -> None:
            """Create a graph with no vertices or edges."""

        @staticmethod
        def crossed_double_box(
            s: ExprLike | None = None, t: ExprLike | None = None
        ) -> _HepModule.FeynmanGraph:
            """Construct the massless two-loop double box with crossed external-leg ordering.

            Parameters
            ----------
            s : ExprLike or None, optional
                Squared momentum ``(p1 + p2)**2``; supply both ``s`` and ``t``, or neither.
            t : ExprLike or None, optional
                Squared momentum ``(p1 + p3)**2``; supply both ``s`` and ``t``, or neither.

            Returns
            -------
            FeynmanGraph
                Graph with the requested topology and kinematics.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.crossed_double_box()
            >>> graph.internal_edge_count()
            7
            """

        @staticmethod
        def equal_mass_bubble(s: ExprLike, mass_sq: ExprLike) -> _HepModule.FeynmanGraph:
            """Construct a one-loop bubble with equal internal masses.

            Parameters
            ----------
            s : ExprLike
                Squared external momentum.
            mass_sq : ExprLike
                Squared mass shared by the internal lines.

            Returns
            -------
            FeynmanGraph
                Graph with the requested topology and kinematics.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.equal_mass_bubble(-1, 2)
            >>> graph.internal_edge_count()
            2
            """

        def external_gram(
            self, /, mandelstam: Iterable[ExprLike] | None = None
        ) -> list[list[Expr]]:
            """Build the Gram matrix of incoming momenta, omitting the last by conservation.

            Parameters
            ----------
            mandelstam : iterable of ExprLike or None, optional
                For four external legs, supply ``[s, t]`` with ``s = (p1 + p2)**2``
                and ``t = (p1 + p3)**2``; omit this for up to three legs.

            Returns
            -------
            list of list of Expr
                Gram matrix in external-leg attachment order.

            Notes
            -----
            For more than four external legs, supply a Gram matrix directly to
            ``to_ibp_family`` or ``reduce_graph_integral``.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massless_bubble(-1)
            >>> graph.external_gram() == [[-1]]
            True
            """

        def external_leg_count(self, /) -> int:
            """Return the number of attached external legs."""

        @staticmethod
        def from_dot(dot: str) -> _HepModule.FeynmanGraph:
            """Import a Feynman graph from Graphviz DOT text.

            Parameters
            ----------
            dot : str
                Graph description; edge ``id`` attributes fix denominator order.

            Returns
            -------
            FeynmanGraph
                Imported graph.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.from_dot("digraph { A -> B [id=0]; }")
            >>> (graph.vertex_count(), graph.internal_edge_count())
            (2, 1)
            """

        @staticmethod
        def from_edges(
            vertex_count: int,
            internal_edges: Sequence[tuple[int, int, ExprLike]],
            external_legs: Sequence[tuple[int, str, ExprLike]],
            cut_invariants: dict[tuple[str, ...], ExprLike] | None = None,
        ) -> _HepModule.FeynmanGraph:
            """Build a graph from zero-based vertex, edge, and external-leg specifications.

            Parameters
            ----------
            vertex_count : int
                Number of vertices; valid indices start at zero.
            internal_edges : sequence of tuple
                Entries ``(source, target, mass_squared)`` in denominator order.
            external_legs : sequence of tuple
                Entries ``(vertex, incoming_momentum_label, momentum_squared)``.
            cut_invariants : dict or None, optional
                Map external labels on either side of a cut to their total momentum
                squared, for cuts with at least two distinct legs on each side.

            Returns
            -------
            FeynmanGraph
                Constructed graph.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.from_edges(2, [(0, 1, 1), (0, 1, 2)], [])
            >>> graph.loop_number()
            1
            """

        def has_tadpole(self, /) -> bool:
            """Return whether an internal edge begins and ends at the same vertex."""

        def integrate_period(
            self,
            /,
            dimension: int = 4,
            check_divergences: bool = True,
            *,
            max_convergence_parameters: int | None = None,
            max_convergence_states: int | None = None,
        ) -> Expr:
            """Integrate a scalar graph with unit propagator powers.

            Parameters
            ----------
            dimension : int, optional
                Positive even dimension ``D``; the measure per loop is
                ``d^Dk / pi^(D/2)``.
            check_divergences : bool, optional
                Check convergence of the projective parameter integral.

            Returns
            -------
            Expr
                Exact period, or the projective residue for a logarithmically divergent
                overall Schwinger scale.

            Notes
            -----
            If no cut invariants were configured, multi-leg cuts use formal symbols.
            Otherwise, every required multi-leg cut invariant must be configured.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.from_edges(2, [(0, 1, 1), (0, 1, 2)], [])
            >>> graph.integrate_period() == 1
            True
            """

        def internal_edge_count(self, /) -> int:
            """Return the number of internal edges, including parallel edges and self-loops."""

        def is_connected(self, /) -> bool:
            """Return whether the vertices form a connected graph via internal edges."""

        def is_isomorphic(self, /, other: _HepModule.FeynmanGraph) -> bool:
            """Compare graph topology while preserving external labels and internal mass labels."""

        def is_one_particle_irreducible(self, /) -> bool:
            """Return whether the graph is connected and remains connected after cutting any one internal edge."""

        def linear_reducibility(self, /) -> _HepModule.LinearReducibilityReport:
            """Search the graph's projective Schwinger charts for a linearly reducible order.

            Returns
            -------
            LinearReducibilityReport
                Strongly typed report carrying ``reducible``, ``explored_states``,
                ``order``, ``stage_alphabets``, ``best_prefix``,
                ``remaining_variables``, and ``obstructing_polynomials``.

            Notes
            -----
            The order omits the parameter fixed to one. If no cut invariants were
            configured, multi-leg cuts use formal symbols; otherwise all required cuts
            must be supplied.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massless_bubble(-1)
            >>> report = graph.linear_reducibility()
            >>> (report.reducible, len(report.order))
            (True, 1)
            """

        def loop_number(self, /) -> int:
            """Return the number of independent loops in the graph."""

        @staticmethod
        def massive_box(
            mass_sq: ExprLike, s: ExprLike | None = None, t: ExprLike | None = None
        ) -> _HepModule.FeynmanGraph:
            """Construct a one-loop box with equal internal masses and massless external legs.

            Parameters
            ----------
            mass_sq : ExprLike
                Squared mass shared by the internal lines.
            s : ExprLike or None, optional
                Squared momentum ``(p1 + p2)**2``; supply both ``s`` and ``t``, or neither.
            t : ExprLike or None, optional
                Squared momentum ``(p1 + p3)**2``; supply both ``s`` and ``t``, or neither.

            Returns
            -------
            FeynmanGraph
                Graph with the requested topology and kinematics.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massive_box(2)
            >>> graph.loop_number()
            1
            """

        @staticmethod
        def massive_kite(s: ExprLike, mass_sq: ExprLike) -> _HepModule.FeynmanGraph:
            """Construct a two-loop kite with five equal-mass propagators.

            Parameters
            ----------
            s : ExprLike
                Squared external momentum.
            mass_sq : ExprLike
                Squared mass shared by the internal lines.

            Returns
            -------
            FeynmanGraph
                Graph with the requested topology and kinematics.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massive_kite(-1, 2)
            >>> graph.internal_edge_count()
            5
            """

        @staticmethod
        def massive_sunrise(s: ExprLike, mass_sq: ExprLike) -> _HepModule.FeynmanGraph:
            """Construct a two-loop sunrise with three equal-mass propagators.

            Parameters
            ----------
            s : ExprLike
                Squared external momentum.
            mass_sq : ExprLike
                Squared mass shared by the internal lines.

            Returns
            -------
            FeynmanGraph
                Graph with the requested topology and kinematics.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massive_sunrise(-1, 2)
            >>> graph.loop_number()
            2
            """

        @staticmethod
        def massless_box(s: ExprLike, t: ExprLike) -> _HepModule.FeynmanGraph:
            """Construct a one-loop box with massless internal and external lines.

            Parameters
            ----------
            s : ExprLike
                Squared momentum ``(p1 + p2)**2``.
            t : ExprLike
                Squared momentum ``(p1 + p3)**2``.

            Returns
            -------
            FeynmanGraph
                Graph with the requested topology and kinematics.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massless_box(-1, -2)
            >>> graph.external_leg_count()
            4
            """

        @staticmethod
        def massless_bubble(s: ExprLike) -> _HepModule.FeynmanGraph:
            """Construct a one-loop bubble with two massless propagators.

            Parameters
            ----------
            s : ExprLike
                Squared external momentum.

            Returns
            -------
            FeynmanGraph
                Graph with the requested topology and kinematics.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massless_bubble(-1)
            >>> graph.loop_number()
            1
            """

        @staticmethod
        def massless_planar_triangle(off_shell: ExprLike) -> _HepModule.FeynmanGraph:
            """Construct a massless two-loop triangle ladder with one off-shell external leg.

            Parameters
            ----------
            off_shell : ExprLike
                Squared momentum of ``p1``; the other two legs are massless.

            Returns
            -------
            FeynmanGraph
                Graph with the requested topology and kinematics.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massless_planar_triangle(-1)
            >>> graph.internal_edge_count()
            6
            """

        @staticmethod
        def massless_sunrise(s: ExprLike) -> _HepModule.FeynmanGraph:
            """Construct a two-loop sunrise with three massless propagators.

            Parameters
            ----------
            s : ExprLike
                Squared external momentum.

            Returns
            -------
            FeynmanGraph
                Graph with the requested topology and kinematics.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massless_sunrise(-1)
            >>> graph.internal_edge_count()
            3
            """

        @staticmethod
        def massless_triangle(s: ExprLike) -> _HepModule.FeynmanGraph:
            """Construct a one-loop massless triangle with one off-shell external leg.

            Parameters
            ----------
            s : ExprLike
                Squared momentum of ``p1``; the other two legs are massless.

            Returns
            -------
            FeynmanGraph
                Graph with the requested topology and kinematics.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massless_triangle(-1)
            >>> graph.loop_number()
            1
            """

        @staticmethod
        def planar_double_box(s: ExprLike, t: ExprLike) -> _HepModule.FeynmanGraph:
            """Construct two massless boxes sharing an edge, with planar external-leg ordering.

            Parameters
            ----------
            s : ExprLike
                Squared momentum ``(p1 + p2)**2``.
            t : ExprLike
                Squared momentum ``(p1 + p3)**2``.

            Returns
            -------
            FeynmanGraph
                Graph with the requested topology and kinematics.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.planar_double_box(-1, -2)
            >>> graph.loop_number()
            2
            """

        def reduce_graph_integral(
            self,
            /,
            gram: Iterable[Iterable[ExprLike]],
            powers: _IntegralPowersInput,
            completion: Iterable[_HepModule.Propagator] | None = None,
            dimension: str = "d",
            r_max: int = 3,
            s_max: int = 1,
        ) -> _IbpSolutions:
            """Reduce one graph integral to masters with modular IBP elimination.

            Parameters
            ----------
            gram : iterable of iterable of ExprLike
                Symmetric Gram matrix of independent incoming momenta in routing order,
                consistent with all declared external squared momenta.
            powers : iterable of int
                Powers in internal-edge order, optionally followed by all numerator-line
                powers (nonpositive and zero if omitted).
            completion : iterable of Propagator or None, optional
                Explicit numerator lines after the physical propagators, in the routed
                momentum basis; remaining basis entries use pure scalar products.
            dimension : str, optional
                Symbol name for the dimension in the IBP system.
            r_max : int, optional
                Default upper bound on the positive power of each propagator in Laporta seeds.
            s_max : int, optional
                Default upper bound on the number of numerator insertions per line in seeds.

            Returns
            -------
            dict
                Map from the padded target tuple to a dictionary of master tuples and exact
                coefficients; scaleless targets have an empty expansion.


            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massless_bubble(-1)
            >>> expansion = graph.reduce_graph_integral(
            ...     graph.external_gram(), [2, 1], r_max=1, s_max=0
            ... )
            >>> list(expansion[(2, 1)])
            [(1, 1)]
            """

        def route_propagators(self, /) -> list[tuple[list[int], list[int], Expr]]:
            """Route loop and external momenta through the graph's internal edges.

            Returns
            -------
            list of tuple
                One ``(loop_coefficients, external_coefficients, mass_squared)`` tuple
                per denominator ``q**2 - mass_squared``, in internal-edge order.
                The external basis uses all incoming legs except the last, in attachment order.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massless_bubble(-1)
            >>> len(graph.route_propagators()) == graph.internal_edge_count()
            True
            """

        def symanzik(self, /) -> _HepModule.SymanzikPolynomials:
            """Compute the first and second Symanzik polynomials in the mostly-minus metric.

            Returns
            -------
            SymanzikPolynomials
                Exact polynomials and their ordered Schwinger parameters.

            Notes
            -----
            The graph must supply any multi-leg cut invariants the polynomials need.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massless_bubble(-1)
            >>> polynomials = graph.symanzik()
            >>> a, b = polynomials.parameters
            >>> polynomials.u == a + b
            True
            """

        def symmetry_factor(self, /) -> int:
            """Return the order of the automorphism group fixing each external leg."""

        @staticmethod
        def tadpole(mass_sq: ExprLike) -> _HepModule.FeynmanGraph:
            """Construct a one-loop vacuum tadpole with one internal propagator.

            Parameters
            ----------
            mass_sq : ExprLike
                Squared mass of the loop propagator.

            Returns
            -------
            FeynmanGraph
                Graph with the requested topology and kinematics.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.tadpole(2)
            >>> graph.has_tadpole()
            True
            """

        def to_ibp_family(
            self,
            /,
            gram: Iterable[Iterable[ExprLike]],
            completion: Iterable[_HepModule.Propagator] | None = None,
            dimension: str = "d",
        ) -> _HepModule.IntegralFamily | None:
            """Build the integration-by-parts family for a connected loop graph.

            Parameters
            ----------
            gram : iterable of iterable of ExprLike
                Symmetric Gram matrix of independent incoming momenta in routing order,
                consistent with all declared external squared momenta.
            completion : iterable of Propagator or None, optional
                Explicit numerator lines after the physical propagators, in the routed
                momentum basis; remaining basis entries use pure scalar products.
            dimension : str, optional
                Symbol name for the dimension in the IBP system.

            Returns
            -------
            IntegralFamily or None
                Family in internal-edge order followed by numerator lines, or ``None``
                when the graph is scaleless.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.massless_bubble(-1)
            >>> family = graph.to_ibp_family(graph.external_gram())
            >>> (family.loop_count, family.line_count)
            (1, 2)
            """

        def vertex_count(self, /) -> int:
            """Return the number of interaction vertices."""

    class FourMomentum:
        """Represent a four-momentum in metric signature ``(+,-,-,-)``."""

        def __init__(self, energy: _HepRealInput, spatial: Sequence[_HepRealInput]) -> None:
            """Construct a momentum from finite energy and spatial components.

            Parameters
            ----------
            energy : float
                Time component of the momentum.
            spatial : sequence of float
                Exactly three components ``(px, py, pz)``.
            """

        @property
        def energy(self) -> float:
            """Time component of the momentum."""

        @property
        def spatial(self) -> tuple[float, float, float]:
            """The spatial components ``(px, py, pz)``."""

        def dot(self, /, other: _HepModule.FourMomentum) -> float:
            """Compute the Minkowski inner product.

            Parameters
            ----------
            other : FourMomentum
                The second momentum.

            Returns
            -------
            float
                Energy product minus the Euclidean spatial inner product.
            """

        def mass_squared(self, /) -> float:
            """Return the Minkowski norm squared of the momentum."""

        def __add__(self, value: _HepModule.FourMomentum, /) -> _HepModule.FourMomentum:
            """Add the energy and spatial components."""

        def __radd__(self, value: _HepModule.FourMomentum, /) -> _HepModule.FourMomentum:
            """Add the energy and spatial components in a reflected sum."""

    class GaugeGroup:
        """Represent a classical gauge group with a fixed or symbolic dimension.

        Use ``su``, ``so``, or ``sp`` to construct a group.
        """

        @staticmethod
        def su(n: SymbolLike | RationalLike) -> _HepModule.GaugeGroup:
            """Construct the defining representation of SU(N).

            Parameters
            ----------
            n : SymbolLike or RationalLike
                Defining dimension, not the rank. A string is taken as a symbol name.
                An exact numeric dimension must be an integer of at least two.

            Returns
            -------
            GaugeGroup
                The SU(N) group.
            """

        @staticmethod
        def so(n: SymbolLike | RationalLike) -> _HepModule.GaugeGroup:
            """Construct the defining representation of SO(N).

            Parameters
            ----------
            n : SymbolLike or RationalLike
                Defining dimension, not the rank. A string is taken as a symbol name.
                An exact numeric dimension must be an integer of at least two.

            Returns
            -------
            GaugeGroup
                The SO(N) group.
            """

        @staticmethod
        def sp(n: SymbolLike | RationalLike) -> _HepModule.GaugeGroup:
            """Construct the defining representation of Sp(N).

            Parameters
            ----------
            n : SymbolLike or RationalLike
                Defining dimension, not the rank. A string is taken as a symbol name.
                An exact numeric dimension must be an even integer of at least two.

            Returns
            -------
            GaugeGroup
                The Sp(N) group.
            """

        def t_f(self, /) -> Expr:
            """Return the trace normalization of the fundamental generators."""

        def c_f(self, /) -> Expr:
            """Return the quadratic Casimir of the fundamental representation."""

        def c_a(self, /) -> Expr:
            """Return the quadratic Casimir of the adjoint representation."""

        def dim_fund(self, /) -> Expr:
            """Return the dimension of the fundamental representation."""

        def dim_adj(self, /) -> Expr:
            """Return the dimension of the adjoint representation."""

    class GeneratedDiagram:
        """Pair a generated Feynman graph with its signed symmetry weight.

        Generate these objects with ``Process.generate_diagrams``.

        Examples
        --------
        >>> from symrs import hep
        >>> process = hep.Process(hep.Model.phi3(), ["phi", "phi"], ["phi", "phi"])
        >>> diagram = process.generate_diagrams()[0]
        >>> (diagram.graph.loop_number(), diagram.weight == 1)
        (0, True)
        """

        @property
        def graph(self) -> _HepModule.FeynmanGraph:
            """Return the generated Feynman graph."""

        @property
        def weight(self) -> Fraction:
            """Return the exact reciprocal automorphism count with a minus sign per closed fermion loop."""

    class GoncharovCoproduct:
        """Represent a formal rational linear combination of pairs of iterated-integral factors."""

        def terms(
            self,
            /,
        ) -> list[tuple[_GoncharovIntegral | None, list[_GoncharovIntegral], Fraction]]:
            """Return the formal coproduct terms.

            Returns
            -------
            list of tuple
                Triples ``(left, right, coefficient)``. Each integral is
                ``(start, letters, end)`` in Chen order, nearest the start first.
                ``left`` is None for the unit; ``right`` lists integrals in product order
                and is empty for the unit. Coefficients are exact fractions.
            """

        def project(self, /, left_weight: int, right_weight: int) -> _HepModule.GoncharovCoproduct:
            """Keep only terms with the requested weights.

            Parameters
            ----------
            left_weight : int
                Weight of the left integral, zero for the unit.
            right_weight : int
                Total weight of the right product, zero for the unit.

            Returns
            -------
            GoncharovCoproduct
                Projection of the coproduct onto the two weights.
            """
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class Histogram1D:
        """Accumulate signed weights in one-dimensional bins.

        Bins include their lower edge but exclude the upper edge, except for the
        last bin, which includes both edges.
        """

        def __init__(self, edges: Sequence[_HepRealInput]) -> None:
            """Construct an empty histogram.

            Parameters
            ----------
            edges : sequence of float
                At least two strictly increasing, finite bin edges with finite widths.
            """

        def fill(self, /, value: _HepRealInput, weight: _HepRealInput) -> bool:
            """Accumulate a weight in the bin containing an observation.

            Parameters
            ----------
            value : float
                Finite observation value.
            weight : float
                Finite, possibly signed weight.

            Returns
            -------
            bool
                Whether the observation fell in a bin and was added.
            """

        def bins(self, /) -> list[tuple[float, float, float, float]]:
            """Return the bin contents in edge order.

            Returns
            -------
            list of tuple of float
                Each tuple contains the lower edge, upper edge, sum of weights, and
                square root of the sum of squared weights.
            """

    class HyperlogExpr:
        """Represent an exact linear combination of hyperlogarithm words.

        Parameters
        ----------
        terms : HyperlogWord, iterable of tuple, or None, optional
            A word with coefficient one, ``(word, coefficient)`` pairs, or ``None``
            for the zero combination.

        Examples
        --------
        >>> from symrs import hep
        >>> word = hep.HyperlogWord([0])
        >>> log = hep.HyperlogExpr.from_word(word)
        >>> log.terms == [(word, 1)]
        True
        """

        def __init__(
            self,
            terms: _HepModule.HyperlogWord
            | Iterable[tuple[_HepModule.HyperlogWord, ExprLike]]
            | None = None,
        ) -> None:
            """Create a zero, single-word, or multi-term hyperlogarithm combination."""

        def __add__(self, value: _HepModule.HyperlogExpr, /) -> _HepModule.HyperlogExpr:
            """Add the coefficients of matching words."""

        def __sub__(self, value: _HepModule.HyperlogExpr, /) -> _HepModule.HyperlogExpr:
            """Subtract the coefficients of matching words."""

        def __neg__(self) -> _HepModule.HyperlogExpr:
            """Negate every coefficient."""

        def __eq__(self, value: object, /) -> bool:
            """Return whether another hyperlogarithm combination is identical."""

        def __ne__(self, value: object, /) -> bool:
            """Return whether another hyperlogarithm combination differs."""

        def __mul__(
            self, value: _HepModule.HyperlogExpr | _HepModule.HyperlogWord, /
        ) -> _HepModule.HyperlogExpr:
            """Multiply by a word or linear combination using the shuffle product."""
        def coproduct(self, argument: ExprLike) -> _HepModule.GoncharovCoproduct:
            """Compute the formal subsequence coproduct, including unit splits.

            Parameters
            ----------
            argument : ExprLike
                Endpoint of the iterated integral.

            Returns
            -------
            GoncharovCoproduct
                Collected tensor terms. A weight-w word contributes 2**w subsets.
            """

        def symbol(self, argument: ExprLike) -> _HepModule.SymbolExpr:
            """Extract the exact tensor symbol at the given endpoint.

            Parameters
            ----------
            argument : ExprLike
                Endpoint of the iterated integral.

            Returns
            -------
            SymbolExpr
                Tensor symbol with rational coefficients.
            """


        def differentiate(self, /, variable: SymbolLike) -> _HepModule.HyperlogExpr:
            """Differentiate each coefficient and word with respect to the endpoint symbol.

            Parameters
            ----------
            variable : SymbolLike
                Endpoint symbol; the letters must not depend on it.

            Returns
            -------
            HyperlogExpr
                Derivative as an exact linear combination.

            Examples
            --------
            >>> from symrs import hep
            >>> word = hep.HyperlogWord([0])
            >>> log = hep.HyperlogExpr.from_word(word)
            >>> from symrs import S
            >>> x = S("x")
            >>> log.differentiate(x).to_expr(x) == 1 / x
            True
            """

        def evaluate_complex(
            self, /, point: complex, *, variable: SymbolLike | None = None
        ) -> complex:
            """Evaluate the linear combination along the straight complex contour from zero.

            Parameters
            ----------
            point : complex
                Complex endpoint; the letters must be finite numeric constants.
            variable : SymbolLike or None, optional
                Bind this coefficient symbol to ``point``; other coefficient symbols must
                not be needed for numerical evaluation.

            Returns
            -------
            complex
                Numerical value at the endpoint.

            Examples
            --------
            >>> from symrs import hep
            >>> word = hep.HyperlogWord([0])
            >>> log = hep.HyperlogExpr.from_word(word)
            >>> from math import pi
            >>> abs(log.evaluate_complex(1j) - 0.5j * pi) < 1e-12
            True
            """

        def evaluate_real(
            self, /, point: float, *, variable: SymbolLike | None = None
        ) -> float:
            """Evaluate the linear combination on the real contour from zero.

            Parameters
            ----------
            point : float
                Real endpoint; the letters must be finite real constants.
            variable : SymbolLike or None, optional
                Bind this coefficient symbol to ``point``; other coefficient symbols must
                not be needed for numerical evaluation.

            Returns
            -------
            float
                Numerical value if the result is real.

            Examples
            --------
            >>> from symrs import S, hep
            >>> from math import log
            >>> x = S("x")
            >>> expr = hep.HyperlogExpr([(hep.HyperlogWord([0]), x)])
            >>> abs(expr.evaluate_real(2, variable=x) - 2 * log(2)) < 1e-12
            True
            """

        @staticmethod
        def from_word(word: _HepModule.HyperlogWord) -> _HepModule.HyperlogExpr:
            """Construct the single term with the supplied word and coefficient one.

            Parameters
            ----------
            word : HyperlogWord
                Word to promote to an exact linear combination.

            Returns
            -------
            HyperlogExpr
                Combination containing just the supplied word.

            Examples
            --------
            >>> from symrs import hep
            >>> word = hep.HyperlogWord([0])
            >>> log = hep.HyperlogExpr.from_word(word)
            >>> log.terms == [(word, 1)]
            True
            """

        def normalize_to_one(self, /, argument: ExprLike) -> _HepModule.HyperlogExpr:
            """Rescale each word to endpoint one while leaving its coefficient unchanged.

            Parameters
            ----------
            argument : ExprLike
                Nonzero rational-function endpoint by which the letters are divided.

            Returns
            -------
            HyperlogExpr
                Combination of rescaled words.

            Notes
            -----
            Nontrivial rescaling requires rational-function letters and no trailing zero.

            Examples
            --------
            >>> from symrs import hep
            >>> expr = hep.HyperlogExpr([(hep.HyperlogWord([4]), 3)])
            >>> expr.normalize_to_one(2).terms == [(hep.HyperlogWord([2]), 3)]
            True
            """

        def regularize(self, /) -> list[tuple[int, _HepModule.HyperlogWord, Expr]]:
            """Separate trailing zeros into powers of the endpoint logarithm term by term.

            Returns
            -------
            list of tuple
                Terms of the form ``(log_power, word, coefficient)``.

            Examples
            --------
            >>> from symrs import hep
            >>> word = hep.HyperlogWord([0])
            >>> log = hep.HyperlogExpr.from_word(word)
            >>> log.regularize() == [(1, hep.HyperlogWord(), 1)]
            True
            """

        @property
        def terms(self) -> list[tuple[_HepModule.HyperlogWord, Expr]]:
            """Return ``(word, coefficient)`` pairs in canonical word order."""

        def to_expr(self, /, argument: ExprLike) -> Expr:
            """Convert the combination to symbolic expressions with the supplied endpoint.

            Parameters
            ----------
            argument : ExprLike
                Endpoint of the hyperlogarithm.

            Returns
            -------
            Expr
                Sum of coefficient-weighted classical functions or formal ``G`` calls.

            Examples
            --------
            >>> from symrs import hep
            >>> word = hep.HyperlogWord([0])
            >>> log = hep.HyperlogExpr.from_word(word)
            >>> from symrs import S
            >>> x = S("x")
            >>> log.to_expr(x) == word.to_expr(x)
            True
            """

    class HyperlogWord:
        """Represent a hyperlogarithm by its ordered sequence of integration letters.

        Parameters
        ----------
        letters : iterable of ExprLike or None, optional
            Letters from outermost to innermost integration; ``None`` gives the
            empty word, which represents the constant one.

        Examples
        --------
        >>> from symrs import hep
        >>> word = hep.HyperlogWord([0, 1])
        >>> (word.weight, word.is_empty)
        (2, False)
        """

        def __init__(self, letters: Iterable[ExprLike] | None = None) -> None:
            """Create a word from ordered letters, or the empty word if no letters are supplied."""

        def __mul__(
            self, value: _HepModule.HyperlogExpr | _HepModule.HyperlogWord, /
        ) -> _HepModule.HyperlogExpr:
            """Return the shuffle product with another word or linear combination."""

        def __eq__(self, value: object, /) -> bool:
            """Return whether another hyperlogarithm word has identical letters."""

        def __ne__(self, value: object, /) -> bool:
            """Return whether another hyperlogarithm word has different letters."""
        def coproduct(self, argument: ExprLike) -> _HepModule.GoncharovCoproduct:
            """Compute the formal subsequence coproduct, including unit splits.

            Parameters
            ----------
            argument : ExprLike
                Endpoint of the iterated integral.

            Returns
            -------
            GoncharovCoproduct
                Collected tensor terms. A weight-w word contributes 2**w subsets.
            """

        def symbol(self, argument: ExprLike) -> _HepModule.SymbolExpr:
            """Extract the exact tensor symbol at the given endpoint.

            Parameters
            ----------
            argument : ExprLike
                Endpoint of the iterated integral.

            Returns
            -------
            SymbolExpr
                Tensor symbol with rational coefficients.
            """


        def differentiate(self, /, variable: SymbolLike) -> _HepModule.HyperlogExpr:
            """Differentiate in the endpoint by removing the outermost letter and applying its kernel.

            Parameters
            ----------
            variable : SymbolLike
                Endpoint symbol; the letters must not depend on it.

            Returns
            -------
            HyperlogExpr
                Derivative as an exact linear combination.

            Examples
            --------
            >>> from symrs import hep
            >>> word = hep.HyperlogWord([0])
            >>> from symrs import S
            >>> x = S("x")
            >>> word.differentiate(x).to_expr(x) == 1 / x
            True
            """

        def evaluate_complex(self, /, point: complex) -> complex:
            """Evaluate the word along the straight complex contour from zero.

            Parameters
            ----------
            point : complex
                Complex endpoint; the letters must be finite numeric constants.

            Returns
            -------
            complex
                Numerical value at the endpoint.

            Examples
            --------
            >>> from symrs import hep
            >>> word = hep.HyperlogWord([0])
            >>> from math import pi
            >>> abs(word.evaluate_complex(1j) - 0.5j * pi) < 1e-12
            True
            """

        def evaluate_real(self, /, point: float) -> float:
            """Evaluate the word on the real contour from zero.

            Parameters
            ----------
            point : float
                Real endpoint; the letters must be finite real constants.

            Returns
            -------
            float
                Numerical value if the result is real.

            Examples
            --------
            >>> from symrs import hep
            >>> word = hep.HyperlogWord([0])
            >>> from math import log
            >>> abs(word.evaluate_real(2) - log(2)) < 1e-12
            True
            """

        @property
        def is_empty(self) -> bool:
            """Return whether the word has no letters."""

        @property
        def letters(self) -> list[Expr]:
            """Return the letters from outermost to innermost integration."""

        def normalize_to_one(self, /, argument: ExprLike) -> _HepModule.HyperlogWord:
            """Rescale a word to endpoint one by dividing its letters by the original endpoint.

            Parameters
            ----------
            argument : ExprLike
                Nonzero rational-function endpoint by which the letters are divided.

            Returns
            -------
            HyperlogWord
                Rescaled word.

            Notes
            -----
            Nontrivial rescaling requires rational-function letters and no trailing zero.

            Examples
            --------
            >>> from symrs import hep
            >>> hep.HyperlogWord([0, 4]).normalize_to_one(2) == hep.HyperlogWord([0, 2])
            True
            """

        def regularize(self, /) -> list[tuple[int, _HepModule.HyperlogWord, Expr]]:
            """Separate trailing zeros into powers of the endpoint logarithm.

            Returns
            -------
            list of tuple
                Terms of the form ``(log_power, word, coefficient)``.

            Examples
            --------
            >>> from symrs import hep
            >>> word = hep.HyperlogWord([0])
            >>> word.regularize() == [(1, hep.HyperlogWord(), 1)]
            True
            """

        def shuffle(self, /, other: _HepModule.HyperlogWord) -> list[_HepModule.HyperlogWord]:
            """Enumerate all order-preserving interleavings of two words, retaining multiplicity.

            Parameters
            ----------
            other : HyperlogWord
                Other word to interleave with this one.

            Returns
            -------
            list of HyperlogWord
                All shuffles, including duplicate words when letters coincide.

            Examples
            --------
            >>> from symrs import hep
            >>> word = hep.HyperlogWord([0])
            >>> word.shuffle(word) == [hep.HyperlogWord([0, 0])] * 2
            True
            """

        def to_expr(self, /, argument: ExprLike) -> Expr:
            """Convert the word to a classical function when recognized or a formal hyperlogarithm otherwise.

            Parameters
            ----------
            argument : ExprLike
                Endpoint of the hyperlogarithm.

            Returns
            -------
            Expr
                Symbolic function of the supplied endpoint.

            Examples
            --------
            >>> from symrs import hep
            >>> hep.HyperlogWord().to_expr(2) == 1
            True
            """

        @property
        def weight(self) -> int:
            """Return the number of letters in the word."""

    class IbpReductionCache:
        """Reuse integral reductions and symbolic recurrences across IBP solves.

        An expansion is keyed by family, specialization, and canonical integral.
        A family-bound recurrence can be used across specializations.

        Examples
        --------
        >>> from symrs import hep
        >>> family = hep.IntegralFamily.massive_tadpole(1)
        >>> cache = hep.IbpReductionCache()
        >>> report = cache.reduce_with_cache(family, [(2,)], bounds=(1, 0))
        >>> report["masters"]
        [(1,)]
        >>> cache.reduce_with_cache(family, [(2,)])["stats"]["hits"]
        1
        """

        def __init__(self) -> None:
            """Create a cache with no stored expansions or rules."""

        def __len__(self, /) -> int:
            """Return the number of stored expansions, not counting symbolic rules."""

        def insert(
            self,
            /,
            family: _HepModule.IntegralFamily,
            target: _IntegralPowersInput,
            expansion: dict[_IntegralPowers, ExprLike | float],
            *,
            specialization: Mapping[str, ExprLike | float] | None = None,
        ) -> None:
            """Store a caller-supplied exact reduction identity that descends in Laporta order.

            Parameters
            ----------
            family : IntegralFamily
                Integral family that defines the propagator order and kinematics.
            target : iterable of int
                Integral power vector in family propagator order.
            expansion : dict
                Map from lower master power tuples to exact rational-function coefficients.
            specialization : dict or None, optional
                Simultaneous exact replacements keyed by symbol name; part of the cache key.

            Notes
            -----
            This checks descent, not the mathematical correctness of the coefficients.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massive_tadpole(1)
            >>> cache = hep.IbpReductionCache()
            >>> cache.insert(family, (2,), {(1,): 2}, specialization={"d": 6})
            >>> cache.lookup(family, (2,), specialization={"d": 6}) == {(1,): 2}
            True
            """

        def import_external_tables(
            self,
            /,
            family: _HepModule.IntegralFamily,
            rules: dict[_IbpTargetT, dict[_IbpMasterT, _ExprLikeT]],
            *,
            specialization: Mapping[str, ExprLike | float] | None = None,
        ) -> None:
            """Import external reduction rules atomically without certifying them.

            Parameters
            ----------
            family : IntegralFamily
                Family defining the power-vector order.
            rules : dict
                Target power vectors mapped to dictionaries of master powers and exact coefficients.
            specialization : dict or None, optional
                Simultaneous substitutions by symbol name, also used in the cache key.
            """

        def import_and_verify_tables(
            self,
            /,
            family: _HepModule.IntegralFamily,
            rules: dict[_IbpTargetT, dict[_IbpMasterT, _ExprLikeT]],
            *,
            bounds: tuple[int, int] = (5, 2),
            specialization: Mapping[str, ExprLike | float] | None = None,
        ) -> None:
            """Import external rules only after proving them in the exact IBP row span.

            Parameters
            ----------
            family : IntegralFamily
                Family defining the power-vector order.
            rules : dict
                Target power vectors mapped to dictionaries of master powers and exact coefficients.
            bounds : tuple of int, optional
                Maximum positive propagator power and maximum numerator power per line.
            specialization : dict or None, optional
                Simultaneous substitutions by symbol name, also used in the cache key.
            """

        def insert_reduction_result(self, /, result: _HepModule.IbpReductionResult) -> None:
            """Import a reduction under its original family and specialization.

            Check ``result.is_exact_certified`` first if an exact proof is required.

            Parameters
            ----------
            result : IbpReductionResult
                Provenance-bearing result from ``IntegralFamily.reduce_result``.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massive_tadpole(1)
            >>> result = family.reduce_result([(2,)], bounds=(1, 0))
            >>> cache = hep.IbpReductionCache()
            >>> cache.insert_reduction_result(result)
            >>> cache.lookup(family, (2,)) == result.solutions[(2,)]
            True
            """

        def insert_rule(
            self, /, family: _HepModule.IntegralFamily, rule: _HepModule.SymbolicIbpRule
        ) -> None:
            """Register a symbolic recurrence for a family across specializations.

            Parameters
            ----------
            family : IntegralFamily
                Integral family that defines the propagator order and kinematics.
            rule : SymbolicIbpRule
                Recurrence derived for the supplied family.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massive_tadpole(1)
            >>> cache = hep.IbpReductionCache()
            >>> rule = family.recurrence([(2, 4)], [(-1,)])
            >>> cache.insert_rule(family, rule)
            >>> report = cache.reduce_with_cache(family, [(3,)], bounds=(1, 0))
            >>> report["stats"]["recurrence_hits"]
            1
            """

        def is_empty(self, /) -> bool:
            """Return whether the cache contains no expansions, regardless of stored rules."""

        @staticmethod
        def load(path: str | PathLike[str]) -> _HepModule.IbpReductionCache:
            """Load a cache from a trusted file written by ``save``."""

        def lookup(
            self,
            /,
            family: _HepModule.IntegralFamily,
            target: _IntegralPowersInput,
            *,
            specialization: Mapping[str, ExprLike | float] | None = None,
        ) -> _IbpRelation | None:
            """Look up a cached expansion without running recurrences or the solver.

            Parameters
            ----------
            family : IntegralFamily
                Integral family that defines the propagator order and kinematics.
            target : iterable of int
                Integral power vector in family propagator order.
            specialization : dict or None, optional
                Simultaneous exact replacements keyed by symbol name; part of the cache key.

            Returns
            -------
            dict or None
                Master tuples mapped to coefficients; ``None`` for a miss and
                ``{}`` for a known zero sector.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massive_tadpole(1)
            >>> cache = hep.IbpReductionCache()
            >>> cache.lookup(family, (2,)) is None
            True
            >>> cache.lookup(hep.IntegralFamily.massless_tadpole(), (2,))
            {}
            """

        def reduce_with_cache(
            self,
            /,
            family: _HepModule.IntegralFamily,
            targets: Iterable[_IntegralPowersInput],
            *,
            bounds: tuple[int, int] = ...,
            modular: bool = False,
            specialization: Mapping[str, ExprLike | float] | None = None,
            primes: int = 4,
        ) -> _CachedIbpReduction:
            """Reduce targets using cached expansions, symbolic rules, and Laporta elimination.

            Parameters
            ----------
            family : IntegralFamily
                Integral family that defines the propagator order and kinematics.
            targets : iterable of iterable of int
                Target power vectors in family propagator order.
            bounds : tuple of int, optional
                Default per-line bounds on positive powers and numerator insertions for
                Laporta seeds.
            modular : bool, optional
                Use modular reconstruction rather than direct rational elimination.
            specialization : dict or None, optional
                Simultaneous exact replacements keyed by symbol name; part of the cache key.
            primes : int, optional
                Number of primes for the modular backend; ignored in direct mode.

            Returns
            -------
            dict
                Keys ``solutions``, ``masters``, and ``stats`` give the target
                expansions, ordered master tuples, and cache usage counts.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massive_tadpole(1)
            >>> cache = hep.IbpReductionCache()
            >>> report = cache.reduce_with_cache(family, [(2,)], bounds=(1, 0))
            >>> report["masters"]
            [(1,)]
            >>> cache.reduce_with_cache(family, [(2,)])["stats"]["hits"]
            1
            """

        def save(self, /, path: str | PathLike[str]) -> None:
            """Write the stored expansions and symbolic rules in deterministic order."""

    class IbpReductionResult:
        """Hold master-integral expansions and the evidence supporting them.

        Obtain a result with ``IntegralFamily.reduce_result`` and import it with
        ``IbpReductionCache.insert_reduction_result``. Independent modular probes
        are evidence for the reconstruction, not an exact proof.

        Examples
        --------
        >>> from symrs import hep
        >>> family = hep.IntegralFamily.massive_tadpole(1)
        >>> result = family.reduce_result([(2,)], bounds=(1, 0))
        >>> result.masters
        [(1,)]
        >>> (2,) in result.solutions
        True
        """

        @property
        def certification_kind(self) -> Literal["exact", "modular_probes"]:
            """Return the strength of the verification performed by the solver."""

        @property
        def is_exact_certified(self) -> bool:
            """Return whether the reduction has an exact proof."""

        @property
        def verification_probes(self) -> int | None:
            """Return the independent probe count or None for exact verification."""

        @property
        def masters(self) -> list[_IntegralPowers]:
            """Return the ordered master-integral power tuples used by the solve."""

        @property
        def solutions(self) -> _IbpSolutions:
            """Return target power tuples mapped to master expansions."""

    class Index:
        """Represent an abstract upper index in a named tensor or color space.

        Parameters
        ----------
        space : str
            Index space: ``"lorentz"``, ``"adjoint"``, ``"fundamental"``, or ``"spinor"``.
        label : str
            Label identifying the index within its space.

        Examples
        --------
        >>> from symrs import hep
        >>> a = hep.Index("adjoint", "a")
        >>> (a.space, a.label)
        ('adjoint', 'a')
        """

        def __init__(self, space: str, label: str) -> None:
            """Construct an upper index with the requested space and label."""

        @property
        def label(self) -> str:
            """Return the index label."""

        @staticmethod
        def lorentz4(label: str, position: _IndexPosition = "up") -> _HepModule.Index:
            """Create a physical four-dimensional Lorentz index.

            Parameters
            ----------
            label : str
                Index label.
            position : {"up", "upper", "down", "lower"}, optional
                Index variance.

            Returns
            -------
            Index
                Index in the physical Lorentz subspace.
            """

        @staticmethod
        def lorentz_eps(label: str, position: _IndexPosition = "up") -> _HepModule.Index:
            """Create an evanescent Lorentz index.

            Parameters
            ----------
            label : str
                Index label.
            position : {"up", "upper", "down", "lower"}, optional
                Index variance.

            Returns
            -------
            Index
                Index in the (d - 4)-dimensional complement.
            """

        @property
        def space(self) -> str:
            """Return the canonical name of the index space."""

    class IntegralEvaluator:
        """Compile a differential equation for repeated numerical transport of master integrals.

        Parameters
        ----------
        system : DifferentialEquationSystem
            Exact coefficient matrix and flow and regulator symbols.
        options : EvaluationOptions or None, optional
            Transport settings; ``None`` uses the default options.

        Examples
        --------
        >>> from symrs import hep
        >>> system = hep.DifferentialEquationSystem.from_matrix("x", "eps", [[0]])
        >>> options = hep.EvaluationOptions(epsilon_order=0)
        >>> evaluator = hep.IntegralEvaluator(system, options)
        >>> initial = hep.BoundarySeed(1, [hep.LaurentSeries(0, [3])])
        >>> values, errors = evaluator.evaluate(initial, 2)
        >>> (values[0].coefficient(0), len(errors))
        ((3+0j), 1)
        """

        def __init__(
            self,
            system: _HepModule.DifferentialEquationSystem,
            options: _HepModule.EvaluationOptions | None = None,
        ) -> None:
            """Compile an exact flow system with the supplied continuation settings."""

        def evaluate(
            self, /, boundary: _HepModule.BoundarySeed, destination: complex
        ) -> tuple[list[_HepModule.LaurentSeries], list[float]]:
            """Transport Laurent-series values from a regular boundary point to a destination.

            Parameters
            ----------
            boundary : BoundarySeed
                Initial values at a regular point in the system basis order. Every
                series must cover the selected regulator order (up to 64 coefficients).
            destination : complex
                Final flow coordinate.

            Returns
            -------
            values : list of LaurentSeries
                Transported series in matrix order.
            errors : list of float
                Absolute error estimates in the same order.

            Examples
            --------
            >>> from symrs import hep
            >>> system = hep.DifferentialEquationSystem.from_matrix("x", "eps", [[0]])
            >>> options = hep.EvaluationOptions(epsilon_order=0)
            >>> evaluator = hep.IntegralEvaluator(system, options)
            >>> initial = hep.BoundarySeed(1, [hep.LaurentSeries(0, [3])])
            >>> values, errors = evaluator.evaluate(initial, 2)
            >>> (values[0].coefficient(0), len(errors))
            ((3+0j), 1)
            """

        def evaluate_frobenius(
            self,
            /,
            boundary: _HepModule.BoundarySeed,
            exponent: _HepModule.LaurentSeries,
            destination: complex,
        ) -> tuple[list[_HepModule.LaurentSeries], list[float]]:
            """Continue a nonresonant Frobenius mode from a regular singular point.

            Parameters
            ----------
            boundary : BoundarySeed
                Singular coordinate and leading Laurent-series coefficients of the mode.
            exponent : LaurentSeries
                Regulator expansion of the Frobenius exponent.
            destination : complex
                Final flow coordinate.

            Returns
            -------
            values : list of LaurentSeries
                Transported series in matrix order.
            errors : list of float
                Absolute error estimates in the same order.

            Examples
            --------
            >>> from symrs import S, hep
            >>> x = S("x")
            >>> system = hep.DifferentialEquationSystem.from_matrix(x, "eps", [[1 / x]])
            >>> options = hep.EvaluationOptions(epsilon_order=0)
            >>> evaluator = hep.IntegralEvaluator(system, options)
            >>> leading = hep.LaurentSeries(0, [1])
            >>> boundary = hep.BoundarySeed(0, [leading])
            >>> values, errors = evaluator.evaluate_frobenius(boundary, leading, 2)
            >>> abs(values[0].coefficient(0) - 2) < 1e-12
            True
            """

        def evaluate_log_frobenius(
            self, /, seed: _HepModule.LogFrobeniusSeed, destination: complex
        ) -> tuple[list[_HepModule.LaurentSeries], list[float]]:
            """Continue a regular-singular Frobenius mode on the seed's logarithmic branch.

            Parameters
            ----------
            seed : LogFrobeniusSeed
                Leading log-free coefficients, exponent series, and branch winding.
            destination : complex
                Target coordinate.

            Returns
            -------
            tuple[list[LaurentSeries], list[float]]
                Transported series and absolute error estimates, both in basis order.

            Examples
            --------
            >>> from symrs import S, hep
            >>> x, eps = S("x", "eps")
            >>> system = hep.DifferentialEquationSystem.from_matrix(x, eps,
            ...     [[0, 1 / x], [0, 0]])
            >>> options = hep.EvaluationOptions(epsilon_order=0)
            >>> evaluator = hep.IntegralEvaluator(system, options)
            >>> boundary = hep.BoundarySeed(0, [hep.LaurentSeries(0, [0]),
            ...     hep.LaurentSeries(0, [1])])
            >>> seed = hep.LogFrobeniusSeed(boundary, hep.LaurentSeries(0, [0]))
            >>> values, errors = evaluator.evaluate_log_frobenius(seed, 1)
            >>> assert abs(values[0].coefficient(0)) < 1e-12
            >>> assert values[1].coefficient(0) == 1
            """

        def evaluate_many(
            self, /, boundary: _HepModule.BoundarySeed, destinations: Sequence[complex]
        ) -> list[tuple[list[_HepModule.LaurentSeries], list[float]]]:
            """Transport one regular boundary seed to independent destinations in input order.

            Parameters
            ----------
            boundary : BoundarySeed
                Starting coordinate and series in basis order.
            destinations : sequence of complex
                Target coordinates.

            Returns
            -------
            list[tuple[list[LaurentSeries], list[float]]]
                One pair of transported series and absolute error estimates per destination.

            Examples
            --------
            >>> from symrs import S, hep
            >>> x, eps = S("x", "eps")
            >>> system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[1 / x]])
            >>> options = hep.EvaluationOptions(epsilon_order=0)
            >>> evaluator = hep.IntegralEvaluator(system, options)
            >>> seed = hep.BoundarySeed(1, [hep.LaurentSeries(0, [1])])
            >>> results = evaluator.evaluate_many(seed, [3, 2])
            >>> coefficients = [v[0].coefficient(0) for v, _ in results]
            >>> assert all(abs(a - b) < 1e-12 for a, b in zip(coefficients, [3, 2]))
            """

    class IntegralFamily:
        """Represent a dimensionally regularized family of loop integrals indexed by line powers.

        Examples
        --------
        >>> from symrs import hep
        >>> family = hep.IntegralFamily.massive_tadpole(2)
        >>> assert family.loop_count == 1
        >>> assert family.integral([2]) == [2]
        """

        @property
        def dimension(self) -> str:
            """Name of the dimension variable used in dimensional regularization."""

        def discover_symmetries(self) -> list[list[int]]:
            """Discover permutations preserving the integral family.

            Returns
            -------
            list of list of int
                Generators as zero-based permutations in family line order.
            """

        def discover_sector_aliases(
            self, sectors: Sequence[int]
        ) -> list[tuple[list[int], list[int]]]:
            """Discover active-line correspondences between isomorphic scalar sectors."""

        def with_sector_alias(
            self, source: Sequence[int], destination: Sequence[int]
        ) -> _HepModule.IntegralFamily:
            """Declare a scalar DE equivalence by paired zero-based active propagator indices."""

        @staticmethod
        def equal_mass_bubble(
            mass_squared: ExprLike, external_invariant: ExprLike
        ) -> _HepModule.IntegralFamily:
            """Create a one-loop bubble family with equal propagator masses.

            Parameters
            ----------
            mass_squared : ExprLike
                Squared mass of the massive propagator or propagators.
            external_invariant : ExprLike
                Squared external momentum.

            Returns
            -------
            IntegralFamily
                Family for the specified topology.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.equal_mass_bubble(1, -2)
            >>> assert family.line_count == 2
            """

        @staticmethod
        def from_propagators(
            loop_count: int,
            external_gram: Iterable[Iterable[ExprLike | float]],
            propagators: Iterable[_HepModule.Propagator],
            completion: Iterable[_HepModule.Propagator] | None = None,
            dimension: SymbolLike | None = None,
            *,
            zero_sectors: Iterable[int] | None = None,
            symmetries: Iterable[Iterable[int]] | None = None,
        ) -> _HepModule.IntegralFamily:
            """Build an arbitrary L-loop integral family from explicit propagators and external Gram matrix.

            Parameters
            ----------
            loop_count : int
                Number of loop momenta ``L``.
            external_gram : iterable of iterable of ExprLike or float
                Symmetric ``E x E`` Gram matrix of independent external momenta ``p_i . p_j``.
            propagators : iterable of Propagator
                Physical denominator propagators; loop and external coefficients may be exact rational functions.
            completion : iterable of Propagator or None, optional
                Explicit auxiliary scalar-product numerators (ISPs). Remaining independent loop scalar products are completed automatically.
            dimension : SymbolLike or None, optional
                Dimensional-regularization symbol; defaults to ``d``.
            zero_sectors : iterable of int or None, optional
                Additional scaleless sector bitmasks to declare identically zero.
            symmetries : iterable of iterable of int or None, optional
                Zero-based line-index permutations preserving the family.

            Returns
            -------
            IntegralFamily
                Validated family ready for IBP reduction, Kira YAML export, and differential equations.
            """

        @property
        def external_count(self) -> int:
            """Number of independent external momenta in the family."""

        def to_kira_yaml(self, /, family_name: str) -> tuple[str, str]:
            """Export Kira configuration without writing files.

            Returns
            -------
            tuple of str
                Contents of ``integralfamilies.yaml`` and ``kinematics.yaml``, in that order.
            """

        def integral(self, /, powers: _IntegralPowersInput) -> list[int]:
            """Validate an integral power vector against the number of lines in this family.

            Parameters
            ----------
            powers : iterable of int
                One signed propagator or scalar-product power per family line.

            Returns
            -------
            list[int]
                Supplied powers in family line order as a list.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.equal_mass_bubble(1, -2)
            >>> assert family.integral([2, 1]) == [2, 1]
            """

        @property
        def line_count(self) -> int:
            """Number of indexed lines, including any irreducible scalar-product lines."""

        @property
        def loop_count(self) -> int:
            """Number of independent loop momenta in the family."""

        @staticmethod
        def massive_kite(s: ExprLike, m_sq: ExprLike) -> _HepModule.IntegralFamily:
            """Create a two-loop kite family with two equal-mass propagators.

            Parameters
            ----------
            s : ExprLike
                Squared external momentum.
            m_sq : ExprLike
                Common squared mass of the two massive lines.

            Returns
            -------
            IntegralFamily
                Family for the specified topology.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massive_kite(-2, 1)
            >>> assert family.loop_count == 2 and family.line_count == 5
            """

        @staticmethod
        def massive_tadpole(mass_squared: ExprLike) -> _HepModule.IntegralFamily:
            """Create a one-loop tadpole family with a massive line.

            Parameters
            ----------
            mass_squared : ExprLike
                Squared mass of the massive propagator or propagators.

            Returns
            -------
            IntegralFamily
                Family for the specified topology.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massive_tadpole(2)
            >>> assert family.line_count == 1
            """

        @staticmethod
        def massless_box(s: ExprLike, t: ExprLike) -> _HepModule.IntegralFamily:
            """Create a one-loop massless box family with two Mandelstam invariants.

            Parameters
            ----------
            s : ExprLike
                First Mandelstam invariant.
            t : ExprLike
                Second Mandelstam invariant.

            Returns
            -------
            IntegralFamily
                Family for the specified topology.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massless_box(-2, -3)
            >>> assert family.loop_count == 1
            """

        @staticmethod
        def massless_bubble(external_invariant: ExprLike) -> _HepModule.IntegralFamily:
            """Create a one-loop bubble family with massless propagators.

            Parameters
            ----------
            external_invariant : ExprLike
                Squared external momentum.

            Returns
            -------
            IntegralFamily
                Family for the specified topology.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massless_bubble(-2)
            >>> assert family.line_count == 2
            """

        @staticmethod
        def massless_sunrise(external_invariant: ExprLike) -> _HepModule.IntegralFamily:
            """Create a two-loop sunrise family with three massless propagators.

            Parameters
            ----------
            external_invariant : ExprLike
                Squared external momentum.

            Returns
            -------
            IntegralFamily
                Family for the specified topology.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massless_sunrise(-2)
            >>> assert family.loop_count == 2
            """

        @staticmethod
        def massless_tadpole() -> _HepModule.IntegralFamily:
            """Create a scaleless one-loop tadpole family.

            Returns
            -------
            IntegralFamily
                Family for the specified topology.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massless_tadpole()
            >>> assert family.line_count == 1
            """

        @staticmethod
        def massless_triangle(external_invariant: ExprLike) -> _HepModule.IntegralFamily:
            """Create a one-loop massless triangle family with two lightlike external legs.

            Parameters
            ----------
            external_invariant : ExprLike
                Squared sum of the two lightlike external momenta.

            Returns
            -------
            IntegralFamily
                Family for the specified topology.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massless_triangle(-2)
            >>> assert family.line_count == 3
            """

        def top_sector_rank(
            self,
            /,
            targets: Iterable[_IntegralPowersInput],
            *,
            bounds: tuple[int, int] = (0, 0),
            max_seeds: int | None = None,
        ) -> int:
            """Return the rank modulo pinches in one finite seed window.

            Compare ranks at increasing bounds to check for stabilization.
            """

        def masters(
            self,
            /,
            targets: Iterable[_IntegralPowersInput],
            r_max: int = 3,
            s_max: int = 1,
            *,
            max_seeds: int | None = None,
        ) -> list[_IntegralPowers]:
            """Determine the master integrals found by exact reduction of the targets.

            Parameters
            ----------
            targets : iterable of iterable of int
                Integral powers in family line order, one vector per target.
            r_max : int, optional
                Maximum positive propagator power in a seed.
            s_max : int, optional
                Maximum numerator insertion count below zero on any seed line.

            Returns
            -------
            list[tuple[int, ...]]
                Power tuples of the master integrals.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massive_tadpole(2)
            >>> assert family.masters([(2,)]) == [(1,)]
            """

        def recurrence(
            self, /, pattern: Sequence[tuple[int, int]], seed_offsets: Sequence[Sequence[int]]
        ) -> _HepModule.SymbolicIbpRule | None:
            """Try to derive a descending symbolic integration-by-parts recurrence.

            Parameters
            ----------
            pattern : sequence of tuple[int, int]
                Inclusive lower and upper power bounds for each family line.
            seed_offsets : sequence of sequence of int
                Power shifts from which to generate candidate identities.

            Returns
            -------
            SymbolicIbpRule or None
                Descending rule, or None if no rule is found.

            Examples
            --------
            >>> from symrs import S, hep
            >>> family = hep.IntegralFamily.massive_tadpole(S("m2"))
            >>> rule = family.recurrence([(2, 4)], [(-1,)])
            >>> assert rule is not None
            >>> assert rule.pattern == [(2, 4)]
            """

        def reduce(
            self,
            targets: Iterable[_IntegralPowersInput],
            r_max: int = 3,
            s_max: int = 1,
            modular: bool = True,
            specialization: Mapping[str, ExprLike | float] | None = None,
            primes: int = 3,
            threads: int | None = None,
            *,
            max_seeds: int | None = None,
            reconstruction: _HepModule.ReconstructionOptions | None = None,
            discover_symmetries: bool = True,
            syzygy_mask: int | None = None,
            syzygy_degree: int | None = None,
        ) -> _IbpSolutions:
            """Reduce target integrals to master integrals using integration by parts.

            Parameters
            ----------
            targets : iterable of iterable of int
                Integral powers in family line order, one vector per target.
            r_max : int, optional
                Maximum positive propagator power in a seed.
            s_max : int, optional
                Maximum numerator insertion count below zero on any seed line.
            modular : bool, optional
                Use finite-field sampling and exact rational reconstruction instead
                of direct elimination over rational functions.
            specialization : dict[str, ExprLike or float] or None, optional
                Values to substitute for symbols before modular reduction. This
                argument is ignored by direct reduction.
            primes : int, optional
                Number of primes used for modular reduction.
            threads : int or None, optional
                Modular worker limit; None uses the available CPU count.
            max_seeds : int or None, optional
                Cap on the number of generated seeds; None uses the default.
            reconstruction : ReconstructionOptions or None, optional
                Sampling and verification limits for modular reconstruction.
            discover_symmetries : bool, optional
                Discover and use line permutations that preserve the family.
            syzygy_mask : int or None, optional
                Bit mask of protected lines. When supplied, use only IBP identities
                tangent to the corresponding propagator hypersurfaces.
            syzygy_degree : int or None, optional
                Maximum degree of tangent vector fields. Requires syzygy_mask;
                the default in that mode is one.

            Returns
            -------
            dict[tuple[int, ...], dict[tuple[int, ...], Expr]]
                Map target powers to master expansions. Use ``reduce_result`` instead
                to distinguish an exact proof from independent modular probes.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massive_tadpole(2)
            >>> solutions = family.reduce([(2,)], modular=False)
            >>> assert set(solutions[(2,)]) == {(1,)}
            """

        def reduce_result(
            self,
            targets: Iterable[_IntegralPowersInput],
            *,
            bounds: tuple[int, int] = (3, 1),
            modular: bool = True,
            specialization: Mapping[str, ExprLike | float] | None = None,
            primes: int = 3,
            threads: int | None = None,
            max_seeds: int | None = None,
            reconstruction: _HepModule.ReconstructionOptions | None = None,
            discover_symmetries: bool = True,
            syzygy_mask: int | None = None,
            syzygy_degree: int | None = None,
        ) -> _HepModule.IbpReductionResult:
            """Return a reduction with its verification strength for later cache insertion.

            Parameters
            ----------
            targets : iterable of iterable of int
                Integral powers in family line order, one vector per target.
            bounds : tuple[int, int], optional
                Maximum positive seed power and maximum numerator insertions per
                line, in that order.
            modular : bool, optional
                Use finite-field sampling and exact rational reconstruction instead
                of direct elimination over rational functions.
            specialization : dict[str, ExprLike or float] or None, optional
                Values to substitute for symbols before reduction in either backend.
            primes : int, optional
                Number of primes used for modular reduction.
            threads : int or None, optional
                Modular worker limit; None uses the available CPU count.
            max_seeds : int or None, optional
                Cap on the number of generated seeds; None uses the default.
            reconstruction : ReconstructionOptions or None, optional
                Sampling and verification limits for modular reconstruction.
            discover_symmetries : bool, optional
                Discover and use line permutations that preserve the family.
            syzygy_mask : int or None, optional
                Bit mask of protected lines. When supplied, use only IBP identities
                tangent to the corresponding propagator hypersurfaces.
            syzygy_degree : int or None, optional
                Maximum degree of tangent vector fields. Requires syzygy_mask;
                the default in that mode is one.

            Returns
            -------
            IbpReductionResult
                Solutions, masters, and whether their verification was exact or probe-only.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massive_tadpole(2)
            >>> result = family.reduce_result([(2,)], modular=False)
            >>> assert result.masters == [(1,)]
            """

        def symbolic_templates(self, /) -> list[_HepModule.SymbolicIbpTemplate]:
            """Generate symbolic integration-by-parts identities in operator order.

            Returns
            -------
            list[SymbolicIbpTemplate]
                Templates with coefficients polynomial or rational in the symbolic
                line indices and family parameters.

            Examples
            --------
            >>> from symrs import hep
            >>> family = hep.IntegralFamily.massive_tadpole(2)
            >>> (template,) = family.symbolic_templates()
            >>> assert set(template.terms) == {(0,), (1,)}
            """

        def with_discovered_symmetries(self) -> _HepModule.IntegralFamily:
            """Enable discovered as well as declared family symmetries.

            Returns
            -------
            IntegralFamily
                A copy of the family with the additional symmetries enabled.
            """
        def _repr_html_(self, /) -> str: ...

    class IntegrationSettings:
        """Control exact Euclidean hyperlogarithmic integration.

        Parameters
        ----------
        check_divergences : bool, optional
            Reject uncanceled endpoint divergences. If false, use the difference
            of regularized finite parts.
        max_weight : int or None, optional
            Maximum active hyperlogarithm weight. None uses the native default of 10.
        rationalize : bool, optional
            Try a contour-certified quadratic coordinate change when needed.
        """

        def __init__(
            self,
            *,
            check_divergences: bool = True,
            max_weight: int | None = None,
            rationalize: bool = False,
        ) -> None:
            """Create exact integration settings."""

        @property
        def check_divergences(self) -> bool:
            """Return whether uncanceled endpoint divergences are rejected."""

        @property
        def max_weight(self) -> int:
            """Return the effective maximum active hyperlogarithm weight."""

        @property
        def rationalize(self) -> bool:
            """Return whether a contour-certified quadratic change may be tried."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class Kinematics:
        """Describe on-shell Mandelstam kinematics for p1 + p2 → p3 + p4.

        Parameters
        ----------
        masses : iterable of ExprLike or None, optional
            On-shell masses of p1, p2, p3, and p4, in order (not squared).
            None makes every leg massless.

        Examples
        --------
        >>> from symrs import hep
        >>> kin = hep.Kinematics([2, 2, 0, 0])
        >>> assert kin.dot("p1", "p1") == 4
        >>> assert kin.dot("p3", "p3") == 0
        """

        def __init__(self, masses: Iterable[ExprLike] | None = None) -> None:
            """Create a four-leg kinematic configuration with optional on-shell masses."""

        def dot(self, /, left: _MomentumLike, right: _MomentumLike) -> Expr:
            """Express the Minkowski inner product of two external legs in Mandelstam variables and masses.

            Parameters
            ----------
            left : Momentum or str
                First external leg.
            right : Momentum or str
                Second external leg.

            Returns
            -------
            Expr
                Exact on-shell inner product.

            Examples
            --------
            >>> from symrs import hep
            >>> kin = hep.Kinematics()
            >>> assert kin.dot("p1", "p2") == kin.s / 2
            """

        def flux(self, /, p0: _MomentumLike, p1: _MomentumLike) -> Expr:
            """Compute the invariant two-body flux for a pair of external legs.

            Parameters
            ----------
            p0 : Momentum or str
                First external leg.
            p1 : Momentum or str
                Second external leg.

            Returns
            -------
            Expr
                Exact flux, 4 times the square root of (p0·p1)^2 - p0^2 p1^2.

            Examples
            --------
            >>> from symrs import hep
            >>> from fractions import Fraction
            >>> kin = hep.Kinematics()
            >>> flux = kin.flux("p1", "p2")
            >>> assert flux == 2 * (kin.s ** 2) ** Fraction(1, 2)
            """

        def mandelstam_relation(self, /) -> Expr:
            """Return s + t + u minus the sum of the four squared masses.

            Returns
            -------
            Expr
                Exact expression that vanishes on shell.

            Examples
            --------
            >>> from symrs import hep
            >>> kin = hep.Kinematics([2, 0, 0, 0])
            >>> assert kin.mandelstam_relation() == kin.s + kin.t + kin.u - 4
            """

        @property
        def masses(self) -> list[Expr]:
            """On-shell masses of the four external legs in p1, p2, p3, p4 order."""

        @property
        def momenta(self) -> list[_HepModule.Momentum]:
            """Momentum objects for the four external legs in p1, p2, p3, p4 order."""

        def momentum(self, /, name: str) -> _HepModule.Momentum | None:
            """Look up an external momentum by name.

            Parameters
            ----------
            name : str
                External leg label, such as "p1".

            Returns
            -------
            Momentum or None
                The matching leg, or None if the name is not present.

            Examples
            --------
            >>> from symrs import hep
            >>> kin = hep.Kinematics()
            >>> assert kin.momentum("p1") == hep.Momentum("p1")
            >>> assert kin.momentum("k") is None
            """

        def reduce(self, /, expression: Expr) -> Expr:
            """Replace symbolic external-leg dot products with exact Mandelstam expressions.

            Parameters
            ----------
            expression : Expr
                Expression containing symbolic products such as dot(p1, p2).

            Returns
            -------
            Expr
                Expression after kinematic substitutions.

            Examples
            --------
            >>> from symrs import hep
            >>> kin = hep.Kinematics()
            >>> dot = hep.Momentum("p1").dot("p2")
            >>> assert kin.reduce(dot) == kin.s / 2
            """

        @property
        def s(self) -> Expr:
            """Mandelstam symbol s, representing the square of p1 + p2."""

        @property
        def t(self) -> Expr:
            """Mandelstam symbol t, representing the square of p1 - p3."""

        @property
        def u(self) -> Expr:
            """Mandelstam symbol u, representing the square of p1 - p4."""

    class LandauSingularity:
        """Represent an algebraic Landau locus and the parameter support producing it."""

        @property
        def kind(self) -> Literal["leading", "subleading", "second_type"]:
            """Return the type of Landau equation system."""

        @property
        def active_indices(self) -> list[int]:
            """Return the zero-based active indices in Symanzik parameter order."""

        @property
        def locus_kind(self) -> Literal["hypersurface", "joint_zero_set"]:
            """Return whether the locus has one defining equation or a joint zero set."""

        @property
        def locus_polynomials(self) -> list[Expr]:
            """Return the defining polynomials, which must vanish simultaneously."""

    class LaurentSeries:
        """Store a finite Laurent expansion in the regulator with double-precision complex coefficients.

        Parameters
        ----------
        min_power : int
            Lowest stored power of the regulator.
        coefficients : sequence of complex
            Nonempty contiguous coefficients in ascending power order.

        Examples
        --------
        >>> from symrs import hep
        >>> series = hep.LaurentSeries(-1, [2, 3j])
        >>> assert series.min_power == -1 and series.max_power == 0
        >>> assert series.coefficient(0) == 3j
        """

        def __init__(self, min_power: int, coefficients: Sequence[complex]) -> None:
            """Create a Laurent series from a starting power and consecutive coefficients."""

        def coefficient(self, /, power: int) -> complex:
            """Look up a regulator coefficient, returning zero outside the stored range.

            Parameters
            ----------
            power : int
                Regulator exponent.

            Returns
            -------
            complex
                Stored coefficient or 0j.

            Examples
            --------
            >>> from symrs import hep
            >>> series = hep.LaurentSeries(-1, [2, 3j])
            >>> assert series.coefficient(-1) == 2
            >>> assert series.coefficient(1) == 0j
            """

        @property
        def coefficients(self) -> list[complex]:
            """Stored complex coefficients in ascending power order."""

        @property
        def max_power(self) -> int:
            """Highest regulator power stored in the series."""

        @property
        def min_power(self) -> int:
            """Lowest regulator power stored in the series."""
        def _repr_latex_(self, /) -> str: ...

    class LinearReducibilityReport:
        """Strongly typed result of linear-reducibility analysis for a polynomial alphabet or Feynman graph."""

        @property
        def reducible(self) -> bool:
            """Whether a complete linearly reducible integration order was found."""

        @property
        def explored_states(self) -> int:
            """Number of search states explored."""

        @property
        def order(self) -> list[Expr]:
            """Valid integration order (empty when obstructed)."""

        @property
        def stage_alphabets(self) -> list[list[Polynomial]]:
            """Compatibility alphabets at each integration stage (empty when obstructed)."""

        @property
        def best_prefix(self) -> list[Expr]:
            """Longest linearly reducible variable prefix found before obstruction."""

        @property
        def remaining_variables(self) -> list[Expr]:
            """Variables left unintegrated when obstructed."""

        @property
        def obstructing_polynomials(self) -> list[Polynomial]:
            """Nonlinear polynomials obstructing further linear integration."""

        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def __repr__(self, /) -> str: ...
        def _repr_html_(self, /) -> str: ...

    class LogFrobeniusSeed:
        """Specify the leading log-free coefficients and logarithmic branch of a regular-singular mode.

        Parameters
        ----------
        boundary : BoundarySeed
            Pole coordinate and leading log-free coefficients, not point values
            at the pole.
        exponent : LaurentSeries
            Local Frobenius exponent as a regulator expansion beginning at
            power zero.
        winding : int, optional
            Integer offset to the principal logarithm: add 2πi times winding.

        Examples
        --------
        >>> from symrs import hep
        >>> boundary = hep.BoundarySeed(0, [hep.LaurentSeries(0, [1])])
        >>> seed = hep.LogFrobeniusSeed(boundary, hep.LaurentSeries(0, [0.5]),
        ...     winding=-1)
        >>> assert seed.winding == -1
        """

        def __init__(
            self,
            boundary: _HepModule.BoundarySeed,
            exponent: _HepModule.LaurentSeries,
            winding: int = 0,
        ) -> None:
            """Create a Frobenius seed with an explicit winding around its singular point."""

        @property
        def boundary(self) -> _HepModule.BoundarySeed:
            """Pole coordinate and leading log-free coefficients of the mode."""

        @property
        def exponent(self) -> _HepModule.LaurentSeries:
            """Local Frobenius exponent as a Laurent expansion in the regulator."""

        @property
        def winding(self) -> int:
            """Integer winding added to the principal logarithm branch."""

    class LhefEvent:
        """Nominal Les Houches event with particle rows in file order."""

        def __init__(
            self,
            process_id: int,
            weight: float,
            particles: Sequence[_HepModule.LhefParticle],
            scale: float = -1.0,
            alpha_qed: float = -1.0,
            alpha_qcd: float = -1.0,
        ) -> None: ...
        @staticmethod
        def from_phase_space_point(
            point: _HepModule.PhaseSpacePoint,
            incoming: Sequence[_HepModule.LhefParticle],
            outgoing: Sequence[tuple[int, float]],
            process_id: int,
        ) -> _HepModule.LhefEvent:
            """Build an event from generated momenta, keeping the raw phase-space weight.

            Parameters
            ----------
            point : PhaseSpacePoint
                Generated outgoing momenta and weight.
            incoming : sequence of LhefParticle
                Exactly two beam particles in the same frame and units as the point.
            outgoing : sequence of tuple
                One ``(PDG ID, mass)`` pair per generated momentum.
            process_id : int
                Subprocess identifier from the initialization record.
            """

        @property
        def process_id(self) -> int: ...
        @property
        def weight(self) -> float: ...
        @property
        def scale(self) -> float: ...
        @property
        def alpha_qed(self) -> float: ...
        @property
        def alpha_qcd(self) -> float: ...
        @property
        def particles(self) -> list[_HepModule.LhefParticle]: ...

    class LhefInit:
        """Les Houches initialization record for two beams and their subprocesses."""

        def __init__(
            self,
            beam_ids: tuple[int, int],
            beam_energies: tuple[float, float],
            weight_strategy: int,
            processes: Sequence[_HepModule.LhefProcess],
            pdf_groups: tuple[int, int] = (0, 0),
            pdf_ids: tuple[int, int] = (0, 0),
        ) -> None: ...
        @property
        def beam_ids(self) -> tuple[int, int]: ...
        @property
        def beam_energies(self) -> tuple[float, float]:
            """Beam energies in GeV."""

        @property
        def weight_strategy(self) -> int: ...
        @property
        def processes(self) -> list[_HepModule.LhefProcess]: ...
        @property
        def pdf_groups(self) -> tuple[int, int]: ...
        @property
        def pdf_ids(self) -> tuple[int, int]: ...

    class LhefParticle:
        """Les Houches particle row; mother indices are one-based, or zero when absent."""

        def __init__(
            self,
            pdg_id: int,
            status: int,
            mothers: tuple[int, int],
            color: tuple[int, int],
            momentum: _HepModule.FourMomentum,
            mass: float,
            lifetime: float = 0.0,
            spin: float = 9.0,
        ) -> None: ...
        @property
        def pdg_id(self) -> int: ...
        @property
        def status(self) -> int: ...
        @property
        def mothers(self) -> tuple[int, int]: ...
        @property
        def color(self) -> tuple[int, int]: ...
        @property
        def momentum(self) -> _HepModule.FourMomentum: ...
        @property
        def mass(self) -> float: ...
        @property
        def lifetime(self) -> float: ...
        @property
        def spin(self) -> float: ...

    class LhefProcess:
        """Les Houches subprocess with cross section and uncertainty in picobarns."""

        def __init__(
            self, process_id: int, cross_section: float, cross_section_error: float, max_weight: float
        ) -> None: ...
        @property
        def process_id(self) -> int: ...
        @property
        def cross_section(self) -> float: ...
        @property
        def cross_section_error(self) -> float: ...
        @property
        def max_weight(self) -> float: ...

    class LoopByLoopRepresentation:
        """Represent ordered one-loop Baikov projections in a supplementary coordinate basis.

        Notes
        -----
        The stage factors apply where their Gram determinants are nonzero.
        """

        @property
        def coordinates(self) -> list[Expr]:
            """Return propagator coordinates followed by supplementary scalar products."""

        @property
        def propagator_lines(self) -> list[int]:
            """Return zero-based family line indices for the propagator coordinates."""

        @property
        def stages(self) -> list[_LoopByLoopStage]:
            """Return the Gram projection stages in innermost-first order."""

        @property
        def isps(self) -> list[_LoopByLoopIsp]:
            """Return the supplementary irreducible scalar-product coordinates."""

        @property
        def inverse_jacobian(self) -> Expr:
            """Return the signed inverse Jacobian from stage scalar products to the coordinates."""

    class MaximalCut:
        """Represent a coordinate restriction of the Baikov polynomial.

        Notes
        -----
        This is a coordinate restriction, not a higher-power residue.
        """

        @property
        def sector(self) -> int:
            """Return the original sector bit mask."""

        @property
        def polynomial(self) -> Expr:
            """Return the restricted Gram polynomial, including for scaleless sectors."""

        @property
        def active_coordinates(self) -> list[Expr]:
            """Return the coordinates set to zero, in family line order."""

        @property
        def remaining_coordinates(self) -> list[Expr]:
            """Return all uncut coordinates, even those absent from the restricted polynomial."""

        @property
        def is_scaleless(self) -> bool:
            """Return whether the family marks this sector as scaleless."""

        @property
        def is_identically_zero(self) -> bool:
            """Return whether the restricted Gram polynomial vanishes identically."""

        @property
        def is_zero(self) -> bool:
            """Return whether the sector is scaleless or the restricted polynomial is zero."""

    class Model:
        """Represent the particles and interaction rules of a validated particle-physics model.

        Examples
        --------
        >>> from symrs import hep
        >>> source = hep.Model.qed().to_json()
        >>> assert hep.Model.from_json(source).name == "QED"
        """

        @staticmethod
        def from_json(source: str) -> _HepModule.Model:
            """Decode and validate a model from its exact JSON representation.

            Parameters
            ----------
            source : str
                Model JSON, as produced by Model.to_json.

            Returns
            -------
            Model
                Validated particle and interaction definitions.

            Examples
            --------
            >>> from symrs import hep
            >>> source = hep.Model.qed().to_json()
            >>> assert hep.Model.from_json(source).to_json() == source
            """

        @staticmethod
        def from_ufo_dir(path: str | PathLike[str]) -> _HepModule.UfoModel:
            """Read a tree-level UFO directory without executing its Python sources.

            Parameters
            ----------
            path : str or os.PathLike
                UFO directory; its resolved basename supplies the model name.

            Returns
            -------
            UfoModel
                Imported model and UFO metadata.
            """

        @staticmethod
        def from_ufo_sources(name: str, files: dict[str, str]) -> _HepModule.UfoModel:
            """Parse tree-level UFO sources without executing them.

            Parameters
            ----------
            name : str
                Name of the resulting model.
            files : dict[str, str]
                UFO file basenames mapped to their contents. particles.py is required;
                parameters.py, couplings.py, lorentz.py, and vertices.py are supported.

            Returns
            -------
            UfoModel
                Imported model and UFO metadata.
            """

        @property
        def name(self) -> str:
            """Descriptive name of the model."""

        @staticmethod
        def phi3() -> _HepModule.Model:
            """Create a model with one real scalar and a cubic self-interaction.

            Returns
            -------
            Model
                Built-in model with its particles and interaction rules.

            Examples
            --------
            >>> from symrs import hep
            >>> model = hep.Model.phi3()
            >>> assert model.name.startswith("phi")
            """

        @staticmethod
        def phi_3_4() -> _HepModule.Model:
            """Create a model with one real scalar and independent cubic and quartic interactions.

            Returns
            -------
            Model
                Built-in model with its particles and interaction rules.

            Examples
            --------
            >>> from symrs import hep
            >>> model = hep.Model.phi_3_4()
            >>> assert model.name.startswith("phi")
            """

        @staticmethod
        def qcd() -> _HepModule.Model:
            """Create covariant-gauge QCD with one generic quark flavor and an adjoint ghost.

            Returns
            -------
            Model
                Built-in model with its particles and interaction rules.

            Examples
            --------
            >>> from symrs import hep
            >>> model = hep.Model.qcd()
            >>> assert model.name == "QCD"
            """

        @staticmethod
        def qed() -> _HepModule.Model:
            """Create QED with a photon, an electron, and a muon with symbolic fermion masses.

            Returns
            -------
            Model
                Built-in model with its particles and interaction rules.

            Examples
            --------
            >>> from symrs import hep
            >>> model = hep.Model.qed()
            >>> assert model.name == "QED"
            """

        @staticmethod
        def standard_model() -> _HepModule.Model:
            """Create the built-in physical-field Standard Model core.

            Returns
            -------
            Model
                Built-in model with its particles and interaction rules.

            Examples
            --------
            >>> from symrs import hep
            >>> model = hep.Model.standard_model()
            >>> assert model.name == "Standard Model"
            """

        def to_json(self, /) -> str:
            """Serialize the model to deterministic JSON without losing exact coefficients.

            Returns
            -------
            str
                Serialized model accepted by Model.from_json.

            Examples
            --------
            >>> from symrs import hep
            >>> model = hep.Model.qcd()
            >>> assert hep.Model.from_json(model.to_json()).name == model.name
            """

    class Momentum:
        """Represent a named symbolic four-momentum.

        Parameters
        ----------
        name : str
            Momentum label, such as "p1".

        Examples
        --------
        >>> from symrs import S, hep
        >>> momentum = hep.Momentum("p1")
        >>> assert momentum.to_expr() == S("p1")
        """

        def __init__(self, name: str) -> None:
            """Create a four-momentum with the given symbol name."""

        def __eq__(self, value: object, /) -> bool:
            """Return whether this momentum matches another momentum or symbol name."""

        def __ne__(self, value: object, /) -> bool:
            """Return whether this momentum differs from another momentum or symbol name."""

        def dot(self, /, other: _MomentumLike) -> Expr:
            """Form the symbolic Minkowski inner product with another four-momentum.

            Parameters
            ----------
            other : Momentum or str
                Second momentum or its label.

            Returns
            -------
            Expr
                Exact symbolic dot product, independent of argument order.

            Examples
            --------
            >>> from symrs import hep
            >>> p = hep.Momentum("p")
            >>> q = hep.Momentum("q")
            >>> assert p.dot("q") == q.dot(p)
            """

        @property
        def name(self) -> str:
            """Symbol name of the momentum."""

        def to_expr(self, /) -> Expr:
            """Return the symbol representing this four-momentum.

            Returns
            -------
            Expr
                Symbol expression for the momentum label.

            Examples
            --------
            >>> from symrs import S, hep
            >>> assert hep.Momentum("p").to_expr() == S("p")
            """

    class MpBoundarySeed:
        """Store multiprecision boundary values or leading Frobenius coefficients at a complex coordinate.

        Parameters
        ----------
        coordinate : str or tuple[str, str]
            Decimal string or (real, imaginary) pair of decimal strings.
        values : sequence of MpLaurentSeries
            Series in basis order, at the same precision as the coordinate.
        precision_bits : int
            Number of fractional binary bits.

        Examples
        --------
        >>> from symrs import hep
        >>> series = hep.MpLaurentSeries(0, ["1.25"], 128)
        >>> seed = hep.MpBoundarySeed("2", [series], 128)
        >>> assert seed.coordinate == ("2", "0")
        >>> assert seed.values[0].coefficient(0) == ("1.25", "0")
        """

        def __init__(
            self,
            coordinate: _DecimalInput,
            values: Sequence[_HepModule.MpLaurentSeries],
            precision_bits: int,
        ) -> None:
            """Create a boundary seed whose coordinate and series share one precision."""

        @property
        def abs_error(self) -> str | None:
            """Optional absolute error estimate as a decimal string, or None."""

        @property
        def coordinate(self) -> tuple[str, str]:
            """Boundary coordinate as a pair of real and imaginary decimal strings."""

        @property
        def precision_bits(self) -> int:
            """Number of fractional binary bits shared by coordinates and coefficients."""

        @property
        def values(self) -> list[_HepModule.MpLaurentSeries]:
            """Boundary Laurent series in basis order."""

        def with_abs_error(self, /, abs_error: str) -> _HepModule.MpBoundarySeed:
            """Copy the seed with a specified absolute error estimate.

            Parameters
            ----------
            abs_error : str
                Nonnegative decimal error estimate rounded to the seed precision.

            Returns
            -------
            MpBoundarySeed
                Separate seed with the new estimate.

            Examples
            --------
            >>> from symrs import hep
            >>> series = hep.MpLaurentSeries(0, ["1.25"], 128)
            >>> seed = hep.MpBoundarySeed("2", [series], 128)
            >>> assert seed.with_abs_error("0.125").abs_error == "0.125"
            >>> assert seed.abs_error is None
            """

    class MpFeynmanFlow:
        """Continue an IBP family in a supplied master basis at fixed multiprecision."""

        @staticmethod
        def from_graph(
            graph: _HepModule.FeynmanGraph,
            gram: Iterable[Iterable[ExprLike]],
            parameter: SymbolLike,
            epsilon: SymbolLike,
            basis: Iterable[_IntegralPowersInput],
            precision_bits: int = 128,
            r_max: int = 3,
            s_max: int = 1,
            *,
            completion: Iterable[_HepModule.Propagator] | None = None,
            dimension: str = "d",
            options: _HepModule.EvaluationOptions | None = None,
        ) -> _HepModule.MpFeynmanFlow | None:
            """Route a graph and compile the flow in a supplied master basis.

            Parameters
            ----------
            graph : FeynmanGraph
                Graph supplying the routed denominators.
            gram : iterable of iterable of ExprLike
                Exact external-momentum Gram matrix in the graph routing order.
            parameter : SymbolLike
                Flow parameter symbol or name.
            epsilon : SymbolLike
                Dimensional regulator symbol or name.
            basis : iterable of iterable of int
                Master powers in family line order, one vector per master.
            precision_bits : int, optional
                Fractional binary precision, at least 32 bits.
            r_max : int, optional
                Maximum positive propagator power in a seed.
            s_max : int, optional
                Maximum numerator insertion count below zero on any seed line.
            completion : iterable of Propagator or None, optional
                Additional lines completing the scalar-product basis, after the routed graph lines.
            dimension : str, optional
                Name of the dimension symbol in the routed family.
            options : EvaluationOptions or None, optional
                Local series, transport, and threading options. None uses the defaults.

            Returns
            -------
            MpFeynmanFlow or None
                Compiled flow in routed edge order followed by completion lines,
                or None if the graph is scaleless.
            """

        @staticmethod
        def from_family(
            family: _HepModule.IntegralFamily,
            parameter: SymbolLike,
            epsilon: SymbolLike,
            basis: Iterable[_IntegralPowersInput],
            precision_bits: int = 128,
            r_max: int = 3,
            s_max: int = 1,
            *,
            options: _HepModule.EvaluationOptions | None = None,
        ) -> _HepModule.MpFeynmanFlow:
            """Derive and compile a one-parameter connection for an integral family.

            Parameters
            ----------
            family : IntegralFamily
                Family supplying the integral derivatives and reduction.
            parameter : SymbolLike
                Flow parameter symbol or name.
            epsilon : SymbolLike
                Dimensional regulator symbol or name.
            basis : iterable of iterable of int
                Master powers in family line order, one vector per master.
            precision_bits : int, optional
                Fractional binary precision, at least 32 bits.
            r_max : int, optional
                Maximum positive propagator power in a seed.
            s_max : int, optional
                Maximum numerator insertion count below zero on any seed line.
            options : EvaluationOptions or None, optional
                Local series, transport, and threading options. None uses the defaults.

            Returns
            -------
            MpFeynmanFlow
                Compiled flow in the supplied master order.
            """

        @staticmethod
        def from_shifted_family(
            family: _HepModule.IntegralFamily,
            z: SymbolLike,
            epsilon: SymbolLike,
            basis: Iterable[_IntegralPowersInput],
            precision_bits: int = 128,
            r_max: int = 3,
            s_max: int = 1,
            *,
            options: _HepModule.EvaluationOptions | None = None,
        ) -> _HepModule.MpFeynmanFlow:
            """Compile auxiliary-mass flow for a family that already contains the mass shift.

            Parameters
            ----------
            family : IntegralFamily
                Family whose physical squared masses already include the shift.
            z : SymbolLike
                Auxiliary squared-mass shift symbol or name.
            epsilon : SymbolLike
                Dimensional regulator symbol or name.
            basis : iterable of iterable of int
                Master powers in family line order, one vector per master.
            precision_bits : int, optional
                Fractional binary precision, at least 32 bits.
            r_max : int, optional
                Maximum positive propagator power in a seed.
            s_max : int, optional
                Maximum numerator insertion count below zero on any seed line.
            options : EvaluationOptions or None, optional
                Local series, transport, and threading options. None uses the defaults.

            Returns
            -------
            MpFeynmanFlow
                Compiled auxiliary-mass flow in the supplied master order.
            """

        @property
        def basis(self) -> list[list[int]]:
            """Return the integral power vectors in boundary-seed and result order."""

        def evaluate(
            self,
            /,
            seed: _HepModule.MpBoundarySeed,
            destination: _DecimalInput,
        ) -> tuple[list[_HepModule.MpLaurentSeries], list[str]]:
            """Continue a regular multiprecision boundary to one destination.

            Parameters
            ----------
            seed : MpBoundarySeed
                Regular starting coordinate and series in master order at the flow precision.
            destination : str or tuple[str, str]
                Decimal string or (real, imaginary) pair of decimal strings.

            Returns
            -------
            tuple[list[MpLaurentSeries], list[str]]
                Transported series and absolute error estimates in master order,
                with each estimate written as a decimal string.
            """

        def evaluate_many(
            self,
            /,
            seed: _HepModule.MpBoundarySeed,
            destinations: Sequence[_DecimalInput],
        ) -> list[tuple[list[_HepModule.MpLaurentSeries], list[str]]]:
            """Continue the same boundary independently to multiple destinations.

            Parameters
            ----------
            seed : MpBoundarySeed
                Regular starting coordinate and series in master order at the flow precision.
            destinations : sequence of str or tuple[str, str]
                Decimal strings or (real, imaginary) pairs of decimal strings.

            Returns
            -------
            list of tuple
                One series-and-error pair per destination, in input order. Within each
                pair, series and decimal-string errors follow master order.
            """

    class MpIntegralEvaluator:
        """Compile and transport a one-parameter integral connection in multiprecision arithmetic.

        Parameters
        ----------
        system : DifferentialEquationSystem
            Exact one-parameter connection to compile.
        precision_bits : int
            Fractional binary precision, at least 32 bits.
        options : EvaluationOptions or None, optional
            Local series, transport, and threading options.

        Examples
        --------
        >>> from symrs import S, hep
        >>> x, eps = S("x", "eps")
        >>> system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[0]])
        >>> options = hep.EvaluationOptions(epsilon_order=0)
        >>> evaluator = hep.MpIntegralEvaluator(system, 128, options)
        >>> series = hep.MpLaurentSeries(0, ["1.25"], 128)
        >>> seed = hep.MpBoundarySeed("2", [series], 128)
        >>> values, errors = evaluator.evaluate(seed, "3")
        >>> assert values[0].coefficient(0) == ("1.25", "0")
        """

        def __init__(
            self,
            system: _HepModule.DifferentialEquationSystem,
            precision_bits: int,
            options: _HepModule.EvaluationOptions | None = None,
        ) -> None:
            """Compile a one-parameter connection at the requested fractional precision."""

        def evaluate(
            self, /, boundary: _HepModule.MpBoundarySeed, destination: _DecimalInput
        ) -> tuple[list[_HepModule.MpLaurentSeries], list[str]]:
            """Transport a regular multiprecision boundary value to a new coordinate.

            Parameters
            ----------
            boundary : MpBoundarySeed
                Starting coordinate and series at the evaluator precision.
            destination : str or tuple[str, str]
                Decimal string or (real, imaginary) pair of decimal strings.

            Returns
            -------
            tuple[list[MpLaurentSeries], list[str]]
                Transported series and absolute error estimates in basis order,
                with each error written as a decimal string.

            Examples
            --------
            >>> from symrs import S, hep
            >>> x, eps = S("x", "eps")
            >>> system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[0]])
            >>> options = hep.EvaluationOptions(epsilon_order=0)
            >>> evaluator = hep.MpIntegralEvaluator(system, 128, options)
            >>> series = hep.MpLaurentSeries(0, ["1.25"], 128)
            >>> seed = hep.MpBoundarySeed("2", [series], 128)
            >>> values, errors = evaluator.evaluate(seed, "3")
            >>> assert values[0].coefficient(0) == ("1.25", "0")
            """

        def fundamental_matrix(
            self, /, start: _DecimalInput, destination: _DecimalInput
        ) -> list[list[list[ComplexBall]]]:
            """Certified U(destination, start) with U(start, start) = I at an ordinary point.

            Returns `[epsilon power][row][column]` for orders 0 through `epsilon_order`.
            Coordinates are decimal strings or (real, imaginary) pairs rounded to
            the evaluator precision. The enclosure is for these dyadic endpoints
            and the actual polygonal path, using the configured thresholds.
            """

        def evaluate_matrix(
            self,
            /,
            initial_matrix: Sequence[Sequence[Sequence[ComplexBall]]],
            start: _DecimalInput,
            destination: _DecimalInput,
        ) -> list[list[list[ComplexBall]]]:
            """Continue all columns of an enclosed matrix jet from an ordinary point.

            Both input and result are square matrices indexed by
            `[epsilon power][row][column]`. Supply all orders from zero through `epsilon_order`.
            Passing a previous result preserves its uncertainties across segments.
            """

        def evaluate_frobenius_matrix(
            self,
            /,
            singular_point: _FrobeniusCoordinate,
            destination: _FrobeniusCoordinate,
            *,
            winding: int = 0,
        ) -> list[list[list[ComplexBall]]]:
            """Enclose H(z) exp(R log z), H(0) = I, z = x - singular_point.

            Coordinates are exact rationals or pairs (real, imaginary). Use an int,
            Fraction, rational Expr, decimal string or "p/q"; a rounded decimal is
            not an exact pole. R is the residue at the fixed simple pole. Jordan
            blocks and positive-integer resonances are allowed. At resonance H
            includes logarithms with zero free generalized-kernel constant. The first ray has
            argument in (-pi, pi] plus 2*pi*winding. Returns `[epsilon power][row][column]`,
            including the analytic germ tail, branch factor and all steps.
            """

        def connection_matrix(
            self,
            /,
            start: _FrobeniusCoordinate,
            end: _FrobeniusCoordinate,
            match_point: _FrobeniusCoordinate,
        ) -> list[list[list[ComplexBall]]]:
            """Enclose Phi_end(match_point)^(-1) Phi_start(match_point).

            Match normalized principal-branch frames from two fixed simple poles
            at the same exact ordinary point. Inputs follow evaluate_frobenius_matrix.
            Coefficients are `[epsilon power][row][column]`.
            Raises ValueError if invertibility cannot be certified.
            """

        def evaluate_frobenius(
            self,
            /,
            boundary: _HepModule.MpBoundarySeed,
            exponent: _HepModule.MpLaurentSeries,
            destination: _DecimalInput,
        ) -> tuple[list[_HepModule.MpLaurentSeries], list[str]]:
            """Continue a multiprecision Frobenius mode from a regular-singular point on the principal branch.

            Parameters
            ----------
            boundary : MpBoundarySeed
                Pole coordinate and leading coefficients, not point values at the
                pole, at the evaluator precision.
            exponent : MpLaurentSeries
                Frobenius exponent beginning at regulator power zero and matching
                the evaluator precision.
            destination : str or tuple[str, str]
                Decimal string or (real, imaginary) pair of decimal strings.

            Returns
            -------
            tuple[list[MpLaurentSeries], list[str]]
                Transported series and absolute error estimates in basis order,
                with each error written as a decimal string.

            Examples
            --------
            >>> from symrs import S, hep
            >>> x, eps = S("x", "eps")
            >>> system = hep.DifferentialEquationSystem.from_matrix(x, eps, [[1 / x]])
            >>> options = hep.EvaluationOptions(epsilon_order=0)
            >>> evaluator = hep.MpIntegralEvaluator(system, 128, options)
            >>> series = hep.MpLaurentSeries(0, ["1.25"], 128)
            >>> seed = hep.MpBoundarySeed("0", [series], 128)
            >>> exponent = hep.MpLaurentSeries(0, ["1"], 128)
            >>> values, errors = evaluator.evaluate_frobenius(seed, exponent, "2")
            >>> assert abs(float(values[0].coefficient(0)[0]) - 2.5) < 1e-14
            """

        @property
        def precision_bits(self) -> int:
            """Number of fractional binary bits used for inputs and returned series."""

    class MpLaurentSeries:
        """Store a finite Laurent expansion with fixed binary fractional precision.

        Parameters
        ----------
        min_power : int
            Lowest stored regulator power.
        coefficients : sequence of str or tuple[str, str]
            Nonempty decimal coefficients in ascending power order, each given
            as a real string or a (real, imaginary) string pair.
        precision_bits : int
            Fractional binary bits to which each input component is rounded.

        Examples
        --------
        >>> from symrs import hep
        >>> series = hep.MpLaurentSeries(-1, ["2", ("1", "0.25")], 128)
        >>> assert series.coefficient(0) == ("1", "0.25")
        """

        def __init__(
            self, min_power: int, coefficients: Sequence[_DecimalInput], precision_bits: int
        ) -> None:
            """Create a Laurent series by rounding exact decimal inputs to the specified binary precision."""

        def coefficient(self, /, power: int) -> tuple[str, str]:
            """Look up a Laurent coefficient as a pair of exact decimal strings.

            Parameters
            ----------
            power : int
                Regulator exponent.

            Returns
            -------
            tuple[str, str]
                Real and imaginary parts, or ("0", "0") outside the stored range.

            Examples
            --------
            >>> from symrs import hep
            >>> series = hep.MpLaurentSeries(0, ["1.25"], 128)
            >>> assert series.coefficient(0) == ("1.25", "0")
            >>> assert series.coefficient(1) == ("0", "0")
            """

        @property
        def coefficients(self) -> list[tuple[str, str]]:
            """Stored real and imaginary decimal string pairs in ascending power order."""

        @property
        def max_power(self) -> int:
            """Highest regulator power stored in the series."""

        @property
        def min_power(self) -> int:
            """Lowest regulator power stored in the series."""

        @property
        def precision_bits(self) -> int:
            """Number of fractional binary bits used by the coefficients."""

    class MultiParameterDifferentialEquation:
        """Represent a linear differential system with one exact connection matrix per kinematic parameter.

        Examples
        --------
        >>> from symrs import S, hep
        >>> x, y, eps = S("x", "y", "eps")
        >>> system = hep.MultiParameterDifferentialEquation.from_matrices(
        ...     [x, y], eps, [[[eps / x]], [[2 * eps / y]]])
        >>> assert system.parameters == ["x", "y"]
        >>> assert system.dimension == 1
        >>> assert system.verify_integrability() is None
        """

        @property
        def cache_stats(self) -> _CacheStats | None:
            """IBP reduction cache statistics, or None when no cache was used."""

        @property
        def dimension(self) -> int:
            """Number of components in the solution vector."""

        @property
        def epsilon(self) -> str:
            """Dimensional regularization parameter name."""

        @property
        def basis(self) -> list[list[int]] | None:
            """Master integral index powers in basis order, if constructed from a family."""

        @property
        def matrices(self) -> list[list[list[Expr]]]:
            """Connection matrices in parameter order."""

        @property
        def imaginary_matrices(self) -> list[list[list[Expr]]] | None:
            """Imaginary parts of complex connection matrices, if present."""

        @property
        def spectator_symbols(self) -> list[str]:
            """Return inert coefficient symbol names in alphabetical order."""

        def substitute(
            self, /, replacements: dict[SymbolLike, ExprLike | float]
        ) -> _HepModule.MultiParameterDifferentialEquation:
            """Substitute inert symbols simultaneously without specializing active coordinates."""

        def project(self, /, parameter: SymbolLike) -> _HepModule.DifferentialEquationSystem:
            """Select a single direction, keeping other coordinates as inert spectators."""

        def matrix(self, /, parameter: SymbolLike) -> list[list[Expr]]:
            """Return the connection matrix for a single kinematic parameter."""

        def imaginary_matrix(self, /, parameter: SymbolLike) -> list[list[Expr]] | None:
            """Return the imaginary matrix part for a single parameter, if complex."""

        def evaluate_path(
            self,
            /,
            boundary: Iterable[_HepModule.LaurentSeries],
            path: _HepModule.ParameterPath,
            options: _HepModule.EvaluationOptions | None = None,
        ) -> tuple[list[_HepModule.LaurentSeries], list[float]]:
            """Transport a boundary vector along a piecewise-linear path through parameter space.

            Parameters
            ----------
            boundary : iterable of LaurentSeries
                Starting values at the first path point, in basis order.
            path : ParameterPath
                Path with coordinates in the system parameter order; its segment
                prescriptions override any threshold option.
            options : EvaluationOptions or None, optional
                Continuation settings; None uses defaults.

            Returns
            -------
            tuple[list[LaurentSeries], list[float]]
                Transported series and absolute error estimates, both in basis order.

            Examples
            --------
            >>> from symrs import S, hep
            >>> x, y, eps = S("x", "y", "eps")
            >>> system = hep.MultiParameterDifferentialEquation.from_matrices(
            ...     [x, y], eps, [[[eps / x]], [[2 * eps / y]]])
            >>> from math import log
            >>> path = hep.ParameterPath([[1, 1], [2, 1], [2, 3]])
            >>> boundary = [hep.LaurentSeries(0, [1, 0])]
            >>> options = hep.EvaluationOptions(epsilon_order=1)
            >>> values, errors = system.evaluate_path(boundary, path, options)
            >>> assert abs(values[0].coefficient(1) - (log(2) + 2 * log(3))) < 1e-12
            """

        @staticmethod
        def from_family(
            family: _HepModule.IntegralFamily,
            basis: Iterable[_IntegralPowersInput],
            parameters: Iterable[SymbolLike],
            epsilon: SymbolLike,
            r_max: int = 3,
            s_max: int = 1,
            *,
            cache: _HepModule.IbpReductionCache | None = None,
        ) -> _HepModule.MultiParameterDifferentialEquation:
            """Derive exact connection matrices by integration-by-parts reduction in a master basis.

            Parameters
            ----------
            family : IntegralFamily
                Integral family that defines the derivatives and line powers.
            basis : iterable of iterable of int
                Ordered master integrals as signed line-power vectors.
            parameters : iterable of SymbolLike
                Kinematic symbols, in the order used for matrices and coordinates.
            epsilon : SymbolLike
                Dimensional regulator symbol.
            r_max : int, optional
                Maximum positive propagator power in a seed.
            s_max : int, optional
                Maximum numerator insertion count below zero on any seed line.
            cache : IbpReductionCache or None, optional
                Optional cache for reusing integration-by-parts reductions.

            Returns
            -------
            MultiParameterDifferentialEquation
                One matrix per kinematic parameter, in the given basis.

            Examples
            --------
            >>> from symrs import S, hep
            >>> rho, m2, eps = S("rho", "m2", "eps")
            >>> family = hep.IntegralFamily.equal_mass_bubble(m2, -rho)
            >>> system = hep.MultiParameterDifferentialEquation.from_family(
            ...     family, [[1, 0], [1, 1]], [rho, m2], eps, r_max=2)
            >>> assert system.dimension == 2
            >>> assert system.verify_integrability() is None
            """

        @staticmethod
        def from_matrices(
            parameters: Iterable[SymbolLike],
            epsilon: SymbolLike,
            matrices: Iterable[_FlowMatrix],
        ) -> _HepModule.MultiParameterDifferentialEquation:
            """Construct a system from rational connection matrices in parameter order.

            Parameters
            ----------
            parameters : iterable of SymbolLike
                Kinematic symbols, in the order used for matrices and coordinates.
            epsilon : SymbolLike
                Dimensional regulator symbol.
            matrices : iterable of Matrix or nested rows
                One equally sized square matrix per parameter.

            Returns
            -------
            MultiParameterDifferentialEquation
                Exact connection system.

            Examples
            --------
            >>> from symrs import S, hep
            >>> x, y, eps = S("x", "y", "eps")
            >>> system = hep.MultiParameterDifferentialEquation.from_matrices(
            ...     [x, y], eps, [[[eps / x]], [[2 * eps / y]]])
            >>> assert system.parameters == ["x", "y"]
            """

        @property
        def parameters(self) -> list[str]:
            """Kinematic parameter names in connection matrix order."""

        def pullback_segment(
            self, /, start: Sequence[complex], end: Sequence[complex]
        ) -> _HepModule.DifferentialEquationSystem:
            """Pull the connection back to the local coordinate on a straight segment.

            Parameters
            ----------
            start : sequence of complex
                Starting coordinates in system parameter order.
            end : sequence of complex
                Ending coordinates in system parameter order.

            Returns
            -------
            DifferentialEquationSystem
                Exact equation in one segment parameter running from zero to one.

            Examples
            --------
            >>> from symrs import S, hep
            >>> x, y, eps = S("x", "y", "eps")
            >>> system = hep.MultiParameterDifferentialEquation.from_matrices(
            ...     [x, y], eps, [[[eps / x]], [[2 * eps / y]]])
            >>> segment = system.pullback_segment([1, 1], [2, 3])
            >>> assert segment.dimension == 1
            >>> assert segment.imaginary_matrix is None
            """

        def verify_integrability(self, /) -> None:
            """Check exact flatness of the connection and raise if mixed derivatives do not commute.

            Raises
            ------
            ValueError
                The connection fails the flatness identities.

            Examples
            --------
            >>> from symrs import S, hep
            >>> x, y, eps = S("x", "y", "eps")
            >>> system = hep.MultiParameterDifferentialEquation.from_matrices(
            ...     [x, y], eps, [[[eps / x]], [[2 * eps / y]]])
            >>> assert system.verify_integrability() is None
            """

    class MultiPointKinematics:
        """Represent symbolic on-shell kinematics for at least three external legs.

        Leg signs convert raw momenta to the all-outgoing convention. Pair
        invariants use the signed momenta, while scalar products and Gram
        matrices use the raw momenta.
        """

        def __init__(
            self,
            mass_squares: Iterable[ExprLike],
            signs: Sequence[int] | None = None,
            momenta: Iterable[_MomentumLike] | None = None,
        ) -> None:
            """Construct kinematics from squared masses, orientations, and names.

            Parameters
            ----------
            mass_squares : iterable of ExprLike
                Exact squared masses, one per leg in zero-based order.
            signs : sequence of int or None, optional
                ``+1`` for outgoing momenta and ``-1`` for incoming momenta.
                ``None`` selects all-outgoing signs.
            momenta : iterable of Momentum or str or None, optional
                Distinct external momenta or names in leg order. ``None`` uses
                ``p1``, ``p2``, and so on.
            """

        @property
        def momenta(self) -> list[_HepModule.Momentum]:
            """Raw external momenta in leg order."""

        @property
        def mass_squares(self) -> list[Expr]:
            """Exact squared masses in leg order."""

        @property
        def signs(self) -> list[int]:
            """Signs taking raw momenta to the all-outgoing convention."""

        def basis(self, /) -> list[tuple[tuple[int, int], Expr]]:
            """Return the independent pair-invariant basis.

            Returns
            -------
            list of tuple
                Each entry contains an index pair ``(i, j)`` and its invariant symbol.
            """

        def invariant(self, /, i: int, j: int) -> Expr:
            """Compute the invariant from the signed sum of two momenta.

            Parameters
            ----------
            i, j : int
                Zero-based external leg labels.

            Returns
            -------
            Expr
                Exact signed two-leg invariant in the kinematic basis.
            """

        def dot(self, /, p: _MomentumLike, q: _MomentumLike) -> Expr:
            """Compute a raw-momentum inner product without applying leg signs.

            Parameters
            ----------
            p, q : Momentum or str
                The two external momenta or their names.

            Returns
            -------
            Expr
                Exact scalar product in the kinematic basis.
            """

        def dot_indexed(self, /, i: int, j: int) -> Expr:
            """Compute a raw-momentum inner product by leg label.

            Parameters
            ----------
            i, j : int
                Zero-based external leg labels.

            Returns
            -------
            Expr
                Exact scalar product without leg signs.
            """

        def reduce(self, /, expr: ExprLike) -> Expr:
            """Replace named binary scalar products by their basis expressions.

            Parameters
            ----------
            expr : ExprLike
                Expression potentially containing calls of the form ``dot(p, q)``
                with named external momenta.

            Returns
            -------
            Expr
                Expression after kinematic substitutions.
            """

        def gram_matrix(self, /, subset: Sequence[int]) -> list[list[Expr]]:
            """Construct a Gram matrix of raw scalar products.

            Parameters
            ----------
            subset : sequence of int
                Zero-based legs in the requested row and column order.

            Returns
            -------
            list of list of Expr
                Gram entries in row-major order. Repeated legs repeat rows and columns.
            """

        def gram_determinant(self, /, subset: Sequence[int]) -> Expr:
            """Compute the exact determinant of a raw-momentum Gram matrix.

            Parameters
            ----------
            subset : sequence of int
                Zero-based legs in the requested row and column order.

            Returns
            -------
            Expr
                Gram determinant; the empty determinant is one.
            """

        def check_gram_4d(
            self, /, specialization: Mapping[_SymbolT, ExprLike]
        ) -> Literal["satisfied", "violated", "unresolved"]:
            """Check the Gram rank bound of four after simultaneous substitutions.

            Parameters
            ----------
            specialization : mapping of SymbolLike to ExprLike
                Exact substitutions with symbol expressions or symbol names as keys.

            Returns
            -------
            {"satisfied", "violated", "unresolved"}
                Whether the bound holds, fails, or cannot be resolved symbolically.

            Notes
            -----
            This rank test does not establish that a real Minkowski configuration exists.
            """

    class ParameterPath:
        """Represent a piecewise-linear path with equally spaced segment boundaries on [0, 1].

        Parameters
        ----------
        points : sequence of sequence of complex
            At least two same-length, nonempty coordinate vectors.
        prescriptions : sequence of str or None, optional
            One threshold prescription per segment: "straight" or "upper".
            None uses "straight" throughout; "upper" directs transport above
            crossed real poles.

        Examples
        --------
        >>> from symrs import hep
        >>> path = hep.ParameterPath([[1, 1], [2, 1], [2, 3]])
        >>> assert path.boundaries == [0.0, 0.5, 1.0]
        >>> assert path.evaluate(0.75) == [2, 2]
        """

        def __init__(
            self, points: Sequence[Sequence[complex]], prescriptions: Sequence[str] | None = None
        ) -> None:
            """Connect consecutive coordinate vectors with straight segments and threshold prescriptions."""

        @property
        def boundaries(self) -> list[float]:
            """Global path coordinates of the segment endpoints, including zero and one."""

        def evaluate(self, /, t: float) -> list[complex]:
            """Interpolate all kinematic coordinates at a global path coordinate.

            Parameters
            ----------
            t : float
                Global path coordinate between zero and one, inclusive.

            Returns
            -------
            list[complex]
                Coordinates in the same order as the input vectors.

            Examples
            --------
            >>> from symrs import hep
            >>> path = hep.ParameterPath([[1, 1], [2, 1], [2, 3]])
            >>> assert path.evaluate(0.75) == [2, 2]
            """

    class ParkeTaylorAmplitude:
        """Represent a Parke-Taylor tree amplitude as ``i * numerator / product(denominator)``.

        Construct an amplitude with ``parke_taylor``.
        """

        @property
        def numerator(self) -> _HepModule.BracketPolynomial:
            """Signed numerator polynomial."""

        @property
        def denominator(self) -> list[_HepModule.AngleBracket]:
            """Angle factors in increasing orientation, sorted by leg labels."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class PhaseSpacePoint:
        """Represent a weighted event with labeled outgoing momenta."""

        def __init__(
            self, momenta: Sequence[_HepModule.FourMomentum], weight: _HepRealInput
        ) -> None:
            """Construct an event for a custom phase-space map.

            Parameters
            ----------
            momenta : sequence of FourMomentum
                At least two outgoing momenta with nonnegative energies.
            weight : float
                Finite, nonnegative phase-space weight.

            Notes
            -----
            The caller is responsible for making the momenta on-shell and supplying
            the Lorentz-invariant measure. Kinematic constraints are not checked.
            """

        @property
        def momenta(self) -> list[_HepModule.FourMomentum]:
            """Outgoing momenta in leg order."""

        @property
        def weight(self) -> float:
            """Lorentz-invariant phase-space weight of the event."""

    class Process:
        """Represent an ordered incoming and outgoing particle state in a model.

        Parameters
        ----------
        model : Model
            Particle and interaction rules for this process.
        incoming : sequence of str
            Incoming species names in external-leg order.
        outgoing : sequence of str
            Outgoing species names in external-leg order.

        Examples
        --------
        >>> from symrs import hep
        >>> process = hep.Process(hep.Model.phi3(), ["phi", "phi"], ["phi", "phi"])
        >>> assert len(process.generate_diagrams()) == 3
        """

        def __init__(
            self, model: _HepModule.Model, incoming: Sequence[str], outgoing: Sequence[str]
        ) -> None:
            """Create a process with ordered incoming and outgoing species in the supplied model."""

        def generate_diagrams(self, /, loops: int = 0) -> list[_HepModule.GeneratedDiagram]:
            """Enumerate connected Feynman diagrams at the requested loop order.

            Parameters
            ----------
            loops : int, optional
                Nonnegative loop count; zero selects tree diagrams.

            Returns
            -------
            list[GeneratedDiagram]
                Generated diagrams with fixed external labels and symmetry weights;
                an unknown species or impossible process yields an empty list.

            Examples
            --------
            >>> from symrs import hep
            >>> process = hep.Process(hep.Model.phi3(), ["phi", "phi"], ["phi", "phi"])
            >>> diagrams = process.generate_diagrams()
            >>> assert len(diagrams) == 3
            >>> assert all(d.graph.loop_number() == 0 for d in diagrams)
            """

        @property
        def incoming(self) -> list[str]:
            """Incoming particle names in the supplied order."""

        @property
        def outgoing(self) -> list[str]:
            """Outgoing particle names in the supplied order."""

    class Propagator:
        """Represent a denominator equal to the square of a routed momentum minus its squared mass.

        Parameters
        ----------
        loop_coefficients : iterable of ExprLike or float
            Coefficients of the loop momenta in the routed momentum.
        external_coefficients : iterable of ExprLike or float
            Coefficients of the external momenta in the routed momentum.
        mass_squared : ExprLike or float or None, optional
            Squared mass in the denominator; None sets it to zero.

        Examples
        --------
        >>> from symrs import hep
        >>> line = hep.Propagator([1], [-1], mass_squared=2)
        >>> assert isinstance(line, hep.Propagator)
        """

        def __init__(
            self,
            loop_coefficients: Iterable[ExprLike | float],
            external_coefficients: Iterable[ExprLike | float],
            mass_squared: ExprLike | float | None = None,
        ) -> None:
            """Create a propagator from the loop and external momentum coefficients and its squared mass."""

        @staticmethod
        def massless(
            loop_coefficients: Iterable[ExprLike | float],
            external_coefficients: Iterable[ExprLike | float],
        ) -> _HepModule.Propagator:
            """Create a propagator with zero squared mass.

            Parameters
            ----------
            loop_coefficients : iterable of ExprLike or float
                Coefficients of the loop momenta in the routed momentum.
            external_coefficients : iterable of ExprLike or float
                Coefficients of the external momenta in the routed momentum.

            Returns
            -------
            Propagator
                Massless denominator with the supplied momentum routing.

            Examples
            --------
            >>> from symrs import hep
            >>> line = hep.Propagator.massless([1], [-1])
            >>> assert isinstance(line, hep.Propagator)
            """

    class QuadraticRationalization:
        """Represent a certified rational chart of the signed cover ``y**2 = Q(x)``.

        Notes
        -----
        The root coordinate is signed. The chart does not certify a principal
        branch, absence of contour poles, or specializations of symbolic parameters.
        """

        @staticmethod
        def discover(
            poly: Polynomial | ExprLike,
            variable: SymbolLike,
            parameter: SymbolLike,
        ) -> _HepModule.QuadraticRationalization:
            """Try exact rational point discovery at zero and projective infinity.

            Parameters
            ----------
            poly : Polynomial or ExprLike
                Quadratic polynomial in the selected variable.
            variable : SymbolLike
                Coordinate being parametrized, as a symbol or its name.
            parameter : SymbolLike
                New rational chart parameter, as a symbol or its name.

            Returns
            -------
            QuadraticRationalization
                Rational chart certified by substitution into the quadratic equation.
            """

        @staticmethod
        def threshold(
            variable: SymbolLike,
            parameter: SymbolLike,
            scale: ExprLike,
            mass_squared: ExprLike,
        ) -> _HepModule.QuadraticRationalization:
            """Parametrize ``y**2 = (x - scale) * (x - mass_squared)``.

            Parameters
            ----------
            variable : SymbolLike
                Coordinate being parametrized, as a symbol or its name.
            parameter : SymbolLike
                New rational chart parameter, as a symbol or its name.
            scale : ExprLike
                First rational-function endpoint, distinct from ``mass_squared``.
            mass_squared : ExprLike
                Second rational-function endpoint.

            Returns
            -------
            QuadraticRationalization
                Certified chart for the signed quadratic cover.

            Notes
            -----
            Writing ``s = scale``, ``m2 = mass_squared`` and ``t = parameter``,
            the chart uses ``x = (s + m2)/2 - (m2 - s)*(t + 1/t)/4`` and
            ``y = (m2 - s)*(1/t - t)/4``.
            """

        @property
        def variable_map(self) -> Expr:
            """Return the rational substitution ``x(t)``."""

        @property
        def root_map(self) -> Expr:
            """Return the signed square-root coordinate ``y(t)``."""

        @property
        def jacobian(self) -> Expr:
            """Return the signed derivative ``dx/dt``."""

        def pullback(self, /, expr: ExprLike) -> Expr:
            """Substitute ``x(t)`` into a rational function.

            Parameters
            ----------
            expr : ExprLike
                Rational function to express in the chart parameter.

            Returns
            -------
            Expr
                Substituted rational function, without a Jacobian factor.

            Notes
            -----
            The pullback does not preserve removable singularities of the input.
            """
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class Rambo:
        """Sample labeled massive or massless final-state momenta with RAMBO."""

        def __init__(
            self, center_of_mass_energy: _HepRealInput, masses: Sequence[_HepRealInput]
        ) -> None:
            """Construct a RAMBO phase-space sampler.

            Parameters
            ----------
            center_of_mass_energy : float
                Positive finite total energy, at least the sum of ``masses``.
            masses : sequence of float
                At least two finite nonnegative final-state masses in leg order.
            """

        @property
        def center_of_mass_energy(self) -> float:
            """Center-of-mass energy used to generate events."""

        @property
        def dimensions(self) -> int:
            """Number of coordinates per event: two for two bodies, otherwise four per leg."""

        def generate(
            self, /, coordinates: Sequence[_HepRealInput]
        ) -> _HepModule.PhaseSpacePoint:
            """Generate one weighted phase-space event.

            Parameters
            ----------
            coordinates : sequence of float
                Exactly ``dimensions`` coordinates, each strictly between zero and one.

            Returns
            -------
            PhaseSpacePoint
                Event with outgoing momenta ordered as in ``masses``.
            """

        def generate_batch(
            self, /, points: Sequence[Sequence[_HepRealInput]]
        ) -> list[_HepModule.PhaseSpacePoint]:
            """Generate weighted phase-space events without holding the GIL.

            Parameters
            ----------
            points : sequence of sequence of float
                One open-unit-cube coordinate vector per event, each of length ``dimensions``.

            Returns
            -------
            list of PhaseSpacePoint
                Events in input order; momenta in each event follow ``masses``.
            """

    class ReconstructionOptions:
        """Set work limits for sparse modular rational reconstruction.

        Parameters
        ----------
        max_line_degree : int, optional
            Maximum total degree of each numerator and denominator on a radial line.
        max_samples_per_prime : int, optional
            Maximum fitting oracle calls attempted per prime image.
        max_primes : int, optional
            Maximum candidate fitting primes, not the minimum number of usable images.
        verification_probes : int, optional
            Positive number of independent solves at distinct non-fitting primes.
        """

        def __init__(
            self,
            max_line_degree: int = 128,
            max_samples_per_prime: int = 100_000,
            max_primes: int = 12,
            verification_probes: int = 4,
        ) -> None:
            """Set modular reconstruction and verification limits."""

        @property
        def max_line_degree(self) -> int:
            """Return the maximum numerator and denominator degree on a radial line."""

        @property
        def max_samples_per_prime(self) -> int:
            """Return the maximum fitting samples per prime."""

        @property
        def max_primes(self) -> int:
            """Return the maximum candidate prime count."""

        @property
        def verification_probes(self) -> int:
            """Return the number of independent prime verification solves."""

    class Sector:
        """Represent a primary or recursively decomposed unit-cube chart."""

        @property
        def primary_parameter(self) -> int:
            """Return the zero-based index of the largest original Feynman parameter."""

        @property
        def variables(self) -> list[Expr]:
            """Return the chart variables in exponent order."""

        @property
        def u(self) -> Expr:
            """Return the residual first Symanzik polynomial after factoring endpoint monomials."""

        @property
        def f(self) -> Expr:
            """Return the residual second Symanzik polynomial after factoring endpoint monomials."""

        @property
        def exponents(self) -> list[tuple[Fraction, int]]:
            """Return ``(constant, epsilon_coefficient)`` exponent pairs, including the Jacobian."""

    class SectorDecomposition:
        """Represent the endpoint-resolved unit-cube charts of a scalar integral."""

        @staticmethod
        def from_symanzik(
            symanzik: _HepModule.SymanzikPolynomials,
            powers: Sequence[int],
            dimension: int = 4,
            max_depth: int = 32,
        ) -> _HepModule.SectorDecomposition:
            """Construct primary charts and recursively resolve endpoint monomials.

            Parameters
            ----------
            symanzik : SymanzikPolynomials
                Graph polynomials in the original Feynman parameters.
            powers : sequence of int
                Positive propagator powers in Symanzik parameter order.
            dimension : int, optional
                Space-time dimension at epsilon zero; the expansion uses
                ``dimension - 2*epsilon``.
            max_depth : int, optional
                Maximum number of blowups on a path, excluding primary projection.

            Returns
            -------
            SectorDecomposition
                Resolved charts. A scaleless input has no sectors.
            """

        @property
        def sectors(self) -> list[_HepModule.Sector]:
            """Return the resolved charts."""

        def laurent(self, /, max_eps_order: int) -> _HepModule.SectorLaurent:
            """Expand the decomposed integral by iterated endpoint subtraction.

            Parameters
            ----------
            max_eps_order : int
                Highest epsilon order to return, including that order and all more
                singular poles.

            Returns
            -------
            SectorLaurent
                Coefficients as sums of convergent unit-cube integrals.
            """

    class SectorIntegrand:
        """Represent a single integral contribution to one epsilon coefficient."""

        @property
        def variables(self) -> list[Expr]:
            """Return the integration variables for this unit-cube contribution."""

        @property
        def expression(self) -> Expr:
            """Return the endpoint-subtracted integrand to evaluate inside the unit cube."""

    class SectorLaurent:
        """Represent Laurent coefficients as sums of convergent unit-cube integrals."""

        @property
        def coefficients(self) -> dict[int, list[_HepModule.SectorIntegrand]]:
            """Return the contributions keyed by epsilon order, including negative powers."""

        def evaluate(
            self,
            /,
            kinematics: dict[str, _SectorKinematicsValueT],
            quadrature_order: int = 16,
        ) -> dict[int, float]:
            """Estimate the Laurent coefficients at real Euclidean kinematics.

            Parameters
            ----------
            kinematics : dict
                Kinematic symbol names mapped to real values convertible to float.
            quadrature_order : int, optional
                Number of Gauss-Legendre nodes per coordinate, at least 2 (subject to point/storage budgets).

            Returns
            -------
            dict[int, float]
                Numerical coefficient estimates keyed by epsilon order.

            Notes
            -----
            The fixed-order quadrature does not provide an error bound. Compare
            different orders to assess convergence.
            """

    class SeedOptions:
        """Set Laporta seed-box bounds and the seed budget after pruning.

        Parameters
        ----------
        r_max : int
            Maximum positive propagator power in a seed.
        s_max : int
            Maximum numerator insertion count below zero on any seed line.
        max_seeds : int, optional
            Maximum seeds after zero-sector and applicable symmetry pruning. Unbounded by default.
        """

        def __init__(self, r_max: int, s_max: int, max_seeds: int | None = None) -> None:
            """Set seed-box power bounds and the candidate limit."""

        @property
        def r_max(self) -> int:
            """Return the maximum positive propagator power."""

        @property
        def s_max(self) -> int:
            """Return the maximum numerator insertion count per seed line."""

        @property
        def max_seeds(self) -> int:
            """Return the maximum number of seeds after pruning."""

    class SpinorKinematics:
        """Represent validated on-shell, momentum-conserving spinor kinematics.

        The scalar domain is fixed at construction. Scalar outputs are ``complex``,
        ``Fraction``, or canonical integer residues according to ``field``.
        """

        @staticmethod
        def from_spinors_complex(
            spinors: Sequence[_SpinorPairInput[_HepComplexInput]]
        ) -> _HepModule.SpinorKinematics:
            """Validate complex spinor pairs supplied in leg order.

            Parameters
            ----------
            spinors : sequence of pairs of complex spinors
                Pairs ``(lambda, lambda_tilde)`` indexed by leg. Each spinor has two components.

            Returns
            -------
            SpinorKinematics
                Complex binary64 kinematics with vanishing total momentum.
            """

        @staticmethod
        def from_twistors_complex(
            twistors: Sequence[Sequence[_HepComplexInput]]
        ) -> _HepModule.SpinorKinematics:
            """Construct complex kinematics from cyclic momentum twistors.

            Parameters
            ----------
            twistors : sequence of sequence of complex
                One four-component momentum twistor per leg, in cyclic order.

            Returns
            -------
            SpinorKinematics
                Complex binary64 kinematics reconstructed from the twistors.
            """

        @staticmethod
        def generate_complex(n: int, seed: int) -> _HepModule.SpinorKinematics:
            """Generate a reproducible complex momentum-twistor sample.

            Parameters
            ----------
            n : int
                Number of external legs, at least three.
            seed : int
                Unsigned 64-bit seed.

            Returns
            -------
            SpinorKinematics
                Complex binary64 kinematics for a generated point.
            """

        @staticmethod
        def from_spinors_rational(
            spinors: Sequence[_SpinorPairInput[_HepRationalInput]]
        ) -> _HepModule.SpinorKinematics:
            """Validate exact rational spinor pairs supplied in leg order.

            Parameters
            ----------
            spinors : sequence of pairs of exact rational spinors
                Pairs ``(lambda, lambda_tilde)`` indexed by leg. Each spinor has two components.

            Returns
            -------
            SpinorKinematics
                Exact rational kinematics with vanishing total momentum.
            """

        @staticmethod
        def from_twistors_rational(
            twistors: Sequence[Sequence[_HepRationalInput]]
        ) -> _HepModule.SpinorKinematics:
            """Construct exact rational kinematics from cyclic momentum twistors.

            Parameters
            ----------
            twistors : sequence of sequence of exact rational
                One four-component momentum twistor per leg, in cyclic order.

            Returns
            -------
            SpinorKinematics
                Exact rational kinematics reconstructed from the twistors.
            """

        @staticmethod
        def generate_rational(n: int, seed: int) -> _HepModule.SpinorKinematics:
            """Generate a reproducible exact rational momentum-twistor sample.

            Parameters
            ----------
            n : int
                Number of external legs, at least three.
            seed : int
                Unsigned 64-bit seed.

            Returns
            -------
            SpinorKinematics
                Exact rational kinematics for a generated point.
            """

        @staticmethod
        def from_spinors_modular(
            prime: int, spinors: Sequence[_SpinorPairInput[SupportsIndex]]
        ) -> _HepModule.SpinorKinematics:
            """Validate integer spinor pairs supplied in leg order.

            Parameters
            ----------
            prime : int
                Unsigned 64-bit prime modulus, strictly greater than two.
            spinors : sequence of pairs of integer spinors
                Pairs ``(lambda, lambda_tilde)`` indexed by leg. Each spinor has two components.

            Returns
            -------
            SpinorKinematics
                Prime-field kinematics with vanishing total momentum.
            """

        @staticmethod
        def from_twistors_modular(
            prime: int, twistors: Sequence[Sequence[SupportsIndex]]
        ) -> _HepModule.SpinorKinematics:
            """Construct integer kinematics from cyclic momentum twistors.

            Parameters
            ----------
            prime : int
                Unsigned 64-bit prime modulus, strictly greater than two.
            twistors : sequence of sequence of integer
                One four-component momentum twistor per leg, in cyclic order.

            Returns
            -------
            SpinorKinematics
                Prime-field kinematics reconstructed from the twistors.
            """

        @staticmethod
        def generate_modular(prime: int, n: int, seed: int) -> _HepModule.SpinorKinematics:
            """Generate a reproducible integer momentum-twistor sample.

            Parameters
            ----------
            prime : int
                Unsigned 64-bit prime modulus, strictly greater than two.
            n : int
                Number of external legs, at least three.
            seed : int
                Unsigned 64-bit seed.

            Returns
            -------
            SpinorKinematics
                Prime-field kinematics for a generated point.
            """

        @property
        def field(self) -> Literal["complex", "rational", "modular"]:
            """Scalar domain used by the point."""

        @property
        def prime(self) -> int | None:
            """Prime modulus, or ``None`` in characteristic zero."""

        @property
        def legs(self) -> list[_SpinorMatrix[complex]] | list[_SpinorMatrix[Fraction]] | list[_SpinorMatrix[int]]:
            """Pairs ``(lambda, lambda_tilde)`` with two components per spinor, in leg order."""

        def momentum(self, /, leg: int) -> _SpinorMatrixValue:
            """Return the momentum bispinor for one leg.

            Parameters
            ----------
            leg : int
                Zero-based external leg label.

            Returns
            -------
            tuple of tuple
                Row-major 2 by 2 bispinor with entries in the point's scalar domain.
            """

        def angle(self, /, i: int, j: int) -> _SpinorValue:
            """Evaluate the oriented angle bracket for two legs.

            Parameters
            ----------
            i, j : int
                Zero-based external leg labels in the requested orientation.

            Returns
            -------
            complex, Fraction, or int
                Value in the scalar domain of the point.
            """

        def square(self, /, i: int, j: int) -> _SpinorValue:
            """Evaluate the oriented square bracket for two legs.

            Parameters
            ----------
            i, j : int
                Zero-based external leg labels in the requested orientation.

            Returns
            -------
            complex, Fraction, or int
                Value in the scalar domain of the point.
            """

        def mandelstam(self, /, i: int, j: int) -> _SpinorValue:
            """Evaluate ``angle(i, j) * square(j, i)``.

            Parameters
            ----------
            i, j : int
                Zero-based external leg labels in the requested orientation.

            Returns
            -------
            complex, Fraction, or int
                Value in the scalar domain of the point.
            """

        def evaluate_polynomial(self, /, poly: _HepModule.BracketPolynomial) -> _SpinorValue:
            """Evaluate a bracket polynomial in this point's scalar domain.

            Parameters
            ----------
            poly : BracketPolynomial
                Exact bracket polynomial to evaluate.

            Returns
            -------
            complex, Fraction, or int
                Value in the scalar domain of the point.
            """

        def evaluate_parke_taylor_reduced(
            self, /, pt: _HepModule.ParkeTaylorAmplitude
        ) -> _SpinorValue:
            """Evaluate a Parke-Taylor amplitude with its overall ``i`` removed.

            Parameters
            ----------
            pt : ParkeTaylorAmplitude
                Exact MHV amplitude to evaluate.

            Returns
            -------
            complex, Fraction, or int
                Value in the scalar domain of the point.
            """

        def evaluate_parke_taylor(self, /, pt: _HepModule.ParkeTaylorAmplitude) -> complex:
            """Evaluate a Parke-Taylor amplitude including its overall ``i``.

            Parameters
            ----------
            pt : ParkeTaylorAmplitude
                Exact MHV amplitude to evaluate.

            Returns
            -------
            complex
                Amplitude at this complex kinematic point.

            Raises
            ------
            ValueError
                If the point is not complex or the amplitude cannot be evaluated.
            """

        def reduced_polarization(
            self,
            /,
            leg: int,
            helicity: _HelicityLike,
            reference: _SpinorPairInput[_SpinorReferenceScalar] | None = None,
        ) -> _SpinorMatrixValue:
            """Evaluate a gluon polarization bispinor divided by ``sqrt(2)``.

            Parameters
            ----------
            leg : int
                Zero-based external leg label.
            helicity : int or str
                Helicity sign: ``+1`` or ``"+"`` for plus, ``-1`` or ``"-"`` for minus.
            reference : pair of spinors or None, optional
                Two two-component reference spinors in the point's scalar domain.
                ``None`` selects a nonsingular reference automatically.

            Returns
            -------
            tuple of tuple
                Row-major 2 by 2 reduced bispinor with entries in the point's scalar domain.
            """

    class SquareBracket:
        """Represent an oriented square bracket ``[ij]``.

        Parameters
        ----------
        i, j : int
            Ordered zero-based external leg labels.
        """

        def __init__(self, i: int, j: int) -> None:
            """Construct the oriented square bracket.

            Parameters
            ----------
            i, j : int
                Ordered zero-based external leg labels.
            """

        @property
        def legs(self) -> tuple[int, int]:
            """Ordered pair of zero-based leg labels."""

        def conjugate(self, /) -> _HepModule.AngleBracket:
            """Exchange chirality and reverse the leg order."""

        def as_polynomial(self, /) -> _HepModule.BracketPolynomial:
            """Convert to the canonical polynomial, applying bracket antisymmetry."""

        def __add__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical sum as a bracket polynomial."""

        def __radd__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical sum as a bracket polynomial."""

        def __sub__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical difference as a bracket polynomial."""

        def __rsub__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical difference as a bracket polynomial."""

        def __mul__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical product as a bracket polynomial."""

        def __rmul__(self, value: _BracketOperand, /) -> _HepModule.BracketPolynomial:
            """Return the canonical product as a bracket polynomial."""

        def __neg__(self, /) -> _HepModule.BracketPolynomial:
            """Negate and return the canonical polynomial."""

        def __pow__(self, value: int, mod: None = None, /) -> _HepModule.BracketPolynomial:
            """Raise to a nonnegative integer power.

            Parameters
            ----------
            value : int
                Exponent in the inclusive range 0 to ``2**32 - 1``.
            mod : None, optional
                Only ``None`` is supported; modular exponentiation is not available.

            Returns
            -------
            BracketPolynomial
                Canonical polynomial power.
            """
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class SymanzikPolynomials:
        """Hold the exact first and second Symanzik polynomials of a Feynman graph.

        Examples
        --------
        >>> from symrs import hep
        >>> graph = hep.FeynmanGraph.from_edges(2, [(0, 1, 1), (0, 1, 2)], [])
        >>> polynomials = graph.symanzik()
        >>> x0, x1 = polynomials.parameters
        >>> assert polynomials.u == x0 + x1
        """

        @property
        def f(self) -> Expr:
            """Second Symanzik polynomial as an expression."""

        def is_scaleless(self, /) -> bool:
            """Test whether the Lee-Pomeransky polynomial admits a scaling with nonzero weight.

            Returns
            -------
            bool
                True if U or F is zero or U + F has a common nonzero scaling weight.

            Examples
            --------
            >>> from symrs import hep
            >>> graph = hep.FeynmanGraph.from_edges(2, [(0, 1, 1), (0, 1, 2)], [])
            >>> assert not graph.symanzik().is_scaleless()
            """

        @property
        def parameters(self) -> list[Expr]:
            """Schwinger parameter symbols in internal-edge order."""

        @property
        def u(self) -> Expr:
            """First Symanzik polynomial as an expression."""

    class SymbolCoproduct:
        """Represent deconcatenation of symbol words, not the underlying iterated integral."""

        def terms(self, /) -> list[tuple[_HepModule.SymbolWord, _HepModule.SymbolWord, Fraction]]:
            """Return the deconcatenation coproduct terms.

            Returns
            -------
            list of tuple
                Triples ``(left_word, right_word, coefficient)`` in canonical order,
                with exact fractions as coefficients.
            """

        def project(self, /, left_weight: int, right_weight: int) -> _HepModule.SymbolCoproduct:
            """Keep only terms of the requested left and right weights.

            Parameters
            ----------
            left_weight : int
                Number of slots in the left word.
            right_weight : int
                Number of slots in the right word.

            Returns
            -------
            SymbolCoproduct
                Projection of the coproduct onto the two weights.
            """
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class SymbolExpr:
        """Represent a rational linear combination of tensor words.

        Parameters
        ----------
        terms : iterable of tuple[SymbolWord, RationalLike] or None, optional
            Word-coefficient pairs to combine. None constructs the zero symbol.
        """

        def __init__(
            self,
            terms: Iterable[tuple[_HepModule.SymbolWord, RationalLike]] | None = None,
        ) -> None:
            """Combine tensor words with exact rational coefficients."""

        @staticmethod
        def from_tensor(letters: Iterable[ExprLike]) -> _HepModule.SymbolExpr:
            """Expand a tensor of rational functions into canonical words.

            Parameters
            ----------
            letters : iterable of ExprLike
                Nonzero rational functions in tensor order.

            Returns
            -------
            SymbolExpr
                Rational linear combination of canonical irreducible tensor words.
            """

        def terms(self, /) -> list[tuple[_HepModule.SymbolWord, Fraction]]:
            """Return the nonzero symbol terms.

            Returns
            -------
            list of tuple
                Pairs ``(word, coefficient)`` in canonical word order.
                The coefficients are exact fractions.
            """

        def is_zero(self, /) -> bool:
            """Return whether the symbol has no nonzero terms."""

        def shuffle(self, /, other: _HepModule.SymbolExpr) -> _HepModule.SymbolExpr:
            """Multiply symbols by shuffling their words with multiplicities.

            Parameters
            ----------
            other : SymbolExpr
                Right factor in the shuffle product.

            Returns
            -------
            SymbolExpr
                The shuffle product.
            """

        def __add__(self, value: _HepModule.SymbolExpr, /) -> _HepModule.SymbolExpr:
            """Add two symbols term by term."""

        def __mul__(self, value: _HepModule.SymbolExpr, /) -> _HepModule.SymbolExpr:
            """Multiply two symbols by shuffle."""

        def is_integrable(self, /, variables: Iterable[SymbolLike]) -> bool:
            """Check the adjacent dlog-wedge equations.

            Parameters
            ----------
            variables : iterable of SymbolLike
                Variables to differentiate with respect to. Unlisted variables are
                held constant.

            Returns
            -------
            bool
                Whether the symbol satisfies the integrability equations.
            """

        def first_entries_allowed(self, /, allowed: Iterable[ExprLike]) -> bool:
            """Test whether every first entry is an allowed canonical factor.

            Parameters
            ----------
            allowed : iterable of ExprLike
                Rational entries whose canonical factors are permitted in the first slot.

            Returns
            -------
            bool
                Whether every first-slot factor belongs to the allowed set.
            """

        def deconcatenate(self, /) -> _HepModule.SymbolCoproduct:
            """Split each word at every boundary, including the unit splits.

            Returns
            -------
            SymbolCoproduct
                Pairs of word prefixes and suffixes with their exact coefficients.
            """
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class SymbolWord:
        """Represent an ordered tensor of monic irreducible polynomial factors over the rationals.

        Parameters
        ----------
        factors : iterable of ExprLike
            Factors in tensor order. Each must be an irreducible polynomial up to
            a nonzero rational unit.
        """

        def __init__(self, factors: Iterable[ExprLike]) -> None:
            """Canonicalize irreducible factors up to rational units."""

        @property
        def factors(self) -> list[Expr]:
            """Return canonical polynomial factors as expressions in tensor order."""

        @property
        def weight(self) -> int:
            """Return the number of tensor slots."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def __hash__(self, /) -> int: ...

    class SymbolicIbpRule:
        """Represent a family-bound descending recurrence for integration-by-parts reduction.

        Examples
        --------
        >>> from symrs import S, hep
        >>> family = hep.IntegralFamily.massive_tadpole(S("m2"))
        >>> rule = family.recurrence([(2, 4)], [(-1,)])
        >>> assert rule is not None
        >>> assert rule.pattern == [(2, 4)]
        >>> assert rule.apply(family, (5,)) is None
        """

        def apply(
            self, /, family: _HepModule.IntegralFamily, target: _IntegralPowersInput
        ) -> _IbpRelation | None:
            """Apply this recurrence to a concrete integral if it can lower the target.

            Parameters
            ----------
            family : IntegralFamily
                Integral family to which the recurrence belongs.
            target : iterable of int
                Target powers in family line order.

            Returns
            -------
            dict[tuple[int, ...], Expr] or None
                Expansion from lower integral powers to exact coefficients, or None
                when the recurrence cannot lower the target.

            Examples
            --------
            >>> from symrs import S, hep
            >>> family = hep.IntegralFamily.massive_tadpole(S("m2"))
            >>> rule = family.recurrence([(2, 4)], [(-1,)])
            >>> assert rule is not None
            >>> relation = rule.apply(family, (3,))
            >>> assert relation is not None and set(relation) == {(2,)}
            >>> assert rule.apply(family, (5,)) is None
            """

        @property
        def pattern(self) -> list[tuple[int, int]]:
            """Inclusive power bounds of the recurrence in family line order."""

    class SymbolicIbpTemplate:
        """Represent an integration-by-parts identity with symbolic line powers.

        Examples
        --------
        >>> from symrs import S, hep
        >>> family = hep.IntegralFamily.massive_tadpole(S("m2"))
        >>> (template,) = family.symbolic_templates()
        >>> assert template.index_symbols == [S("a_1")]
        >>> assert set(template.terms) == {(0,), (1,)}
        """

        @property
        def index_symbols(self) -> list[Expr]:
            """Symbolic integral indices in family line order."""

        def specialize(self, /, seed: _IntegralPowersInput) -> _IbpRelation:
            """Substitute concrete powers into the identity and combine symmetry-equivalent terms.

            Parameters
            ----------
            seed : iterable of int
                Seed powers in family line order.

            Returns
            -------
            dict[tuple[int, ...], Expr]
                Specialized identity mapping power tuples to exact coefficients,
                with scaleless sectors omitted.

            Examples
            --------
            >>> from symrs import S, hep
            >>> family = hep.IntegralFamily.massive_tadpole(S("m2"))
            >>> (template,) = family.symbolic_templates()
            >>> assert set(template.specialize((3,))) == {(3,), (4,)}
            """

        @property
        def terms(self) -> _IbpRelation:
            """Map from tuples of index shifts to exact symbolic coefficients."""

    class SyzygyIbpGenerator:
        """Generate bounded IBP identities that do not raise selected propagator powers.

        Parameters
        ----------
        family : IntegralFamily
            Family supplying the propagators and line coordinates.
        protected_mask : int
            Bit mask selecting physical propagators by their original family line indices.
        max_degree : int
            Maximum total degree of vector-field coefficients in the independent line
            coordinates.

        Notes
        -----
        This is a bounded ansatz in the span of loop and external momenta, not
        an unbounded module generating set.
        """

        def __init__(
            self,
            family: _HepModule.IntegralFamily,
            protected_mask: int,
            max_degree: int,
            *,
            max_columns: int | None = None,
            max_rows: int | None = None,
            max_terms: int | None = None,
            max_field_operations: int | None = None,
        ) -> None:
            """Find a bounded basis of propagator-tangent vector fields."""

        @property
        def vector_fields_count(self) -> int:
            """Return the number of vector fields in the bounded basis."""

        def identities(self, /, seed: _IntegralPowersInput) -> list[_IbpRelation]:
            """Evaluate the propagator-tangent identities at an integral seed.

            Parameters
            ----------
            seed : iterable of int
                Seed powers in family line order.

            Returns
            -------
            list of dict
                Sparse IBP rows mapping integral-power tuples to exact coefficients.
            """

    class Tensor:
        """Represent an exact Lorentz tensor expression with abstract indices.

        Examples
        --------
        >>> from symrs import hep
        >>> upper = hep.Tensor.metric("mu", "nu")
        >>> lower = hep.Tensor.metric("mu", "nu", "down")
        >>> trace = (upper * lower).contract().scalar_value()
        >>> assert str(trace) == "d"
        """

        def _repr_latex_(self, /) -> str:
            """Return LaTeX for notebook display."""

        def __add__(self, value: _HepModule.Tensor, /) -> _HepModule.Tensor:
            """Add another tensor expression."""

        def __eq__(self, value: object, /) -> bool:
            """Return whether this tensor equals another tensor or scalar expression."""

        def __ne__(self, value: object, /) -> bool:
            """Return whether this tensor differs from another tensor or scalar expression."""

        def __mul__(self, value: _HepModule.Tensor, /) -> _HepModule.Tensor:
            """Form the tensor product with another expression."""

        def __rmul__(self, value: ExprLike, /) -> _HepModule.Tensor:
            """Multiply the tensor by an exact scalar expression."""

        def contract(self, /) -> _HepModule.Tensor:
            """Contract all dummy index pairs using this tensor's dimensions.

            Returns
            -------
            Tensor
                Contracted expression, which may retain free indices.

            Examples
            --------
            >>> from symrs import hep
            >>> upper = hep.Tensor.metric("mu", "nu")
            >>> lower = hep.Tensor.metric("mu", "nu", "down")
            >>> trace = (upper * lower).contract().scalar_value()
            >>> assert str(trace) == "d"
            """

        def is_zero(self, /) -> bool:
            """Return whether the tensor expression is zero."""

        @staticmethod
        def levi_civita(indices: Iterable[_LorentzIndexLike]) -> _HepModule.Tensor:
            """Build the physical four-dimensional Levi-Civita tensor.

            Parameters
            ----------
            indices : iterable of Lorentz index specifiers
                Exactly four indices in antisymmetrization order.

            Returns
            -------
            Tensor
                Levi-Civita tensor with the given indices.
            """

        @staticmethod
        def levi_civita_momenta(momenta: Iterable[_MomentumLike]) -> _HepModule.Tensor:
            """Contract the physical Levi-Civita tensor with four momenta.

            Parameters
            ----------
            momenta : iterable of Momentum or str
                Exactly four momenta in contraction order.

            Returns
            -------
            Tensor
                The pseudoscalar contraction.
            """

        @staticmethod
        def metric(
            first: str, second: str, position: _IndexPosition = "up"
        ) -> _HepModule.Tensor:
            """Create a metric tensor with two Lorentz indices of the same variance.

            Parameters
            ----------
            first : str
                First Lorentz index label.
            second : str
                Second Lorentz index label.
            position : {"up", "upper", "down", "lower"}, optional
                Index variance; the default is upper.

            Returns
            -------
            Tensor
                Metric factor with symbolic dimension.

            Examples
            --------
            >>> from symrs import hep
            >>> upper = hep.Tensor.metric("mu", "nu")
            >>> lower = hep.Tensor.metric("mu", "nu", "down")
            >>> trace = (upper * lower).contract().scalar_value()
            >>> assert str(trace) == "d"
            """

        @staticmethod
        def momentum(
            momentum: _MomentumLike, index: _LorentzIndexLike, position: _IndexPosition = "up"
        ) -> _HepModule.Tensor:
            """Create a Lorentz tensor factor representing one indexed momentum.

            Parameters
            ----------
            momentum : Momentum or str
                Momentum object or symbol name.
            index : Index, str, or tuple
                Lorentz index, label, or (space, label[, position]) tuple.
            position : {"up", "upper", "down", "lower"}, optional
                Variance applied to string index labels; an Index keeps its own
                variance. The default for strings is upper.

            Returns
            -------
            Tensor
                Indexed momentum factor.

            Examples
            --------
            >>> from symrs import hep
            >>> p = hep.Momentum("p")
            >>> up = hep.Tensor.momentum(p, "mu")
            >>> down = hep.Tensor.momentum(p, "mu", "down")
            >>> assert (up * down).contract().scalar_value() == p.dot(p)
            """

        @staticmethod
        def projected_metric(
            space: _LorentzSpace, first: _LorentzIndexLike, second: _LorentzIndexLike
        ) -> _HepModule.Tensor:
            """Build a metric in the specified Lorentz sector.

            Parameters
            ----------
            space : str
                Lorentz sector: full, physical, or evanescent.
            first, second : Lorentz index specifiers
                Indices of the projected metric.

            Returns
            -------
            Tensor
                Projected metric.
            """

        @staticmethod
        def projected_momentum(
            space: _LorentzSpace, momentum: _MomentumLike, index: _LorentzIndexLike
        ) -> _HepModule.Tensor:
            """Build a momentum component in the specified Lorentz sector.

            Parameters
            ----------
            space : str
                Lorentz sector: full, physical, or evanescent.
            momentum : Momentum or str
                Momentum object or name.
            index : Lorentz index specifier
                Free index of the projected momentum.

            Returns
            -------
            Tensor
                Projected momentum component.
            """

        def scalar_value(self, /) -> Expr:
            """Extract the exact scalar expression when no free index remains.

            Returns
            -------
            Expr
                Scalar value of the tensor expression.

            Raises
            ------
            ValueError
                The expression still has free indices.

            Examples
            --------
            >>> from symrs import hep
            >>> upper = hep.Tensor.metric("mu", "nu")
            >>> lower = hep.Tensor.metric("mu", "nu", "down")
            >>> trace = (upper * lower).contract().scalar_value()
            >>> assert str(trace) == "d"
            """

        @staticmethod
        def schouten(
            five_indices: Iterable[_LorentzIndexLike], contracted_index: _LorentzIndexLike
        ) -> _HepModule.Tensor:
            """Rewrite a product of the physical metric and a Levi-Civita tensor.

            Parameters
            ----------
            five_indices : iterable of Lorentz index specifiers
                Exactly five indices to antisymmetrize.
            contracted_index : Lorentz index specifier
                The other metric index in the Schouten sum.

            Returns
            -------
            Tensor
                Four-term Schouten expansion of g₄(a, x) ε(b, c, d, e),
                where a through e are five_indices and x is contracted_index.
            """

        def to_expr(self, /) -> Expr:
            """Convert the indexed tensor expression to a symbolic Expr."""

    class TensorReducer:
        """Project loop numerator tensors of arbitrary rank onto a covariant basis.

        Parameters
        ----------
        dimension : ExprLike or str
            Spacetime dimension or dimension symbol name.
        integrated : iterable of Momentum or str
            Loop momenta whose indexed factors the reducer projects.

        Examples
        --------
        >>> from symrs import hep
        >>> k = hep.Momentum("k")
        >>> numerator = hep.Tensor.momentum(k, "mu") * hep.Tensor.momentum(k, "nu")
        >>> reducer = hep.TensorReducer(4, [k])
        >>> reduced = reducer.reduce(numerator)
        >>> lower = hep.Tensor.metric("mu", "nu", "down")
        >>> assert (reduced * lower).contract().scalar_value() == k.dot(k)
        """

        def __init__(
            self, dimension: ExprLike | str, integrated: Iterable[_MomentumLike]
        ) -> None:
            """Create a Lorentz numerator reducer for the selected integrated momenta."""

        def gram_determinant(self) -> Expr:
            """Compute the determinant of the external-momentum Gram matrix.

            Returns
            -------
            Expr
                Exact determinant; one for an empty external basis.
            """

        def reduce(self, tensor: _HepModule.Tensor) -> _HepModule.Tensor:
            """Replace indexed factors of selected loop momenta by their covariant moments.

            Parameters
            ----------
            tensor : Tensor
                Numerator tensor to project.

            Returns
            -------
            Tensor
                Projected expression; unselected factors are retained.

            Examples
            --------
            >>> from symrs import hep
            >>> k = hep.Momentum("k")
            >>> numerator = hep.Tensor.momentum(k, "mu") * hep.Tensor.momentum(k, "nu")
            >>> reducer = hep.TensorReducer(4, [k])
            >>> reduced = reducer.reduce(numerator)
            >>> lower = hep.Tensor.metric("mu", "nu", "down")
            >>> assert (reduced * lower).contract().scalar_value() == k.dot(k)
            """

        def reduce_dimension_shifted(
            self,
            expression: _HepModule.Tensor,
            propagator_shifts: Iterable[_MomentumLike | None],
            powers: Sequence[int],
        ) -> list[_HepModule.DimensionShiftTerm]:
            """Reduce a one-loop numerator without inverting the external Gram matrix.

            Parameters
            ----------
            expression : Tensor
                Tensor numerator to reduce.
            propagator_shifts : iterable of Momentum, str, or None
                Momentum shifts in propagator order; None denotes a zero shift.
            powers : sequence of int
                Positive powers in the same propagator order.

            Returns
            -------
            list of DimensionShiftTerm
                Tensor coefficients of scalar integrals with shifted dimensions and powers.
            """

        def with_external_gram(
            self, external: Iterable[_MomentumLike], gram: Iterable[Iterable[ExprLike]]
        ) -> _HepModule.TensorReducer:
            """Return a reducer specialized to the supplied external Gram matrix.

            Parameters
            ----------
            external : iterable of Momentum or str
                Independent external momenta not integrated by this reducer.
            gram : iterable of iterable of ExprLike
                Square symmetric matrix of exact scalar products in basis order.

            Returns
            -------
            TensorReducer
                Reducer with the given external basis and Gram matrix.
            """

        def with_external_momenta(
            self, external: Iterable[_MomentumLike]
        ) -> _HepModule.TensorReducer:
            """Return a reducer with an independent external-momentum basis for the integration weight.

            Parameters
            ----------
            external : iterable of Momentum or str
                Independent external momenta, not including any integrated momentum.

            Returns
            -------
            TensorReducer
                Separate reducer using the supplied external basis.

            Examples
            --------
            >>> from symrs import hep
            >>> k, p = hep.Momentum("k"), hep.Momentum("p")
            >>> reducer = hep.TensorReducer(4, [k]).with_external_momenta([p])
            >>> projected = reducer.reduce(hep.Tensor.momentum(k, "mu"))
            >>> p_mu = hep.Tensor.momentum(p, "mu").to_expr()
            >>> assert projected.to_expr() == p_mu * k.dot(p) / p.dot(p)
            """

    class UfoModel:
        """Hold an imported tree model and its original UFO declaration metadata.

        Import these models with ``Model.from_ufo_dir`` or ``Model.from_ufo_sources``.
        """

        @property
        def model(self) -> _HepModule.Model:
            """Model for diagram generation, including unsupported interaction topologies."""

        def particles(self, /) -> dict[str, _UfoParticleRecord]:
            """Return UFO particle declarations.

            Returns
            -------
            dict
                Declarations keyed by UFO binding name.
                Declarations include generated antiparticles; charge and quantum numbers are exact fractions.
            """

        def parameters(self, /) -> dict[str, _UfoParameterRecord]:
            """Return UFO parameter declarations.

            Returns
            -------
            dict
                Declarations keyed by UFO binding name.
                Values are retained as source formulas, not applied as default substitutions.
            """

        def couplings(self, /) -> dict[str, _UfoCouplingRecord]:
            """Return UFO coupling declarations.

            Returns
            -------
            dict
                Declarations keyed by UFO binding name.
                Values remain source formulas, with perturbative orders recorded by name.
            """

        def lorentz(self, /) -> dict[str, _UfoLorentzRecord]:
            """Return UFO Lorentz declarations.

            Returns
            -------
            dict
                Declarations keyed by UFO binding name.
                Each declaration preserves its UFO spin codes and Lorentz structure source.
            """

        def vertices(self, /) -> dict[str, _UfoVertexRecord]:
            """Return UFO vertex declarations.

            Returns
            -------
            dict
                Declarations keyed by UFO binding name.
                Each coupling key is a zero-based ``(color, Lorentz)`` slot pair.
            """

        def unsupported_vertices(self, /) -> list[_UfoUnsupportedVertexRecord]:
            """Report vertices retained for diagram generation but not amplitude evaluation.

            Returns
            -------
            list of dict
                Each report contains a declared vertex name and the reason it is unsupported.
            """

    @staticmethod
    def analyze_graph_linear_reducibility(
        graph: _HepModule.FeynmanGraph,
    ) -> _HepModule.LinearReducibilityReport:
        """Search the graph's projective Cheng-Wu charts for a linearly reducible alphabet.

        Parameters
        ----------
        graph : FeynmanGraph
            Graph supplying the Symanzik polynomials and any configured cuts.

        Returns
        -------
        LinearReducibilityReport
            Strongly typed report carrying ``reducible``, ``explored_states``,
            ``order``, ``stage_alphabets``, ``best_prefix``,
            ``remaining_variables``, and ``obstructing_polynomials``.

        Notes
        -----
        The returned order omits the Schwinger parameter fixed to one.
        This check does not establish convergence of the graph integral.

        Examples
        --------
        >>> from symrs import S, hep
        >>> graph = hep.FeynmanGraph.from_edges(2, [(0, 1, 1), (0, 1, 2)], [])
        >>> report = hep.analyze_graph_linear_reducibility(graph)
        >>> assert report.reducible and report.order == [S("x1")]
        """

    @staticmethod
    def angle_square_chain(
        left: int, momentum_legs: Sequence[int], right: int
    ) -> _HepModule.BracketPolynomial:
        """Expand a angle-square chain over a momentum sum.

        Parameters
        ----------
        left, right : int
            Zero-based labels of the external legs at the two ends of the chain.
        momentum_legs : sequence of int
            Zero-based leg labels summed to form the intermediate momentum.

        Returns
        -------
        BracketPolynomial
            Canonical polynomial for ``sum(<left k> [k right], k in momentum_legs)``.
        """

    @staticmethod
    def c_a() -> Expr:
        """Return the SU(Nc) adjoint quadratic Casimir Nc.

        Returns
        -------
        Expr
            Symbol Nc.

        Examples
        --------
        >>> from symrs import S, hep
        >>> assert hep.c_a() == S("Nc")
        """

    @staticmethod
    def c_f() -> Expr:
        """Return the SU(Nc) fundamental quadratic Casimir (Nc^2 - 1) / (2 Nc).

        Returns
        -------
        Expr
            Exact symbolic Casimir.

        Examples
        --------
        >>> from symrs import S, hep
        >>> assert abs(hep.c_f().eval_f64({S("Nc"): 3}) - 4 / 3) < 1e-14
        """

    @staticmethod
    def change_fibration_basis(
        word: _HepModule.HyperlogWord, argument: ExprLike, var: SymbolLike
    ) -> list[tuple[_HepModule.HyperlogWord, Expr, list[Expr]]]:
        """Reexpress a moving hyperlogarithm in a fixed-letter basis in the chosen variable.

        Parameters
        ----------
        word : HyperlogWord
            Word whose letters may depend on the chosen variable.
        argument : ExprLike
            Original argument of the word.
        var : SymbolLike
            Symbol whose dependence is moved to the new word's argument.

        Returns
        -------
        list[tuple[HyperlogWord, Expr, list[Expr]]]
            Terms (word, coefficient, constants); multiply each exact coefficient
            by all its constant factors and by the new word evaluated at var.

        Notes
        -----
        The identity is on the Euclidean germ as var approaches zero from above,
        not a continuation across poles.

        Examples
        --------
        >>> from symrs import S, func, hep
        >>> x = S("x")
        >>> terms = hep.change_fibration_basis(hep.HyperlogWord([0]), 2 * x, x)
        >>> assert (hep.HyperlogWord([0]), 1, []) in terms
        >>> assert (hep.HyperlogWord(), 1, [func("Log", 2)]) in terms
        """

    @staticmethod
    def classical_polylog_symbol(weight: int, argument: ExprLike) -> _HepModule.SymbolExpr:
        """Compute the symbol of the classical polylogarithm ``Li_weight(argument)``.

        Parameters
        ----------
        weight : int
            Positive polylogarithm weight.
        argument : ExprLike
            Rational-function argument.

        Returns
        -------
        SymbolExpr
            Canonical expansion of the tensor with leading entry ``1 - argument``,
            followed by ``weight - 1`` copies of ``argument``, with a minus sign.
            Defined constant values have zero symbol.
        """

    @staticmethod
    def count_lee_pomeransky_masters(
        symanzik: _HepModule.SymanzikPolynomials,
        point: dict[str, _KinematicPointValueT],
        symmetries: Sequence[Sequence[int]] | None = None,
        *,
        max_sectors: int | None = None,
    ) -> int:
        """Sum the exact Lee-Pomeransky critical counts over sector orbits.

        Parameters
        ----------
        symanzik : SymanzikPolynomials
            Graph polynomials defining ``G = U + F``.
        point : dict[str, ExprLike or str]
            Kinematic symbol names mapped to unconditional exact rational values.
            String values are parsed as expressions; floating-point values are not accepted.
        symmetries : sequence of sequences of int or None, optional
            Permutation generators preserving the unspecialized polynomial.
            Each permutation lists zero-based parameter-slot images. None uses
            no generators.

        Returns
        -------
        int
            Sum of the symmetry-invariant critical scheme lengths over sector orbits.
        """

    @staticmethod
    def dirac_chain_to_form(elements: Iterable[_DiracElementLike], spin_line: int = 1) -> str:
        """Export an ordered Dirac chain as a FORM ``Local`` definition.

        Parameters
        ----------
        elements : iterable
            Ordered Dirac elements in the same notation as ``dirac_trace``.
        spin_line : int, optional
            Positive FORM spin-line identifier.
        """

    @staticmethod
    def dirac_trace(
        elements: Iterable[_DiracElementLike],
        dimension: Expr | int | str | None = None,
        scheme: _Gamma5Scheme = "strict",
    ) -> _HepModule.Tensor:
        """Compute the exact Dirac trace of a chain of gamma matrices and slashed momenta.

        Parameters
        ----------
        elements : iterable
            Chain in multiplication order. Use a Lorentz Index or label for a
            gamma matrix, a Momentum or ("slash", name) for a slash, or
            ("gamma", label, position) to set gamma-index variance. The strings
            "gamma5", "proj_l", and "proj_r" select chiral elements.
        dimension : Expr, int, str, or None, optional
            Spacetime dimension or a symbol name; None uses four for four_dim and
            symbolic d otherwise.
        scheme : {"strict", "four_dim", "ndr", "larin", "bmhv"}, optional
            Prescription for gamma5. The default strict scheme rejects chiral elements.

        Returns
        -------
        Tensor
            Exact trace, possibly with free Lorentz indices.

        Notes
        -----
        The empty chain has trace four. NDR rejects ambiguous odd gamma5 traces
        away from dimension four.

        Examples
        --------
        >>> from symrs import hep
        >>> p = hep.Momentum("p")
        >>> q = hep.Momentum("q")
        >>> trace = hep.dirac_trace([p, q]).contract()
        >>> assert trace.scalar_value() == 4 * p.dot(q)
        """

    @staticmethod
    def dirac_trace_with_scheme(
        elements: Iterable[_DiracElementLike],
        scheme: _Gamma5Scheme,
        dimension: Expr | int | str | None = None,
    ) -> _HepModule.Tensor:
        """Compute the exact Dirac trace with an explicit gamma5 prescription.

        Parameters
        ----------
        elements : iterable
            Gamma matrices, slashed momenta, gamma5, or chiral projectors, in chain order.
        scheme : {"strict", "four_dim", "ndr", "larin", "bmhv"}
            Dimensional-regularization prescription for gamma5.
        dimension : Expr, int, str, or None, optional
            Spacetime dimension; defaults to four for four_dim and symbolic d otherwise.

        Returns
        -------
        Tensor
            Exact trace, possibly with free Lorentz indices.
        """

    @staticmethod
    def equal_mass_bubble_seed(
        rho: complex, mass_squared: float, z: complex, epsilon_order: int
    ) -> _HepModule.BoundarySeed:
        """Construct an auxiliary mass-flow seed for the equal-mass tadpole and bubble.

        Parameters
        ----------
        rho : complex
            Euclidean external momentum squared.
        mass_squared : float
            Real unshifted squared mass.
        z : complex
            Auxiliary squared-mass shift and seed coordinate.
        epsilon_order : int
            Highest included regulator power.

        Returns
        -------
        BoundarySeed
            Seed at z with the tadpole first and bubble second.

        Notes
        -----
        The expansion requires |rho / (mass_squared + z)| ≤ 1 and a nonzero
        finite shifted squared mass.

        Examples
        --------
        >>> from symrs import hep
        >>> seed = hep.equal_mass_bubble_seed(0.5, 1.0, 8j, 0)
        >>> assert seed.coordinate == 8j
        >>> assert len(seed.values) == 2
        >>> assert seed.values[1].coefficient(-1) == 1
        """

    @overload
    @staticmethod
    def evaluate_hyperlog_points_parallel(
        weights: Sequence[float], points: Sequence[complex], *, detailed: Literal[False] = False
    ) -> list[complex]:
        """Evaluate one real-letter hyperlogarithm word at a batch of complex points.

        Parameters
        ----------
        weights : sequence of float
            Real letters of the hyperlogarithm word, in order.
        points : sequence of complex
            Evaluation arguments.
        detailed : bool, optional
            If true, return ``(value, uncertainty, None)`` or ``(None, None, error)``
            for each point instead of stopping at the first failure.

        Returns
        -------
        list[complex]
            Numerical values in the same order as points.

        Raises
        ------
        ValueError
            An evaluation failed; the error identifies the first failing input index.

        Examples
        --------
        >>> from symrs import hep
        >>> from math import log
        >>> values = hep.evaluate_hyperlog_points_parallel([-1], [1, 0.5])
        >>> assert abs(values[0] - log(2)) < 1e-12
        >>> assert abs(values[1] - log(1.5)) < 1e-12
        """

    @overload
    @staticmethod
    def evaluate_hyperlog_points_parallel(
        weights: Sequence[float], points: Sequence[complex], *, detailed: Literal[True]
    ) -> list[tuple[complex, float, None] | tuple[None, None, str]]: ...
    @overload
    @staticmethod
    def evaluate_hyperlog_points_parallel(
        weights: Sequence[float], points: Sequence[complex], *, detailed: bool
    ) -> list[complex] | list[tuple[complex, float, None] | tuple[None, None, str]]: ...

    @staticmethod
    def factorized_vacuum_seed(
        mass_squared: complex, powers: Sequence[int], epsilon_order: int
    ) -> _HepModule.LaurentSeries:
        """Compute the Laurent expansion of an equal-mass two-loop vacuum that factors into tadpoles.

        Parameters
        ----------
        mass_squared : complex
            Finite nonzero squared mass.
        powers : sequence of int
            Exactly two propagator powers, each from 1 to 128.
        epsilon_order : int
            Highest included regulator power.

        Returns
        -------
        LaurentSeries
            Double-precision expansion of the analytic product of the two
            tadpole integrals.

        Examples
        --------
        >>> from symrs import hep
        >>> seed = hep.factorized_vacuum_seed(1, [1, 1], 0)
        >>> assert seed.min_power == -2 and seed.max_power == 0
        >>> assert seed.coefficient(-2) == 1
        """

    @staticmethod
    def find_linear_integration_order(
        polynomials: Iterable[Polynomial | ExprLike], vars: Iterable[SymbolLike]
    ) -> _HepModule.LinearReducibilityReport:
        """Search for an integration order with a linearly reducible polynomial alphabet.

        Parameters
        ----------
        polynomials : iterable of Polynomial or ExprLike
            Polynomial factors or exact polynomial expressions for the alphabet.
        vars : iterable of SymbolLike
            Distinct integration variables; other symbols are parameters.

        Returns
        -------
        LinearReducibilityReport
            Strongly typed report carrying ``reducible``, ``explored_states``,
            ``order``, ``stage_alphabets``, ``best_prefix``,
            ``remaining_variables``, and ``obstructing_polynomials``.

        Examples
        --------
        >>> from symrs import S, hep
        >>> x, y = S("x", "y")
        >>> report = hep.find_linear_integration_order([x + (y + 1) * (y + 2)], [y, x])
        >>> assert report.reducible and report.order == [x, y]
        """

    @staticmethod
    def from_form_expr(text: str) -> Expr:
        """Parse a FORM right-hand side or a single expression definition."""

    @staticmethod
    def gluon_amplitude(
        kinematics: _HepModule.SpinorKinematics,
        order: Sequence[int],
        helicities: Sequence[_HelicityLike],
        references: Sequence[_SpinorPairInput[_SpinorReferenceScalar]] | None = None,
    ) -> _SpinorValue:
        """Evaluate a color-ordered gluon tree amplitude in the Parke-Taylor convention.

        Parameters
        ----------
        kinematics : SpinorKinematics
            Validated on-shell, momentum-conserving external legs.
        order : sequence of int
            Cyclic color order, a permutation of the zero-based leg labels.
        helicities : sequence of int or str
            One helicity per leg: ``+1`` or ``"+"`` for plus, ``-1`` or ``"-"`` for minus.
        references : sequence of spinor pairs or None, optional
            Optional reference spinor pair for every leg, in leg-label order and in
            the same scalar domain as the point. ``None`` selects nonsingular references.

        Returns
        -------
        complex, Fraction, or int
            Color-ordered amplitude divided by ``i * g**(n - 2)``, in the scalar
            domain of the point.
        """

    @staticmethod
    def gluon_gauge_invariant(
        kinematics: _HepModule.SpinorKinematics,
        order: Sequence[int],
        helicities: Sequence[_HelicityLike],
        first: Sequence[_SpinorPairInput[_SpinorReferenceScalar]],
        second: Sequence[_SpinorPairInput[_SpinorReferenceScalar]],
        tolerance: _HepRealInput = 1e-10,
    ) -> bool:
        """Compare a gluon amplitude using two sets of gauge references.

        Parameters
        ----------
        kinematics : SpinorKinematics
            Validated kinematic point at which to compare the amplitudes.
        order : sequence of int
            Cyclic color order, a permutation of the zero-based leg labels.
        helicities : sequence of int or str
            One helicity per leg: ``+1`` or ``"+"`` for plus, ``-1`` or ``"-"`` for minus.
        first, second : sequence of spinor pairs
            Two choices of reference spinors, with one pair per leg in each set.
            Components must be in the point's scalar domain.
        tolerance : float, optional
            Finite nonnegative tolerance. For complex amplitudes ``a`` and ``b``,
            the comparison uses ``tolerance * max(1, abs(a), abs(b))``.

        Returns
        -------
        bool
            Whether the two amplitudes agree. Exact rational and modular results are
            compared for equality.
        """

    @staticmethod
    def integrate_cross_section(
        generator: _HepModule.Rambo | _HepModule.BreitWignerChannel,
        matrix_element: _PhaseSpaceMeasure,
        samples: int = 10000,
        seed: int = 0,
        incoming_masses: Sequence[_HepRealInput] = (0.0, 0.0),
        symmetry_factor: int = 1,
        observables: Sequence[_PhaseSpaceObservable] | None = None,
    ) -> _HepModule.CrossSection:
        """Integrate a spin- and color-averaged squared matrix element.

        Parameters
        ----------
        generator : Rambo or BreitWignerChannel
            Generator of weighted final-state events.
        matrix_element : callable
            Maps a ``PhaseSpacePoint`` to a finite nonnegative squared amplitude.
            Return zero to reject an event.
        samples : int, optional
            Number of Monte Carlo samples; at least two.
        seed : int, optional
            Unsigned 64-bit sampling seed.
        incoming_masses : sequence of float, optional
            Exactly two finite nonnegative masses for the incoming legs.
            Their sum must be below the center-of-mass energy.
        symmetry_factor : int, optional
            Positive divisor for identical final-state particles.
        observables : sequence of tuple or None, optional
            Each tuple pairs histogram bin edges with a callable returning an
            observable value for a ``PhaseSpacePoint``.

        Returns
        -------
        CrossSection
            Flux-normalized cross section, its Monte Carlo standard error, and
            histograms in observable order.

        Notes
        -----
        Callbacks may run on worker threads in unspecified order. Observables
        are evaluated only for events with a positive contribution.
        """

    @staticmethod
    def integrate_graph_period(
        graph: _HepModule.FeynmanGraph,
        dimension: int = 4,
        check_divergences: bool = True,
        *,
        max_convergence_parameters: int | None = None,
        max_convergence_states: int | None = None,
    ) -> Expr:
        """Integrate a scalar Feynman graph with unit propagator powers.

        Parameters
        ----------
        graph : FeynmanGraph
            Graph supplying the Symanzik polynomials and any configured cuts.
        dimension : int, optional
            Positive even spacetime dimension; defaults to four.
        check_divergences : bool, optional
            Check for uncanceled endpoint divergences.

        Returns
        -------
        Expr
            Exact graph period, or the projective residue if the overall
            Schwinger scale is logarithmically divergent.

        Notes
        -----
        The normalization is d^Dk / π^(D/2) for each loop. Multi-leg cut
        invariants are formal symbols unless supplied by the graph.

        Examples
        --------
        >>> from symrs import func, hep
        >>> graph = hep.FeynmanGraph.from_edges(2, [(0, 1, 1), (0, 1, 2)], [])
        >>> assert hep.integrate_graph_period(graph, dimension=2) == func("Log", 2)
        >>> assert hep.integrate_graph_period(graph) == 1
        """

    @staticmethod
    def integrate_parametric(
        expr: ExprLike,
        vars: Iterable[SymbolLike],
        check_divergences: bool = True,
        *,
        max_weight: int | None = None,
        rationalize: bool = False,
    ) -> Expr:
        """Set the last variable to one and integrate the remaining variables in the given order.

        Parameters
        ----------
        expr : ExprLike
            Rational-function combination of hyperlogarithms.
        vars : iterable of SymbolLike
            Ordered variables: the last is fixed to one, and each preceding
            variable is integrated from zero to infinity.
        check_divergences : bool, optional
            Check for uncanceled endpoint divergences.
        max_weight : int or None, optional
            Limit on hyperlogarithm weight; None uses the default.
        rationalize : bool, optional
            Attempt to rationalize supported quadratic roots before integration.

        Returns
        -------
        Expr
            Exact integrated expression on the Euclidean branch.

        Notes
        -----
        The Cheng-Wu projection is valid for a projective integral when the
        integrand is homogeneous of degree minus the number of variables.
        Homogeneity is not checked.

        Examples
        --------
        >>> from symrs import S, hep
        >>> x, y = S("x", "y")
        >>> assert hep.integrate_parametric((x + y) ** -2, [x, y]) == 1
        """

    @staticmethod
    def integrate_parametric_auto(
        expr: ExprLike,
        vars: Iterable[SymbolLike],
        check_divergences: bool = True,
        *,
        max_weight: int | None = None,
        rationalize: bool = False,
    ) -> Expr:
        """Fix the last variable to one and integrate the remaining variables in a certified linear order.

        Parameters
        ----------
        expr : ExprLike
            Rational-function combination of hyperlogarithms.
        vars : iterable of SymbolLike
            Variables to project and integrate; the last is fixed to one.
        check_divergences : bool, optional
            Check for uncanceled endpoint divergences.
        max_weight : int or None, optional
            Limit on hyperlogarithm weight; None uses the default.
        rationalize : bool, optional
            Attempt to rationalize supported quadratic roots before integration.

        Returns
        -------
        Expr
            Exact integrated expression on the Euclidean branch.

        Notes
        -----
        The Cheng-Wu projection is valid for a projective integral when the
        integrand is homogeneous of degree minus the number of variables.
        Homogeneity is not checked.
        The certificate covers the polynomial alphabet, not convergence or
        the contour.

        Examples
        --------
        >>> from symrs import S, func, hep
        >>> x, y, z = S("x", "y", "z")
        >>> integrand = z / (x * z + (y + z) * (y + 2 * z)) ** 2
        >>> assert hep.integrate_parametric_auto(integrand, [y, x, z]) == func("Log", 2)
        """

    @staticmethod
    def integrate_zero_to_infinity(
        expr: ExprLike,
        var: SymbolLike,
        check_divergences: bool = True,
        *,
        max_weight: int | None = None,
        rationalize: bool = False,
    ) -> Expr:
        """Integrate a rational-function combination of hyperlogarithms from zero to infinity.

        Parameters
        ----------
        expr : ExprLike
            Integrand using G(a1, ..., aw, x) for a word at x or Log of positive
            rational functions with linear factors. Rational denominators must
            factor linearly over any remaining parameters.
        var : SymbolLike
            Integration variable.
        check_divergences : bool, optional
            Check for uncanceled endpoint divergences.
        max_weight : int or None, optional
            Limit on hyperlogarithm weight; None uses the default.
        rationalize : bool, optional
            Attempt to rationalize supported quadratic roots before integration.

        Returns
        -------
        Expr
            Exact integral on the Euclidean branch.

        Notes
        -----
        Keep letters and poles off the integration path. Rational-function
        simplification cancels removable singularities and does not preserve
        input domain predicates.

        Examples
        --------
        >>> from symrs import S, func, hep
        >>> x = S("x")
        >>> integrand = func("G", -1, x) / (1 + x) ** 2
        >>> assert hep.integrate_zero_to_infinity(integrand, x) == 1
        """

    @staticmethod
    def kite_period(
        rho: ExprLike, m1_sq: ExprLike | None = 0, m2_sq: ExprLike | None = 0
    ) -> Expr:
        """Evaluate the finite four-dimensional scalar kite period at Euclidean momentum.

        Parameters
        ----------
        rho : int, Fraction or float
            Positive Euclidean external momentum squared.
        m1_sq, m2_sq : int, Fraction, float or None, optional
            Nonnegative squared masses on the two adjacent potentially massive
            lines. Each defaults to zero; None also denotes zero.

        Returns
        -------
        Expr
            Exact period for unit powers and the measure d^4k d^4l / π^4.

        Notes
        -----
        Floating-point inputs are converted to their exact rational values.

        Examples
        --------
        >>> from symrs import func, hep
        >>> assert hep.kite_period(2) == 3 * func("Zeta", 3)
        """

    @staticmethod
    def landau_singularities(
        symanzik: _HepModule.SymanzikPolynomials,
        *,
        max_supports: int | None = None,
        max_projections: int | None = None,
        max_steps: int | None = None,
        timeout_ms: int | None = None,
    ) -> list[_HepModule.LandauSingularity]:
        """List the proper algebraic Landau loci of a graph.

        Parameters
        ----------
        symanzik : SymanzikPolynomials
            Unspecialized graph polynomials defining the Landau equations.

        Returns
        -------
        list[LandauSingularity]
            Defining equations and parameter support for each locus.

        Notes
        -----
        The algebraic calculation does not check reality, positivity, or whether
        a locus lies on the physical sheet.
        """

    @staticmethod
    def lee_pomeransky_polynomial(symanzik: _HepModule.SymanzikPolynomials) -> Expr:
        """Return the unspecialized Lee-Pomeransky polynomial ``G = U + F``.

        Parameters
        ----------
        symanzik : SymanzikPolynomials
            First and second Symanzik polynomials of the graph.

        Returns
        -------
        Expr
            Sum of the first and second Symanzik polynomials.
        """

    @staticmethod
    def mandelstam_bracket(i: int, j: int) -> _HepModule.BracketPolynomial:
        """Construct the massless Mandelstam invariant ``<ij>[ji]``.

        Parameters
        ----------
        i, j : int
            Zero-based leg labels.

        Returns
        -------
        BracketPolynomial
            Canonical exact polynomial for the bracket product.
        """

    @staticmethod
    def massless_phase_space_volume(s: _HepRealInput, n: int) -> float:
        """Compute the volume of labeled massless phase space.

        Parameters
        ----------
        s : float
            Positive finite squared center-of-mass energy.
        n : int
            Number of outgoing bodies, at least two.

        Returns
        -------
        float
            Lorentz-invariant phase-space volume without any identical-particle divisor.
        """

    @staticmethod
    def metric_tensor(
        first: str, second: str, dimension: int | str | None = None
    ) -> _HepModule.Tensor:
        """Construct an upper-index Lorentz metric tensor with a chosen dimension.

        Parameters
        ----------
        first : str
            First Lorentz index label.
        second : str
            Second Lorentz index label.
        dimension : int or str or None, optional
            Integer spacetime dimension or a symbol name; None uses symbolic d.

        Returns
        -------
        Tensor
            Metric factor whose contractions use the chosen spacetime dimension.

        Examples
        --------
        >>> from symrs import hep
        >>> upper = hep.metric_tensor("mu", "nu", dimension=4)
        >>> lower = hep.Tensor.metric("mu", "nu", "down")
        >>> assert (upper * lower).contract().scalar_value() == 4
        """

    @staticmethod
    def parse_fire_tables(text: str, family_index: int) -> _IbpSolutions:
        """Read exact FIRE ``.tables`` reductions for the indicated file family index.

        Returns
        -------
        dict
            Reduction targets mapped to master power tuples and exact coefficients.
        """

    @staticmethod
    def parse_kira_tables(text: str, family_name: str) -> _IbpSolutions:
        """Read exact Kira ``kira2math`` reductions for the named family.

        Returns
        -------
        dict
            Reduction targets mapped to master power tuples and exact coefficients.
        """

    @staticmethod
    def parke_taylor(
        order: Sequence[int], negative_helicities: Sequence[int]
    ) -> _HepModule.ParkeTaylorAmplitude:
        """Construct an exact color-ordered MHV tree amplitude at unit coupling.

        Parameters
        ----------
        order : sequence of int
            Cyclic order of three or more distinct zero-based external leg labels.
        negative_helicities : sequence of int
            Exactly two distinct negative-helicity leg labels from ``order``.

        Returns
        -------
        ParkeTaylorAmplitude
            The signed numerator and oriented denominator factors, with a formal
            overall ``i``.

        Notes
        -----
        At three points this angle-bracket expression applies to the complex
        MHV kinematic branch.
        """

    @staticmethod
    def polylog(weight: int, z: complex) -> complex:
        """Evaluate the principal polylogarithm Li_weight(z) numerically.

        Parameters
        ----------
        weight : int
            Polylogarithm order: 1, 2, 3, or 4 (lower half-plane cut for real z > 1).
        z : complex
            Complex argument.

        Returns
        -------
        complex
            Numerical value on the principal branch.

        Examples
        --------
        >>> from symrs import hep
        >>> from math import log
        >>> assert abs(hep.polylog(1, 0.5) - log(2)) < 1e-12
        """

    @staticmethod
    def quark_gluon_amplitude(
        kinematics: _HepModule.SpinorKinematics,
        order: Sequence[int],
        helicities: Sequence[_HelicityLike],
        references: Sequence[_SpinorPairInput[_SpinorReferenceScalar]] | None = None,
    ) -> _SpinorValue:
        """Evaluate a color-ordered tree amplitude with one massless quark line.

        Parameters
        ----------
        kinematics : SpinorKinematics
            Validated on-shell, momentum-conserving external legs.
        order : sequence of int
            Permutation of zero-based leg labels. The first and last labels are
            the outgoing quark and antiquark; the other labels are gluons.
        helicities : sequence of int or str
            One helicity per leg: ``+1`` or ``"+"`` for plus, ``-1`` or ``"-"`` for minus.
        references : sequence of spinor pairs or None, optional
            Optional reference spinor pair for every leg, in leg-label order and in
            the same scalar domain as the point. ``None`` selects nonsingular references.

        Returns
        -------
        complex, Fraction, or int
            Color-ordered amplitude divided by ``i * g**(n - 2)``, in the scalar
            domain of the point.
        """

    @staticmethod
    def read_lhef(text: str) -> tuple[_HepModule.LhefInit, list[_HepModule.LhefEvent]]:
        """Read nominal LHEF 3.0 initialization and event records from XML text.

        Notes
        -----
        Headers, comments and extensions are discarded; event groups are unsupported.
        """

    @staticmethod
    def square_angle_chain(
        left: int, momentum_legs: Sequence[int], right: int
    ) -> _HepModule.BracketPolynomial:
        """Expand a square-angle chain over a momentum sum.

        Parameters
        ----------
        left, right : int
            Zero-based labels of the external legs at the two ends of the chain.
        momentum_legs : sequence of int
            Zero-based leg labels summed to form the intermediate momentum.

        Returns
        -------
        BracketPolynomial
            Canonical polynomial for ``sum([left k] <k right>, k in momentum_legs)``.
        """

    @staticmethod
    def t_f() -> Expr:
        """Return the fundamental SU(Nc) Dynkin index in the normalization T_F = 1/2.

        Returns
        -------
        Expr
            Exact rational one half.

        Examples
        --------
        >>> from fractions import Fraction
        >>> from symrs import hep
        >>> assert hep.t_f() == Fraction(1, 2)
        """

    @staticmethod
    def tadpole_seed(
        mass_squared: complex, power: int, epsilon_order: int
    ) -> _HepModule.LaurentSeries:
        """Compute the one-loop massive vacuum Laurent expansion for a given propagator power.

        Parameters
        ----------
        mass_squared : complex
            Finite nonzero squared mass.
        power : int
            Propagator power from 1 to 128.
        epsilon_order : int
            Highest included regulator power.

        Returns
        -------
        LaurentSeries
            Double-precision expansion with the Minkowski sign convention and
            without exp(gamma_E * epsilon) normalization.

        Examples
        --------
        >>> from symrs import hep
        >>> seed = hep.tadpole_seed(2, 1, 0)
        >>> assert seed.min_power == -1 and seed.max_power == 0
        >>> assert seed.coefficient(-1) == 2
        """

    @staticmethod
    def tensor_to_form(tensor: _HepModule.Tensor) -> str:
        """Export a tensor as a FORM ``Local`` definition."""

    @staticmethod
    def to_form_expr(expression: Expr) -> str:
        """Export an exact expression as a FORM right-hand side."""

    @staticmethod
    def tree_amplitude_squared(
        process: _HepModule.Process, dimension: int | str | None = None
    ) -> Expr:
        """Compute the exact spin-, polarization-, and color-summed squared tree amplitude.

        Parameters
        ----------
        process : Process
            Process for which to generate tree diagrams.
        dimension : int or str or None, optional
            Integer spacetime dimension or a symbol name; None uses symbolic d.

        Returns
        -------
        Expr
            Squared amplitude with diagram interference, without averaging
            initial states.

        Examples
        --------
        >>> from symrs import S, hep
        >>> process = hep.Process(hep.Model.phi3(), ["phi", "phi"], ["phi", "phi"])
        >>> amplitude = hep.tree_amplitude_squared(process, dimension=4)
        >>> s, t, u, mass, coupling = S("s", "t", "u", "m_phi", "g_3")
        >>> assert abs(amplitude.eval_f64({s: 2, t: 3, u: 4, mass: 1, coupling: 1})
        ...            - (1 + 1 / 2 + 1 / 3) ** 2) < 1e-12
        """

    @staticmethod
    def write_lhef(init: _HepModule.LhefInit, events: Sequence[_HepModule.LhefEvent]) -> str:
        """Write nominal initialization and event records as LHEF 3.0 XML text."""

    @staticmethod
    def zeta_real(s: float) -> float:
        """Evaluate the Riemann zeta function at a nonnegative real argument other than one.

        Parameters
        ----------
        s : float
            Nonnegative real point; s = 1 is a pole.

        Returns
        -------
        float
            Numerical value of the zeta function.

        Examples
        --------
        >>> from symrs import hep
        >>> from math import pi
        >>> assert abs(hep.zeta_real(2) - pi ** 2 / 6) < 1e-12
        """

hep: _HepModule
_LorentzIndexLike = (
    _HepModule.Index | str | tuple[_LorentzSpace, str] | tuple[_LorentzSpace, str, _IndexPosition]
)

RationalLike = int | Fraction
ExprLike = Expr | RationalLike
_FlowMatrix = Matrix | Iterable[Iterable[ExprLike | float]]
_FrobeniusCoordinate = str | ExprLike | tuple[str | ExprLike, str | ExprLike]
SymbolLike = Expr | str
LimitTarget = (
    RationalLike
    | Expr
    | float
    | Literal["inf", "+inf", "-inf", "oo", "+oo", "-oo", "infinity", "+infinity", "-infinity"]
)
SolveDomain = _Reals | type[_Reals] | None
SolveResult = list[dict[Expr, Expr | RealRoot]]
_Extension = AlgebraicExtension | AlgebraicRoot | Expr
ExtensionLike = _Extension | Iterable[_Extension]
NumericValue = float | complex | ComplexFloat

_RealInput = RationalLike | Float | Decimal | SupportsFloat | str
_NumericInput = _RealInput | complex | ComplexFloat
_DomainChecks = Literal["strict", "runtime", "unchecked"]
_NativeMode = Literal["real", "complex"]
_PrintModeLike = PrintMode | str
_Inlining = Literal["auto", "always", "never"]
_AttributeLike = SymbolAttribute | str
_AttributesLike = SymbolAttributes | _AttributeLike | Iterable[_AttributeLike]

class _OdeFractionLike(Protocol):
    @property
    def numerator(self) -> SupportsIndex: ...
    @property
    def denominator(self) -> SupportsIndex: ...

_OdeScalar = ExprLike | str | _OdeFractionLike
_Comparison = Literal["<", "<=", ">", ">=", "==", "!="]
_SecondOrderKind = Literal[
    "constant",
    "constant_coefficients",
    "constant-coefficients",
    "cauchy_euler",
    "cauchy-euler",
    "euler",
]
_SolveEquations = ExprLike | Eq | Iterable[ExprLike | Eq]
_SolveVariables = SymbolLike | Iterable[SymbolLike]
_MatchRow = dict[str, Expr | tuple[int, ...] | dict[str, Expr]]

_ExprT = TypeVar("_ExprT", bound=Expr)
_ExprLikeT = TypeVar("_ExprLikeT", bound=ExprLike)
_IbpTargetT = TypeVar("_IbpTargetT", bound=_IntegralPowersInput)
_IbpMasterT = TypeVar("_IbpMasterT", bound=_IntegralPowersInput)
_IbpSpecializationT = TypeVar("_IbpSpecializationT", bound=ExprLike | float)
_SymbolT = TypeVar("_SymbolT", bound=SymbolLike)
_AttributeT = TypeVar("_AttributeT", bound=_AttributeLike)
_NumericInputT = TypeVar("_NumericInputT", bound=_NumericInput)
_FloatT = TypeVar("_FloatT", bound=float)
_KeyT = TypeVar("_KeyT")
_ValueT = TypeVar("_ValueT")

_MomentumLike = _HepModule.Momentum | str
_ColorIndexLike = _HepModule.Index | str | tuple[str, str]
_DiracElementLike = (
    _HepModule.Momentum | _HepModule.Index | str | tuple[str, str] | tuple[str, str, str]
)

class _HepFractionLike(Protocol):
    @property
    def numerator(self) -> SupportsIndex: ...
    @property
    def denominator(self) -> SupportsIndex: ...

_HepRealInput = SupportsFloat | SupportsIndex
_HepComplexInput = complex | SupportsComplex | _HepRealInput
_HepRationalInput = SupportsIndex | _HepFractionLike
_BracketOperand = (
    _HepModule.AngleBracket
    | _HepModule.SquareBracket
    | _HepModule.BracketPolynomial
    | int
    | _HepFractionLike
)
_SpinorInputScalar = TypeVar("_SpinorInputScalar")
_SpinorPairInput = Sequence[Sequence[_SpinorInputScalar]]
_SpinorOutputScalar = TypeVar("_SpinorOutputScalar")
_SpinorMatrix = tuple[
    tuple[_SpinorOutputScalar, _SpinorOutputScalar],
    tuple[_SpinorOutputScalar, _SpinorOutputScalar],
]
_SpinorValue = complex | Fraction | int
_SpinorMatrixValue = _SpinorMatrix[complex] | _SpinorMatrix[Fraction] | _SpinorMatrix[int]
_SpinorReferenceScalar = _HepComplexInput | _HepRationalInput
_HelicityLike = SupportsIndex | Literal["+", "-"]
_PhaseSpaceMeasure = Callable[[_HepModule.PhaseSpacePoint], _HepRealInput]
_PhaseSpaceObservable = tuple[Sequence[_HepRealInput], _PhaseSpaceMeasure]

class _UfoParticleRecord(TypedDict):
    """An original UFO particle declaration or its generated antiparticle."""

    name: str
    anti_name: str
    pdg: int
    spin: int
    color: int
    mass: str
    width: str | None
    charge: Fraction | None
    texname: str | None
    antitexname: str | None
    line: str | None
    quantum_numbers: dict[str, Fraction]
    goldstone: bool

class _UfoParameterRecord(TypedDict):
    """A UFO parameter declaration, with its value retained as source text."""

    name: str
    nature: Literal["external", "internal"]
    kind: Literal["real", "complex"]
    value: str
    texname: str | None
    lhablock: str | None
    lhacode: list[int] | None

class _UfoCouplingRecord(TypedDict):
    """A UFO coupling declaration with its perturbative orders."""

    name: str
    value: str
    order: dict[str, int]

class _UfoLorentzRecord(TypedDict):
    """A UFO Lorentz declaration with its spin codes and source structure."""

    name: str
    spins: list[int]
    structure: str

class _UfoVertexRecord(TypedDict):
    """A UFO vertex declaration, with references normalized to binding names."""

    name: str
    particles: list[str]
    color: list[str]
    lorentz: list[str]
    couplings: dict[tuple[int, int], str]

class _UfoUnsupportedVertexRecord(TypedDict):
    """A preserved UFO vertex that cannot be evaluated."""

    vertex: str
    reason: str

_KinematicPointValueT = TypeVar("_KinematicPointValueT", bound=ExprLike | str)
_SectorKinematicsValueT = TypeVar("_SectorKinematicsValueT", bound=SupportsFloat | SupportsIndex)
_GoncharovIntegral = tuple[Expr, list[Expr], Expr]

class _LoopByLoopStage(TypedDict):
    """Describe a one-loop Gram projection in the loop-by-loop Baikov representation.

    Attributes
    ----------
    loop_index : int
        Zero-based index of the projected loop momentum.
    directions : list[list[Expr]]
        Coefficients of the projection directions in family loop-momentum order,
        followed by external-momentum order.
    polynomial : Expr
        Gram determinant with the projected momentum included.
    gram : Expr
        Gram determinant of the projection directions.
    polynomial_exponent : Expr
        Exponent of the Gram determinant including the projected momentum.
    gram_exponent : Expr
        Exponent of the Gram determinant of the projection directions.
    """

    loop_index: int
    directions: list[list[Expr]]
    polynomial: Expr
    gram: Expr
    polynomial_exponent: Expr
    gram_exponent: Expr

class _LoopByLoopIsp(TypedDict):
    """Describe a supplementary irreducible scalar-product coordinate.

    Attributes
    ----------
    loop_index : int
        Zero-based index of the loop momentum in the scalar product.
    direction : list[Expr]
        Coefficients of the other direction in family loop-momentum order,
        followed by external-momentum order.
    """

    loop_index: int
    direction: list[Expr]

# Native domain submodules.
_circuits: _SystemsModule
_clifford: _CliffordModule
_commutative: _CommutativeModule
_control: _MechanicsModule
_crnt: _SystemsModule
_crypto: _CryptoModule
_diffgeom: _DiffgeomModule
_dsp: _SystemsModule
_holonomic: _HolonomicModule
_lie: _LieModule
_mechanics: _MechanicsModule
_pde: _PdeDiscretizeModule
_quantum: _QuantumModule
_real_geometry: _RealGeometryModule
_sde: _SystemsModule
_sparse_ad: _MechanicsModule
_stats: _SystemsModule
_string: _StringModule
_amo_optics: _AmoOpticsModule
_ant: _AntModule
_condmat: _CondmatModule
_continuum: _ContinuumModule
_gravity: _GravityModule
_qft: _QftModule
_statmech: _StatmechModule
_bio: _BioModule
# Native namespaces include typed matrix expressions, certificates and spectral AD.
_ml: _MlModule
_logic: _LogicModule
_tcs: _TcsModule
_tensor: _TensorModule
_tensor_ir: _TensorIrModule
_topology: _TopologyModule
_units: _UnitsModule
_verify: _VerifyExtModule

class CancellationToken:
    """Thread-safe, one-shot flag for cancelling cooperative SymRS computations."""

    def __init__(self, /) -> None: ...
    def cancel(self, /) -> None: ...
    @property
    def is_cancelled(self, /) -> bool: ...
    def _repr_html_(self, /) -> str: ...

class CancelScope:
    """Context manager keeping a cooperative timeout or cancellation token active on this thread."""

    def __enter__(self, /) -> CancelScope: ...
    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object, /) -> bool: ...
    @property
    def is_cancelled(self, /) -> bool: ...

def _with_timeout(seconds: float, /) -> CancelScope: ...
def with_cancellation(token: CancellationToken, /) -> CancelScope: ...
def is_cancelled() -> bool: ...
