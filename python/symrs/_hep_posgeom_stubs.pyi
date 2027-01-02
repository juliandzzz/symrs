"""Type contracts for HEP geometry, graph renormalization, and elliptic periods."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction

from ._domain_stubs import _Scalar
from ._symrs import Expr, SymbolLike, _HepModule

class GrassmannianPoint:
    """Oriented maximal minors of a full-rank rational matrix."""

    def __init__(self, rows: Sequence[Sequence[_Scalar]]) -> None:
        """Construct a Grassmannian point from a matrix representative.

        Parameters
        ----------
        rows : Sequence[Sequence[_Scalar]]
            Full-row-rank rational matrix.
        """
    def plucker_minor(self, ordered_columns: Sequence[int]) -> Fraction | None:
        """Evaluate an oriented Plücker coordinate.

        Parameters
        ----------
        ordered_columns : Sequence[int]
            Zero-based columns in determinant order.

        Returns
        -------
        Fraction | None
            Signed minor, or None for a sequence with invalid length or indices.
        """
    def is_totally_positive(self) -> bool:
        """Check total positivity in the Grassmannian.

        Returns
        -------
        bool
            Whether every increasing maximal minor is positive.
        """
    def positroid_cell(self) -> PositroidCell:
        """Recover the positroid cell from its nonzero Plücker coordinates.

        Returns
        -------
        PositroidCell
            Cell of the totally nonnegative Grassmannian containing this point.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class PositroidCell:
    """Cell of the totally nonnegative Grassmannian."""

    @property
    def grassmann_necklace(self) -> list[list[int]]:
        """Return the cyclically minimal nonzero bases.

        Returns
        -------
        list[list[int]]
            Return the cyclically minimal nonzero bases.
        """
    @property
    def decorated_permutation(self) -> list[tuple[int, str]]:
        """Return images with ordinary, loop, or coloop decoration.

        Returns
        -------
        list[tuple[int, str]]
            Return images with ordinary, loop, or coloop decoration.
        """
    def is_in_closure_of(self, upper: PositroidCell) -> bool:
        """Check the positroid closure order.

        Parameters
        ----------
        upper : PositroidCell
            Cell whose closure is being tested.

        Returns
        -------
        bool
            Whether this cell lies in the closure of the upper cell.
        """
    def checks_plabic_labels(self, labels: Sequence[Sequence[int]]) -> bool:
        """Check the proposed plabic face labels.

        Parameters
        ----------
        labels : Sequence[Sequence[int]]
            Candidate face labels, including the boundary labels.

        Returns
        -------
        bool
            Whether the proposed labels satisfy weak separation and boundary conditions.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """
    def _repr_svg_(self) -> str | None:
        """Render the diagram for Jupyter.

        Returns
        -------
        str | None
            SVG markup or None when the diagram exceeds the display budget.
        """

class PluckerRelation:
    """Exact signed quadratic relation among maximal minors."""

    @property
    def terms(self) -> list[tuple[int, list[int], list[int]]]:
        """Return each sign and its two ordered column sets.

        Returns
        -------
        list[tuple[int, list[int], list[int]]]
            Return each sign and its two ordered column sets.
        """
    def evaluate(self, point: GrassmannianPoint) -> Fraction | None:
        """Evaluate the quadratic relation on the point.

        Parameters
        ----------
        point : GrassmannianPoint
            Grassmannian point of compatible dimensions.

        Returns
        -------
        Fraction | None
            Exact residual or None if indices do not fit the point.
        """
    def _repr_latex_(self) -> str:
        """Render the symbolic object for Jupyter.

        Returns
        -------
        str
            Inline TeX markup for the object.
        """

class ProjectiveSimplex:
    """Positive-orientation simplex in the projective affine chart."""

    def __init__(self, vertices: Sequence[Sequence[_Scalar]]) -> None:
        """Construct the projective simplex from affine vertices.

        Parameters
        ----------
        vertices : Sequence[Sequence[_Scalar]]
            Affinely independent rational vertices.
        """
    def canonical_form(self, coordinates: Sequence[_Scalar]) -> Expr:
        """Calculate the simplex canonical form coefficient.

        Parameters
        ----------
        coordinates : Sequence[_Scalar]
            Homogeneous coordinates, including the zeroth coordinate.

        Returns
        -------
        Expr
            Coefficient of the oriented projective top form.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class ProjectivePolygon:
    """Strictly convex oriented polygon in an affine chart."""

    def __init__(self, vertices: Sequence[Sequence[_Scalar]]) -> None:
        """Validate the ordered convex boundary.

        Parameters
        ----------
        vertices : Sequence[Sequence[_Scalar]]
            Counterclockwise rational planar vertices.
        """
    def canonical_form_by_fan(self, anchor: int, coordinates: Sequence[_Scalar]) -> Expr:
        """Compute the canonical form by fan triangulation.

        Parameters
        ----------
        anchor : int
            Zero-based fan triangulation vertex.
        coordinates : Sequence[_Scalar]
            Three homogeneous rational coordinates.

        Returns
        -------
        Expr
            Canonical form coefficient computed by summing the fan.
        """
    def canonical_form_by_dual(self, coordinates: Sequence[_Scalar]) -> Expr:
        """Compute the canonical form by polar dual volume.

        Parameters
        ----------
        coordinates : Sequence[_Scalar]
            Three homogeneous rational coordinates.

        Returns
        -------
        Expr
            Canonical form coefficient from dual volume.
        """
    def edge_residue(self, edge: int, u: _Scalar) -> Expr:
        """Evaluate the residue on a boundary edge.

        Parameters
        ----------
        edge : int
            Zero-based boundary edge index.
        u : _Scalar
            Parameter for affine interpolation along the edge.

        Returns
        -------
        Expr
            Coefficient of the oriented interval form along the edge.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class RationalOneForm:
    """A rational coefficient times the variable differential."""

    def __init__(self, numerator: Sequence[_Scalar], denominator: Sequence[_Scalar]) -> None:
        """Reduce a rational one-form coefficient.

        Parameters
        ----------
        numerator : Sequence[_Scalar]
            Numerator coefficients in ascending degree order.
        denominator : Sequence[_Scalar]
            Nonzero denominator coefficients in ascending degree order.
        """
    def evaluate_coefficient(self, x: _Scalar) -> Fraction | None:
        """Evaluate the rational coefficient.

        Parameters
        ----------
        x : _Scalar
            Exact rational evaluation point.

        Returns
        -------
        Fraction | None
            Value of the coefficient, or None at a pole.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class LogarithmicTwist:
    """A rational logarithmic twist with nonresonant residues."""

    def __init__(self, residues: Sequence[tuple[_Scalar, _Scalar]]) -> None:
        """Construct a twist and check nonresonance, including at infinity.

        Parameters
        ----------
        residues : Sequence[tuple[_Scalar, _Scalar]]
            Pairs of distinct rational poles and nonintegral residues.
        """
    def intersection(self, left: RationalOneForm, right: RationalOneForm) -> Fraction:
        """Evaluate the one-dimensional twisted de Rham pairing.

        Parameters
        ----------
        left : RationalOneForm
            Form for the positive twist.
        right : RationalOneForm
            Form for the negative twist.

        Returns
        -------
        Fraction
            Exact twisted intersection number.
        """
    def covariant_derivative(self, numerator: Sequence[_Scalar], denominator: Sequence[_Scalar]) -> RationalOneForm:
        """Apply d plus the logarithmic twist to a rational function.

        Parameters
        ----------
        numerator : Sequence[_Scalar]
            Numerator polynomial coefficients.
        denominator : Sequence[_Scalar]
            Denominator polynomial coefficients.

        Returns
        -------
        RationalOneForm
            Twisted covariant derivative of the rational function.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class CoupledTwist2D:
    """The twist ``u = ∏ P_i(z1, z2)**alpha_i`` over the rationals."""

    def __init__(
        self, z1: Expr | str, z2: Expr | str, factors: Sequence[tuple[_Scalar, _Scalar]]
    ) -> None:
        """Specify the fiber coordinate, base coordinate, and polynomial/exponent pairs."""
    def dual(self) -> CoupledTwist2D:
        """Return the twist with every exponent negated."""
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...

class GaussManinFibration:
    """Exact recursive intersections of rational two-forms over ``Q(z2)``."""

    def __init__(self, twist: CoupledTwist2D) -> None:
        """Construct the fiber basis and connections for a fiber-nonresonant twist."""
    @property
    def fiber_rank(self) -> int:
        """Dimension of the generic fiber cohomology."""
    def fiber_intersection_matrix(self) -> list[list[Expr]]:
        """Return the fiber pairing matrix C in the monomial logarithmic basis."""
    def gauss_manin_connection(self, dual: bool = False) -> list[list[Expr]]:
        """Return the connection in row convention; ``dual=True`` uses the reciprocal twist."""
    def intersection_number(self, left: _Scalar, right: _Scalar) -> Fraction | Expr:
        """Pair the given coefficients of ``dz1 ∧ dz2`` by local residues."""
    def verify_connection_compatibility(self) -> bool:
        """Check ``dC/dz2 = Omega C + C (Omega_dual)^T`` exactly."""
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...

class AffineBetaFibration:
    """Two-dimensional logarithmic fibration with two moving affine poles."""

    def __init__(self, base: LogarithmicTwist, left: Sequence[_Scalar], right: Sequence[_Scalar], residues: Sequence[_Scalar]) -> None:
        """Construct the normalized fiber and induced base twist.

        Parameters
        ----------
        base : LogarithmicTwist
            Base twist before including the moving fiber gap.
        left : Sequence[_Scalar]
            Constant and slope of the left fiber pole.
        right : Sequence[_Scalar]
            Constant and slope of the right fiber pole.
        residues : Sequence[_Scalar]
            Left and right fiber residues.
        """
    def fiber_coordinate(self, x: _Scalar, y: _Scalar) -> Expr:
        """Map to the fixed poles at zero and one.

        Parameters
        ----------
        x : _Scalar
            Base coordinate.
        y : _Scalar
            Original fiber coordinate.

        Returns
        -------
        Expr
            Normalized coordinate (y - left(x)) / (right(x) - left(x)).
        """
    def intersection(self, left: Sequence[tuple[RationalOneForm, RationalOneForm]], right: Sequence[tuple[RationalOneForm, RationalOneForm]]) -> Fraction:
        """Pair sums of base/fiber product forms in the normalized chart.

        Parameters
        ----------
        left : Sequence[tuple[RationalOneForm, RationalOneForm]]
            Base and fiber product terms for the positive twist.
        right : Sequence[tuple[RationalOneForm, RationalOneForm]]
            Base and fiber product terms for the negative twist.

        Returns
        -------
        Fraction
            Exact twisted intersection number.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

def plucker_relations(rank: int, columns: int) -> list[PluckerRelation]:
    """Generate general Plücker relations for the Grassmannian.

    Parameters
    ----------
    rank : int
        Dimension of the row plane.
    columns : int
        Dimension of the ambient space.

    Returns
    -------
    list[PluckerRelation]
        Nontrivial quadratic Plücker relations.
    """

def three_term_plucker_relations(rank: int, columns: int) -> list[PluckerRelation]:
    """Generate three-term Plücker relations for the Grassmannian.

    Parameters
    ----------
    rank : int
        Dimension of the row plane.
    columns : int
        Dimension of the ambient space.

    Returns
    -------
    list[PluckerRelation]
        Three-term quadratic Plücker relations.
    """

def triangulated_canonical_form(simplices: Sequence[ProjectiveSimplex], coordinates: Sequence[_Scalar]) -> Expr:
    """Compute a triangulated canonical form.

    Parameters
    ----------
    simplices : Sequence[ProjectiveSimplex]
        Oriented simplex decomposition.
    coordinates : Sequence[_Scalar]
        Common homogeneous coordinates.

    Returns
    -------
    Expr
        Sum of canonical coefficients with spurious poles canceled.
    """

def polar_volume_canonical_form(inward_facets: Sequence[Sequence[_Scalar]], dual_boundary_simplices: Sequence[Sequence[int]], coordinates: Sequence[_Scalar]) -> Expr:
    """Compute the polar-dual canonical form.

    Parameters
    ----------
    inward_facets : Sequence[Sequence[_Scalar]]
        Inward facet covectors.
    dual_boundary_simplices : Sequence[Sequence[int]]
        Oriented simplicial boundary in dual facet-index order.
    coordinates : Sequence[_Scalar]
        Homogeneous coordinates.

    Returns
    -------
    Expr
        Canonical coefficient from the dual volume.
    """

def product_twisted_intersection(base: LogarithmicTwist, fiber: LogarithmicTwist, left: Sequence[tuple[RationalOneForm, RationalOneForm]], right: Sequence[tuple[RationalOneForm, RationalOneForm]]) -> Fraction:
    """Evaluate the product twisted de Rham pairing.

    Parameters
    ----------
    base : LogarithmicTwist
        Logarithmic twist in the base variable.
    fiber : LogarithmicTwist
        Logarithmic twist in the fiber variable.
    left : Sequence[tuple[RationalOneForm, RationalOneForm]]
        Product terms for the positive twist.
    right : Sequence[tuple[RationalOneForm, RationalOneForm]]
        Product terms for the negative twist.

    Returns
    -------
    Fraction
        Bilinear sum of base and fiber intersection products.
    """

_LaurentSeries = dict[int, Expr]
_FeynmanGraph = _HepModule.FeynmanGraph
_GraphFactor = tuple[_FeynmanGraph, dict[int, int]]

def feynman_coproduct(
    graph: _FeynmanGraph, *, dimension: int = 4
) -> list[tuple[Fraction, list[_GraphFactor], list[_GraphFactor]]]:
    """Return exact coproduct terms; an empty factor list means the unit."""
    ...

def zimmermann_forests(graph: _FeynmanGraph, *, dimension: int = 4) -> list[list[list[int]]]:
    """Return UV forests as sets of nested or disjoint parent edge subsets."""
    ...

def graph_minimal_subtraction(
    graph: _FeynmanGraph,
    bare: Callable[[_FeynmanGraph, dict[int, int]], Mapping[int, _Scalar]],
    *,
    dimension: int = 4,
    weights: Mapping[SymbolLike, int] | None = None,
) -> tuple[_LaurentSeries, _LaurentSeries, _LaurentSeries, str | None]:
    """Return preparation, counterterm, renormalized series, and a locality diagnostic (None on success)."""
    ...

class PicardFuchsOperator:
    """Exact rational or algebraic coefficients in ascending derivative order."""

    def __init__(self, variable: SymbolLike, coefficients: Sequence[_Scalar]) -> None: ...
    @property
    def variable(self) -> Expr: ...
    @property
    def coefficients(self) -> tuple[Expr, ...]: ...
    @property
    def order(self) -> int: ...
    def singular_points(self) -> list[Expr]:
        """Distinct finite poles after dividing by the leading derivative coefficient."""
    def indicial_polynomial(
        self, center: _Scalar | None, *, max_input_degree: int | None = None
    ) -> list[Fraction | Expr]: ...
    def frobenius(
        self,
        center: _Scalar | None,
        order: int,
        *,
        max_order: int | None = None,
        max_input_degree: int | None = None,
    ) -> FrobeniusBasis: ...
    def analytic_solution(
        self,
        center: _Scalar,
        source: _Scalar,
        constant: _Scalar,
        order: int,
        *,
        max_order: int | None = None,
        max_input_degree: int | None = None,
    ) -> FrobeniusSeries: ...
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class FrobeniusBasis:
    """Local homogeneous periods with an explicit repeated-root log flag."""

    @property
    def first(self) -> FrobeniusSeries: ...
    @property
    def second(self) -> FrobeniusSeries: ...
    @property
    def solutions(self) -> list[FrobeniusSeries]: ...
    @property
    def is_logarithmic(self) -> bool: ...
    def nome(self, scale: _Scalar) -> list[Fraction | Expr]: ...
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class FrobeniusSeries:
    """A rational exponent and a finite vector of exact series coefficients."""

    @property
    def exponent(self) -> Fraction: ...
    @property
    def coefficients(self) -> list[Fraction | Expr]: ...
    @property
    def log_coefficients(self) -> list[list[Fraction | Expr]]: ...
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class QuarticPeriods:
    """Complete elliptic periods pulled back from a family of four ordered roots."""

    def __init__(self, variable: SymbolLike, roots: Sequence[_Scalar]) -> None: ...
    @property
    def parameter(self) -> Expr: ...
    @property
    def radicand(self) -> Expr: ...
    def complete_periods(self) -> tuple[Expr, Expr]: ...
    def operator(self) -> PicardFuchsOperator: ...
    def wronskian_over_pi(self) -> Expr: ...
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class EqualMassSunrise:
    """Dimensionally regulated equal-mass sunrise in the variable s=p²/m²."""

    def __init__(self, variable: SymbolLike, regulator: SymbolLike) -> None: ...
    @property
    def operator(self) -> PicardFuchsOperator: ...
    @property
    def regulator(self) -> Expr: ...
    @property
    def normalized_source(self) -> Fraction: ...
    def at_epsilon(self, epsilon: _Scalar) -> PicardFuchsOperator: ...
    @staticmethod
    def periods_d2(variable: SymbolLike) -> QuarticPeriods: ...
    def regulated_frobenius(
        self, center: _Scalar | None, order: int, *, max_order: int | None = None
    ) -> tuple[RegulatedFrobeniusSeries, RegulatedFrobeniusSeries]: ...
    def regulated_particular_at_zero(
        self, order: int, *, max_order: int | None = None
    ) -> RegulatedFrobeniusSeries: ...
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class UnequalMassSunrise:
    """Two-loop unequal-mass sunrise in D = 2 with Picard-Fuchs operator and Weierstrass invariants."""

    def __init__(self, variable: SymbolLike, masses: Sequence[_Scalar]) -> None: ...
    @property
    def operator(self) -> PicardFuchsOperator: ...
    def periods_d2(self, variable: SymbolLike) -> QuarticPeriods: ...
    def weierstrass_coefficients(self, point: _Scalar) -> list[Fraction]: ...
    def j_invariant(self, point: _Scalar) -> Fraction: ...
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class RegulatedFrobeniusSeries:
    """A Frobenius seed whose exponent and coefficients depend exactly on the regulator."""

    @property
    def exponent(self) -> Expr: ...
    @property
    def coefficients(self) -> list[Expr]: ...
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
