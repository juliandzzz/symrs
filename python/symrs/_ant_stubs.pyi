"""Type contracts for computational algebraic number theory."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Literal, Protocol

from . import _ant_stubs as _types
from ._symrs import Expr

_Rational = int | Fraction
_PointInput = tuple[_Rational, _Rational] | None
_Point = tuple[Fraction, Fraction] | None
_DescentEntry = tuple[int, str, tuple[int, int, int] | None, tuple[int, int] | None]

class NumberField:
    """A rational number field together with its maximal order.

    The generator is the residue of t. Integral basis rows are expressed in the power basis.

    Parameters
    ----------
    polynomial : Sequence[int]
        Monic irreducible integer polynomial in ascending degree order.
    """

    def __init__(self, polynomial: Sequence[_Rational]) -> None:
        """Construct a maximal order by Round 2.

        Parameters
        ----------
        polynomial : Sequence[int]
            Monic irreducible integer polynomial in ascending degree order.
        """

    @property
    def polynomial(self) -> list[int]:
        """Return the defining polynomial in ascending degree order."""

    @property
    def degree(self) -> int:
        """Return the dimension over Q."""

    @property
    def signature(self) -> tuple[int, int]:
        """Return the real places and conjugate pairs of complex places."""

    @property
    def discriminant(self) -> int:
        """Return the signed discriminant of the maximal order."""

    @property
    def index(self) -> int:
        """Return the index of the power order in the maximal order."""

    @property
    def integral_basis(self) -> list[list[Fraction]]:
        """Return the maximal order basis in ascending power coordinates."""

    @property
    def generator(self) -> NumberFieldElement:
        """Return the distinguished generator."""

    def element(self, coefficients: Sequence[_Rational]) -> NumberFieldElement:
        """Reduce a polynomial in the field generator.

        Parameters
        ----------
        coefficients : Sequence[_Rational]
            Coefficients in ascending degree order.

        Returns
        -------
        NumberFieldElement
            An element in reduced power coordinates.
        """

    def integral_element(self, coefficients: Sequence[int]) -> NumberFieldElement:
        """Form an element in the integral basis.

        Parameters
        ----------
        coefficients : Sequence[int]
            One integer coordinate per integral basis vector.

        Returns
        -------
        NumberFieldElement
            The element in the power basis.
        """

    def integral_coordinates(self, element: NumberFieldElement) -> list[int]:
        """Express an integral element in the integral basis.

        Parameters
        ----------
        element : NumberFieldElement
            An integral element of this field.

        Returns
        -------
        list[int]
            Coordinates in basis order. A nonintegral element is rejected.
        """

    def prime_decomposition(self, prime: int) -> PrimeDecomposition:
        """Factor a rational prime in the maximal order.

        Parameters
        ----------
        prime : int
            A rational prime.

        Returns
        -------
        PrimeDecomposition
            Prime ideal factors and their splitting invariants.
        """

    def class_group(self) -> ClassGroup:
        """Compute the ideal class group.

        Returns
        -------
        ClassGroup
            Certified invariant factors, subject to the native search bounds.
        """

    @property
    def unit_rank(self) -> int:
        """Return the Dirichlet unit rank, including unsupported generator cases."""

    def unit_group(self) -> UnitGroup:
        """Compute the unit group for Q, quadratic, or mixed-signature cubic fields.

        Returns
        -------
        UnitGroup
            Exact generators for torsion and the free part.
        """

    def _repr_latex_(self) -> str:
        """Render the mathematical object as notebook LaTeX."""

class NumberFieldElement:
    """An exact element of a fixed number-field presentation.

    Arithmetic requires operands from the same presentation.
    """

    @property
    def field(self) -> NumberField:
        """Return the underlying field presentation."""

    @property
    def coefficients(self) -> list[Fraction]:
        """Return the reduced ascending power coordinates."""

    def norm(self) -> Fraction:
        """Compute the signed field norm.

        Returns
        -------
        Fraction
            Determinant of the multiplication operator.
        """

    def trace(self) -> Fraction:
        """Compute the field trace.

        Returns
        -------
        Fraction
            Trace of the multiplication operator.
        """

    def __add__(self, other: NumberFieldElement) -> NumberFieldElement:
        """Add two field elements.

        Parameters
        ----------
        other : NumberFieldElement
            An element of the same field.

        Returns
        -------
        NumberFieldElement
            Their sum.
        """

    def __sub__(self, other: NumberFieldElement) -> NumberFieldElement:
        """Subtract two field elements.

        Parameters
        ----------
        other : NumberFieldElement
            An element of the same field.

        Returns
        -------
        NumberFieldElement
            Their difference.
        """

    def __mul__(self, other: NumberFieldElement) -> NumberFieldElement:
        """Multiply two field elements.

        Parameters
        ----------
        other : NumberFieldElement
            An element of the same field.

        Returns
        -------
        NumberFieldElement
            Their product.
        """

    def __truediv__(self, other: NumberFieldElement) -> NumberFieldElement:
        """Divide two field elements.

        Parameters
        ----------
        other : NumberFieldElement
            A nonzero element of the same field.

        Returns
        -------
        NumberFieldElement
            Their quotient.
        """

    def inverse(self) -> NumberFieldElement:
        """Invert a nonzero element.

        Returns
        -------
        NumberFieldElement
            The multiplicative inverse.
        """

    def _repr_latex_(self) -> str:
        """Render the mathematical object as notebook LaTeX."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class PrimeDecomposition:
    """The factorization of a rational prime in a maximal order."""

    @property
    def prime(self) -> int:
        """Return the rational prime."""

    @property
    def factors(self) -> list[tuple[int, int, int]]:
        """Return (ramification index, residue degree, ideal norm) for each factor."""

    @property
    def ideal_bases(self) -> list[list[list[int]]]:
        """Return the row Hermite bases in maximal-order coordinates."""

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class ClassGroup:
    """The finite ideal class group of a maximal order."""

    @property
    def invariant_factors(self) -> list[int]:
        """Return the invariant factors greater than one in divisibility order."""

    @property
    def class_number(self) -> int:
        """Return the product of the invariant factors, or one for the trivial group."""

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class UnitGroup:
    """A Dirichlet unit group with generators for roots of unity and the free part."""

    @property
    def rank(self) -> int:
        """Return the number of fundamental units."""

    @property
    def torsion_order(self) -> int:
        """Return the order of the roots-of-unity subgroup."""

    @property
    def torsion_generator(self) -> NumberFieldElement:
        """Return a generator of the roots of unity."""

    @property
    def fundamental_units(self) -> list[NumberFieldElement]:
        """Return a basis modulo roots of unity."""

    def regulator(self, bits: int = 53) -> Fraction:
        """Approximate the regulator at the specified binary precision.

        Parameters
        ----------
        bits : int
            Working binary precision.

        Returns
        -------
        Fraction
            The dyadic numerical approximation, not an enclosure or a rounding certificate.
        """

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class Qp:
    """A p-adic field with bounded finite-precision arithmetic.

    Parameters
    ----------
    prime : int
        A rational prime.
    """

    def __init__(self, prime: int) -> None:
        """Validate the prime and construct the field.

        Parameters
        ----------
        prime : int
            A rational prime.
        """

    @property
    def prime(self) -> int:
        """Return the residue characteristic."""

    def __call__(self, value: _Rational, digits: int = 20) -> PadicNumber:
        """Round an exact rational to a p-adic ball.

        Parameters
        ----------
        value : int or Fraction
            The exact input rational.
        digits : int
            Requested number of p-adic digits.

        Returns
        -------
        PadicNumber
            An approximation with up to the requested significant digits; zero stays exact.
        """

    def residue_ball(self, residue: int, offset: int = 0, digits: int = 20) -> PadicNumber:
        """Construct p**offset * residue + O(p**(offset + digits)).

        Parameters
        ----------
        residue : int
            A residue at the given scale.
        offset : int
            The scale exponent.
        digits : int
            Requested number of p-adic digits.

        Returns
        -------
        PadicNumber
            The normalized ball.
        """

    def hensel_lift_root(self, polynomial: Sequence[int], seed: int, digits: int) -> PadicNumber:
        """Lift a root seed satisfying the Hensel convergence criterion.

        Parameters
        ----------
        polynomial : Sequence[int]
            Coefficients in ascending degree order.
        seed : int
            An integer near the root, with v_p(f(seed)) > 2 v_p(f'(seed)).
        digits : int
            Requested absolute precision exponent.

        Returns
        -------
        PadicNumber
            The unique lifted root ball certified by the seed.
        """

    def hensel_lift_factors(
        self,
        polynomial: Sequence[int],
        monic: Sequence[int],
        complement: Sequence[int],
        digits: int,
    ) -> tuple[list[int], list[int]]:
        """Lift a supplied two-factor coprime factorization modulo p.

        Parameters
        ----------
        polynomial : Sequence[int]
            Coefficients in ascending degree order.
        monic : Sequence[int]
            Monic factor of positive degree modulo p.
        complement : Sequence[int]
            Nonzero coprime complementary factor modulo p.
        digits : int
            Requested modulus exponent.

        Returns
        -------
        tuple[list[int], list[int]]
            Canonical coefficient vectors reconstructing the polynomial modulo p**digits.
        """

    def newton_slopes(self, polynomial: Sequence[int]) -> list[tuple[int, Fraction]]:
        """Read root valuations from the lower Newton polygon.

        Parameters
        ----------
        polynomial : Sequence[int]
            Coefficients in ascending degree order.

        Returns
        -------
        list[tuple[int, Fraction]]
            Pairs of segment width and root valuation (the negative slope).
        """

    def lift_newton_segment(
        self, polynomial: Sequence[int], segment_index: int, digits: int
    ) -> list[PadicNumber]:
        """Lift the factor containing all roots of an integral valuation.

        Parameters
        ----------
        polynomial : Sequence[int]
            Coefficients in ascending degree order.
        segment_index : int
            Zero-based segment index in increasing degree.
        digits : int
            Requested number of p-adic digits.

        Returns
        -------
        list[PadicNumber]
            The coefficients of the monic factor; it need not be irreducible.
        """

    def teichmuller(self, residue: int, digits: int = 20) -> PadicNumber:
        """Return the Teichmüller representative of a residue.

        Parameters
        ----------
        residue : int
            An integer, taken modulo p.
        digits : int
            A positive absolute precision exponent.

        Returns
        -------
        PadicNumber
            For a nonzero residue, the unique lift satisfying x**p = x; zero lifts to exact zero.
        """

    def _repr_latex_(self) -> str:
        """Render the mathematical object as notebook LaTeX."""

class PadicNumber:
    """An exact zero or a p-adic ball; equality compares the represented balls."""

    @property
    def prime(self) -> int:
        """Return the field prime."""

    @property
    def precision(self) -> int | None:
        """Return the exponent N in O(p**N), or None for exact zero."""

    @property
    def unit_residue(self) -> int | None:
        """Return the normalized unit residue, if the valuation is known and finite."""

    def valuation(self) -> tuple[Literal["exact", "at_least", "infinity"], int | None]:
        """Read all certified valuation information.

        Returns
        -------
        tuple[Literal["exact", "at_least", "infinity"], int | None]
            A status and its integer value or lower bound; infinity denotes exact zero.
        """

    def truncate(self, precision: int) -> PadicNumber:
        """Discard digits above an absolute precision.

        Parameters
        ----------
        precision : int
            The new O(p**N) exponent.

        Returns
        -------
        PadicNumber
            The truncated approximation.
        """

    def __add__(self, other: PadicNumber) -> PadicNumber:
        """Add p-adic balls.

        Parameters
        ----------
        other : PadicNumber
            A ball in the same prime.

        Returns
        -------
        PadicNumber
            The sum ball.
        """

    def __sub__(self, other: PadicNumber) -> PadicNumber:
        """Subtract p-adic balls.

        Parameters
        ----------
        other : PadicNumber
            A ball in the same prime.

        Returns
        -------
        PadicNumber
            The difference ball.
        """

    def __mul__(self, other: PadicNumber) -> PadicNumber:
        """Multiply p-adic balls.

        Parameters
        ----------
        other : PadicNumber
            A ball in the same prime.

        Returns
        -------
        PadicNumber
            The product ball.
        """

    def __truediv__(self, other: PadicNumber) -> PadicNumber:
        """Divide by a p-adic ball not containing zero.

        Parameters
        ----------
        other : PadicNumber
            A divisor in the same prime.

        Returns
        -------
        PadicNumber
            The quotient ball.
        """

    def inverse(self) -> PadicNumber:
        """Invert a p-adic ball not containing zero.

        Returns
        -------
        PadicNumber
            The inverse with justified precision.
        """

    def pow(self, power: int, digits: int) -> PadicNumber:
        """Raise a p-adic ball to an integer power.

        Parameters
        ----------
        power : int
            An integer exponent.
        digits : int
            Requested number of p-adic digits.

        Returns
        -------
        PadicNumber
            The power up to the justified precision.
        """

    def sqrt(self) -> PadicNumber:
        """Take one p-adic square-root branch.

        Returns
        -------
        PadicNumber
            A root ball at the precision justified by the input.
        """

    def log(self) -> PadicNumber:
        """Evaluate the native p-adic logarithm.

        Returns
        -------
        PadicNumber
            The logarithm at the justified precision.
        """

    def exp(self, digits: int) -> PadicNumber:
        """Evaluate the p-adic exponential in its convergence domain.

        Parameters
        ----------
        digits : int
            Requested number of p-adic digits.

        Returns
        -------
        PadicNumber
            The exponential at the justified precision.
        """

    def _repr_latex_(self) -> str:
        """Render the mathematical object as notebook LaTeX."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class GaloisGroup:
    """A certified classification in the transitive action on roots."""

    @property
    def name(self) -> str:
        """Return the group label, such as C3 or S3."""

    @property
    def order(self) -> int:
        """Return the group order."""

    @property
    def is_solvable(self) -> bool:
        """Return whether the polynomial is solvable by radicals."""

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class SplittingField:
    """An exact splitting field with all roots in one power basis."""

    @property
    def degree(self) -> int:
        """Return the field degree over Q."""

    @property
    def polynomial(self) -> list[Fraction]:
        """Return the monic minimal polynomial of the common generator."""

    @property
    def roots(self) -> list[tuple[list[Fraction], int]]:
        """Return reduced root coordinates and multiplicities."""

    def automorphism_permutations(self) -> list[list[int]]:
        """Compute all automorphisms in their action on distinct roots.

        Returns
        -------
        list[list[int]]
            Zero-based permutations in root order.
        """

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class RadicalFormula:
    """Root expressions with ordered and branch-consistent radical choices.

    Resolve each symbol once, in definition order. All occurrences must use that choice.
    """

    @property
    def definitions(self) -> list[tuple[str, int, Expr | None]]:
        """Return ordered (symbol name, degree or order, radicand) triples. None denotes a primitive root of unity."""

    @property
    def roots(self) -> list[Expr]:
        """Return all root expressions, including multiplicities."""

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class EllipticCurveQ:
    """A nonsingular rational Weierstrass equation.

    Coefficients are ordered (a1, a2, a3, a4, a6). Represent the identity by None.

    Parameters
    ----------
    coefficients : Sequence[_Rational]
        Five Weierstrass coefficients (a1, a2, a3, a4, a6).
    """

    def __init__(self, coefficients: Sequence[_Rational]) -> None:
        """Construct a nonsingular equation over Q.

        Parameters
        ----------
        coefficients : Sequence[_Rational]
            Five Weierstrass coefficients (a1, a2, a3, a4, a6).
        """

    @property
    def coefficients(self) -> list[Fraction]:
        """Return the equation coefficients in standard order."""

    @property
    def discriminant(self) -> Fraction:
        """Return the discriminant of the supplied equation, not necessarily minimal."""

    @property
    def j_invariant(self) -> Fraction:
        """Return the exact j-invariant."""

    def minimal_model(self) -> EllipticCurveQ:
        """Compute a global minimal integral equation.

        Returns
        -------
        EllipticCurveQ
            An isomorphic minimal model. Points on the original equation keep their original coordinates.
        """

    def conductor(self) -> int:
        """Compute the product of local conductor factors.

        Returns
        -------
        int
            The conductor for a word-sized minimal discriminant.
        """

    def contains(self, point: _PointInput) -> bool:
        """Test membership in the supplied equation.

        Parameters
        ----------
        point : _PointInput
            Affine coordinates (x, y), or None for infinity.

        Returns
        -------
        bool
            Whether the point is on this model.
        """

    def add(self, left: _PointInput, right: _PointInput) -> _Point:
        """Apply the elliptic group law.

        Parameters
        ----------
        left : _PointInput
            Affine coordinates (x, y), or None for infinity.
        right : _PointInput
            Affine coordinates (x, y), or None for infinity.

        Returns
        -------
        _Point
            The exact sum on the given equation.
        """

    def multiply(self, point: _PointInput, scalar: int) -> _Point:
        """Multiply a point by an integer.

        Parameters
        ----------
        point : _PointInput
            Affine coordinates (x, y), or None for infinity.
        scalar : int
            The integer scalar, which may be negative.

        Returns
        -------
        _Point
            The exact multiple.
        """

    def torsion_subgroup(self) -> TorsionSubgroup:
        """Compute the rational torsion subgroup.

        Returns
        -------
        TorsionSubgroup
            Certified torsion points and invariant factors.
        """

    def canonical_height(self, point: _PointInput, *, doublings: int = 8) -> tuple[float, float]:
        """Estimate the canonical Néron-Tate height.

        Parameters
        ----------
        point : _PointInput
            Affine coordinates (x, y), or None for infinity.
        doublings : int
            Number of exact doublings, limited by coordinate growth.

        Returns
        -------
        tuple[float, float]
            The height approximation and its truncation bound, excluding floating-point rounding.
        """

    def two_isogeny_descent(self) -> MordellWeilResult:
        """Run two-isogeny descent on a model y² = x³ + a x² + b x.

        Returns
        -------
        MordellWeilResult
            Certified rank bounds and square-class evidence for integral a and b.
        """

    def l_value(
        self, s: _Rational | None = None, *, working_bits: int = 56, max_terms: int = 16_384
    ) -> LFunctionResult:
        """Enclose L(E,s) at a real rational argument (default 1)."""
        ...

    def l_derivative_at_one(
        self, order: int = 1, *, working_bits: int = 56, max_terms: int = 16_384
    ) -> LFunctionResult:
        """Enclose the ordinary central derivative, without division by order factorial."""
        ...

    def analytic_rank(
        self, *, working_bits: int = 56, max_terms: int = 16_384, max_order: int = 4
    ) -> AnalyticRankReport:
        """Compute central derivative enclosures and separate proved from unresolved vanishing."""
        ...

    def bsd_invariants(
        self, generators: Sequence[tuple[_Rational, _Rational]] | None = None, *,
        working_bits: int = 56, max_terms: int = 16_384, max_order: int = 4,
    ) -> BsdReport:
        """Evaluate BSD quantities; the predicted Sha is conditional on the supplied basis."""
        ...

    def mordell_weil_basis(
        self, *, max_height: int = 32, max_prime_saturation: int = 13, working_bits: int = 56,
    ) -> MordellWeilBasis:
        """Find an independent subgroup with certified rank bounds and local saturation tests."""
        ...

    def count_points(self, prime: int) -> int:
        """Count points on a good reduction, including infinity.

        Parameters
        ----------
        prime : int
            A rational prime.

        Returns
        -------
        int
            The cardinality of E(F_p) at a good prime within the native bound.
        """

    def a_p(self, prime: int) -> int:
        """Compute the local Euler coefficient at a good or bad prime.

        Parameters
        ----------
        prime : int
            A rational prime.

        Returns
        -------
        int
            The trace at good reduction, ±1 at multiplicative reduction, or zero at additive reduction.
        """

    def _repr_latex_(self) -> str:
        """Render the mathematical object as notebook LaTeX."""

class TorsionSubgroup:
    """The finite subgroup of rational torsion points."""

    @property
    def points(self) -> list[_Point]:
        """Return the complete list of rational torsion points, including infinity."""

    @property
    def invariant_factors(self) -> list[int]:
        """Return the nontrivial invariant factors in divisibility order."""

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class MordellWeilResult:
    """Rank bounds and evidence from a two-isogeny descent.

    This result is not a certificate of a saturated basis of Mordell-Weil generators.
    """

    @property
    def rank_bounds(self) -> tuple[int, int]:
        """Return the inclusive certified lower and upper bounds."""

    @property
    def exact_rank(self) -> int | None:
        """Return the rank when the certified bounds agree."""

    @property
    def curve_classes(self) -> list[_DescentEntry]:
        """Return class, status, optional (u, v, w) witness, and optional (prime, modulus) obstruction."""

    @property
    def isogenous_classes(self) -> list[_DescentEntry]:
        """Return the same evidence for the isogenous model."""

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class LFunctionResult:
    """Dyadic estimate with an exact absolute error bound enclosing the value."""

    @property
    def value(self) -> Fraction: ...
    @property
    def error_bound(self) -> Fraction: ...
    def _repr_html_(self) -> str: ...
    def _repr_latex_(self) -> str: ...

class AnalyticRankReport:
    """Central derivative enclosures and rank evidence."""

    @property
    def rank(self) -> int | None:
        """Analytic rank when all lower derivatives are proved zero."""
        ...
    @property
    def estimated_rank(self) -> int | None:
        """First derivative proved nonzero, even if a lower derivative is unresolved."""
        ...
    @property
    def root_number(self) -> int: ...
    @property
    def derivatives(self) -> list[LFunctionResult]: ...
    def _repr_html_(self) -> str: ...
    def _repr_latex_(self) -> str: ...

class BsdReport:
    """Numerical comparison of the two sides of the BSD leading-term formula."""

    @property
    def real_period(self) -> LFunctionResult: ...
    @property
    def tamagawa_product(self) -> int: ...
    @property
    def torsion_order(self) -> int: ...
    @property
    def analytic_rank(self) -> AnalyticRankReport: ...
    @property
    def leading_coefficient(self) -> LFunctionResult | None: ...
    @property
    def regulator(self) -> LFunctionResult | None: ...
    @property
    def predicted_sha(self) -> LFunctionResult | None: ...
    def _repr_html_(self) -> str: ...
    def _repr_latex_(self) -> str: ...

class MordellWeilBasis:
    """Independent rational points, a regulator enclosure, and rank and saturation certificates."""

    @property
    def torsion_generators(self) -> list[tuple[Fraction, Fraction]]: ...
    @property
    def free_generators(self) -> list[tuple[Fraction, Fraction]]: ...
    @property
    def regulator(self) -> Fraction: ...
    @property
    def regulator_error_bound(self) -> Fraction: ...
    @property
    def rank_lower_bound(self) -> int: ...
    @property
    def rank_upper_bound(self) -> int | None: ...
    @property
    def is_rank_certified(self) -> bool: ...
    @property
    def saturation_primes_checked(self) -> list[int]: ...
    @property
    def saturation_index_bound(self) -> int | None: ...
    @property
    def is_saturated(self) -> bool: ...
    def _repr_html_(self) -> str: ...
    def _repr_latex_(self) -> str: ...

class ModularFormSpace:
    """A modular-form or cusp-form space for Γ₀(N) with trivial character.

    Parameters
    ----------
    weight : int
        Nonnegative integer weight.
    level : int
        Positive level; one denotes SL₂(Z).
    cusp : bool
        Select the cusp space instead of the full space.
    """

    def __init__(self, weight: int, level: int = 1, *, cusp: bool = False) -> None:
        """Compute the dimension of the selected space.

        Parameters
        ----------
        weight : int
            Nonnegative integer weight.
        level : int
            Positive level; one denotes SL₂(Z).
        cusp : bool
            Select the cusp space instead of the full space.
        """

    @property
    def dimension(self) -> int:
        """Return the dimension of this space."""

    @property
    def weight(self) -> int:
        """Return the modular weight."""

    @property
    def level(self) -> int:
        """Return the level N."""

    @property
    def cusp(self) -> bool:
        """Return whether this is the cusp space."""

    def sturm_bound(self) -> int:
        """Compute the inclusive Sturm index.

        Returns
        -------
        int
            The index floor(k [SL₂(Z):Γ₀(N)] / 12).
        """

    def cusp_basis(self, precision: int) -> list[QExpansion]:
        """Compute the supported weight-k cusp basis.

        Parameters
        ----------
        precision : int
            Positive precision: the number of q-coefficients retained.

        Returns
        -------
        list[QExpansion]
            Basis expansions for level one or a supported higher-level case.
        """

    def hecke(self, index: int, form: QExpansion) -> QExpansion:
        """Apply the Hecke formula; this does not certify modularity.

        Parameters
        ----------
        index : int
            Positive Hecke index n.
        form : QExpansion
            Known expansion of a weight-k form at this level.

        Returns
        -------
        QExpansion
            Expansion through floor((input precision - 1) / n).
        """

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class QExpansion:
    """An exact power series modulo q**precision.

    Parameters
    ----------
    coefficients : Sequence[_Rational]
        Coefficients in ascending degree order.
    """

    def __init__(self, coefficients: Sequence[_Rational]) -> None:
        """Construct a nonempty finite truncation.

        Parameters
        ----------
        coefficients : Sequence[_Rational]
            Coefficients in ascending degree order.
        """

    @property
    def precision(self) -> int:
        """Return the first unknown exponent."""

    @property
    def coefficients(self) -> list[Fraction]:
        """Return the known coefficients in order."""

    def coefficient(self, degree: int) -> Fraction | None:
        """Read a coefficient.

        Parameters
        ----------
        degree : int
            A nonnegative exponent.

        Returns
        -------
        Fraction | None
            The exact value, or None beyond the known truncation.
        """

    def truncate(self, precision: int) -> QExpansion:
        """Discard terms from a given exponent.

        Parameters
        ----------
        precision : int
            Positive precision: the number of q-coefficients retained.

        Returns
        -------
        QExpansion
            The truncated expansion.
        """

    def __add__(self, other: QExpansion) -> QExpansion:
        """Add two series.

        Parameters
        ----------
        other : QExpansion
            The other series.

        Returns
        -------
        QExpansion
            Their sum at the common precision.
        """

    def __mul__(self, other: QExpansion) -> QExpansion:
        """Multiply two series.

        Parameters
        ----------
        other : QExpansion
            The other series.

        Returns
        -------
        QExpansion
            Their product at the common precision.
        """

    def scale(self, scalar: _Rational) -> QExpansion:
        """Multiply the expansion by a rational.

        Parameters
        ----------
        scalar : int or Fraction
            An exact scalar.

        Returns
        -------
        QExpansion
            The scaled expansion.
        """

    def _repr_latex_(self) -> str:
        """Render the mathematical object as notebook LaTeX."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class ModularSymbols:
    """The exact Manin quotient for Gamma_0(level) with trivial character.

    Use the plus reflection sign for the dimension of holomorphic cusp forms.
    All matrices act on row coordinates.
    """

    def __init__(
        self, level: int, weight: int = 2, *, sign: Literal["full", "plus", "minus"] = "plus"
    ) -> None: ...
    @property
    def level(self) -> int: ...
    @property
    def weight(self) -> int: ...
    @property
    def sign(self) -> Literal["full", "plus", "minus"]: ...
    @property
    def dimension(self) -> int:
        """Dimension of the relative quotient, including noncuspidal symbols."""
    @property
    def cuspidal_dimension(self) -> int:
        """Dimension of the kernel of the boundary map."""
    def cuspidal_basis(self) -> list[list[Fraction]]:
        """One row per basis vector in Manin quotient coordinates."""
    def hecke_matrix(self, prime: int, *, cuspidal: bool = False) -> list[list[Fraction]]:
        """Return T_p (U_p for p dividing the level) on the quotient or cusp subspace."""
    def newform_decomposition(self, separator: Sequence[tuple[int, int]]) -> list[NewformComponent]:
        """Find rational newform components with a separating (prime, multiplier) combination."""
    def _repr_html_(self) -> str: ...

class NewformComponent:
    """A rational component certified by the separating Hecke operator."""

    @property
    def eigenpolynomial(self) -> list[Fraction]:
        """Monic irreducible eigenvalue polynomial in ascending degree order."""
    @property
    def basis(self) -> list[list[Fraction]]:
        """Basis rows in Manin quotient coordinates."""
    def _repr_latex_(self) -> str: ...

class RayClassGroup:
    """A certified ray class group with its minimal conductor and Artin map.

    Each finite-ideal generator is a vector in the field's integral basis.
    Real places are zero-based, in increasing order of the real roots.
    """

    def __init__(
        self,
        field: NumberField,
        generators: Sequence[Sequence[int]],
        *,
        real_places: Sequence[int] = (),
    ) -> None: ...
    @property
    def modulus(self) -> tuple[list[list[int]], list[int]]:
        """Input finite ideal row HNF and real place indices."""
    @property
    def conductor(self) -> tuple[list[list[int]], list[int]]:
        """Minimal finite ideal row HNF and real place indices."""
    @property
    def order(self) -> int:
        """Order of the group, or degree of the ray class field."""
    @property
    def invariant_factors(self) -> list[int]:
        """Nontrivial cyclic factor orders, in divisibility order."""
    def artin(self, generators: Sequence[Sequence[int]]) -> list[int]:
        """Additive Artin coordinates for a nonzero ideal coprime to the conductor."""
    def frobenius(self, prime: int, factor: int = 0) -> list[int]:
        """Artin coordinates of an unramified prime ideal indexed as in prime_decomposition."""
    def residue_degree(self, prime: int, factor: int = 0) -> int:
        """Residue degree above the selected unramified prime ideal."""
    def splits_completely(self, prime: int, factor: int = 0) -> bool:
        """Whether the selected unramified prime ideal splits completely."""
    def _repr_html_(self) -> str: ...

class HyperellipticCurve:
    """Smooth projective model of y² = Q(x) for squarefree Q of odd or even degree at least three."""

    def __init__(self, prime: int, coefficients: Sequence[int]) -> None:
        """Construct over a prime field from ascending coefficients, reduced modulo prime."""
    @staticmethod
    def over_extension(
        prime: int, modulus: Sequence[int], coefficients: Sequence[Sequence[int]]
    ) -> HyperellipticCurve:
        """Construct over an extension with ascending modulus and power-basis coordinates."""
    @property
    def prime(self) -> int: ...
    @property
    def extension_degree(self) -> int: ...
    @property
    def field_size(self) -> int: ...
    @property
    def genus(self) -> int: ...
    def _repr_latex_(self) -> str: ...

class KedlayaZeta:
    """Certified exact zeta numerator, count, and p-adic Frobenius data."""

    @property
    def field_size(self) -> int: ...
    @property
    def numerator(self) -> list[int]:
        """Ascending coefficients of det(1 - T F_q)."""
    @property
    def point_count(self) -> int:
        """Number of rational points on the smooth projective curve, including infinity."""
    @property
    def frobenius_residues(self) -> list[list[list[int]]]:
        """Scaled matrix modulo p^precision, with power-basis coordinates in each entry."""
    @property
    def frobenius_scale(self) -> int:
        """Exponent of p used to scale the Frobenius matrix before taking residues."""
    @property
    def frobenius_precision(self) -> int:
        """Modulus exponent for the scaled Frobenius matrix."""
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...

class _AntModule(Protocol):
    """Define the interface of the native mathematical namespace."""

    NumberField: type[_types.NumberField]
    NumberFieldElement: type[_types.NumberFieldElement]
    PrimeDecomposition: type[_types.PrimeDecomposition]
    ClassGroup: type[_types.ClassGroup]
    UnitGroup: type[_types.UnitGroup]
    Qp: type[_types.Qp]
    PadicNumber: type[_types.PadicNumber]
    GaloisGroup: type[_types.GaloisGroup]
    SplittingField: type[_types.SplittingField]
    RadicalFormula: type[_types.RadicalFormula]
    EllipticCurveQ: type[_types.EllipticCurveQ]
    TorsionSubgroup: type[_types.TorsionSubgroup]
    MordellWeilResult: type[_types.MordellWeilResult]
    AnalyticRankReport: type[_types.AnalyticRankReport]
    BsdReport: type[_types.BsdReport]
    LFunctionResult: type[_types.LFunctionResult]
    MordellWeilBasis: type[_types.MordellWeilBasis]
    ModularFormSpace: type[_types.ModularFormSpace]
    QExpansion: type[_types.QExpansion]
    HyperellipticCurve: type[_types.HyperellipticCurve]
    KedlayaZeta: type[_types.KedlayaZeta]
    ModularSymbols: type[_types.ModularSymbols]
    NewformComponent: type[_types.NewformComponent]
    RayClassGroup: type[_types.RayClassGroup]

    def galois_group(self, polynomial: Sequence[_Rational]) -> _types.GaloisGroup:
        """Classify the rational Galois group of an irreducible polynomial.

        Exact resolvents distinguish all 16 transitive groups of irreducible sextics.

        Parameters
        ----------
        polynomial : Sequence[_Rational]
            Coefficients in ascending degree order.

        Returns
        -------
        GaloisGroup
            A certified transitive group for a supported degree and class.
        """

    def splitting_field(self, polynomial: Sequence[_Rational]) -> _types.SplittingField:
        """Construct a splitting field over Q.

        Parameters
        ----------
        polynomial : Sequence[_Rational]
            Coefficients in ascending degree order.

        Returns
        -------
        SplittingField
            An exact common field with root multiplicities.
        """

    def radical_roots(self, polynomial: Sequence[_Rational]) -> _types.RadicalFormula:
        """Compute branch-consistent radical roots for supported polynomials.

        Parameters
        ----------
        polynomial : Sequence[_Rational]
            Coefficients in ascending degree order.

        Returns
        -------
        RadicalFormula
            The root expressions and ordered definitions.
        """

    def cyclotomic_radicals(self, order: int) -> _types.RadicalFormula:
        """Describe all primitive roots of unity of a given order.

        Parameters
        ----------
        order : int
            Positive order of the primitive roots.

        Returns
        -------
        RadicalFormula
            A radical formula in a common cyclotomic generator.
        """

    def eisenstein_series(self, weight: int, precision: int) -> _types.QExpansion:
        """Compute the normalized level-one Eisenstein series E_k.

        Parameters
        ----------
        weight : int
            Even weight at least four.
        precision : int
            Positive precision: the number of q-coefficients retained.

        Returns
        -------
        QExpansion
            The exact expansion, including the constant term 1.
        """

    def delta(self, precision: int) -> _types.QExpansion:
        """Compute the level-one modular discriminant Δ of weight 12.

        Parameters
        ----------
        precision : int
            Positive precision: the number of q-coefficients retained.

        Returns
        -------
        QExpansion
            The expansion q - 24 q² + 252 q³ + … to the requested precision.
        """

    def hilbert_class_polynomial(self, discriminant: int) -> list[int]:
        """Exact coefficients of the negative-discriminant class polynomial, in ascending degree."""

    def kedlaya_point_count(self, curve: _types.HyperellipticCurve) -> int:
        """Count points over the defining field, including infinity."""

    def kedlaya_zeta(self, curve: _types.HyperellipticCurve) -> _types.KedlayaZeta:
        """Compute the exact zeta numerator, point count and certified Frobenius matrix."""

    def solve_thue(self, coefficients: Sequence[int], m: int) -> list[tuple[int, int]]:
        """Find all integral pairs with sum(coefficients[i] * x^i * y^(d-i)) = m."""

    def solve_s_unit(self, primes: Sequence[int]) -> list[tuple[Fraction, Fraction]]:
        """Find all ordered rational S-unit pairs summing to one."""
