"""Type contracts for the native symbolic-domain extension submodules."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from fractions import Fraction
from os import PathLike
from typing import Any, ClassVar, Literal, NoReturn, Protocol, TypeVar

# Qualify class names inside protocols, whose attributes shadow those names.
from . import _domain_stubs as _types
from ._logic_stubs import _LogicLimits, _LogicQe
from ._symrs import Expr, Matrix, Polynomial, _Assumptions

_Scalar = Expr | str | int | Fraction
_SosTarget = _Scalar | Polynomial | Matrix | Sequence[Sequence[_Scalar | Polynomial]]
_SymbolLike = Expr | str
_SymbolKey = TypeVar("_SymbolKey", bound=_SymbolLike)
_CoordinateValue = TypeVar("_CoordinateValue", bound="_Scalar | RealAlgebraic")
_FormCoefficient = TypeVar("_FormCoefficient", bound=_Scalar)

class _ArrayLike(Protocol):
    def __array__(self, *args: Any, **kwargs: Any) -> Any: ...

_FloatVector = Sequence[float] | _ArrayLike

class MetricSignature:
    """Describe a diagonal metric in an orthogonal Clifford basis.

    Basis vectors are ordered by square: +1, then -1, then 0. The associated
    Clifford algebra is Cl(positive, negative, null).

    Parameters
    ----------
    positive : int
        Number of basis vectors with square +1.
    negative : int, optional
        Number of basis vectors with square -1.
    null : int, optional
        Number of basis vectors with square 0.

    Examples
    --------
    >>> from symrs.clifford import MetricSignature
    >>> metric = MetricSignature(2, 1, 1)
    >>> [metric.basis_square(i) for i in range(metric.dimension)]
    [1, 1, -1, 0]
    """

    def __init__(self, /, positive: int, negative: int = 0, null: int = 0) -> None:
        """Create a signature from counts of positive, negative, and null directions."""

    @staticmethod
    def euclidean(dimension: int) -> MetricSignature:
        """Construct the positive-definite signature Cl(dimension, 0, 0).

        Parameters
        ----------
        dimension : int
            Number of Euclidean directions.

        Returns
        -------
        MetricSignature
            A metric with all basis squares equal to +1.
        """

    @staticmethod
    def sta() -> MetricSignature:
        """Construct the spacetime signature with squares (+1, -1, -1, -1)."""

    @staticmethod
    def pga3d() -> MetricSignature:
        """Construct Cl(3, 0, 1) for plane-based projective geometry."""

    @staticmethod
    def cga3d() -> MetricSignature:
        """Construct Cl(4, 1, 0) for conformal geometry."""

    @property
    def dimension(self) -> int:
        """Number of basis vectors, including null directions."""

    def basis_square(self, /, index: int) -> int:
        """Return the square (+1, -1, or 0) of a zero-based basis vector."""

    @property
    def pseudoscalar_mask(self) -> int:
        """Blade mask with every basis-vector bit set."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class Multivector:
    """Represent a sparse element of a Clifford algebra.

    Each term is an exact scalar coefficient times an ordered basis blade.
    The blade mask encodes its basis vectors: mask 0 denotes the scalar, and
    bit i denotes basis vector i. The geometric product combines metric
    contractions and the exterior product.

    Parameters
    ----------
    signature : MetricSignature
        Diagonal metric shared by the terms.
    terms : sequence of (int, Expr, str, int or Fraction) pairs
        Blade masks and their coefficients; repeated masks are combined.

    Examples
    --------
    >>> from symrs.clifford import MetricSignature, Multivector
    >>> signature = MetricSignature.euclidean(2)
    >>> e1 = Multivector.basis_vector(signature, 0)
    >>> e2 = Multivector.basis_vector(signature, 1)
    >>> (e1 * e1)[0] == 1
    True
    >>> (e2 * e1)[3] == -1
    True
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __init__(
        self, /, signature: MetricSignature, terms: Sequence[tuple[int, _Scalar]]
    ) -> None:
        """Construct a multivector from blade masks and exact coefficients."""

    @staticmethod
    def zero(signature: MetricSignature) -> Multivector:
        """Construct the additive identity in the given signature."""

    @staticmethod
    def scalar(signature: MetricSignature, coefficient: _Scalar) -> Multivector:
        """Construct a grade-zero multivector from an exact coefficient."""

    @staticmethod
    def basis_vector(signature: MetricSignature, index: int) -> Multivector:
        """Construct a unit basis vector.

        Parameters
        ----------
        signature : MetricSignature
            Ambient signature.
        index : int
            Zero-based index of the basis direction.

        Returns
        -------
        Multivector
            The vector with coefficient one at mask ``1 << index``.
        """

    @staticmethod
    def basis_blade(signature: MetricSignature, mask: int) -> Multivector:
        """Construct an ordered unit basis blade.

        Parameters
        ----------
        signature : MetricSignature
            Ambient signature.
        mask : int
            Bit mask selecting the basis vectors of the blade.

        Returns
        -------
        Multivector
            The blade with coefficient one at the specified mask.
        """

    @property
    def signature(self) -> MetricSignature:
        """Diagonal metric of the ambient Clifford algebra."""

    @property
    def terms(self) -> list[tuple[int, Expr]]:
        """Nonzero terms as (blade mask, coefficient) pairs."""

    def coefficient(self, /, mask: int) -> Expr:
        """Return the coefficient of a blade, or zero if it is absent."""

    def is_zero(self, /) -> bool:
        """Test whether the multivector vanishes on its domain."""

    def scale(self, /, scalar: _Scalar) -> Multivector:
        """Multiply every coefficient by an exact scalar.

        Parameters
        ----------
        scalar : Expr, str, int or Fraction
            Multiplicative factor.

        Returns
        -------
        Multivector
            Scaled multivector in the same signature.
        """

    def add(self, /, rhs: Multivector) -> Multivector:
        """Add corresponding coefficients in the common signature."""

    def geometric_product(self, /, rhs: Multivector) -> Multivector:
        """Multiply two multivectors in the Clifford algebra.

        For basis vectors, the symmetric part of the product is the metric and
        the antisymmetric part is their wedge.

        Parameters
        ----------
        rhs : Multivector
            Right operand in the same metric signature.

        Returns
        -------
        Multivector
            The Clifford product, also available as ``self * rhs``.

        Examples
        --------
        >>> from symrs.clifford import MetricSignature, Multivector
        >>> signature = MetricSignature.euclidean(2)
        >>> e1 = Multivector.basis_vector(signature, 0)
        >>> e2 = Multivector.basis_vector(signature, 1)
        >>> (e1.geometric_product(e2))[3] == 1
        True
        """

    def outer_product(self, /, rhs: Multivector) -> Multivector:
        """Take the exterior (wedge) product.

        Parameters
        ----------
        rhs : Multivector
            Right operand in the same metric signature.

        Returns
        -------
        Multivector
            The wedge product, with grades added on homogeneous terms.
        """

    def inner_product(self, /, rhs: Multivector) -> Multivector:
        """Take the Hestenes inner product.

        Scalar operands contribute zero to this product.

        Parameters
        ----------
        rhs : Multivector
            Right operand in the same metric signature.

        Returns
        -------
        Multivector
            For homogeneous terms of positive grades r and s, the grade |r - s|
            part of the geometric product.
        """

    def left_contraction(self, /, rhs: Multivector) -> Multivector:
        """Contract the left multivector into the right one.

        Parameters
        ----------
        rhs : Multivector
            Right operand in the same metric signature.

        Returns
        -------
        Multivector
            For homogeneous terms of grades r and s, the grade s - r part of the
            geometric product if r <= s, otherwise zero.
        """

    def right_contraction(self, /, rhs: Multivector) -> Multivector:
        """Contract the right multivector into the left one.

        Parameters
        ----------
        rhs : Multivector
            Right operand in the same metric signature.

        Returns
        -------
        Multivector
            For homogeneous terms of grades r and s, the grade r - s part of the
            geometric product if r >= s, otherwise zero.
        """

    def regressive_product(self, /, rhs: Multivector) -> Multivector:
        """Take the regressive product using the Poincaré complement.

        This operation is defined even when the metric is degenerate.

        Parameters
        ----------
        rhs : Multivector
            Right operand in the same metric signature.

        Returns
        -------
        Multivector
            The inverse complement of the wedge of the two complements.
        """

    def sandwich(self, /, rhs: Multivector) -> Multivector:
        """Apply the sandwich product ``self * rhs * self.reverse()``.

        For a unit rotor, the sandwich gives its induced geometric action.

        Parameters
        ----------
        rhs : Multivector
            Element to sandwich in the same signature.

        Returns
        -------
        Multivector
            Result of the sandwich product.
        """

    def reflect(self, /, rhs: Multivector) -> Multivector:
        """Reflect an element using this multivector as the normal.

        Parameters
        ----------
        rhs : Multivector
            Element to reflect in the same signature.

        Returns
        -------
        Multivector
            The product ``self * rhs.grade_involution() * self.inverse()``.
        """

    def scalar_product(self, /, rhs: Multivector) -> Expr:
        """Return the grade-zero coefficient of the geometric product, without reversing either operand."""

    def grade(self, /, grade: int) -> Multivector:
        """Keep only the terms whose blade masks contain the given number of set bits."""

    def is_pure_grade(self, /, grade: int) -> bool:
        """Test whether every nonzero term has the specified grade."""

    def reverse(self, /) -> Multivector:
        """Reverse the order of the vectors in each blade."""

    def dual(self, /) -> Multivector:
        """Take the right Poincaré complement without using the metric."""

    def undual(self, /) -> Multivector:
        """Undo the right Poincaré complement."""

    def grade_involution(self, /) -> Multivector:
        """Negate odd-grade terms and leave even-grade terms unchanged."""

    def conjugate(self, /) -> Multivector:
        """Apply reversion and the grade involution."""

    def inverse(self, /) -> Multivector:
        """Compute a two-sided inverse from the reverse and a scalar norm.

        Both reverse products must agree and be scalar. If nonvanishing is not
        known, the result records the nonzero norm as a domain condition.

        Returns
        -------
        Multivector
            The reverse divided by the common scalar norm.
        """

    def metric_dual(self, /) -> Multivector:
        """Right-multiply by the inverse pseudoscalar in a nondegenerate signature."""

    def metric_undual(self, /) -> Multivector:
        """Undo the metric dual by right-multiplying by the pseudoscalar."""

    def simplified(self, /) -> Multivector:
        """Apply elementary simplification to the exact scalar coefficients."""

    def norm_squared(self, /) -> Expr:
        """Return the signed scalar part of the product with the reverse."""

    def rotor(self, /, angle: _Scalar) -> Multivector:
        """Exponentiate a bivector to form a rotor.

        A non-null bivector is normalized by the square root of the absolute
        value of its square before exponentiation. For a null bivector, the
        exponential terminates at the linear term.

        Parameters
        ----------
        angle : Expr, str, int or Fraction
            Angle parameter in the exponential ``exp(-angle * B / 2)``.

        Returns
        -------
        Multivector
            Rotor in the same signature.

        Examples
        --------
        >>> from symrs.clifford import MetricSignature, Multivector
        >>> signature = MetricSignature.euclidean(2)
        >>> e1 = Multivector.basis_vector(signature, 0)
        >>> e2 = Multivector.basis_vector(signature, 1)
        >>> (e1 * e2).rotor(0)[0] == 1
        True
        """

    def bivector_exp(self, /, scale: _Scalar) -> Multivector:
        """Exponentiate a bivector or commuting sum of simple bivectors: ``exp(scale * B)``."""

    def log(self, /) -> Multivector:
        """Compute the principal logarithm of a planar rotor."""

    def __add__(self, value: Multivector, /) -> Multivector:
        """Add the right operand as a multivector in the same signature."""

    def __radd__(self, value: Multivector, /) -> Multivector:
        """Add the left operand as a multivector in the same signature."""

    def __mul__(self, value: Multivector, /) -> Multivector:
        """Take the geometric product with the right operand."""

    def __rmul__(self, value: Multivector, /) -> Multivector:
        """Take the geometric product with the left operand."""

    def __getitem__(self, key: int, /) -> Expr:
        """Return the coefficient at the given blade mask."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class Pga3d:
    """Construct and transform primitives in 3D projective geometric algebra.

    The plane-based model uses Cl(3, 0, 1): planes are vectors, lines are
    bivectors, and points are trivectors. The wedge gives the meet and the
    regressive product gives the join.

    Examples
    --------
    >>> from symrs.clifford import Pga3d
    >>> xy = Pga3d.plane((0, 0, 1), 0)
    >>> yz = Pga3d.plane((1, 0, 0), 0)
    >>> line = Pga3d.meet(xy, yz)
    >>> line.is_pure_grade(2) and not line.is_zero()
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> Pga3d:
        """Use the Pga3d static constructors to obtain a Pga3d."""

    @staticmethod
    def point(position: Iterable[_Scalar]) -> Multivector:
        """Embed a Cartesian point in projective geometric algebra.

        Parameters
        ----------
        position : iterable of Expr, str, int or Fraction
            Three Cartesian coordinates, in x, y, z order.

        Returns
        -------
        Multivector
            A projective trivector of homogeneous weight one.
        """

    @staticmethod
    def homogeneous_point(position: Iterable[_Scalar], weight: _Scalar) -> Multivector:
        """Encode a point or direction with explicit homogeneous weight.

        Parameters
        ----------
        position : iterable of Expr, str, int or Fraction
            Three unnormalized spatial components.
        weight : Expr, str, int or Fraction
            Homogeneous weight; zero represents a point at infinity.

        Returns
        -------
        Multivector
            The projective point trivector.
        """

    @staticmethod
    def point_coordinates(point: Multivector) -> tuple[Expr, Expr, Expr]:
        """Recover the Cartesian coordinates of a finite projective point.

        Parameters
        ----------
        point : Multivector
            Point trivector with nonzero homogeneous weight.

        Returns
        -------
        tuple of Expr
            Three coordinates obtained by dividing the spatial components by the
            weight.
        """

    @staticmethod
    def plane(normal: Iterable[_Scalar], offset: _Scalar) -> Multivector:
        """Represent the plane ``normal · x + offset = 0``.

        Parameters
        ----------
        normal : iterable of Expr, str, int or Fraction
            Three components of the plane normal.
        offset : Expr, str, int or Fraction
            Constant term of the plane equation.

        Returns
        -------
        Multivector
            The plane vector.
        """

    @staticmethod
    def line(first: Iterable[_Scalar], second: Iterable[_Scalar]) -> Multivector:
        """Construct the line through two Cartesian points.

        Parameters
        ----------
        first : iterable of Expr, str, int or Fraction
            Three coordinates of the first point.
        second : iterable of Expr, str, int or Fraction
            Three coordinates of the second point.

        Returns
        -------
        Multivector
            The regressive join of the projective points.
        """

    @staticmethod
    def meet(first: Multivector, second: Multivector) -> Multivector:
        """Intersect projective primitives by taking their wedge.

        Parameters
        ----------
        first, second : Multivector
            Projective primitives, such as two plane vectors.

        Returns
        -------
        Multivector
            The projective intersection blade.
        """

    @staticmethod
    def join(first: Multivector, second: Multivector) -> Multivector:
        """Span projective primitives by taking their regressive product.

        Parameters
        ----------
        first, second : Multivector
            Projective primitives, such as two point trivectors.

        Returns
        -------
        Multivector
            The projective span blade.
        """

    @staticmethod
    def translator(displacement: Iterable[_Scalar]) -> Multivector:
        """Build a unit translator for sandwich action.

        Parameters
        ----------
        displacement : iterable of Expr, str, int or Fraction
            Three Cartesian components of the translation.

        Returns
        -------
        Multivector
            A translator in the projective model.
        """

    @staticmethod
    def motor(
        rotation_plane: Multivector, angle: _Scalar, displacement: Iterable[_Scalar]
    ) -> Multivector:
        """Compose a rotation about the origin followed by a translation.

        Parameters
        ----------
        rotation_plane : Multivector
            Spatial bivector in the projective algebra, using only the three
            Euclidean basis vectors.
        angle : Expr, str, int or Fraction
            Angle of rotation.
        displacement : iterable of Expr, str, int or Fraction
            Three Cartesian components of the translation.

        Returns
        -------
        Multivector
            A motor whose sandwich action applies the combined motion.
        """

class Cga3d:
    """Construct and transform primitives in 3D conformal geometric algebra.

    In Cl(4, 1, 0), embedded points are null vectors. Lines and circles are
    outer-product blades; the plane and sphere constructors return their
    metric-dual (inner-product) representations.

    Examples
    --------
    >>> from symrs.clifford import Cga3d
    >>> point = Cga3d.point((1, 0, 0))
    >>> unit_sphere = Cga3d.sphere((0, 0, 0), 1)
    >>> point.scalar_product(unit_sphere) == 0
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> Cga3d:
        """Use the Cga3d static constructors to obtain a Cga3d."""

    @staticmethod
    def origin() -> Multivector:
        """Return the conformal null vector representing the Cartesian origin."""

    @staticmethod
    def infinity() -> Multivector:
        """Return the null vector at infinity, paired with the origin by inner product -1."""

    @staticmethod
    def point(position: Iterable[_Scalar]) -> Multivector:
        """Embed a Cartesian point in conformal geometric algebra.

        Parameters
        ----------
        position : iterable of Expr, str, int or Fraction
            Three Cartesian coordinates, in x, y, z order.

        Returns
        -------
        Multivector
            The null vector representing the conformal point.
        """

    @staticmethod
    def point_coordinates(point: Multivector) -> tuple[Expr, Expr, Expr]:
        """Decode the Cartesian coordinates of a finite conformal null point."""

    @staticmethod
    def sphere(center: Iterable[_Scalar], radius_squared: _Scalar) -> Multivector:
        """Represent a sphere by its inner-product null-space vector.

        Parameters
        ----------
        center : iterable of Expr, str, int or Fraction
            Three Cartesian coordinates of the center.
        radius_squared : Expr, str, int or Fraction
            Signed squared radius; a negative value represents an imaginary
            sphere.

        Returns
        -------
        Multivector
            The conformal center vector minus half the squared radius times null
            infinity.
        """

    @staticmethod
    def plane(normal: Iterable[_Scalar], offset: _Scalar) -> Multivector:
        """Represent the plane ``normal · x + offset = 0``.

        Parameters
        ----------
        normal : iterable of Expr, str, int or Fraction
            Three components of the plane normal.
        offset : Expr, str, int or Fraction
            Constant term of the plane equation.

        Returns
        -------
        Multivector
            The metric-dual (inner-product) plane vector.
        """

    @staticmethod
    def line(first: Iterable[_Scalar], second: Iterable[_Scalar]) -> Multivector:
        """Construct the line through two Cartesian points.

        Parameters
        ----------
        first : iterable of Expr, str, int or Fraction
            Three coordinates of the first point.
        second : iterable of Expr, str, int or Fraction
            Three coordinates of the second point.

        Returns
        -------
        Multivector
            The wedge of the two conformal points and null infinity.
        """

    @staticmethod
    def circle(
        first: Iterable[_Scalar], second: Iterable[_Scalar], third: Iterable[_Scalar]
    ) -> Multivector:
        """Construct the circle through three Cartesian points.

        Parameters
        ----------
        first, second, third : iterable of Expr, str, int or Fraction
            Three Cartesian coordinates for each point.

        Returns
        -------
        Multivector
            The wedge of the embedded points; collinear points represent a line.
        """

    @staticmethod
    def plane_through(points: Iterable[Iterable[_Scalar]]) -> Multivector:
        """Construct the outer-product plane through three Cartesian points.

        Parameters
        ----------
        points : iterable of coordinate triples
            Three points specifying the plane.

        Returns
        -------
        Multivector
            The wedge of the three conformal points and null infinity.
        """

    @staticmethod
    def sphere_through(points: Iterable[Iterable[_Scalar]]) -> Multivector:
        """Construct the outer-product sphere through four Cartesian points.

        Parameters
        ----------
        points : iterable of coordinate triples
            Four points specifying the sphere.

        Returns
        -------
        Multivector
            The wedge of the four conformal points; coplanar points give a flat
            primitive.
        """

    @staticmethod
    def meet(first: Multivector, second: Multivector) -> Multivector:
        """Intersect two outer-product primitives via their metric duals.

        Parameters
        ----------
        first, second : Multivector
            Conformal outer-product blades, not the inner-product vectors from
            ``sphere`` or ``plane``.

        Returns
        -------
        Multivector
            The outer-product intersection blade.
        """

    @staticmethod
    def join(first: Multivector, second: Multivector) -> Multivector:
        """Span outer-product primitives with their wedge.

        Parameters
        ----------
        first, second : Multivector
            Conformal outer-product blades, such as embedded points.

        Returns
        -------
        Multivector
            The outer-product span blade.
        """

    @staticmethod
    def translator(displacement: Iterable[_Scalar]) -> Multivector:
        """Build a unit translator for sandwich action.

        Parameters
        ----------
        displacement : iterable of Expr, str, int or Fraction
            Three Cartesian components of the translation.

        Returns
        -------
        Multivector
            A translator in the conformal model.
        """

    @staticmethod
    def motor(
        rotation_plane: Multivector, angle: _Scalar, displacement: Iterable[_Scalar]
    ) -> Multivector:
        """Compose a rotation about the origin followed by a translation.

        Parameters
        ----------
        rotation_plane : Multivector
            Spatial bivector in the conformal algebra, using only the three
            Euclidean basis vectors.
        angle : Expr, str, int or Fraction
            Angle of rotation.
        displacement : iterable of Expr, str, int or Fraction
            Three Cartesian components of the translation.

        Returns
        -------
        Multivector
            A motor whose sandwich action applies the combined motion.
        """

class _CliffordModule(Protocol):
    """Native entry points for the Clifford algebra and its geometric models."""

    MetricSignature: type[_types.MetricSignature]
    Multivector: type[_types.Multivector]
    Pga3d: type[_types.Pga3d]
    Cga3d: type[_types.Cga3d]

class NcPolynomial:
    """Represent a finite rational linear combination of words.

    Multiplication concatenates words in operand order, so distinct letters
    need not commute. The empty word is the multiplicative identity.

    Parameters
    ----------
    terms : iterable of (word, coefficient) pairs, optional
        A word is an iterable of symbol names or symbolic expressions.
        Coefficients must be rational. Omit the terms to construct zero.

    Examples
    --------
    >>> from symrs.commutative import NcPolynomial
    >>> x = NcPolynomial([(("x",), 1)])
    >>> y = NcPolynomial([(("y",), 1)])
    >>> (x * y).terms[0][0]
    ('x', 'y')
    >>> x * y == y * x
    False
    """

    def __init__(
        self, /, terms: Iterable[tuple[Iterable[_SymbolLike], _Scalar]] | None = None
    ) -> None:
        """Create a polynomial from words and their rational coefficients."""

    @property
    def terms(self) -> list[tuple[tuple[str, ...], Fraction]]:
        """Nonzero (word, Fraction) pairs in ascending degree-lexicographic order."""

    def scale(self, /, coefficient: _Scalar) -> NcPolynomial:
        """Multiply all word coefficients by a rational factor.

        Parameters
        ----------
        coefficient : Expr, str, int or Fraction
            Exact rational factor.

        Returns
        -------
        NcPolynomial
            The scaled free-associative polynomial.
        """

    def __bool__(self, /) -> bool:
        """Test whether the polynomial has a nonzero term."""

    def __add__(self, value: NcPolynomial, /) -> NcPolynomial:
        """Add the right polynomial by combining coefficients of equal words."""

    def __radd__(self, value: NcPolynomial, /) -> NcPolynomial:
        """Add the left polynomial by combining coefficients of equal words."""

    def __sub__(self, value: NcPolynomial, /) -> NcPolynomial:
        """Subtract the right polynomial."""

    def __rsub__(self, value: NcPolynomial, /) -> NcPolynomial:
        """Subtract this polynomial from the left operand."""

    def __mul__(self, value: NcPolynomial, /) -> NcPolynomial:
        """Multiply by concatenating words with the right operand last."""

    def __rmul__(self, value: NcPolynomial, /) -> NcPolynomial:
        """Multiply by concatenating words with the left operand first."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class NcGroebnerLimits:
    """Set work bounds for noncommutative Gröbner completion.

    Parameters
    ----------
    max_degree : int
        Maximum word degree.
    max_basis_size : int
        Maximum number of basis polynomials.
    max_steps : int
        Maximum number of completion steps.
    """

    def __init__(self, /, max_degree: int, max_basis_size: int, max_steps: int) -> None:
        """Set the degree, basis-size, and iteration bounds."""

    @staticmethod
    def unbounded() -> NcGroebnerLimits:
        """Return a configuration with no explicit step/degree/basis limits."""

class NcGroebnerBasis:
    """Store a completed Gröbner basis of a two-sided ideal.

    The basis is monic in the word order supplied to ``nc_groebner_basis``
    and gives a unique normal form for a residue class.

    Examples
    --------
    >>> from symrs.commutative import NcPolynomial, nc_groebner_basis
    >>> xx = NcPolynomial([(("x", "x"), 1)])
    >>> basis = nc_groebner_basis([xx])
    >>> basis.contains(xx)
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> NcGroebnerBasis:
        """Use ``nc_groebner_basis`` to obtain a NcGroebnerBasis."""

    @property
    def polynomials(self) -> list[NcPolynomial]:
        """Monic polynomials in the completed basis."""

    def normal_form(self, /, polynomial: NcPolynomial) -> NcPolynomial:
        """Reduce a free-associative polynomial in the basis word order.

        Parameters
        ----------
        polynomial : NcPolynomial
            Polynomial to reduce.

        Returns
        -------
        NcPolynomial
            Unique normal form modulo the two-sided ideal.
        """

    def contains(self, /, polynomial: NcPolynomial) -> bool:
        """Test whether the normal form of a polynomial is zero."""
    def _repr_latex_(self, /) -> str: ...
    def _repr_html_(self, /) -> str: ...

class PolynomialIdeal:
    """Represent an ideal in a rational polynomial ring.

    The ambient variables are part of the ideal, even if they do not occur
    in its generators. The ideal is represented by its reduced lexicographic
    Gröbner basis, which is used for exact membership and normal forms.

    Parameters
    ----------
    generators : iterable of Expr, str, int or Fraction
        Polynomials generating the ideal, with rational coefficients.
    variables : iterable of Expr or str
        Symbols of the ambient polynomial ring, including any unused
        variables.

    Examples
    --------
    >>> from symrs.commutative import PolynomialIdeal
    >>> ideal = PolynomialIdeal(["x^2*y"], ["x", "y"])
    >>> ideal.contains("y")
    False
    >>> ideal.saturate("x").contains("y")
    True
    """

    def __init__(
        self,
        /,
        generators: Iterable[_Scalar],
        variables: Iterable[_SymbolLike],
        *,
        parameters: Iterable[_SymbolLike] | None = None,
        domain: str | None = None,
        max_basis_terms: int | None = None,
        max_matrix_terms: int | None = None,
        max_critical_pairs: int | None = None,
        max_steps: int | None = None,
        max_coefficient_bits: int | None = None,
    ) -> None:
        """Construct an ideal in the rational polynomial ring on the declared variables."""

    @property
    def variables(self) -> list[str]:
        """Names of the ambient variables in canonical lexicographic order."""

    @property
    def parameters(self) -> list[str]:
        """Names of rational-function field parameters, if any."""

    @property
    def generators(self) -> list[Expr]:
        """The reduced lexicographic Gröbner basis, not the input generator list."""

    @property
    def is_unit_ideal(self) -> bool:
        """Whether the ideal equals the entire ambient ring."""

    @property
    def is_zero(self) -> bool:
        """Whether the ideal contains only zero."""

    def normal_form(self, /, polynomial: _Scalar) -> Expr:
        """Reduce a polynomial by the reduced lexicographic Gröbner basis.

        Parameters
        ----------
        polynomial : Expr, str, int or Fraction
            Polynomial of the ambient ring to reduce.

        Returns
        -------
        Expr
            The unique remainder in that monomial order.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal
        >>> ideal = PolynomialIdeal(["x^2 - 1"], ["x"])
        >>> ideal.normal_form("x^2 + 2") == 3
        True
        """

    def contains(self, /, polynomial: _Scalar) -> bool:
        """Test exact ideal membership by reduction to zero."""

    def equals(self, /, other: PolynomialIdeal) -> bool:
        """Test whether two ideals in the same polynomial ring are equal."""

    def groebner_basis(
        self,
        /,
        order: str = "lex",
        *,
        max_basis_terms: int | None = None,
        max_matrix_terms: int | None = None,
        max_critical_pairs: int | None = None,
        max_steps: int | None = None,
        max_coefficient_bits: int | None = None,
    ) -> list[Expr]:
        """Return a reduced Gröbner basis in the specified order.

        Parameters
        ----------
        order : {'lex', 'grevlex'}, optional
            Lexicographic (default) or graded reverse lexicographic monomial
            order.

        Returns
        -------
        list of Expr
            Polynomials in the reduced basis.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal
        >>> ideal = PolynomialIdeal(["x^2 - 1", "x - 1"], ["x"])
        >>> len(ideal.groebner_basis("grevlex"))
        1
        """

    def sum(self, /, other: PolynomialIdeal) -> PolynomialIdeal:
        """Compute the sum of two ideals.

        Parameters
        ----------
        other : PolynomialIdeal
            Second ideal in the same polynomial ring.

        Returns
        -------
        PolynomialIdeal
            The ideal generated by the union of their generators.
        """

    def __add__(self, value: PolynomialIdeal, /) -> PolynomialIdeal:
        """Form the ideal sum with the right operand."""

    def __radd__(self, value: PolynomialIdeal, /) -> PolynomialIdeal:
        """Form the ideal sum with the left operand."""

    def intersection(self, /, other: PolynomialIdeal) -> PolynomialIdeal:
        """Compute the intersection of two ideals.

        Parameters
        ----------
        other : PolynomialIdeal
            Second ideal in the same polynomial ring.

        Returns
        -------
        PolynomialIdeal
            The ideal of polynomials that belong to both operands.
        """

    def __and__(self, value: PolynomialIdeal, /) -> PolynomialIdeal:
        """Intersect with the ideal on the right."""

    def __rand__(self, value: PolynomialIdeal, /) -> PolynomialIdeal:
        """Intersect with the ideal on the left."""

    def quotient(self, /, divisor: PolynomialIdeal) -> PolynomialIdeal:
        """Compute the ideal quotient by another ideal.

        For ideals I and J, the quotient I : J consists of the ring elements f
        for which fJ is contained in I.

        Parameters
        ----------
        divisor : PolynomialIdeal
            Divisor ideal in the same ring.

        Returns
        -------
        PolynomialIdeal
            The ideal quotient in the ambient ring.
        """

    def __truediv__(self, value: PolynomialIdeal, /) -> PolynomialIdeal:
        """Take the colon ideal with the right operand as divisor."""

    def __rtruediv__(self, value: PolynomialIdeal, /) -> PolynomialIdeal:
        """Take the colon ideal of the left operand by this ideal."""

    def saturate(self, /, factor: _Scalar) -> PolynomialIdeal:
        """Saturate the ideal by a polynomial factor.

        The saturation of I by f consists of g for which f^k g belongs to I for
        some k.

        Parameters
        ----------
        factor : Expr, str, int or Fraction
            Polynomial of the ambient ring to saturate by.

        Returns
        -------
        PolynomialIdeal
            Saturation in the ambient polynomial ring.
        """

    def saturate_ideal(self, /, divisor: PolynomialIdeal) -> PolynomialIdeal:
        """Saturate the ideal by a divisor ideal.

        The saturation of I by J consists of f such that fJ^k is contained in I
        for some k.

        Parameters
        ----------
        divisor : PolynomialIdeal
            Divisor ideal in the same polynomial ring.

        Returns
        -------
        PolynomialIdeal
            Saturation in the ambient polynomial ring.
        """

    def eliminate(self, /, variables: Iterable[_SymbolLike]) -> PolynomialIdeal:
        """Eliminate variables by contracting the ideal to a smaller ring.

        Parameters
        ----------
        variables : iterable of Expr or str
            Variables of the original ring to eliminate.

        Returns
        -------
        PolynomialIdeal
            The ideal intersected with the polynomial ring in the retained
            variables.
        """

    def radical_contains(self, /, polynomial: _Scalar) -> bool:
        """Test whether a positive power of the polynomial belongs to this ideal."""

    def contraction(self, /) -> PolynomialIdeal:
        """Contract the ideal to its ambient polynomial ring."""

    def zero_dimensional_radical(self, /) -> PolynomialIdeal:
        """Compute the radical of a zero-dimensional ideal via Seidenberg's lemma."""

    def radical(self, /) -> PolynomialIdeal:
        """Compute the radical of the ideal.

        Returns
        -------
        PolynomialIdeal
            The ideal of all polynomials with a positive power in the original
            ideal.
        """

    def hilbert_series(
        self,
        /,
        *,
        max_basis_terms: int | None = None,
        max_matrix_terms: int | None = None,
        max_critical_pairs: int | None = None,
        max_steps: int | None = None,
        max_coefficient_bits: int | None = None,
    ) -> HilbertSeries:
        """Compute the total-degree Hilbert series of the quotient.

        Returns
        -------
        HilbertSeries
            Series for the total-degree filtration of the quotient.
        """

    def hilbert_polynomial(self, /) -> HilbertPolynomial:
        """Compute the eventual degree-wise Hilbert function of the quotient.

        Returns
        -------
        HilbertPolynomial
            Polynomial for the dimension of each graded piece in sufficiently
            high degree.
        """

    def affine_hilbert_polynomial(self, /) -> HilbertPolynomial:
        """Compute the eventual cumulative Hilbert function of the quotient.

        Returns
        -------
        HilbertPolynomial
            Polynomial for the dimension of all pieces of degree at most the
            argument, for sufficiently high degree.
        """

    def schreyer_resolution(
        self,
        /,
        *,
        max_pairs: int | None = None,
        max_work: int | None = None,
        max_differentials: int | None = None,
        max_coefficient_bits: int | None = None,
    ) -> SchreyerResolution:
        """Compute a Schreyer free resolution of the quotient.

        Returns
        -------
        SchreyerResolution
            Free resolution with its differentials, not necessarily minimal.
        """

    def betti_table(
        self,
        /,
        *,
        max_pairs: int | None = None,
        max_work: int | None = None,
        max_differentials: int | None = None,
        max_coefficient_bits: int | None = None,
    ) -> GradedBettiTable:
        """Compute the minimal graded Betti table of a homogeneous quotient.

        Returns
        -------
        GradedBettiTable
            Numbers of minimal free generators by homological and internal
            degree.
        """

    def krull_dimension(self, /) -> int | None:
        """Return the Krull dimension of the quotient, or None for the zero ring."""

    def primary_decomposition(self, /) -> list[PrimaryComponent]:
        """Decompose the ideal as an intersection of primary ideals.

        Returns
        -------
        list of PrimaryComponent
            Primary ideals paired with their associated primes, including
            embedded components.
        """

    def zero_dimensional_primary_decomposition(self, /) -> list[PrimaryComponent]:
        """Decompose a zero-dimensional ideal into primary components."""

    def associated_primes(self, /) -> list[PolynomialIdeal]:
        """Return the associated primes of the ideal."""

    def minimal_primes(self, /) -> list[PolynomialIdeal]:
        """Return the minimal (isolated) primes of the ideal."""

    def syzygies(
        self,
        /,
        *,
        max_pairs: int | None = None,
        max_work: int | None = None,
        max_differentials: int | None = None,
        max_coefficient_bits: int | None = None,
    ) -> list[list[Expr]]:
        """Compute polynomial relations among the canonical generators.

        Returns
        -------
        list of list of Expr
            Generating vectors in reduced lexicographic basis order.
        """

class HilbertSeries:
    """Store the total-degree Hilbert series of a polynomial quotient.

    The representation is P(t)/(1 - t)^n, where n is the number of ambient
    variables; common factors are not canceled from this denominator.

    Examples
    --------
    >>> from symrs.commutative import PolynomialIdeal
    >>> series = PolynomialIdeal(["x^2"], ["x"]).hilbert_series()
    >>> series.numerator, series.denominator_exponent
    ([1, 0, -1], 1)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> HilbertSeries:
        """Use an ideal's ``hilbert_series`` method to obtain a HilbertSeries."""

    @property
    def numerator(self) -> list[int]:
        """Numerator coefficients in ascending powers of the series variable."""

    @property
    def denominator_exponent(self) -> int:
        """Exponent of the ambient denominator (1 - t)."""

    @property
    def krull_dimension(self) -> int | None:
        """Order of the pole at one, or None for the zero quotient."""

    @property
    def degree(self) -> int:
        """Multiplicity of the quotient, or zero for the zero quotient."""

class HilbertPolynomial:
    """Store the eventual dimension of graded pieces or their cumulative sum."""

    def __new__(cls, _unconstructible: NoReturn, /) -> HilbertPolynomial:
        """Use an ideal's Hilbert polynomial methods to obtain a HilbertPolynomial."""

    @property
    def coefficients(self) -> list[Fraction]:
        """Exact rational power-basis coefficients in ascending degree; empty for the zero polynomial."""

    def evaluate(self, /, degree: int) -> Fraction:
        """Evaluate the polynomial, including outside the range where it agrees with the Hilbert function."""

class PrimaryComponent:
    """Pair a primary ideal in a decomposition with its radical, the associated prime."""

    def __new__(cls, _unconstructible: NoReturn, /) -> PrimaryComponent:
        """Use ``primary_decomposition`` to obtain a PrimaryComponent."""

    @property
    def primary(self) -> PolynomialIdeal:
        """Primary ideal contributing to the intersection."""

    @property
    def associated_prime(self) -> PolynomialIdeal:
        """Prime radical of this primary ideal."""

class SchreyerResolution:
    """Store a free resolution of a polynomial quotient, not necessarily minimal."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SchreyerResolution:
        """Use ``schreyer_resolution`` to obtain a SchreyerResolution."""

    @property
    def variables(self) -> list[str]:
        """Names of the variables in the ambient polynomial ring."""

    @property
    def parameters(self) -> list[str]:
        """Names of rational-function field parameters, if any."""

    @property
    def differentials(self) -> list[ResolutionDifferential]:
        """Differential matrices starting with the Gröbner presentation."""

    @property
    def shifts(self) -> list[list[int]] | None:
        """Free generator degrees by homological degree, or None for inhomogeneous input."""

    @property
    def betti_table(self) -> GradedBettiTable | None:
        """Minimal graded Betti numbers, or None for inhomogeneous input."""

class ResolutionDifferential:
    """Represent a differential matrix between free modules over the polynomial ring."""

    def __new__(cls, _unconstructible: NoReturn, /) -> ResolutionDifferential:
        """Use the ``differentials`` of a Schreyer resolution to obtain a ResolutionDifferential."""

    @property
    def shape(self) -> tuple[int, int]:
        """Number of rows and columns, including for empty matrices."""

    @property
    def columns(self) -> list[list[Expr]]:
        """Differential matrix columns in source free-generator order."""

class GradedBettiTable:
    """Store multiplicities of shifts in a minimal graded free resolution."""

    def __new__(cls, _unconstructible: NoReturn, /) -> GradedBettiTable:
        """Use ``graded_betti_table`` to obtain a GradedBettiTable."""

    @property
    def projective_dimension(self) -> int | None:
        """Largest homological degree with a nonzero entry, or None for the zero quotient."""

    def get(self, /, homological_degree: int, internal_degree: int) -> int:
        """Return a Betti number by homological and internal degree, or zero if absent."""

    def column(self, /, homological_degree: int) -> dict[int, int] | None:
        """Return a map from internal degree to Betti number, or None if the homological degree is absent."""

class _CommutativeModule(Protocol):
    """Native entry points for polynomial ideals and noncommutative Gröbner bases."""

    NcPolynomial: type[_types.NcPolynomial]
    NcGroebnerLimits: type[_types.NcGroebnerLimits]
    NcGroebnerBasis: type[_types.NcGroebnerBasis]
    PolynomialIdeal: type[_types.PolynomialIdeal]
    HilbertSeries: type[_types.HilbertSeries]
    HilbertPolynomial: type[_types.HilbertPolynomial]
    PrimaryComponent: type[_types.PrimaryComponent]
    SchreyerResolution: type[_types.SchreyerResolution]
    ResolutionDifferential: type[_types.ResolutionDifferential]
    GradedBettiTable: type[_types.GradedBettiTable]
    def nc_groebner_basis(
        self,
        /,
        generators: Iterable[_types.NcPolynomial],
        *,
        order: str = "degree_lex",
        limits: _types.NcGroebnerLimits | None = None,
    ) -> _types.NcGroebnerBasis:
        """Complete a two-sided Gröbner basis in a degree-compatible word order.

        Parameters
        ----------
        generators : iterable of NcPolynomial
            Relations generating the two-sided ideal.
        order : {'degree_lex', 'degree_right_lex'}, optional
            Compare word length first, then compare letters from the left
            (default) or right.
        limits : NcGroebnerLimits or None, optional
            Work bounds; the native defaults apply if omitted.

        Returns
        -------
        NcGroebnerBasis
            The completed basis, never a partial basis.

        Raises
        ------
        ValueError
            If a work limit is exceeded or the word order is invalid.

        Examples
        --------
        >>> from symrs.commutative import NcPolynomial, nc_groebner_basis
        >>> xx = NcPolynomial([(("x", "x"), 1)])
        >>> basis = nc_groebner_basis([xx])
        >>> basis.contains(xx)
        True
        """

    def ideal_quotient(
        self, /, ideal: _types.PolynomialIdeal, divisor: _types.PolynomialIdeal
    ) -> _types.PolynomialIdeal:
        """Compute the ideal quotient by another ideal.

        For ideals I and J, the quotient I : J consists of the ring elements f
        for which fJ is contained in I.

        Parameters
        ----------
        ideal : PolynomialIdeal
            Ideal being divided.
        divisor : PolynomialIdeal
            Divisor ideal in the same ring.

        Returns
        -------
        PolynomialIdeal
            The ideal quotient in the ambient ring.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal, ideal_quotient
        >>> ideal = PolynomialIdeal(["x^2"], ["x"])
        >>> divisor = PolynomialIdeal(["x"], ["x"])
        >>> ideal_quotient(ideal, divisor).equals(divisor)
        True
        """

    def ideal_saturation(
        self, /, ideal: _types.PolynomialIdeal, factor: _Scalar
    ) -> _types.PolynomialIdeal:
        """Saturate the ideal by a polynomial factor.

        The saturation of I by f consists of g for which f^k g belongs to I for
        some k.

        Parameters
        ----------
        ideal : PolynomialIdeal
            Ideal to saturate.
        factor : Expr, str, int or Fraction
            Polynomial of the ambient ring to saturate by.

        Returns
        -------
        PolynomialIdeal
            Saturation in the ambient polynomial ring.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal, ideal_saturation
        >>> ideal = PolynomialIdeal(["x^2*y"], ["x", "y"])
        >>> ideal_saturation(ideal, "x").contains("y")
        True
        """

    def ideal_saturation_ideal(
        self, /, ideal: _types.PolynomialIdeal, divisor: _types.PolynomialIdeal
    ) -> _types.PolynomialIdeal:
        """Saturate the ideal by a divisor ideal.

        The saturation of I by J consists of f such that fJ^k is contained in I
        for some k.

        Parameters
        ----------
        ideal : PolynomialIdeal
            Ideal to saturate.
        divisor : PolynomialIdeal
            Divisor ideal in the same polynomial ring.

        Returns
        -------
        PolynomialIdeal
            Saturation in the ambient polynomial ring.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal, ideal_saturation_ideal
        >>> ideal = PolynomialIdeal(["x^2*y"], ["x", "y"])
        >>> divisor = PolynomialIdeal(["x"], ["x", "y"])
        >>> ideal_saturation_ideal(ideal, divisor).contains("y")
        True
        """

    def eliminate_variables(
        self, /, ideal: _types.PolynomialIdeal, eliminated: Iterable[_SymbolLike]
    ) -> _types.PolynomialIdeal:
        """Eliminate variables by contracting the ideal to a smaller ring.

        Parameters
        ----------
        ideal : PolynomialIdeal
            Ideal in the original ring.
        eliminated : iterable of Expr or str
            Variables of the original ring to eliminate.

        Returns
        -------
        PolynomialIdeal
            The ideal intersected with the polynomial ring in the retained
            variables.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal, eliminate_variables
        >>> ideal = PolynomialIdeal(["x - y", "y^2 - 1"], ["x", "y"])
        >>> eliminate_variables(ideal, ["x"]).contains("y^2 - 1")
        True
        """

    def radical_contains(self, /, ideal: _types.PolynomialIdeal, polynomial: _Scalar) -> bool:
        """Test membership in the radical of an ideal.

        Parameters
        ----------
        ideal : PolynomialIdeal
            Ideal whose radical is tested.
        polynomial : Expr, str, int or Fraction
            Candidate polynomial in the same ring.

        Returns
        -------
        bool
            True if some positive power of the polynomial belongs to the ideal.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal, radical_contains
        >>> ideal = PolynomialIdeal(["x^2"], ["x"])
        >>> radical_contains(ideal, "x")
        True
        """

    def zero_dimensional_radical(
        self, /, ideal: _types.PolynomialIdeal
    ) -> _types.PolynomialIdeal:
        """Compute the radical of a zero-dimensional ideal.

        Parameters
        ----------
        ideal : PolynomialIdeal
            Ideal defining the quotient or decomposition.

        Returns
        -------
        PolynomialIdeal
            A radical ideal defining the same points with multiplicities
            removed.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal, zero_dimensional_radical
        >>> ideal = PolynomialIdeal(["(x - 1)^2"], ["x"])
        >>> zero_dimensional_radical(ideal).contains("x - 1")
        True
        """

    def hilbert_series(
        self,
        /,
        ideal: _types.PolynomialIdeal,
        *,
        max_basis_terms: int | None = None,
        max_matrix_terms: int | None = None,
        max_critical_pairs: int | None = None,
        max_steps: int | None = None,
        max_coefficient_bits: int | None = None,
    ) -> _types.HilbertSeries:
        """Compute the total-degree Hilbert series.

        Parameters
        ----------
        ideal : PolynomialIdeal
            Ideal defining the quotient or decomposition.

        Returns
        -------
        HilbertSeries
            The Hilbert series of the associated graded quotient.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal, hilbert_series
        >>> ideal = PolynomialIdeal(["x^2"], ["x"])
        >>> hilbert_series(ideal).degree
        2
        """

    def hilbert_polynomial(self, /, ideal: _types.PolynomialIdeal) -> _types.HilbertPolynomial:
        """Compute the eventual degree-wise Hilbert function.

        Parameters
        ----------
        ideal : PolynomialIdeal
            Ideal defining the quotient or decomposition.

        Returns
        -------
        HilbertPolynomial
            A polynomial giving the dimension of each sufficiently large graded
            piece.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal, hilbert_polynomial
        >>> ideal = PolynomialIdeal(["x^2"], ["x", "y"])
        >>> hilbert_polynomial(ideal).evaluate(10) == 2
        True
        """

    def affine_hilbert_polynomial(
        self, /, ideal: _types.PolynomialIdeal
    ) -> _types.HilbertPolynomial:
        """Compute the eventual cumulative Hilbert function.

        Parameters
        ----------
        ideal : PolynomialIdeal
            Ideal defining the quotient or decomposition.

        Returns
        -------
        HilbertPolynomial
            A polynomial giving the dimension through each sufficiently large
            degree.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal, affine_hilbert_polynomial
        >>> ideal = PolynomialIdeal(["x^2"], ["x", "y"])
        >>> affine_hilbert_polynomial(ideal).evaluate(10) == 21
        True
        """

    def krull_dimension(self, /, ideal: _types.PolynomialIdeal) -> int | None:
        """Compute the Krull dimension of the quotient.

        Parameters
        ----------
        ideal : PolynomialIdeal
            Ideal defining the quotient or decomposition.

        Returns
        -------
        int or None
            The Krull dimension, or None if the quotient is the zero ring.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal, krull_dimension
        >>> ideal = PolynomialIdeal(["x*y"], ["x", "y"])
        >>> krull_dimension(ideal)
        1
        """

    def primary_decomposition(
        self, /, ideal: _types.PolynomialIdeal
    ) -> list[_types.PrimaryComponent]:
        """Express the ideal as an intersection of primary ideals.

        Parameters
        ----------
        ideal : PolynomialIdeal
            Ideal defining the quotient or decomposition.

        Returns
        -------
        list of PrimaryComponent
            Primary components paired with their associated primes.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal, primary_decomposition
        >>> ideal = PolynomialIdeal(["x*y"], ["x", "y"])
        >>> len(primary_decomposition(ideal))
        2
        """

    def associated_primes(
        self, /, ideal: _types.PolynomialIdeal
    ) -> list[_types.PolynomialIdeal]:
        """Return the associated primes of the ideal."""

    def minimal_primes(
        self, /, ideal: _types.PolynomialIdeal
    ) -> list[_types.PolynomialIdeal]:
        """Return the minimal (isolated) primes of the ideal."""

    def zero_dimensional_primary_decomposition(
        self, /, ideal: _types.PolynomialIdeal
    ) -> list[_types.PrimaryComponent]:
        """Decompose a zero-dimensional ideal into primary components.

        Parameters
        ----------
        ideal : PolynomialIdeal
            Ideal defining the quotient or decomposition.

        Returns
        -------
        list of PrimaryComponent
            Primary ideals and their associated primes, retaining
            multiplicities.

        Examples
        --------
        >>> from symrs.commutative import PolynomialIdeal, zero_dimensional_primary_decomposition
        >>> ideal = PolynomialIdeal(["x^2 - 1"], ["x"])
        >>> len(zero_dimensional_primary_decomposition(ideal))
        2
        """

    def multivariate_syzygy_generators(
        self,
        /,
        generators: Iterable[_Scalar],
        variables: Iterable[_SymbolLike],
        *,
        parameters: Iterable[_SymbolLike] | None = None,
        domain: str | None = None,
        max_pairs: int | None = None,
        max_work: int | None = None,
        max_differentials: int | None = None,
        max_coefficient_bits: int | None = None,
    ) -> list[list[Expr]]:
        """Compute a generating set for the polynomial relations among the inputs.

        Parameters
        ----------
        generators : iterable of Expr, str, int or Fraction
            Polynomials generating the ideal, with rational coefficients.
        variables : iterable of Expr or str
            Symbols of the ambient polynomial ring, including any unused
            variables.

        Returns
        -------
        list of list of Expr
            Syzygy vectors whose entries follow the original generator order.

        Examples
        --------
        >>> from symrs.commutative import multivariate_syzygy_generators
        >>> len(multivariate_syzygy_generators(["x", "y"], ["x", "y"]))
        1
        """

    def schreyer_resolution(
        self,
        /,
        generators: Iterable[_Scalar],
        variables: Iterable[_SymbolLike],
        *,
        parameters: Iterable[_SymbolLike] | None = None,
        domain: str | None = None,
        max_pairs: int | None = None,
        max_work: int | None = None,
        max_differentials: int | None = None,
        max_coefficient_bits: int | None = None,
    ) -> _types.SchreyerResolution:
        """Compute a Schreyer free resolution for the quotient.

        Parameters
        ----------
        generators : iterable of Expr, str, int or Fraction
            Polynomials generating the ideal, with rational coefficients.
        variables : iterable of Expr or str
            Symbols of the ambient polynomial ring, including any unused
            variables.

        Returns
        -------
        SchreyerResolution
            A free resolution whose first differential uses a Gröbner
            presentation.

        Examples
        --------
        >>> from symrs.commutative import schreyer_resolution
        >>> schreyer_resolution(["x", "y"], ["x", "y"]).differentials[1].shape
        (2, 1)
        """

    def graded_betti_table(
        self,
        /,
        generators: Iterable[_Scalar],
        variables: Iterable[_SymbolLike],
        *,
        parameters: Iterable[_SymbolLike] | None = None,
        domain: str | None = None,
        max_pairs: int | None = None,
        max_work: int | None = None,
        max_differentials: int | None = None,
        max_coefficient_bits: int | None = None,
    ) -> _types.GradedBettiTable:
        """Compute the minimal graded Betti table for a homogeneous quotient.

        Parameters
        ----------
        generators : iterable of Expr, str, int or Fraction
            Polynomials generating the ideal, with rational coefficients.
        variables : iterable of Expr or str
            Symbols of the ambient polynomial ring, including any unused
            variables.

        Returns
        -------
        GradedBettiTable
            Numbers of minimal free generators by homological degree and shift.

        Examples
        --------
        >>> from symrs.commutative import graded_betti_table
        >>> graded_betti_table(["x", "y"], ["x", "y"]).get(1, 1)
        2
        """

class PrimeCurve:
    """A nonsingular short Weierstrass curve over a prime field.

    The affine equation is ``y**2 = x**3 + a*x + b`` over the field
    of order ``p``. The group also contains the point at infinity.

    Parameters
    ----------
    characteristic : int
        Prime ``p`` greater than 3.
    a, b : int
        Nonnegative coefficients, reduced modulo ``p``.

    Examples
    --------
    >>> from symrs.crypto import PrimeCurve
    >>> curve = PrimeCurve(5, 1, 0)
    >>> p, q = curve.point(0, 0), curve.point(2, 0)
    >>> curve.add(p, q).coordinates
    (3, 0)
    >>> curve.mul(p, 2).is_identity
    True
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __init__(self, /, characteristic: int, a: int, b: int) -> None:
        """Initialize a nonsingular curve from its characteristic and coefficients."""

    @property
    def characteristic(self) -> int:
        """Prime characteristic of the field of definition."""

    @property
    def coefficients(self) -> tuple[int, int]:
        """Curve coefficients ``(a, b)`` as canonical field residues."""

    def identity(self, /) -> PrimePoint:
        """Return the point at infinity, the identity for addition."""

    def point(self, /, x: int, y: int) -> PrimePoint:
        """Construct an affine point on this curve.

        Parameters
        ----------
        x, y : int
            Nonnegative coordinates, reduced modulo the characteristic.

        Returns
        -------
        PrimePoint
            The validated point on the curve.

        Raises
        ------
        ValueError
            If the reduced coordinates do not satisfy the curve equation.
        """

    def add(self, /, left: PrimePoint, right: PrimePoint) -> PrimePoint:
        """Add two points on this curve.

        Parameters
        ----------
        left, right : PrimePoint
            Points on this curve, including the identity.

        Returns
        -------
        PrimePoint
            The group sum.
        """

    def negate(self, /, point: PrimePoint) -> PrimePoint:
        """Return the additive inverse of a point on this curve."""

    def mul(self, /, point: PrimePoint, scalar: int) -> PrimePoint:
        """Multiply a point on this curve by a nonnegative integer.

        Parameters
        ----------
        point : PrimePoint
            Point on this curve.
        scalar : int
            Nonnegative multiplier with at most 8192 bits.

        Returns
        -------
        PrimePoint
            The group multiple, or the identity for a zero scalar.
        """

    def point_order(self, /, point: PrimePoint, bound: int) -> int:
        """Find the exact additive order of a point using at most ``bound`` additions."""

    def extend(self, /, field: FiniteExtField) -> ExtensionCurve:
        """Base-change this prime curve to a finite extension field of the same characteristic."""

    def weil_pairing(self, /, left: PrimePoint, right: PrimePoint, order: int) -> int:
        """Compute the Weil pairing of two torsion points.

        Parameters
        ----------
        left, right : PrimePoint
            Points on this curve killed by ``order``.
        order : int
            Pairing order, at least two and coprime to the characteristic.

        Returns
        -------
        int
            Pairing value as a canonical residue in the prime field.

        Raises
        ------
        ValueError
            If the points are on a different curve, the order is invalid,
            or either point is not killed by that order.

        Examples
        --------
        >>> from symrs.crypto import PrimeCurve
        >>> curve = PrimeCurve(5, 1, 0)
        >>> curve.weil_pairing(curve.point(0, 0), curve.point(2, 0), 2)
        4
        """

    def tate_pairing(self, /, left: PrimePoint, right: PrimePoint, order: int) -> int:
        """Compute the reduced Tate pairing over the prime field.

        Parameters
        ----------
        left : PrimePoint
            Point on this curve killed by ``order``.
        right : PrimePoint
            Point on this curve representing a class modulo multiples of ``order``.
        order : int
            Pairing order, at least two and dividing ``p - 1``.

        Returns
        -------
        int
            Pairing value as a canonical residue in the prime field.

        Raises
        ------
        ValueError
            If the points are on a different curve, the order is invalid,
            or the left point is not killed by that order.

        Examples
        --------
        >>> from symrs.crypto import PrimeCurve
        >>> curve = PrimeCurve(5, 1, 0)
        >>> curve.tate_pairing(curve.point(0, 0), curve.point(2, 0), 2)
        4
        """

    def velu_isogeny(self, /, kernel: Sequence[PrimePoint]) -> VeluIsogeny:
        """Construct the Vélu isogeny for an explicit subgroup.

        Parameters
        ----------
        kernel : sequence of PrimePoint
            Distinct points on this curve forming a subgroup of order at most
            256. Include the point at infinity.

        Returns
        -------
        VeluIsogeny
            The separable quotient map with the supplied kernel.

        Examples
        --------
        >>> from symrs.crypto import PrimeCurve
        >>> curve = PrimeCurve(5, 1, 0)
        >>> point = curve.point(0, 0)
        >>> quotient = curve.velu_isogeny([curve.identity(), point])
        >>> quotient.degree, quotient.evaluate(point).is_identity
        (2, True)
        """
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class PrimePoint:
    """A point on a short Weierstrass curve over a prime field.

    Use ``PrimeCurve.point`` to create an affine point or
    ``PrimeCurve.identity`` to obtain the point at infinity. Group operations
    are methods of the curve.

    Examples
    --------
    >>> from symrs.crypto import PrimeCurve
    >>> curve = PrimeCurve(5, 0, 1)
    >>> point = curve.point(0, 1)
    >>> point.coordinates
    (0, 1)
    >>> curve.add(point, curve.negate(point)).coordinates is None
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> PrimePoint:
        """Prevent direct construction; use a point factory on ``PrimeCurve``."""

    @property
    def curve(self) -> PrimeCurve:
        """Curve to which the point belongs."""

    @property
    def coordinates(self) -> tuple[int, int] | None:
        """Affine coordinates as canonical residues, or None at infinity."""

    @property
    def is_identity(self) -> bool:
        """Whether this is the point at infinity."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class ExtensionCurve:
    """A short Weierstrass elliptic curve over a finite extension field."""

    def __init__(
        self, /, field: FiniteExtField, a: ExtFieldElem, b: ExtFieldElem
    ) -> None: ...
    @property
    def field(self) -> FiniteExtField: ...
    @property
    def coefficients(self) -> tuple[ExtFieldElem, ExtFieldElem]: ...
    def _repr_latex_(self) -> str: ...
    def identity(self, /) -> ExtensionPoint: ...
    def point(self, /, x: ExtFieldElem, y: ExtFieldElem) -> ExtensionPoint: ...
    def embed_prime(self, /, point: PrimePoint) -> ExtensionPoint: ...
    def add(self, /, left: ExtensionPoint, right: ExtensionPoint) -> ExtensionPoint: ...
    def negate(self, /, point: ExtensionPoint) -> ExtensionPoint: ...
    def mul(self, /, point: ExtensionPoint, scalar: int) -> ExtensionPoint: ...
    def point_order(self, /, point: ExtensionPoint, bound: int) -> int: ...
    def weil_pairing(
        self, /, left: ExtensionPoint, right: ExtensionPoint, order: int
    ) -> ExtFieldElem: ...
    def tate_pairing(
        self, /, left: ExtensionPoint, right: ExtensionPoint, order: int
    ) -> ExtFieldElem: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class ExtensionPoint:
    """A rational point on an ``ExtensionCurve``."""

    def __new__(cls, _unconstructible: NoReturn, /) -> ExtensionPoint: ...
    @property
    def curve(self) -> ExtensionCurve: ...
    @property
    def coordinates(self) -> tuple[ExtFieldElem, ExtFieldElem] | None: ...
    @property
    def is_identity(self) -> bool: ...
    def _repr_latex_(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class VeluIsogeny:
    """A separable quotient map with a finite subgroup as its kernel.

    Use ``PrimeCurve.velu_isogeny`` to specify all kernel points, or
    ``VeluIsogeny.from_generator`` for a cyclic kernel. The map sends every
    kernel point to the identity of the quotient curve.

    Examples
    --------
    >>> from symrs.crypto import PrimeCurve, VeluIsogeny
    >>> curve = PrimeCurve(5, 1, 0)
    >>> quotient = VeluIsogeny.from_generator(curve.point(0, 0), 2)
    >>> quotient.degree, quotient.evaluate(curve.point(0, 0)).is_identity
    (2, True)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> VeluIsogeny:
        """Prevent direct construction; use a subgroup or generator factory."""

    @staticmethod
    def from_generator(generator: PrimePoint, order: int) -> VeluIsogeny:
        """Construct the Vélu quotient by a cyclic subgroup.

        Parameters
        ----------
        generator : PrimePoint
            Rational point on the source curve.
        order : int
            Exact additive order of the generator, from 1 to 256.

        Returns
        -------
        VeluIsogeny
            The separable quotient map whose kernel is generated by ``generator``.
        """

    @property
    def source(self) -> PrimeCurve:
        """Source curve on which the kernel is defined."""

    @property
    def target(self) -> PrimeCurve:
        """Quotient curve to which points are mapped."""

    @property
    def degree(self) -> int:
        """Degree of the isogeny, equal to the kernel order."""

    @property
    def kernel(self) -> list[PrimePoint]:
        """Kernel points, including the point at infinity."""

    def evaluate(self, /, point: PrimePoint) -> PrimePoint:
        """Map a source point to the quotient curve.

        Parameters
        ----------
        point : PrimePoint
            Point on the source curve.

        Returns
        -------
        PrimePoint
            Image on the target curve, the identity if ``point`` is in the kernel.
        """

class FiniteExtField:
    """A finite field presented as a prime-field polynomial quotient.

    For a prime ``p`` and an irreducible polynomial ``f`` of degree ``m``,
    the quotient ``F_p[t]/(f)`` has ``p**m`` elements.

    Parameters
    ----------
    characteristic : int
        Prime ``p``.
    modulus : sequence of int
        Nonnegative coefficients of ``f``, from constant to highest degree.
        The polynomial is reduced modulo ``p`` and made monic. It must
        have positive degree and be irreducible.

    Examples
    --------
    >>> from symrs.crypto import FiniteExtField
    >>> field = FiniteExtField(2, [1, 1, 1])  # t**2 + t + 1
    >>> field.cardinality
    4
    >>> t = field.element([0, 1])
    >>> (t * t).coefficients
    [1, 1]
    >>> t in field
    True
    """

    def __init__(self, /, characteristic: int, modulus: Sequence[int]) -> None:
        """Initialize the field from a prime and an irreducible modulus."""

    @property
    def characteristic(self) -> int:
        """Prime characteristic of the field."""

    @property
    def degree(self) -> int:
        """Degree of the defining polynomial over the prime field."""

    @property
    def cardinality(self) -> int:
        """Number of elements, equal to ``characteristic**degree``."""

    def element(self, /, coefficients: Sequence[int]) -> ExtFieldElem:
        """Construct an element from a polynomial representative.

        Parameters
        ----------
        coefficients : sequence of int
            Nonnegative coefficients in ascending degree order.

        Returns
        -------
        ExtFieldElem
            The element after reduction modulo the characteristic and the
            defining polynomial.
        """

    def constant(self, /, value: int) -> ExtFieldElem:
        """Embed a nonnegative integer as a constant, reduced modulo the characteristic."""

    def __contains__(self, key: object, /) -> bool:
        """Test whether the object is an element with this same field presentation."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class ExtFieldElem:
    """An element of a finite extension field in a polynomial basis.

    Create elements with ``FiniteExtField.element`` or
    ``FiniteExtField.constant``. Addition, subtraction and multiplication
    require operands with the same defining field presentation.

    Examples
    --------
    >>> from symrs.crypto import FiniteExtField
    >>> field = FiniteExtField(2, [1, 1, 1])
    >>> t = field.element([0, 1])
    >>> (t * t.inverse()).coefficients
    [1]
    >>> t.minimal_polynomial()
    [1, 1, 1]
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> ExtFieldElem:
        """Prevent direct construction; use a factory on ``FiniteExtField``."""

    @property
    def coefficients(self) -> list[int]:
        """Canonical coefficients in ascending degree order, with trailing zeros omitted."""

    def __add__(self, value: ExtFieldElem, /) -> ExtFieldElem:
        """Add another element of the same field presentation."""

    def __radd__(self, value: ExtFieldElem, /) -> ExtFieldElem:
        """Add this element to a left operand of the same field presentation."""

    def __sub__(self, value: ExtFieldElem, /) -> ExtFieldElem:
        """Subtract another element of the same field presentation."""

    def __rsub__(self, value: ExtFieldElem, /) -> ExtFieldElem:
        """Subtract this element from a left operand of the same field presentation."""

    def __neg__(self, /) -> ExtFieldElem:
        """Return the additive inverse in the same field."""

    def __mul__(self, value: ExtFieldElem, /) -> ExtFieldElem:
        """Multiply by another element of the same field presentation."""

    def __rmul__(self, value: ExtFieldElem, /) -> ExtFieldElem:
        """Multiply a left operand of the same field presentation by this element."""

    def pow(self, /, exponent: int) -> ExtFieldElem:
        """Raise this element to a nonnegative integer power.

        Parameters
        ----------
        exponent : int
            Nonnegative exponent.

        Returns
        -------
        ExtFieldElem
            Power in the same field.
        """

    def inverse(self, /) -> ExtFieldElem:
        """Return the multiplicative inverse of a nonzero element.

        Returns
        -------
        ExtFieldElem
            Element whose product with this one is one.

        Raises
        ------
        ZeroDivisionError
            If this element is zero.
        """

    def frobenius(self, /) -> ExtFieldElem:
        """Apply Frobenius by raising this element to the characteristic."""

    def trace(self, /) -> int:
        """Sum the iterates of Frobenius over the extension degree.

        Returns
        -------
        int
            Field trace as a canonical residue in the prime subfield.
        """

    def norm(self, /) -> int:
        """Multiply the iterates of Frobenius over the extension degree.

        Returns
        -------
        int
            Field norm as a canonical residue in the prime subfield.
        """

    def minimal_polynomial(self, /) -> list[int]:
        """Find the minimal polynomial of this element over the prime field.

        Returns
        -------
        list of int
            Canonical coefficients in ascending degree order.
        """
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class BooleanGroebnerBasis:
    """A Gröbner basis for Boolean polynomials over the two-element field.

    The ring imposes ``x_i**2 = x_i`` for every variable, so monomials
    are squarefree. Bit ``i`` in a monomial mask represents ``x_i``; mask
    zero represents the constant one. An empty list represents zero.

    Parameters
    ----------
    variables : int
        Number of variables, from 0 to 64.
    generators : sequence of sequences of int
        One list of monomial masks per generator. Repeated masks cancel
        in pairs.
    max_work : int, optional
        Work budget for computing the basis; exhaustion raises ``RuntimeError``.

    Examples
    --------
    >>> from symrs.crypto import BooleanGroebnerBasis
    >>> basis = BooleanGroebnerBasis(2, [[1, 2]])  # x_0 + x_1
    >>> basis.reduce([3, 1])  # x_0*x_1 + x_0 vanishes modulo the ideal
    []
    """

    def __init__(
        self, /, variables: int, generators: Sequence[Sequence[int]], *, max_work: int = 1_000_000
    ) -> None:
        """Compute a Boolean Gröbner basis from generators encoded as monomial masks."""

    @property
    def polynomials(self) -> list[list[int]]:
        """Basis polynomials as monomial masks, excluding the implicit Boolean equations."""

    @property
    def is_unit(self) -> bool:
        """Whether the ideal contains one."""

    def reduce(self, /, masks: Sequence[int], *, max_work: int = 1_000_000) -> list[int]:
        """Reduce a Boolean polynomial to normal form.

        Parameters
        ----------
        masks : sequence of int
            Nonnegative monomial masks using the variables of the basis.
        max_work : int, optional
            Work budget for reduction; exhaustion raises ``RuntimeError``.

        Returns
        -------
        list of int
            Masks of the normal form, or an empty list for zero.
        """
    def _repr_latex_(self, /) -> str: ...

class FqGroebnerBasis:
    """A Gröbner basis of multivariate polynomials over a prime field.

    The term order is graded reverse lexicographic. Field equations
    ``x_i**p = x_i`` are not implicit in this polynomial ring.

    Parameters
    ----------
    characteristic : int
        Prime ``p``.
    variables : int
        Number of variables, from 0 to 64.
    generators : sequence of sequences of tuple
        Each term is an ``(exponents, coefficient)`` pair with one
        nonnegative exponent per variable and a nonnegative coefficient
        reduced modulo ``p``.
    max_work : int, optional
        Work budget for computing the basis; exhaustion raises ``RuntimeError``.

    Examples
    --------
    >>> from symrs.crypto import FqGroebnerBasis
    >>> basis = FqGroebnerBasis(5, 1, [[([1], 1), ([0], 4)]])  # x - 1
    >>> basis.reduce([([2], 1)])  # x**2 reduces to 1
    [([0], 1)]
    """

    def __init__(
        self,
        /,
        characteristic: int,
        variables: int,
        generators: Sequence[Sequence[tuple[Sequence[int], int]]],
        *,
        max_work: int = 1_000_000,
    ) -> None:
        """Compute a Gröbner basis from prime-field polynomial generators."""

    @property
    def polynomials(self) -> list[list[tuple[list[int], int]]]:
        """Basis polynomials as lists of nonzero ``(exponents, coefficient)`` terms."""

    @property
    def is_unit(self) -> bool:
        """Whether the ideal contains one."""

    def reduce(
        self, /, terms: Sequence[tuple[Sequence[int], int]], *, max_work: int = 1_000_000
    ) -> list[tuple[list[int], int]]:
        """Reduce a prime-field polynomial to normal form.

        Parameters
        ----------
        terms : sequence of tuple
            Pairs of nonnegative exponent vectors and coefficient representatives.
            Each vector has one exponent per variable.
        max_work : int, optional
            Work budget for reduction; exhaustion raises ``RuntimeError``.

        Returns
        -------
        list of tuple
            Nonzero ``(exponents, coefficient)`` terms of the normal form in
            descending graded reverse lexicographic order.
        """
    def _repr_latex_(self, /) -> str: ...

class LatticeBasis:
    """An integer lattice represented by a full-row-rank basis.

    The lattice consists of integer linear combinations of the rows. A
    basis can have fewer rows than ambient coordinates.

    Parameters
    ----------
    rows : sequence of sequences of int
        Nonempty, rectangular matrix of linearly independent integer rows.

    Examples
    --------
    >>> from symrs.crypto import LatticeBasis
    >>> lattice = LatticeBasis([[1, 1], [1, 0]])
    >>> reduced, transform = lattice.lll()
    >>> reduced
    [[1, 0], [0, 1]]
    >>> lattice.nearest_plane([2, 0])
    ([2, 0], [0, 2])
    """

    def __init__(self, /, rows: Sequence[Sequence[int]]) -> None:
        """Initialize the lattice from independent integer row vectors."""

    def lll(
        self, /, *, delta: _Scalar | None = None, max_steps: int | None = None
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Reduce the row basis with the exact Lenstra-Lenstra-Lovász algorithm.

        Parameters
        ----------
        delta : int, Fraction, str, Expr or None, optional
            Exact Lovász parameter strictly between ``1/4`` and ``1``.
            None selects ``3/4``. Strings and expressions must evaluate to
            unconditional rational constants.
        max_steps : int or None, optional
            Positive limit on row visits. None selects 100,000.

        Returns
        -------
        reduced_basis : list of list of int
            Reduced rows spanning the same lattice.
        transform : list of list of int
            Unimodular integer matrix. Multiplying it by the original basis
            on the right gives ``reduced_basis``.

        Raises
        ------
        RuntimeError
            If the row-visit budget is exhausted. No partial result is returned.
        """

    def bkz(
        self,
        /,
        block_size: int,
        *,
        delta: _Scalar | None = None,
        max_steps: int = 100_000,
        max_nodes: int = 1_000_000,
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Reduce the row basis with exact, bounded block Korkine-Zolotarev reduction.

        A block size equal to the rank puts a shortest nonzero lattice vector
        in the first row.

        Parameters
        ----------
        block_size : int
            Block size from 2 through the basis rank.
        delta : int, Fraction, str, Expr or None, optional
            Exact Lovász parameter strictly between ``1/4`` and ``1``.
            None selects ``3/4``. Strings and expressions must evaluate to
            unconditional rational constants.
        max_steps : int, optional
            Positive limit on LLL row visits; the default is 100,000.
        max_nodes : int, optional
            Positive limit on visited enumeration nodes; the default is
            1,000,000.

        Returns
        -------
        reduced_basis : list of list of int
            Reduced rows spanning the same lattice.
        transform : list of list of int
            Unimodular integer matrix. Multiplying it by the original basis
            on the right gives ``reduced_basis``.

        Raises
        ------
        RuntimeError
            If either work budget is exhausted. No partial result is returned.
        """

    def nearest_plane(self, /, target: Iterable[_Scalar]) -> tuple[list[int], list[int]]:
        """Approximate the nearest lattice point using Babai rounding.

        The method works in exact arithmetic but does not guarantee a closest
        point. It implicitly projects the target onto the span of the basis
        and rounds half-integer ties away from zero.

        Parameters
        ----------
        target : iterable of int, Fraction, str or Expr
            Exact rational coordinates, one for each column of the basis.
            Strings and expressions must evaluate to unconditional rational
            constants.

        Returns
        -------
        point : list of int
            Approximate nearest lattice point.
        coefficients : list of int
            Integer coefficients expressing ``point`` in the original row basis.
        """

    def exact_svp(
        self,
        /,
        *,
        max_nodes: int = 1_000_000,
        block_size: int | None = None,
        delta: _Scalar | None = None,
        max_steps: int | None = None,
        max_bkz_nodes: int = 1_000_000,
    ) -> SvpCertificate:
        """Find a shortest nonzero lattice vector by exact enumeration.

        Set ``block_size`` for BKZ pre-reduction instead of LLL.
        """

    def exact_cvp(
        self,
        /,
        target: Iterable[_Scalar],
        *,
        method: Literal["enumeration", "kannan_embedding"] = "enumeration",
        max_nodes: int = 1_000_000,
        block_size: int | None = None,
        delta: _Scalar | None = None,
        max_steps: int | None = None,
        max_bkz_nodes: int = 1_000_000,
    ) -> CvpCertificate:
        """Find a closest lattice point to an exact rational target.

        The target may lie outside the row span. Set ``block_size`` for BKZ
        pre-reduction instead of LLL.
        """
    def _repr_latex_(self, /) -> str: ...
    def _repr_html_(self, /) -> str: ...

class SvpCertificate:
    """An exact shortest-vector witness in the original lattice basis."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SvpCertificate:
        """Disallow direct construction; use ``LatticeBasis.exact_svp``."""

    @property
    def point(self) -> tuple[list[int], list[int]]:
        """Return the lattice vector and its integer coefficients in the original row basis."""

    @property
    def squared_norm(self) -> int:
        """Return the exact squared Euclidean norm of the witness."""

    def verify(self, /, basis: LatticeBasis, *, max_nodes: int = 1_000_000) -> bool:
        """Check the witness by replaying the bounded optimality search on the original basis."""

class CvpCertificate:
    """An exact closest-point witness in the original lattice basis."""

    def __new__(cls, _unconstructible: NoReturn, /) -> CvpCertificate:
        """Disallow direct construction; use ``LatticeBasis.exact_cvp``."""

    @property
    def point(self) -> tuple[list[int], list[int]]:
        """Return the lattice point and its integer coefficients in the original row basis."""

    @property
    def squared_distance(self) -> Fraction:
        """Return the exact squared Euclidean distance to the target."""

    def verify(
        self,
        /,
        basis: LatticeBasis,
        target: Iterable[_Scalar],
        *,
        max_nodes: int = 1_000_000,
    ) -> bool:
        """Check the witness by replaying the bounded optimality search for the target."""

class R1csSystem:
    """A system of rank-one constraints over a prime field.

    For each constraint the product of two linear forms in the witness
    must equal a third form. Wire zero is the constant one.

    Parameters
    ----------
    characteristic : int
        Prime ``p``.
    wire_count : int
        Total number of wires, including the constant wire.
    constraints : sequence of tuple
        Triples ``(left, right, output)`` of linear forms. Each form is
        a sequence of ``(wire, coefficient)`` pairs with zero-based wire
        indices and nonnegative coefficients reduced modulo ``p``.

    Examples
    --------
    >>> from symrs.crypto import R1csSystem
    >>> square = ([(1, 1)], [(1, 1)], [(2, 1)])  # wire 1 squared = wire 2
    >>> system = R1csSystem(5, 3, [square])
    >>> system.check_witness([1, 2, 4])
    True
    >>> system.check_witness([1, 2, 3])
    False
    """

    def __init__(
        self,
        /,
        characteristic: int,
        wire_count: int,
        constraints: Sequence[
            tuple[Sequence[tuple[int, int]], Sequence[tuple[int, int]], Sequence[tuple[int, int]]]
        ],
    ) -> None:
        """Initialize the system from triples of sparse linear forms."""

    @property
    def wire_count(self) -> int:
        """Total number of wires, including the constant wire."""

    @property
    def constraint_count(self) -> int:
        """Number of rank-one equations in the system."""

    def check_witness(self, /, witness: Sequence[int]) -> bool:
        """Check whether a full witness satisfies every constraint.

        Parameters
        ----------
        witness : sequence of int
            One nonnegative value per wire, reduced modulo the characteristic.
            The first value must represent one.

        Returns
        -------
        bool
            True if all equations hold, False otherwise.

        Raises
        ------
        ValueError
            If the length is wrong or wire zero does not represent one.
        """

    def to_qap(self, /) -> Qap:
        """Interpolate the constraints as a quadratic arithmetic program.

        Constraint rows are assigned consecutive field points starting at
        zero. The number of rows must not exceed the characteristic or the
        supported polynomial degree.

        Returns
        -------
        Qap
            Polynomial representation of the rank-one constraints.
        """

    def find_underconstrained_witnesses(
        self, /, fixed: Sequence[tuple[int, int]], *, max_work: int = 1_000_000
    ) -> list[list[int]]:
        """Classify the number of witnesses extending a partial assignment.

        Parameters
        ----------
        fixed : sequence of tuple
            Distinct ``(wire, value)`` assignments with nonnegative values
            reduced modulo the characteristic. Do not include wire zero;
            at most 64 wires may remain free.
        max_work : int, optional
            Shared work budget for constructing and solving the resulting
            polynomial system.

        Returns
        -------
        list of list of int
            No witnesses for an inconsistent assignment, one for a unique
            completion, or two distinct witnesses to certify nonuniqueness.
            Each returned witness includes the constant wire.

        Raises
        ------
        RuntimeError
            If the work budget is exhausted before the classification is known.

        Examples
        --------
        >>> from symrs.crypto import R1csSystem
        >>> square = ([(1, 1)], [(1, 1)], [(2, 1)])
        >>> system = R1csSystem(5, 3, [square])
        >>> system.find_underconstrained_witnesses([(1, 2)])
        [[1, 2, 4]]
        """
    def _repr_html_(self, /) -> str: ...

class Qap:
    """A quadratic arithmetic program obtained by interpolating constraints.

    Create one with ``R1csSystem.to_qap``. For a witness, the polynomial
    ``left*right - output`` is divisible by the vanishing polynomial if and
    only if the witness satisfies the original constraints. All coefficient
    lists are in ascending degree order, with an empty list for zero.

    Examples
    --------
    >>> from symrs.crypto import R1csSystem
    >>> square = ([(1, 1)], [(1, 1)], [(2, 1)])
    >>> copy = ([(2, 1)], [(0, 1)], [(3, 1)])
    >>> qap = R1csSystem(7, 4, [square, copy]).to_qap()
    >>> qap.vanishing
    [0, 6, 1]
    >>> qap.witness_quotient([1, 3, 2, 2])
    [2]
    >>> qap.witness_quotient([1, 3, 2, 3]) is None
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> Qap:
        """Prevent direct construction; use ``R1csSystem.to_qap`` instead."""

    @property
    def vanishing(self) -> list[int]:
        """Ascending coefficients of the monic polynomial vanishing at all row points."""

    def wire_polynomials(self, /, wire: int) -> tuple[list[int], list[int], list[int]]:
        """Return the interpolating polynomials for a single wire.

        Parameters
        ----------
        wire : int
            Zero-based index of the wire, including zero for the constant.

        Returns
        -------
        tuple of list of int
            Ascending coefficient lists for the left, right and output
            polynomials, in that order.
        """

    def witness_polynomials(
        self, /, witness: Sequence[int]
    ) -> tuple[list[int], list[int], list[int]]:
        """Combine per-wire polynomials using the witness entries as weights.

        Parameters
        ----------
        witness : sequence of int
            One nonnegative value per wire, reduced modulo the characteristic.
            The first value must represent one.

        Returns
        -------
        tuple of list of int
            Ascending coefficient lists for the weighted left, right and
            output polynomials, in that order.
        """

    def witness_quotient(self, /, witness: Sequence[int]) -> list[int] | None:
        """Divide the witness residual by the vanishing polynomial if it divides exactly.

        Parameters
        ----------
        witness : sequence of int
            One nonnegative value per wire, reduced modulo the characteristic.
            The first value must represent one.

        Returns
        -------
        list of int or None
            Ascending coefficients of ``(left*right - output) / vanishing``
            for a satisfying witness, or None if a validly formed witness
            fails a constraint.

        Raises
        ------
        ValueError
            If the length is wrong or wire zero does not represent one.
        """

class CyclotomicRing:
    """A power-of-two negacyclic polynomial ring modulo an integer.

    Elements are represented in ``(Z/qZ)[x]/(x**n + 1)``, so ``x**n``
    reduces to ``-1``. Multiplication by number-theoretic transform (NTT)
    requires a prime modulus with a primitive ``2*n``-th root of unity.

    Parameters
    ----------
    dimension : int
        Power of two ``n`` from 1 through ``2**20``.
    modulus : int
        Coefficient modulus ``q``, at least two.

    Examples
    --------
    >>> from symrs.crypto import CyclotomicRing
    >>> ring = CyclotomicRing(4, 17)
    >>> ring.multiply_ntt([0, 0, 0, 1], [0, 1])  # x**3 * x = -1
    [16, 0, 0, 0]
    """

    def __init__(self, /, dimension: int, modulus: int) -> None:
        """Initialize the negacyclic ring with its dimension and coefficient modulus."""

    def multiply_ntt(
        self, /, left: Sequence[int], right: Sequence[int], *, candidate_limit: int = 256
    ) -> list[int]:
        """Multiply two polynomials using a negacyclic number-theoretic transform.

        This method requires a prime modulus ``q`` congruent to 1 modulo
        ``2*n``, where ``n`` is the ring dimension.

        Parameters
        ----------
        left, right : sequence of int
            At most ``n`` nonnegative coefficients per input, in ascending
            degree order. They are reduced modulo ``q`` and padded with zeros.
        candidate_limit : int, optional
            Maximum number of candidates to test for a primitive root.

        Returns
        -------
        list of int
            Exactly ``n`` canonical product coefficients in ascending degree order.

        Raises
        ------
        RuntimeError
            If the root search exhausts its candidate budget.
        """

    def multiply_schoolbook(
        self, /, left: Sequence[int], right: Sequence[int], *, product_limit: int = 1_000_000
    ) -> list[int]:
        """Multiply two polynomials by exact negacyclic schoolbook convolution."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class LinearCode:
    """A linear block code given by the row span of a generator matrix.

    The code keeps a full-rank reduced row echelon basis for its row span.
    Messages are encoded relative to this canonical basis, not the input
    rows.

    Parameters
    ----------
    characteristic : int
        Prime ``p``.
    length : int
        Number of symbols in each codeword.
    generator : sequence of sequences of int
        Generator rows of the specified length, with entries in
        ``0, ..., p - 1``. Dependent rows are discarded.

    Examples
    --------
    >>> from symrs.crypto import LinearCode
    >>> code = LinearCode(3, 3, [[1, 1, 1], [2, 2, 2]])
    >>> code.generator_rref
    [[1, 1, 1]]
    >>> word = code.encode([2])
    >>> word
    [2, 2, 2]
    >>> code.syndrome(word)
    [0, 0]
    """

    def __init__(
        self, /, characteristic: int, length: int, generator: Sequence[Sequence[int]]
    ) -> None:
        """Construct a linear code from generator rows over a prime field."""

    @property
    def characteristic(self) -> int:
        """Prime characteristic of the coefficient field."""

    @property
    def length(self) -> int:
        """Number of symbols in each codeword."""

    @property
    def dimension(self) -> int:
        """Dimension of the code, equal to the rank of the generator matrix."""

    @property
    def generator_rref(self) -> list[list[int]]:
        """Full-rank generator matrix in reduced row echelon form."""

    def parity_check(self, /) -> list[list[int]]:
        """Return a basis of the orthogonal complement as parity-check rows.

        Returns
        -------
        list of list of int
            A matrix with ``length - dimension`` rows, each of length
            ``length``.
        """

    def minimum_distance(self, /, *, max_codewords: int = 1_000_000) -> int | None:
        """Compute the exact minimum Hamming weight of nonzero codewords within budget, or None for the zero code."""

    def dual(self, /) -> LinearCode:
        """Construct the code orthogonal to this code under the standard dot product."""

    def encode(self, /, message: Sequence[int]) -> list[int]:
        """Encode a message in the canonical generator basis.

        Parameters
        ----------
        message : sequence of int
            One canonical field residue per row of ``generator_rref``.

        Returns
        -------
        list of int
            Linear combination of those rows as a full-length codeword.
        """

    def syndrome(self, /, word: Sequence[int]) -> list[int]:
        """Multiply a word by the parity-check matrix.

        Parameters
        ----------
        word : sequence of int
            A full-length word of canonical field residues.

        Returns
        -------
        list of int
            One field residue per parity-check row. All entries vanish exactly
            when the word is in the code.
        """
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class ReedSolomonCode:
    """A Reed-Solomon evaluation code over a prime field.

    A codeword evaluates a polynomial of degree less than the dimension
    at the specified points, in their original order.

    Parameters
    ----------
    characteristic : int
        Prime ``p``.
    dimension : int
        Number of message symbols, from one through the code length.
    evaluation_points : sequence of int
        Distinct canonical field residues in ``0, ..., p - 1``. Their
        number is the code length.

    Examples
    --------
    >>> from symrs.crypto import ReedSolomonCode
    >>> code = ReedSolomonCode(7, 2, [0, 1, 2, 3])
    >>> code.encode([1, 2])  # evaluate 1 + 2*x
    [1, 3, 5, 0]
    >>> code.decode([1, 3, 6, 0])
    ([1, 3, 5, 0], [(2, 1)])
    """

    def __init__(
        self, /, characteristic: int, dimension: int, evaluation_points: Sequence[int]
    ) -> None:
        """Construct an evaluation code from distinct points over a prime field."""

    @property
    def characteristic(self) -> int:
        """Prime characteristic of the coefficient field."""

    @property
    def length(self) -> int:
        """Number of evaluation points and symbols per codeword."""

    @property
    def dimension(self) -> int:
        """Number of coefficients of the message polynomial."""

    @property
    def evaluation_points(self) -> list[int]:
        """Evaluation points in the order used to form codewords."""

    @property
    def minimum_distance(self) -> int:
        """Minimum Hamming distance, equal to ``length - dimension + 1``."""

    @property
    def correction_radius(self) -> int:
        """Maximum number of correctable symbol errors, ``(length - dimension) // 2``."""

    def encode(self, /, coefficients: Sequence[int]) -> list[int]:
        """Evaluate a message polynomial to form a codeword.

        Parameters
        ----------
        coefficients : sequence of int
            Exactly ``dimension`` canonical residues in ascending degree order.

        Returns
        -------
        list of int
            Polynomial values in the supplied evaluation-point order.
        """

    def encode_systematic(self, /, message: Sequence[int]) -> list[int]:
        """Encode a message as the initial symbols of a codeword.

        Parameters
        ----------
        message : sequence of int
            Exactly ``dimension`` canonical field residues.

        Returns
        -------
        list of int
            Unique codeword whose first ``dimension`` symbols equal ``message``.
        """

    def syndrome(self, /, word: Sequence[int]) -> list[int]:
        """Compute the weighted syndrome moments of a word.

        Parameters
        ----------
        word : sequence of int
            A full-length word of canonical field residues.

        Returns
        -------
        list of int
            ``length - dimension`` field residues, all zero exactly when
            the word is in the code.
        """

    def contains(self, /, word: Sequence[int]) -> bool:
        """Test whether a validly formed word belongs to the code.

        Parameters
        ----------
        word : sequence of int
            A full-length word of canonical field residues.

        Returns
        -------
        bool
            True if the word is a codeword, without attempting correction.

        Raises
        ------
        ValueError
            If the word length is wrong or an entry is not a canonical residue.
        """

    def decode(self, /, received: Sequence[int]) -> tuple[list[int], list[tuple[int, int]]]:
        """Correct symbol errors using Berlekamp-Massey decoding.

        Parameters
        ----------
        received : sequence of int
            Received word of length ``length``, with canonical field residues.

        Returns
        -------
        codeword : list of int
            The codeword within the correction radius.
        corrections : list of tuple
            ``(position, magnitude)`` pairs for changed symbols. Positions
            are zero-based; each magnitude is the received symbol minus the
            corrected symbol modulo the characteristic.

        Raises
        ------
        ValueError
            If the input is invalid or no codeword is certified within the
            correction radius.

        Examples
        --------
        >>> from symrs.crypto import ReedSolomonCode
        >>> code = ReedSolomonCode(7, 2, [0, 1, 2, 3])
        >>> word, corrections = code.decode([1, 3, 6, 0])
        >>> word, corrections
        ([1, 3, 5, 0], [(2, 1)])
        """
    def _repr_html_(self, /) -> str: ...

class ExtensionReedSolomonCode:
    """A Reed-Solomon evaluation code over a finite extension field."""

    def __init__(
        self,
        /,
        field: FiniteExtField,
        dimension: int,
        evaluation_points: Sequence[ExtFieldElem],
    ) -> None: ...
    @property
    def field(self) -> FiniteExtField: ...
    @property
    def length(self) -> int: ...
    @property
    def dimension(self) -> int: ...
    @property
    def evaluation_points(self) -> list[ExtFieldElem]: ...
    @property
    def minimum_distance(self) -> int: ...
    @property
    def correction_radius(self) -> int: ...
    def _repr_html_(self) -> str: ...
    def encode(self, /, coefficients: Sequence[ExtFieldElem]) -> list[ExtFieldElem]: ...
    def encode_systematic(self, /, message: Sequence[ExtFieldElem]) -> list[ExtFieldElem]: ...
    def syndrome(self, /, word: Sequence[ExtFieldElem]) -> list[ExtFieldElem]: ...
    def contains(self, /, word: Sequence[ExtFieldElem]) -> bool: ...
    def decode(
        self, /, received: Sequence[ExtFieldElem]
    ) -> tuple[list[ExtFieldElem], list[tuple[int, ExtFieldElem]]]: ...

_TableColumn = Literal["advice", "fixed", "instance"]
_TableCell = tuple[_TableColumn, int, int]
_TableQuery = tuple[_TableColumn, int, int]
_TablePolynomial = Sequence[tuple[int, Sequence[tuple[_TableQuery, int]]]]

class PlonkishCircuit:
    """Local PlonKish gates, copies, and lookup constraints over a prime field.

    Public instance and private advice assignments are flat, column-major buffers.
    """

    def __init__(
        self,
        /,
        characteristic: int,
        rows: int,
        advice_columns: int,
        fixed_columns: Sequence[Sequence[int]] | None = None,
        instance_columns: int = 0,
    ) -> None:
        """Create a table circuit; supply fixed values with one row sequence per column."""

    def add_gate(self, /, rows: Sequence[int] | None, polynomial: _TablePolynomial) -> None:
        """Require the polynomial to vanish on the selected rows, or all rows if None.

        Each term is a coefficient and a sequence of (query, exponent) pairs.
        Queries are (column kind, column index, signed rotation); rotations wrap.
        """

    def add_copy(self, /, left: _TableCell, right: _TableCell) -> None:
        """Require equality between cells given by (column kind, column index, row index)."""

    def add_lookup(
        self,
        /,
        rows: Sequence[int] | None,
        query: Sequence[_TablePolynomial],
        table: Sequence[Sequence[int]],
    ) -> None:
        """Require the query polynomials to match a static tuple on each selected row.

        Table entries may be reused; the constraint checks membership, not multiset equality.
        """

    def is_satisfied(self, /, public: Sequence[int], private: Sequence[int]) -> bool:
        """Check the gate, copy, and lookup constraints for the given assignments."""

    def find_underconstrained_witnesses(
        self,
        /,
        public: Sequence[int],
        *,
        max_work: int = 1_000_000,
    ) -> list[list[int]]:
        """Return up to two private assignments compatible with the public input.

        Returns
        -------
        list of list of int
            Zero witnesses for no solution, one for a unique solution, or two
            for nonuniqueness. An unclassified search raises instead.
        """

class AirCircuit:
    """Local AIR transition and boundary constraints over a prime field.

    Private traces are flat column-major buffers. Public inputs are scalars in
    declared order and can be queried as instance columns.
    """

    def __init__(
        self,
        /,
        characteristic: int,
        rows: int,
        trace_columns: int,
        public_inputs: int = 0,
    ) -> None:
        """Create a trace circuit with fixed row and column counts."""

    def add_transition(self, /, polynomial: _TablePolynomial) -> None:
        """Require the polynomial to vanish on adjacent rows without wrapping.

        Each term is a coefficient and a sequence of (query, exponent) pairs.
        Advice queries allow rotation zero or one; instance queries require zero.
        """

    def add_boundary(self, /, row: int, polynomial: _TablePolynomial) -> None:
        """Require the polynomial to vanish at the specified row using rotation zero."""

    def is_satisfied(self, /, public: Sequence[int], private: Sequence[int]) -> bool:
        """Check the transition and boundary constraints for the given trace and inputs."""

    def find_underconstrained_witnesses(
        self,
        /,
        public: Sequence[int],
        *,
        max_work: int = 1_000_000,
    ) -> list[list[int]]:
        """Return up to two private assignments compatible with the public input.

        Returns
        -------
        list of list of int
            Zero witnesses for no solution, one for a unique solution, or two
            for nonuniqueness. An unclassified search raises instead.
        """

class _CryptoModule(Protocol):
    """Native types and operations backing the Python cryptography namespace."""

    PrimeCurve: type[_types.PrimeCurve]
    PrimePoint: type[_types.PrimePoint]
    ExtensionCurve: type[_types.ExtensionCurve]
    ExtensionPoint: type[_types.ExtensionPoint]
    VeluIsogeny: type[_types.VeluIsogeny]
    FiniteExtField: type[_types.FiniteExtField]
    ExtFieldElem: type[_types.ExtFieldElem]
    BooleanGroebnerBasis: type[_types.BooleanGroebnerBasis]
    FqGroebnerBasis: type[_types.FqGroebnerBasis]
    LatticeBasis: type[_types.LatticeBasis]
    SvpCertificate: type[_types.SvpCertificate]
    CvpCertificate: type[_types.CvpCertificate]
    R1csSystem: type[_types.R1csSystem]
    Qap: type[_types.Qap]
    PlonkishCircuit: type[_types.PlonkishCircuit]
    AirCircuit: type[_types.AirCircuit]
    CyclotomicRing: type[_types.CyclotomicRing]
    LinearCode: type[_types.LinearCode]
    ReedSolomonCode: type[_types.ReedSolomonCode]
    ExtensionReedSolomonCode: type[_types.ExtensionReedSolomonCode]
    def lll_reduce(
        self,
        /,
        basis: Sequence[Sequence[int]],
        *,
        delta: _Scalar | None = None,
        max_steps: int = 100_000,
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Reduce lattice rows with exact LLL and return the unimodular transform."""

    def bkz_reduce(
        self,
        /,
        basis: Sequence[Sequence[int]],
        block_size: int,
        *,
        delta: _Scalar | None = None,
        max_steps: int = 100_000,
        max_nodes: int = 1_000_000,
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Reduce lattice rows with bounded BKZ and return the unimodular transform."""

    def babai_nearest_plane(
        self, /, basis: Sequence[Sequence[int]], target: Iterable[_Scalar]
    ) -> tuple[list[int], list[int]]:
        """Approximate the nearest lattice point and return its row coefficients."""

class DifferentialForm:
    """Represent a homogeneous differential form in a coordinate basis.

    Basis terms are wedges of coordinate differentials. Permuting axes
    changes the sign by the parity of the permutation; a term with a
    repeated axis vanishes.

    Parameters
    ----------
    chart : Chart
        Coordinate chart shared by the operands.
    degree : int
        Exterior degree. A degree-zero form has scalar basis tuple ``()``.
    terms : dict or iterable of pairs, optional
        Pairs of zero-based axis sequences and exact scalar coefficients.
        Omitting terms constructs the zero form of the specified degree.

    Examples
    --------
    >>> from symrs.diffgeom import Chart, DifferentialForm
    >>> chart = Chart(["x", "y"])
    >>> form = DifferentialForm(chart, 1, {(1,): "x"})
    >>> str(form.exterior_derivative().coefficient([0, 1]))
    '1'
    """

    def __init__(
        self,
        /,
        chart: Chart,
        degree: int,
        terms: dict[tuple[int, ...], _FormCoefficient]
        | Iterable[tuple[Sequence[int], _Scalar]]
        | None = None,
    ) -> None:
        """Construct a form from coordinate basis terms."""

    @property
    def chart(self) -> Chart:
        """Return the coordinate chart."""

    @property
    def degree(self) -> int:
        """Return the exterior degree, including formal degrees for zero forms."""

    def is_zero(self, /) -> bool:
        """Test whether all coefficients normalize to zero."""

    def coefficient(self, /, axes: Sequence[int]) -> Expr:
        """Return the coefficient in the specified wedge order.

        Parameters
        ----------
        axes : sequence of int
            Zero-based coordinate axes in the requested order.

        Returns
        -------
        Expr
            Exact coefficient, including the sign of the basis ordering.

        Examples
        --------
        >>> from symrs.diffgeom import Chart, DifferentialForm
        >>> chart = Chart(["x", "y"])
        >>> area = DifferentialForm(chart, 2, {(0, 1): 1})
        >>> str(area.coefficient([1, 0]))
        '-1'
        """

    def __add__(self, value: DifferentialForm, /) -> DifferentialForm:
        """Add forms of the same degree on the same chart."""

    def __radd__(self, value: DifferentialForm, /) -> DifferentialForm:
        """Add this form to a form of the same degree on the same chart."""

    def wedge(self, /, other: DifferentialForm) -> DifferentialForm:
        """Take the alternating exterior product with another form.

        Parameters
        ----------
        other : DifferentialForm
            Right operand on the same chart.

        Returns
        -------
        DifferentialForm
            Wedge product, with degree equal to the sum of the input degrees.

        Examples
        --------
        >>> from symrs.diffgeom import Chart, DifferentialForm
        >>> chart = Chart(["x", "y"])
        >>> dx = DifferentialForm(chart, 1, {(0,): 1})
        >>> dy = DifferentialForm(chart, 1, {(1,): 1})
        >>> str(dx.wedge(dy).coefficient([0, 1]))
        '1'
        """

    def exterior_derivative(self, /) -> DifferentialForm:
        """Apply the exterior derivative, raising the degree by one."""

    def interior_product(self, /, vector: Iterable[_Scalar]) -> DifferentialForm:
        """Insert a vector into the first slot of the form.

        Parameters
        ----------
        vector : iterable of scalar
            Contravariant vector components in chart order.

        Returns
        -------
        DifferentialForm
            Contracted form, with degree one less than the input.

        Examples
        --------
        >>> from symrs.diffgeom import Chart, DifferentialForm
        >>> chart = Chart(["x", "y"])
        >>> dx = DifferentialForm(chart, 1, {(0,): 1})
        >>> str(dx.interior_product([2, 0]).coefficient([]))
        '2'
        """

    def lie_derivative(self, /, vector: Iterable[_Scalar]) -> DifferentialForm:
        """Take the Lie derivative along a vector field using Cartan's formula.

        Parameters
        ----------
        vector : iterable of scalar
            Contravariant vector components in chart order.

        Returns
        -------
        DifferentialForm
            Lie derivative, with the same degree as the input.

        Examples
        --------
        >>> from symrs.diffgeom import Chart, DifferentialForm
        >>> chart = Chart(["x", "y"])
        >>> form = DifferentialForm(chart, 1, {(1,): "x"})
        >>> str(form.lie_derivative([1, 0]).coefficient([1]))
        '1'
        """

    def hodge_star(
        self, /, metric: MetricTensor, *, reversed: bool = False
    ) -> DifferentialForm:
        """Apply the metric Hodge star to the form.

        Parameters
        ----------
        metric : MetricTensor
            Metric on the same chart.
        reversed : bool, optional
            Use the opposite of the chart orientation when true.

        Returns
        -------
        DifferentialForm
            Hodge dual of complementary exterior degree.

        Examples
        --------
        >>> from symrs.diffgeom import Chart, DifferentialForm, MetricTensor
        >>> chart = Chart(["x", "y"])
        >>> metric = MetricTensor(chart, [[1, 0], [0, 1]])
        >>> dx = DifferentialForm(chart, 1, {(0,): 1})
        >>> str(dx.hodge_star(metric).coefficient([1]))
        '1'
        """

    def codifferential(self, /, metric: MetricTensor) -> DifferentialForm:
        """Apply the metric formal adjoint of the exterior derivative.

        Parameters
        ----------
        metric : MetricTensor
            Metric on the same chart.

        Returns
        -------
        DifferentialForm
            Codifferential, of degree one less than the input.

        Examples
        --------
        >>> from symrs.diffgeom import Chart, DifferentialForm, MetricTensor
        >>> chart = Chart(["x", "y"])
        >>> metric = MetricTensor(chart, [[1, 0], [0, 1]])
        >>> field = DifferentialForm(chart, 1, {(0,): "x"})
        >>> str(field.codifferential(metric).coefficient([]))
        '-1'
        """

    def laplace_de_rham(self, /, metric: MetricTensor) -> DifferentialForm:
        """Apply the Laplace-de Rham operator ``d delta + delta d``.

        Parameters
        ----------
        metric : MetricTensor
            Metric on the same chart.

        Returns
        -------
        DifferentialForm
            Laplacian, with the same degree as the input.

        Examples
        --------
        >>> from symrs.diffgeom import Chart, DifferentialForm, MetricTensor
        >>> chart = Chart(["x", "y"])
        >>> metric = MetricTensor(chart, [[1, 0], [0, 1]])
        >>> field = DifferentialForm(chart, 0, {(): "x^2"})
        >>> str(field.laplace_de_rham(metric).coefficient([]))
        '-2'
        """
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class OrthonormalFrame:
    """Represent a signed orthonormal coframe for a metric.

    The signed sum of the coframe one-forms' tensor squares must
    reproduce the metric exactly. The coframe gives access to the
    Levi-Civita connection and curvature as differential forms.

    Parameters
    ----------
    metric : MetricTensor
        Metric on the same chart.
    coframe : sequence of pairs
        Ordered pairs ``(sign, one_form)`` where each sign is +1 or -1
        and each form has degree one.

    Examples
    --------
    >>> from symrs.diffgeom import Chart, DifferentialForm, MetricTensor, OrthonormalFrame
    >>> chart = Chart(["x", "y"])
    >>> metric = MetricTensor(chart, [[1, 0], [0, 1]])
    >>> dx = DifferentialForm(chart, 1, {(0,): 1})
    >>> dy = DifferentialForm(chart, 1, {(1,): 1})
    >>> frame = OrthonormalFrame(metric, [(1, dx), (1, dy)])
    >>> str(frame.gaussian_curvature())
    '0'
    """

    def __init__(
        self, /, metric: MetricTensor, coframe: Sequence[tuple[int, DifferentialForm]]
    ) -> None:
        """Construct a coframe whose signed squares reproduce the metric."""

    def coframe(self, /, index: int) -> DifferentialForm:
        """Return the one-form at the given zero-based coframe index."""

    def spin_connection(self, /, a: int, b: int) -> DifferentialForm:
        """Return the connection one-form with upper frame index ``a`` and lower index ``b``."""

    def curvature_form(self, /, a: int, b: int) -> DifferentialForm:
        """Return the curvature two-form with upper frame index ``a`` and lower index ``b``."""

    def gaussian_curvature(self, /) -> Expr:
        """Return the Gaussian curvature of a two-dimensional frame."""
    def _repr_latex_(self, /) -> str: ...

class Chart:
    """Fix the independent coordinates and orientation of a local chart.

    Zero-based component indices refer to the order in which the
    coordinates were supplied.

    Parameters
    ----------
    coordinates : iterable of Expr or str
        Distinct coordinate symbols (at least one), in the chosen order.

    Examples
    --------
    >>> from symrs.diffgeom import Chart
    >>> chart = Chart(["x", "y"])
    >>> [str(c) for c in chart.coordinates]
    ['x', 'y']
    """

    def __init__(self, /, coordinates: Iterable[_SymbolLike]) -> None:
        """Construct an ordered chart from distinct symbols."""

    @property
    def dimension(self) -> int:
        """Return the number of coordinates."""

    @property
    def coordinates(self) -> list[Expr]:
        """Return the coordinate symbols in chart order."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class CoordinateTensor:
    """Represent a tensor by its dense components in a chart.

    Contravariant slots come before covariant slots. The components
    are flattened with the final slot varying fastest.

    Parameters
    ----------
    chart : Chart
        Coordinate chart shared by the operands.
    upper, lower : int
        Numbers of contravariant and covariant slots.
    components : iterable of scalar
        Exact component expressions, in flattened slot order.

    Examples
    --------
    >>> from symrs.diffgeom import Chart, CoordinateTensor
    >>> chart = Chart(["x", "y"])
    >>> direction = CoordinateTensor.vector(chart, [1, 0])
    >>> field = CoordinateTensor.vector(chart, ["x", 0])
    >>> str(field.lie_derivative(direction).component([0]))
    '1'
    """

    def __init__(
        self, /, chart: Chart, upper: int, lower: int, components: Iterable[_Scalar]
    ) -> None:
        """Construct a coordinate tensor from flattened exact components."""

    @staticmethod
    def vector(chart: Chart, components: Iterable[_Scalar]) -> CoordinateTensor:
        """Construct a contravariant vector in a chart.

        Parameters
        ----------
        chart : Chart
            Coordinate chart shared by the operands.
        components : iterable of scalar
            Exact contravariant components in chart order.

        Returns
        -------
        CoordinateTensor
            Tensor with one upper slot and no lower slots.

        Examples
        --------
        >>> from symrs.diffgeom import Chart, CoordinateTensor
        >>> chart = Chart(["x", "y"])
        >>> CoordinateTensor.vector(chart, [1, 0]).variance
        (1, 0)
        """

    @property
    def chart(self) -> Chart:
        """Return the coordinate chart."""

    @property
    def variance(self) -> tuple[int, int]:
        """Return the numbers of upper and lower slots, in that order."""

    def component(self, /, indices: Sequence[int]) -> Expr:
        """Return the component at the given slot indices.

        Parameters
        ----------
        indices : sequence of int
            Zero-based index in each slot, with upper slots first.

        Returns
        -------
        Expr
            Exact component on the tensor domain.
        """

    def is_zero(self, /) -> bool:
        """Test whether every component normalizes to zero on the tensor domain."""

    def lie_derivative(self, /, vector: CoordinateTensor) -> CoordinateTensor:
        """Differentiate a tensor along the flow of a vector field.

        Parameters
        ----------
        vector : CoordinateTensor
            Contravariant vector on the same chart.

        Returns
        -------
        CoordinateTensor
            Lie derivative with the same variance as the input tensor.
        """
    def contract(self, /, slot_a: int, slot_b: int) -> CoordinateTensor:
        """Contract two zero-based opposite-variance slots."""
    def contract_with(
        self, /, other: CoordinateTensor, pairs: Sequence[tuple[int, int]]
    ) -> CoordinateTensor:
        """Contract zero-based opposite-variance slot pairs with another tensor."""
    def raise_index(self, /, slot: int, metric: MetricTensor) -> CoordinateTensor:
        """Raise a lower slot using the inverse metric and append the new upper slot."""
    def lower_index(self, /, slot: int, metric: MetricTensor) -> CoordinateTensor:
        """Lower an upper slot using the metric and prepend the new lower slot."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...
    def _repr_html_(self, /) -> str: ...

class MetricTensor:
    """Represent a symmetric metric on its regular locus.

    The matrix contains covariant coefficients of the line element.
    The metric provides its Levi-Civita connection, curvature, and
    exact signature information.

    Parameters
    ----------
    chart : Chart
        Coordinate chart shared by the operands.
    rows : iterable of iterables of scalar
        Square symmetric matrix of exact coefficients in chart order.
    signature : tuple[int, int] or None, optional
        Numbers of positive and negative directions on the chosen
        connected regular domain. If exact inertia is decidable, it is
        checked against this declaration.

    Examples
    --------
    >>> from symrs.diffgeom import Chart, MetricTensor
    >>> chart = Chart(["x", "y"])
    >>> metric = MetricTensor(chart, [[1, 0], [0, 1]])
    >>> metric.curvature().riemann.is_zero()
    True
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __init__(
        self,
        /,
        chart: Chart,
        rows: Iterable[Iterable[_Scalar]],
        *,
        signature: tuple[int, int] | None = None,
    ) -> None:
        """Construct a metric from a chart and a symmetric component matrix."""

    def with_limits(self, /, *, max_scalar_nodes: int) -> MetricTensor:
        """Return a copy of this metric with an explicit scalar expression-node work cap."""

    @staticmethod
    def minkowski(dimension: int = 4) -> MetricTensor:
        """Construct a flat spacetime metric with mostly positive signature.

        The first coordinate is time; the remaining coordinates are Cartesian
        spatial coordinates.

        Parameters
        ----------
        dimension : int, optional
            Spacetime dimension (at least one), including time.

        Returns
        -------
        MetricTensor
            Diagonal metric with signature ``(dimension - 1, 1)``.

        Examples
        --------
        >>> from symrs.diffgeom import MetricTensor
        >>> MetricTensor.minkowski(2).signature()
        (1, 1)
        """

    @staticmethod
    def sphere2(radius: _Scalar | None = None) -> MetricTensor:
        """Construct the metric of a round two-sphere.

        The spherical chart ``(theta, phi)`` excludes the polar axes.

        Parameters
        ----------
        radius : scalar or None, optional
            Constant radius. ``None`` uses the unit sphere.

        Returns
        -------
        MetricTensor
            Positive-definite metric in spherical coordinates.

        Examples
        --------
        >>> from symrs.diffgeom import MetricTensor
        >>> MetricTensor.sphere2(2).component(0, 0).eval_f64({"theta": 1.0})
        4.0
        """

    @staticmethod
    def schwarzschild(mass: _Scalar) -> MetricTensor:
        """Construct the Schwarzschild spacetime metric.

        The spherical chart is ``(t, r, theta, phi)``, away from coordinate
        singularities including the horizon.

        Parameters
        ----------
        mass : scalar
            Mass parameter in geometrized units.

        Returns
        -------
        MetricTensor
            Metric in Schwarzschild coordinates.

        Examples
        --------
        >>> from symrs.diffgeom import MetricTensor
        >>> MetricTensor.schwarzschild(1).dimension
        4
        """

    @staticmethod
    def flrw(scale_factor: _SymbolLike, spatial_curvature: int = 0) -> MetricTensor:
        """Construct an FLRW metric with a formal scale factor.

        The chart is ``(t, r, theta, phi)`` with cosmic time ``t``. The
        scale factor and its derivatives remain formal.

        Parameters
        ----------
        scale_factor : Expr or str
            Symbol naming a smooth unary scale-factor family.
        spatial_curvature : {-1, 0, 1}, optional
            Spatial curvature sign: open, flat, or closed.

        Returns
        -------
        MetricTensor
            Metric for a homogeneous, isotropic spacetime.

        Examples
        --------
        >>> from symrs.diffgeom import MetricTensor
        >>> MetricTensor.flrw("a").signature()
        (3, 1)
        """

    @staticmethod
    def flrw_with_scale_factor(
        scale_factor: _Scalar, spatial_curvature: int = 0
    ) -> MetricTensor:
        """Construct an FLRW metric with an explicit scale factor.

        Use ``t`` for cosmic time in the scale factor and functions that can
        be differentiated symbolically.

        Parameters
        ----------
        scale_factor : scalar
            Differentiable exact expression in ``t``.
        spatial_curvature : {-1, 0, 1}, optional
            Spatial curvature sign: open, flat, or closed.

        Returns
        -------
        MetricTensor
            Metric for a homogeneous, isotropic spacetime.

        Examples
        --------
        >>> from symrs.diffgeom import MetricTensor
        >>> MetricTensor.flrw_with_scale_factor("t^2").dimension
        4
        """

    @staticmethod
    def kerr(mass: _Scalar, spin: _Scalar) -> MetricTensor:
        """Construct the Kerr spacetime metric.

        The chart uses Boyer-Lindquist coordinates ``(t, r, theta, phi)``.

        Parameters
        ----------
        mass : scalar
            Mass parameter in geometrized units.
        spin : scalar
            Specific angular momentum ``J/M`` in geometrized units.

        Returns
        -------
        MetricTensor
            Metric in Boyer-Lindquist coordinates.

        Examples
        --------
        >>> from symrs.diffgeom import MetricTensor
        >>> MetricTensor.kerr(1, 0).dimension
        4
        """

    @staticmethod
    def ads(radius: _Scalar) -> MetricTensor:
        """Construct the four-dimensional anti-de Sitter metric.

        The metric has negative constant spacetime curvature and uses a static
        spherical chart.

        Parameters
        ----------
        radius : scalar
            Curvature radius.

        Returns
        -------
        MetricTensor
            Static-chart anti-de Sitter metric.

        Examples
        --------
        >>> from symrs.diffgeom import MetricTensor
        >>> MetricTensor.ads(2).dimension
        4
        """

    @staticmethod
    def ds(radius: _Scalar) -> MetricTensor:
        """Construct the four-dimensional de Sitter metric.

        The metric has positive constant spacetime curvature and uses a static
        spherical chart.

        Parameters
        ----------
        radius : scalar
            Curvature radius.

        Returns
        -------
        MetricTensor
            Static-chart de Sitter metric.

        Examples
        --------
        >>> from symrs.diffgeom import MetricTensor
        >>> MetricTensor.ds(2).dimension
        4
        """

    @property
    def chart(self) -> Chart:
        """Return the chart in which the metric is expressed."""

    @property
    def dimension(self) -> int:
        """Return the dimension of the chart."""

    @property
    def determinant(self) -> Expr:
        """Return the determinant with the metric's regular-locus restrictions."""

    def component(self, /, row: int, column: int) -> Expr:
        """Return the covariant metric component at the zero-based row and column."""

    def inverse_component(self, /, row: int, column: int) -> Expr:
        """Return the contravariant inverse-metric component at the zero-based row and column."""

    def signature(self, /) -> tuple[int, int]:
        """Return the numbers of positive and negative directions, inferred exactly if not declared."""

    def signature_at(self, /, coordinates: Iterable[_Scalar]) -> tuple[int, int]:
        """Compute the metric signature at an exact point.

        This recomputes inertia without using the declared signature. Any
        metric domain restrictions not verified at the point still apply.

        Parameters
        ----------
        coordinates : iterable of scalar
            Coordinate values in chart order.

        Returns
        -------
        tuple[int, int]
            Numbers of positive and negative directions at the point.
        """

    def volume_density(self, /) -> Expr:
        """Compute the positive coordinate volume density ``sqrt(abs(det(g)))``."""

    def covariant_tensor(self, /) -> CoordinateTensor:
        """Return the metric as a tensor with two covariant slots."""

    def connection(self, /) -> Connection:
        """Compute the torsion-free metric-compatible connection."""

    def curvature(self, /) -> Curvature:
        """Compute the curvature; reuse the result when taking several contractions."""

    def ricci_tensor(self, /) -> CoordinateTensor:
        """Compute the covariant Ricci tensor."""

    def ricci_scalar(self, /) -> Expr:
        """Compute the scalar curvature by tracing the Ricci tensor with the inverse metric."""

    def einstein_tensor(self, /) -> CoordinateTensor:
        """Compute the covariant Einstein tensor."""

    def kretschmann_scalar(self, /) -> Expr:
        """Contract the Riemann tensor with its fully raised form."""

    def geodesic_equations(self, /, parameter: _SymbolLike) -> list[Expr]:
        """Return the residuals of the affine geodesic equations.

        Parameters
        ----------
        parameter : Expr or str
            Symbol for the affine parameter along the curve.

        Returns
        -------
        list[Expr]
            Expressions to set equal to zero, in chart order. Coordinate jets
            are represented by ``Derivative(order, coordinate, parameter)``.

        Examples
        --------
        >>> from symrs.diffgeom import MetricTensor
        >>> metric = MetricTensor.minkowski(2)
        >>> [str(eq) for eq in metric.geodesic_equations("s")]
        ['Derivative(2, t, s)', 'Derivative(2, x, s)']
        """

    def killing_equations(self, /, vector: CoordinateTensor) -> CoordinateTensor:
        """Compute the Lie derivative of the metric along a vector field.

        Parameters
        ----------
        vector : CoordinateTensor
            Contravariant vector on the metric chart.

        Returns
        -------
        CoordinateTensor
            Covariant rank-two tensor whose vanishing is Killing's equation.
        """

    def is_killing(self, /, vector: CoordinateTensor) -> bool:
        """Test whether the Killing equations normalize to zero.

        Parameters
        ----------
        vector : CoordinateTensor
            Contravariant vector on the metric chart.

        Returns
        -------
        bool
            True when exact normalization establishes vanishing.
        """
    def _repr_html_(self, /) -> str: ...

class Connection:
    """Represent the Levi-Civita connection of a coordinate metric.

    The connection is torsion-free and metric-compatible. It supplies
    Christoffel symbols, covariant derivatives, and affine geodesic
    equations.

    Parameters
    ----------
    metric : MetricTensor
        Metric on the same chart.

    Examples
    --------
    >>> from symrs.diffgeom import Connection, MetricTensor
    >>> connection = Connection(MetricTensor.minkowski(2))
    >>> connection.christoffel_second.is_zero()
    True
    """

    def __init__(self, /, metric: MetricTensor) -> None:
        """Compute the Levi-Civita connection of a metric."""

    @property
    def metric(self) -> MetricTensor:
        """Return the metric defining the connection."""

    @property
    def christoffel_first(self) -> CoordinateTensor:
        """Return the first-kind Christoffel symbols as coordinate components, not a tensor under chart changes."""

    @property
    def christoffel_second(self) -> CoordinateTensor:
        """Return the second-kind Christoffel symbols, with the first index raised; these are not tensor components."""

    def covariant_derivative(self, /, tensor: CoordinateTensor) -> CoordinateTensor:
        """Compute the covariant derivative of a coordinate tensor (appends the new lower derivative slot LAST: nabla_j V^i = result.component([i, j])).

        Parameters
        ----------
        tensor : CoordinateTensor
            Tensor on the same chart as the connection.

        Returns
        -------
        CoordinateTensor
            Derivative tensor, with the new derivative index last among the
            covariant slots.

        Examples
        --------
        >>> from symrs.diffgeom import Connection, CoordinateTensor, MetricTensor
        >>> metric = MetricTensor.minkowski(2)
        >>> v = CoordinateTensor.vector(metric.chart, [1, 0])
        >>> Connection(metric).covariant_derivative(v).is_zero()
        True
        """

    def geodesic_equations(
        self, /, velocity: Iterable[_Scalar], acceleration: Iterable[_Scalar]
    ) -> list[Expr]:
        """Evaluate the residuals of the affine geodesic equations.

        Parameters
        ----------
        velocity, acceleration : iterable of scalar
            First and second affine-parameter derivatives of the coordinates,
            in chart order.

        Returns
        -------
        list[Expr]
            Residual expressions, in chart order, to set equal to zero.

        Examples
        --------
        >>> from symrs.diffgeom import Connection, MetricTensor
        >>> connection = Connection(MetricTensor.minkowski(2))
        >>> [str(eq) for eq in connection.geodesic_equations([1, 0], [0, 2])]
        ['0', '2']
        """

    def curvature(self, /) -> Curvature:
        """Compute the curvature using the stored connection coefficients."""
    def _repr_html_(self, /) -> str: ...

class Curvature:
    """Represent the Riemann curvature of a Levi-Civita connection.

    Construct from a metric or use ``Connection.curvature`` to reuse
    already computed Christoffel symbols. Reuse a curvature object
    when computing several contractions.

    Parameters
    ----------
    metric : MetricTensor
        Metric on the same chart.

    Examples
    --------
    >>> from symrs.diffgeom import Curvature, MetricTensor
    >>> curvature = Curvature(MetricTensor.minkowski(2))
    >>> str(curvature.ricci_scalar)
    '0'
    """

    def __init__(self, /, metric: MetricTensor) -> None:
        """Compute curvature from the Levi-Civita connection of a metric."""

    @property
    def riemann(self) -> CoordinateTensor:
        """Return the mixed Riemann tensor with slots in the order ``R^rho_{sigma mu nu}``."""

    def riemann_covariant(self, /) -> CoordinateTensor:
        """Lower the first slot of the mixed Riemann tensor."""

    @property
    def ricci(self) -> CoordinateTensor:
        """Return the covariant Ricci tensor."""

    @property
    def ricci_scalar(self) -> Expr:
        """Return the scalar curvature."""

    def einstein(self, /) -> CoordinateTensor:
        """Compute the covariant Einstein tensor."""

    def weyl(self, /) -> CoordinateTensor:
        """Compute the fully covariant Weyl tensor in dimension three or greater."""

    def kretschmann(self, /) -> Expr:
        """Contract the Riemann tensor with its fully raised form."""
    def _repr_latex_(self, /) -> str: ...
    def _repr_html_(self, /) -> str: ...

class Variance:
    """Specify whether an abstract tensor index is lower or upper.

    Use ``Variance.Covariant`` for a lower index and
    ``Variance.Contravariant`` for an upper index.

    Examples
    --------
    >>> from symrs.tensor import Index, Variance
    >>> Index.covariant("i").variance == Variance.Covariant
    True
    """

    Covariant: ClassVar[Variance]
    Contravariant: ClassVar[Variance]
    def __repr__(self, /) -> str:
        """Return the qualified name of the variance member."""

    def __int__(self, /) -> int:
        """Return zero for covariant and one for contravariant variance."""

    def __new__(cls, _unconstructible: NoReturn, /) -> Variance:
        """Disallow direct construction; use one of the two variance members."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class Grading:
    """The parity of a homogeneous tensor or covariant derivative."""

    Bosonic: ClassVar[Grading]
    Fermionic: ClassVar[Grading]
    def __new__(cls, _unconstructible: NoReturn, /) -> Grading: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

_GradingLike = Literal["bosonic", "fermionic"] | Grading

class Index:
    """Represent a named abstract tensor index with fixed variance.

    Index names shared between one upper and one lower occurrence are
    contracted in a tensor product.

    Parameters
    ----------
    name : str
        Index label.
    variance : Variance
        Whether the index is lower or upper.

    Examples
    --------
    >>> from symrs.tensor import Index
    >>> Index.contravariant("i").name
    'i'
    """

    def __init__(self, /, name: str, variance: Variance) -> None:
        """Construct a named index with the specified variance."""

    @staticmethod
    def covariant(name: str) -> Index:
        """Construct a named lower index."""

    @staticmethod
    def contravariant(name: str) -> Index:
        """Construct a named upper index."""

    @property
    def name(self) -> str | None:
        """Return the label, or ``None`` for an anonymous canonical dummy."""

    @property
    def variance(self) -> Variance:
        """Return whether the index is lower or upper."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class SignedPermutation:
    """Represent a permutation of tensor slots with a sign.

    Output slot ``i`` copies input slot ``images[i]``. Negative sign
    encodes antisymmetry under the permutation.

    Parameters
    ----------
    images : sequence of int
        Permutation of the zero-based slot indices.
    sign : {-1, 1}, optional
        Sign accompanying the permutation.

    Examples
    --------
    >>> from symrs.tensor import SignedPermutation, TensorHead, Variance
    >>> lower = Variance.Covariant
    >>> skew = TensorHead("A", [lower, lower], [SignedPermutation([1, 0], -1)])
    >>> skew.name
    'A'
    """

    def __init__(self, /, images: Sequence[int], sign: int = 1) -> None:
        """Construct a signed permutation of zero-based slots."""

    @staticmethod
    def identity(degree: int) -> SignedPermutation:
        """Return the positive identity on ``degree`` slots."""

    @property
    def images(self) -> list[int]:
        """Return the input slot copied to each output slot."""

    @property
    def sign(self) -> Literal[-1, 1]:
        """Return the scalar sign."""

    def inverse(self, /) -> SignedPermutation:
        """Return the two-sided inverse."""

    def compose(self, /, rhs: SignedPermutation) -> SignedPermutation:
        """Compose on the left, taking ``self.images[rhs.images[i]]`` as image ``i``."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class SignedPermutationGroup:
    """A signed permutation group represented by its stabilizer chain."""

    def __init__(self, /, degree: int, generators: Sequence[SignedPermutation]) -> None:
        """Build the group generated on the given number of slots."""

    @property
    def degree(self) -> int:
        """Return the number of slots."""

    @property
    def order(self) -> int:
        """Return the group order, including the sign kernel."""

    def contains(self, /, permutation: SignedPermutation) -> bool:
        """Test membership, including the scalar sign."""

    @property
    def base(self) -> list[int]:
        """Return the natural slot base, excluding the terminal sign kernel."""

    @property
    def strong_generators(self) -> list[SignedPermutation]:
        """Return generators strong with respect to the slot prefix."""

    def transversal(self, /, level: int) -> list[SignedPermutation]:
        """Return one representative per image of ``level``, fixing all earlier slots.

        The positive identity is always first.
        """

    def transporter(self, /, level: int, image: int) -> SignedPermutation | None:
        """Return the transversal representative sending ``level`` to ``image``, if any."""
    def _repr_html_(self, /) -> str: ...

class YoungTableau:
    """A standard Young tableau with zero-based entries increasing in rows and columns."""

    def __init__(self, /, rows: Sequence[Sequence[int]]) -> None:
        """Construct the tableau from its rows."""

    @staticmethod
    def standard(shape: Sequence[int]) -> list[YoungTableau]:
        """Enumerate the standard tableaux of the given partition shape."""

    @property
    def rows(self) -> list[list[int]]:
        """Return the rows in tableau order."""

    @property
    def rank(self) -> int:
        """Return the number of boxes."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class YoungProjector:
    """The hook-normalized Young projector on an ordered list of free axes.

    This projects onto a GL symmetry type, not a metric trace-free component.
    """

    def __init__(
        self,
        /,
        tableau: YoungTableau,
        slots: Sequence[str],
        *,
        max_monomial_size: int | None = None,
        max_orbit_steps: int | None = None,
        max_relation_steps: int | None = None,
    ) -> None:
        """Bind the tableau to an ordered list of named free axes."""

    @property
    def tableau(self) -> YoungTableau:
        """Return the tableau defining the projector."""

    @property
    def slots(self) -> list[str]:
        """Return the free-axis names in tableau slot order."""

    @property
    def term_count(self) -> int:
        """Return the number of permutation terms in the projector."""

    @property
    def hook_product(self) -> int:
        """Return the hook-length product normalizing the projector."""

    @property
    def terms(self) -> list[tuple[Fraction, list[int]]]:
        """Return the exact coefficients and permutation images of the projector."""

    def project(self, /, sum: TensorSum) -> TensorSum:
        """Apply row symmetrization followed by column antisymmetrization."""

    def garnir_relations(self, /, sum: TensorSum) -> list[TensorSum]:
        """Return the Garnir residuals for successive column belts."""
    def _repr_html_(self, /) -> str: ...

class TensorHead:
    """Declare a graded abstract tensor species and its slot symmetries.

    Parameters
    ----------
    name : str
        Tensor name.
    slots : sequence of Variance
        Variance of each slot, in declaration order.
    generators : sequence of SignedPermutation or None, optional
        Signed generators of the slot symmetry group.
    grading : {"bosonic", "fermionic"} or Grading, optional
        The parity of the tensor. Defaults to bosonic.

    Examples
    --------
    >>> from symrs.tensor import Index, TensorFactor, TensorHead, Variance
    >>> vector = TensorHead("v", [Variance.Contravariant])
    >>> v_i = TensorFactor(vector, [Index.contravariant("i")])
    >>> v_i.head.name
    'v'
    """

    def __init__(
        self,
        /,
        name: str,
        slots: Sequence[Variance],
        generators: Sequence[SignedPermutation] | None = None,
        *,
        grading: _GradingLike | None = None,
    ) -> None:
        """Declare a tensor name, slot variances, and optional symmetry generators."""

    @staticmethod
    def riemann(name: str) -> TensorHead:
        """Declare an all-lowered algebraic curvature tensor.

        The head has the pair symmetries of the Riemann tensor and supports
        reduction by the first Bianchi identity.

        Parameters
        ----------
        name : str
            Name of the tensor species.

        Returns
        -------
        TensorHead
            Riemann tensor head with four covariant slots.

        Examples
        --------
        >>> from symrs.tensor import Index, TensorFactor, TensorHead
        >>> indices = [Index.covariant(i) for i in "abcd"]
        >>> TensorFactor(TensorHead.riemann("R"), indices).head.name
        'R'
        """

    @property
    def name(self) -> str:
        """Return the declared tensor name."""

    @property
    def grading(self) -> Grading:
        """Return the declared tensor parity."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class TensorFactor:
    """Represent a tensor head with indices bound to its slots.

    Parameters
    ----------
    head : TensorHead
        Tensor species being indexed.
    indices : sequence of Index
        One index per declared slot, with matching variance.

    Examples
    --------
    >>> from symrs.tensor import Index, TensorFactor, TensorHead, Variance
    >>> head = TensorHead("v", [Variance.Contravariant])
    >>> factor = TensorFactor(head, [Index.contravariant("a")])
    >>> factor.indices[0].name
    'a'
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __init__(self, /, head: TensorHead, indices: Sequence[Index]) -> None:
        """Bind indices to the declared slots of a tensor head."""

    @property
    def head(self) -> TensorHead:
        """Return the indexed tensor head."""

    @property
    def indices(self) -> list[Index]:
        """Return the indices in slot order."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class TensorProduct:
    """Represent an ordered product of graded indexed tensor factors.

    A repeated named index must occur once up and once down and is
    contracted. The empty product is the scalar one.

    Parameters
    ----------
    factors : sequence of TensorFactor
        Indexed factors to multiply.

    Examples
    --------
    >>> from symrs.tensor import Index, TensorFactor, TensorHead, TensorProduct, Variance
    >>> v = TensorHead("v", [Variance.Contravariant])
    >>> w = TensorHead("w", [Variance.Covariant])
    >>> upper = TensorProduct([TensorFactor(v, [Index.contravariant("i")])])
    >>> lower = TensorProduct([TensorFactor(w, [Index.covariant("i")])])
    >>> (upper * lower).free_indices
    []
    """

    def __init__(self, /, factors: Sequence[TensorFactor]) -> None:
        """Construct a product and validate its index contractions."""

    @property
    def factors(self) -> list[TensorFactor]:
        """Return the indexed factors."""

    @property
    def free_indices(self) -> list[Index]:
        """Return the uncontracted indices in name order."""

    def __mul__(self, value: TensorProduct, /) -> TensorProduct:
        """Multiply two products and contract matching upper and lower free indices."""

    def __rmul__(self, value: TensorProduct, /) -> TensorProduct:
        """Multiply a product on the left by this product on the right."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class TensorSum:
    """Represent an exact rational linear combination of tensor products.

    Every term must share the same free indices. Canonicalization uses
    slot symmetries and identities to compare sums.

    Parameters
    ----------
    terms : iterable of pairs
        Pairs of rational coefficients and tensor products.

    Examples
    --------
    >>> from symrs.tensor import TensorProduct, TensorSum
    >>> one = TensorProduct([])
    >>> TensorSum([(1, one), (-1, one)]).canonicalize().is_zero()
    True
    """

    def __init__(self, /, terms: Iterable[tuple[_Scalar, TensorProduct]]) -> None:
        """Construct a tensor sum from rational coefficient and product pairs."""

    @property
    def terms(self) -> list[tuple[Fraction | Expr, TensorProduct]]:
        """Return the terms as ``(Fraction | Expr, TensorProduct)`` pairs."""

    @property
    def free_indices(self) -> list[Index]:
        """Return the common free indices, retained even on a canonical zero."""

    @property
    def conditions(self) -> list[str]: ...

    def is_zero(self, /) -> bool:
        """Test whether the current representation has no nonzero terms."""

    def canonicalize(
        self,
        /,
        *,
        dimension: int | Expr | None = None,
        max_monomial_size: int | None = None,
        max_orbit_steps: int | None = None,
        max_relation_steps: int | None = None,
    ) -> TensorSum:
        """Reduce the tensor sum modulo slot symmetries and Bianchi identities.

        Summed indices may be renamed without changing the product.
        Canonicalization selects representatives and combines like terms.

        Parameters
        ----------
        dimension : int or None, optional
            Positive dimension in which to also impose Schouten identities.

        Returns
        -------
        TensorSum
            Canonical representative with the original free indices.

        Examples
        --------
        >>> from symrs.diffgeom import (
        ...     Index, SignedPermutation, TensorFactor, TensorHead,
        ...     TensorProduct, TensorSum, Variance,
        ... )
        >>> lower = Variance.Covariant
        >>> skew = TensorHead("A", [lower, lower], [SignedPermutation([1, 0], -1)])
        >>> i, j = Index.covariant("i"), Index.covariant("j")
        >>> a_ij = TensorProduct([TensorFactor(skew, [i, j])])
        >>> a_ji = TensorProduct([TensorFactor(skew, [j, i])])
        >>> TensorSum([(1, a_ij), (1, a_ji)]).canonicalize().is_zero()
        True
        """
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class CovariantDerivative:
    """A homogeneous covariant derivative with a specified index and parity."""

    def __init__(self, /, index: Index, *, grading: _GradingLike | None = None) -> None: ...
    @property
    def index(self) -> Index: ...
    @property
    def grading(self) -> Grading: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class CovariantFactor:
    """A tensor factor with an ordered covariant derivative prefix."""

    def __init__(
        self, /, tensor: TensorFactor, derivatives: Sequence[CovariantDerivative] | None = None
    ) -> None: ...
    @property
    def tensor(self) -> TensorFactor: ...
    @property
    def derivatives(self) -> list[CovariantDerivative]:
        """Return the derivative prefix, outermost derivative first."""
    @property
    def grading(self) -> Grading: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class CovariantTerm:
    """An ordered product of covariantly differentiated tensor factors."""

    def __init__(self, /, factors: Sequence[CovariantFactor]) -> None: ...
    @staticmethod
    def from_tensor_product(product: TensorProduct) -> CovariantTerm: ...
    @property
    def factors(self) -> list[CovariantFactor]: ...
    @property
    def free_indices(self) -> list[Index]: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class CovariantExpr:
    """An exact linear combination of covariant tensor terms."""

    def __init__(self, /, terms: Iterable[tuple[_Scalar, CovariantTerm]]) -> None: ...
    @staticmethod
    def from_tensor_sum(sum: TensorSum) -> CovariantExpr: ...
    @property
    def terms(self) -> list[tuple[Fraction | Expr, CovariantTerm]]: ...
    @property
    def free_indices(self) -> list[Index]: ...
    @property
    def conditions(self) -> list[str]: ...
    def is_zero(self, /) -> bool: ...
    def differentiate(self, /, derivative: CovariantDerivative) -> CovariantExpr:
        """Apply the graded Leibniz rule."""
    def meld(self, /, *, dimension: int | None = None, max_monomial_size: int | None = None, max_orbit_steps: int | None = None, max_relation_steps: int | None = None) -> CovariantExpr: ...
    def canonicalize(self, /, *, dimension: int | None = None) -> CovariantExpr: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class CovariantConnection:
    """An abstract metric-compatible connection, with optional torsion."""

    def __new__(cls, _unconstructible: NoReturn, /) -> CovariantConnection: ...
    @staticmethod
    def torsion_free(
        metric: str | TensorMetric,
        curvature: str,
        *,
        max_monomial_size: int | None = None,
        max_orbit_steps: int | None = None,
        max_relation_steps: int | None = None,
    ) -> CovariantConnection: ...
    @staticmethod
    def torsionful(
        metric: str | TensorMetric,
        curvature: str,
        torsion: str,
        *,
        max_monomial_size: int | None = None,
        max_orbit_steps: int | None = None,
        max_relation_steps: int | None = None,
    ) -> CovariantConnection: ...
    @property
    def metric(self) -> TensorMetric: ...
    @property
    def curvature(self) -> TensorHead: ...
    @property
    def torsion(self) -> TensorHead | None: ...
    def commutator(self, /, a: Index, b: Index, expression: CovariantExpr) -> CovariantExpr: ...
    def sort_derivatives(self, /, expression: CovariantExpr) -> CovariantExpr: ...
    def integrate_by_parts(
        self, /, expression: CovariantExpr, term: int, factor: int
    ) -> CovariantExpr: ...
    def normalize_ibp(self, /, expression: CovariantExpr) -> CovariantExpr: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_html_(self, /) -> str: ...

class AdmDecomposition:
    """A Lorentzian metric split along spacelike coordinate slices.

    The time index is zero-based; the remaining axes keep their chart order.
    """

    def __init__(self, /, metric: MetricTensor, time_index: int) -> None:
        """Decompose the metric along the chosen time coordinate."""

    @property
    def lapse(self) -> Expr:
        """Return the lapse oriented toward increasing time."""

    @property
    def shift(self) -> CoordinateTensor:
        """Return the contravariant shift on the spatial chart."""

    @property
    def spatial_metric(self) -> MetricTensor:
        """Return the positive-definite spatial metric."""

    @property
    def extrinsic_curvature(self) -> CoordinateTensor:
        """Return the covariant extrinsic curvature of the spatial slices."""

    def hamiltonian_constraint(self, /) -> Expr:
        """Compute the scalar vacuum Hamiltonian residual."""

    def momentum_constraint(self, /) -> CoordinateTensor:
        """Compute the covariant vacuum momentum residual."""
    def _repr_latex_(self, /) -> str: ...

class BransDickeEquations:
    """The covariant metric and scalar left-hand sides of the vacuum Brans-Dicke equations."""

    def __new__(cls, _unconstructible: NoReturn, /) -> BransDickeEquations:
        """Disallow direct construction; use ``brans_dicke``."""

    @property
    def metric_lhs(self) -> CoordinateTensor:
        """Return the covariant metric left-hand side."""

    @property
    def scalar_lhs(self) -> Expr:
        """Return the scalar left-hand side, without applying the metric equation."""

    def metric_divergence(self, /) -> CoordinateTensor:
        """Compute the covariant divergence of the metric left-hand side."""

    def noether_residual(self, /) -> CoordinateTensor:
        """Compute the off-shell Noether residual including the scalar field term."""
    def _repr_latex_(self, /) -> str: ...
    def _repr_html_(self, /) -> str: ...

class PetrovType:
    """Algebraic type of the self-dual Weyl operator."""

    O: ClassVar[PetrovType]
    N: ClassVar[PetrovType]
    III: ClassVar[PetrovType]
    D: ClassVar[PetrovType]
    II: ClassVar[PetrovType]
    I: ClassVar[PetrovType]

    def __repr__(self, /) -> str:
        """Return the qualified name of the member."""

    def __int__(self, /) -> int:
        """Return the integer discriminant."""

    def __new__(cls, _unconstructible: NoReturn, /) -> PetrovType:
        """Disallow direct construction; use a named class member."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

_ComplexScalarPair = tuple[_Scalar, _Scalar]
_ComplexExprPair = tuple[Expr, Expr]
_WeylComponents = tuple[
    _ComplexExprPair, _ComplexExprPair, _ComplexExprPair, _ComplexExprPair, _ComplexExprPair
]

class NullTetrad:
    """A normalized Newman-Penrose tetrad for a four-dimensional Lorentzian metric."""

    def __init__(
        self,
        /,
        metric: MetricTensor,
        l: Iterable[_Scalar],
        n: Iterable[_Scalar],
        m: Iterable[_ComplexScalarPair],
        m_bar: Iterable[_ComplexScalarPair],
    ) -> None:
        """Construct the tetrad from four contravariant components per vector.

        Use chart order. ``l`` and ``n`` are real; ``m`` and ``m_bar`` contain
        (real, imaginary) pairs.
        """

    def weyl_scalars(self, /, curvature: Curvature) -> WeylScalars:
        """Contract the Weyl tensor from the same metric with this tetrad."""
    def _repr_latex_(self, /) -> str: ...

class WeylScalars:
    """The five Newman-Penrose scalars as exact (real, imaginary) pairs."""

    def __init__(self, /, scalars: Iterable[_ComplexScalarPair]) -> None:
        """Construct the scalars from five pairs in order Ψ₀ through Ψ₄."""

    @property
    def components(self) -> _WeylComponents:
        """Return the exact scalars in order Ψ₀ through Ψ₄."""

    def invariants(self, /) -> tuple[_ComplexExprPair, _ComplexExprPair]:
        """Return the invariants ``(I, J)`` as exact complex pairs."""

    def petrov_type(self, /) -> PetrovType:
        """Classify the Weyl tensor generically in any symbolic parameters."""
    def _repr_latex_(self, /) -> str: ...

class TensorMetric:
    """A tagged symmetric metric species supporting index raising, lowering, and Kronecker deltas."""

    def __init__(self, /, name: str) -> None: ...
    @property
    def name(self) -> str: ...
    def covariant(self, /, first: str, second: str) -> TensorFactor: ...
    def contravariant(self, /, first: str, second: str) -> TensorFactor: ...
    @staticmethod
    def identity(upper: str, lower: str) -> TensorFactor: ...
    def raise_index(self, /, product: TensorProduct, name: str) -> TensorProduct: ...
    def lower_index(self, /, product: TensorProduct, name: str) -> TensorProduct: ...
    def _repr_latex_(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class _TensorModule(Protocol):
    """The native abstract-index tensor and covariant calculus namespace."""

    Variance: type[_types.Variance]
    Index: type[_types.Index]
    SignedPermutation: type[_types.SignedPermutation]
    TensorHead: type[_types.TensorHead]
    TensorMetric: type[_types.TensorMetric]
    Grading: type[_types.Grading]
    CovariantDerivative: type[_types.CovariantDerivative]
    CovariantFactor: type[_types.CovariantFactor]
    CovariantTerm: type[_types.CovariantTerm]
    CovariantExpr: type[_types.CovariantExpr]
    CovariantConnection: type[_types.CovariantConnection]
    TensorFactor: type[_types.TensorFactor]
    TensorProduct: type[_types.TensorProduct]
    TensorSum: type[_types.TensorSum]
    SignedPermutationGroup: type[_types.SignedPermutationGroup]
    YoungTableau: type[_types.YoungTableau]
    YoungProjector: type[_types.YoungProjector]
    def canonicalize_tensor_expr(
        self,
        /,
        expression: _types.TensorSum,
        *,
        dimension: int | Expr | None = None,
        max_monomial_size: int | None = None,
        max_orbit_steps: int | None = None,
        max_relation_steps: int | None = None,
    ) -> _types.TensorSum:
        """Reduce an abstract-index tensor sum to canonical form."""

class _DiffgeomModule(Protocol):
    """Describe the native differential geometry namespace."""

    DifferentialForm: type[_types.DifferentialForm]
    OrthonormalFrame: type[_types.OrthonormalFrame]
    Chart: type[_types.Chart]
    CoordinateTensor: type[_types.CoordinateTensor]
    MetricTensor: type[_types.MetricTensor]
    Connection: type[_types.Connection]
    Curvature: type[_types.Curvature]
    AdmDecomposition: type[_types.AdmDecomposition]
    BransDickeEquations: type[_types.BransDickeEquations]
    NullTetrad: type[_types.NullTetrad]
    PetrovType: type[_types.PetrovType]
    WeylScalars: type[_types.WeylScalars]

    def killing_equations(
        self,
        /,
        metric: _types.MetricTensor,
        vector: _types.CoordinateTensor,
    ) -> _types.CoordinateTensor:
        """Return the metric Lie derivative, whose vanishing is Killing's equation."""

    def is_killing_vector(
        self,
        /,
        metric: _types.MetricTensor,
        vector: _types.CoordinateTensor,
    ) -> bool:
        """Test whether the Killing equations normalize to zero exactly."""

    def is_conformal_killing_vector(
        self,
        /,
        metric: _types.MetricTensor,
        vector: _types.CoordinateTensor,
    ) -> Expr | None:
        """Return the conformal factor, or None if the identity is not certified."""

    def geodesic_equations(
        self,
        /,
        connection: _types.Connection,
        affine_param: _SymbolLike,
        coord_funcs: Iterable[_Scalar],
    ) -> list[Expr]:
        """Return the affine geodesic residuals for the coordinate functions."""

    def killing_conserved_quantity(
        self,
        /,
        metric: _types.MetricTensor,
        vector: _types.CoordinateTensor,
        affine_param: _SymbolLike,
        coord_funcs: Iterable[_Scalar],
    ) -> Expr:
        """Certify the vector is Killing and contract it with the curve velocity."""

    def einstein_hilbert(
        self,
        /,
        metric: _types.MetricTensor,
        lambda_: _Scalar,
    ) -> _types.CoordinateTensor:
        """Return the Einstein tensor plus the cosmological constant times the metric."""

    def f_r(
        self,
        /,
        metric: _types.MetricTensor,
        f: _Scalar,
        curvature_symbol: _SymbolLike,
    ) -> _types.CoordinateTensor:
        """Return the metric left-hand side for the Lagrangian ``f(R)``."""

    def brans_dicke(
        self,
        /,
        metric: _types.MetricTensor,
        phi: _Scalar,
        omega: _Scalar,
        potential: _Scalar,
        field_symbol: _SymbolLike,
    ) -> _types.BransDickeEquations:
        """Return the vacuum Brans-Dicke equations for constant ``omega`` and nonzero ``phi``."""

    def covariant_divergence(
        self,
        /,
        metric: _types.MetricTensor,
        tensor: _types.CoordinateTensor,
    ) -> _types.CoordinateTensor:
        """Contract the Levi-Civita derivative of a covariant rank-two tensor on the metric chart."""

class HolonomicLimits:
    """Resource limits for holonomic closure, diagonal, and recurrence computations."""

    def __init__(
        self,
        *,
        terms: int | None = None,
        degree: int | None = None,
        matrix_entries: int | None = None,
        coefficient_bits: int | None = None,
    ) -> None: ...
    @staticmethod
    def unbounded() -> HolonomicLimits: ...
    @property
    def terms(self) -> int: ...
    @property
    def degree(self) -> int: ...
    @property
    def matrix_entries(self) -> int: ...
    @property
    def coefficient_bits(self) -> int: ...
    def _repr_html_(self, /) -> str: ...

class HolonomicFunction:
    """Represent an exact D-finite Taylor series at the origin.

    A D-finite series satisfies a linear differential equation with
    polynomial coefficients. Use a named constructor such as
    ``HolonomicFunction.exp()`` or a factory such as ``diagonal``.
    The stored terms are Taylor coefficients, not raw derivatives.

    Examples
    --------
    >>> from symrs.holonomic import HolonomicFunction
    >>> series = HolonomicFunction.exp() + HolonomicFunction.sin()
    >>> series.differentiate().terms(3) == [2, 1, 0]
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> HolonomicFunction:
        """Use a named constructor or a series factory rather than instantiating directly."""

    @staticmethod
    def exp(*, limits: HolonomicLimits | None = None) -> HolonomicFunction:
        """Construct the Taylor series for ``exp(x)`` at zero.

        Returns
        -------
        HolonomicFunction
            The series with coefficient ``1/n!`` at degree ``n``.

        Examples
        --------
        >>> from fractions import Fraction
        >>> from symrs.holonomic import HolonomicFunction
        >>> HolonomicFunction.exp().terms(3) == [1, 1, Fraction(1, 2)]
        True
        """

    @staticmethod
    def sin(*, limits: HolonomicLimits | None = None) -> HolonomicFunction:
        """Construct the Taylor series for ``sin(x)`` at zero.

        Returns
        -------
        HolonomicFunction
            The odd series with linear coefficient one.

        Examples
        --------
        >>> from fractions import Fraction
        >>> from symrs.holonomic import HolonomicFunction
        >>> HolonomicFunction.sin().terms(4) == [0, 1, 0, Fraction(-1, 6)]
        True
        """

    @staticmethod
    def cos(*, limits: HolonomicLimits | None = None) -> HolonomicFunction:
        """Construct the Taylor series for ``cos(x)`` at zero.

        Returns
        -------
        HolonomicFunction
            The even series with constant term one.

        Examples
        --------
        >>> from fractions import Fraction
        >>> from symrs.holonomic import HolonomicFunction
        >>> HolonomicFunction.cos().terms(3) == [1, 0, Fraction(-1, 2)]
        True
        """

    @staticmethod
    def bessel_j(index: int, *, limits: HolonomicLimits | None = None) -> HolonomicFunction:
        """Construct the D-finite Bessel function ``J_index(x)``."""

    @staticmethod
    def catalan_ogf(*, limits: HolonomicLimits | None = None) -> HolonomicFunction:
        """Construct the ordinary generating function of the Catalan numbers.

        Returns
        -------
        HolonomicFunction
            The series for ``(1 - sqrt(1 - 4*x))/(2*x)``, regular at zero.

        Examples
        --------
        >>> from symrs.holonomic import HolonomicFunction
        >>> HolonomicFunction.catalan_ogf().terms(5) == [1, 1, 2, 5, 14]
        True
        """

    @staticmethod
    def fibonacci_ogf(*, limits: HolonomicLimits | None = None) -> HolonomicFunction:
        """Construct the ordinary generating function of the Fibonacci numbers.

        Returns
        -------
        HolonomicFunction
            The series for ``x/(1 - x - x**2)``, starting with zero and one.

        Examples
        --------
        >>> from symrs.holonomic import HolonomicFunction
        >>> HolonomicFunction.fibonacci_ogf().terms(6) == [0, 1, 1, 2, 3, 5]
        True
        """

    def add(self, /, other: HolonomicFunction) -> HolonomicFunction:
        """Add two Taylor series coefficient by coefficient.

        Parameters
        ----------
        other : HolonomicFunction
            Series to add.

        Returns
        -------
        HolonomicFunction
            The sum, also available as ``self + other``.
        """

    def __add__(self, value: HolonomicFunction, /) -> HolonomicFunction:
        """Return the sum of two holonomic series."""

    def __radd__(self, value: HolonomicFunction, /) -> HolonomicFunction:
        """Return the sum with a holonomic series as the left operand."""

    def mul(self, /, other: HolonomicFunction) -> HolonomicFunction:
        """Multiply two Taylor series using the Cauchy product.

        The coefficient of degree ``n`` is the convolution
        ``sum(a[j]*b[n - j] for j in range(n + 1))``.

        Parameters
        ----------
        other : HolonomicFunction
            Series to multiply by.

        Returns
        -------
        HolonomicFunction
            The product, also available as ``self * other``.

        Examples
        --------
        >>> from symrs.holonomic import HolonomicFunction
        >>> fib = HolonomicFunction.fibonacci_ogf()
        >>> (fib * fib).terms(5) == [0, 0, 1, 2, 5]
        True
        """

    def __mul__(self, value: HolonomicFunction, /) -> HolonomicFunction:
        """Return the Cauchy product of two holonomic series."""

    def __rmul__(self, value: HolonomicFunction, /) -> HolonomicFunction:
        """Return the Cauchy product with a holonomic series as the left operand."""

    def differentiate(self, /) -> HolonomicFunction:
        """Return the formal derivative of the series."""

    def integrate(self, /, value_at_center: _Scalar | None = None) -> HolonomicFunction:
        """Integrate the series formally with a prescribed constant term.

        Parameters
        ----------
        value_at_center : Expr, str, int, Fraction, or None, optional
            Exact value of the antiderivative at zero, defaulting to zero.

        Returns
        -------
        HolonomicFunction
            The antiderivative series.

        Examples
        --------
        >>> from symrs.holonomic import HolonomicFunction
        >>> series = HolonomicFunction.cos()
        >>> series.integrate(2).terms(3) == [2, 1, 0]
        True
        """

    def hadamard(self, /, other: HolonomicFunction) -> HolonomicFunction:
        """Multiply corresponding Taylor coefficients, without convolution.

        Parameters
        ----------
        other : HolonomicFunction
            Series to multiply coefficientwise.

        Returns
        -------
        HolonomicFunction
            The series whose degree-``n`` coefficient is ``a[n]*b[n]``.

        Examples
        --------
        >>> from symrs.holonomic import HolonomicFunction
        >>> fib = HolonomicFunction.fibonacci_ogf()
        >>> fib.hadamard(fib).terms(5) == [0, 1, 1, 4, 9]
        True
        """

    def terms(self, /, count: int) -> list[Fraction]:
        """Return a prefix of exact Taylor coefficients.

        Parameters
        ----------
        count : int
            Nonnegative number of coefficients to generate.

        Returns
        -------
        list of Fraction
            Coefficients in increasing degree, starting with the constant term.
        """

    def to_recurrence(self, /) -> PRecursiveSequence:
        """Extract a polynomial recurrence for the Taylor coefficients.

        Returns
        -------
        PRecursiveSequence
            The coefficient sequence with its recurrence and exact initial terms.

        Examples
        --------
        >>> from symrs.holonomic import HolonomicFunction
        >>> series = HolonomicFunction.catalan_ogf()
        >>> series.to_recurrence().terms(5) == [1, 1, 2, 5, 14]
        True
        """
    def _repr_latex_(self, /) -> str: ...

class PRecursiveSequence:
    """Represent a sequence satisfying a polynomial-coefficient recurrence.

    The recurrence is ``sum(p[j](n)*a[n + j] for j in range(r + 1)) = 0``
    for integers ``n >= 0``. Supply the shift coefficients from shift zero
    through shift ``r`` and enough initial terms to fix the sequence.

    Parameters
    ----------
    coefficients : iterable of Expr, str, int, or Fraction
        Polynomials with rational coefficients in forward shift order.
    initial : iterable of Expr, str, int, or Fraction
        Exact rational terms starting at index zero. If the coefficient
        of the highest shift vanishes at a nonnegative index, more than
        ``r`` initial terms may be required.
    variable : Expr or str or None, optional
        Polynomial index symbol, defaulting to ``"n"``.

    Examples
    --------
    >>> from symrs.holonomic import PRecursiveSequence
    >>> fib = PRecursiveSequence([-1, -1, 1], [0, 1])
    >>> fib.terms(6) == [0, 1, 1, 2, 3, 5]
    True
    >>> fib.cauchy_product(fib).terms(5) == [0, 0, 1, 2, 5]
    True
    """

    def __init__(
        self,
        /,
        coefficients: Iterable[_Scalar],
        initial: Iterable[_Scalar],
        *,
        variable: _SymbolLike | None = None,
        limits: HolonomicLimits | None = None,
    ) -> None:
        """Construct a sequence from forward-shift polynomials and exact initial terms."""

    def shift_coefficients(self, /, variable: _SymbolLike | None = None) -> list[Expr]:
        """Return the recurrence polynomials in forward shift order.

        Parameters
        ----------
        variable : Expr or str or None, optional
            Symbol to use in the returned expressions, defaulting to ``"n"``.

        Returns
        -------
        list of Expr
            The coefficients of ``a[n]``, ``a[n + 1]``, and successive shifts.
        """

    def terms(self, /, count: int) -> list[Fraction]:
        """Generate a prefix of the sequence.

        Parameters
        ----------
        count : int
            Nonnegative number of terms to return.

        Returns
        -------
        list of Fraction
            Exact terms starting at index zero.
        """

    def hadamard(self, /, other: PRecursiveSequence) -> PRecursiveSequence:
        """Multiply corresponding terms of two sequences.

        Parameters
        ----------
        other : PRecursiveSequence
            Sequence to multiply term by term.

        Returns
        -------
        PRecursiveSequence
            The sequence with term ``a[n]*b[n]`` at index ``n``.
        """

    def cauchy_product(self, /, other: PRecursiveSequence) -> PRecursiveSequence:
        """Convolve two sequences by multiplying their generating functions.

        Parameters
        ----------
        other : PRecursiveSequence
            Sequence to convolve with.

        Returns
        -------
        PRecursiveSequence
            The sequence with term ``sum(a[j]*b[n - j] for j in range(n + 1))``
            at index ``n``.
        """

    def to_holonomic(self, /) -> HolonomicFunction:
        """Return the ordinary generating function as a holonomic series at zero."""
    def _repr_latex_(self, /) -> str: ...

class CoefficientAsymptotic:
    """Describe certified leading asymptotic growth of series coefficients.

    The coefficient of degree ``n`` is asymptotic to
    ``c * rho**(-n) * n**beta``. The singularity ``rho`` and the algebraic
    part of ``c`` are isolated real roots. If ``has_inverse_sqrt_pi`` is
    true, divide the algebraic factor by ``sqrt(pi)`` to obtain ``c``.
    Use ``rational_asymptotic`` or ``square_root_asymptotic`` to obtain
    this result.

    Examples
    --------
    >>> from fractions import Fraction
    >>> from symrs.holonomic import rational_asymptotic
    >>> result = rational_asymptotic("1/(1 - 3*x)^2")
    >>> lo, hi = result.singularity.interval
    >>> lo < Fraction(1, 3) < hi and result.exponent == 1
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> CoefficientAsymptotic:
        """Obtain this result from a coefficient asymptotic function."""

    @property
    def singularity(self) -> IsolatedReal:
        """The positive dominant singularity determining exponential growth."""

    @property
    def exponent(self) -> Fraction:
        """The exact exponent of the index in the leading term."""

    @property
    def algebraic_factor(self) -> IsolatedReal:
        """The leading amplitude before any factor of ``1/sqrt(pi)``."""

    @property
    def has_inverse_sqrt_pi(self) -> bool:
        """Whether the leading amplitude includes a factor of ``1/sqrt(pi)``."""
    def _repr_latex_(self, /) -> str: ...

class IsolatedReal:
    """Represent a real algebraic number by a polynomial and an isolating interval.

    The interval singles out one real root of the defining polynomial.
    Coefficient asymptotic results use this representation even for
    rational roots.

    Examples
    --------
    >>> from fractions import Fraction
    >>> from symrs.holonomic import rational_asymptotic
    >>> root = rational_asymptotic("1/(1 - 2*x)").singularity
    >>> lo, hi = root.interval
    >>> lo < Fraction(1, 2) < hi
    True
    >>> (symbol,) = root.defining_polynomial.free_symbols()
    >>> root.defining_polynomial.subs({symbol: Fraction(1, 2)}).as_rational()
    Fraction(0, 1)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> IsolatedReal:
        """Obtain an isolated real root from a coefficient asymptotic result."""

    @property
    def defining_polynomial(self) -> Expr:
        """A univariate polynomial that vanishes at the represented root."""

    @property
    def interval(self) -> tuple[Fraction, Fraction]:
        """The exact rational endpoints of an interval isolating the root."""
    def _repr_latex_(self, /) -> str: ...

class QGosperCertificate:
    """Certify a q-hypergeometric antidifference.

    For a term ``T(k)`` and ``K = q**k``, the certificate stores the
    rational multiplier ``M`` of the antidifference ``M(K)*T(k)``.
    Obtain certificates with ``q_gosper``.

    Examples
    --------
    >>> from symrs.holonomic import q_gosper
    >>> certificate = q_gosper("q*(1 + K)")
    >>> certificate is not None and certificate.verify()
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> QGosperCertificate:
        """Obtain an antidifference certificate from ``q_gosper``."""

    @property
    def multiplier(self) -> Expr:
        """The rational multiplier of the original term in its antidifference."""

    def verify(self, /) -> bool:
        """Check the exact identity ``ratio(K)*M(q*K) - M(K) = 1``."""
    def _repr_html_(self, /) -> str: ...

class QZeilbergerCertificate:
    """Certify a q-hypergeometric telescoping identity.

    The weighted forward shifts of ``F(n, k)`` in ``n`` equal
    ``G(n, k + 1) - G(n, k)``, where ``G`` is the multiplier times
    ``F``. Summing over ``k`` can leave boundary contributions.
    Obtain certificates with ``q_zeilberger``.

    Examples
    --------
    >>> from symrs.holonomic import q_zeilberger
    >>> certificate = q_zeilberger(1, "q*(1 + K)")
    >>> certificate.verify()
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> QZeilbergerCertificate:
        """Obtain a telescoping certificate from ``q_zeilberger``."""

    @property
    def coefficients(self) -> list[Expr]:
        """The rational coefficients in ``q`` and ``N = q**n``, starting at shift zero."""

    @property
    def multiplier(self) -> Expr:
        """The rational multiplier of the summand in the discrete flux."""

    def verify(self, /) -> bool:
        """Check the exact identity equating the shift sum to the flux difference."""
    def _repr_html_(self, /) -> str: ...

class MultivariateDiagonalCertificate:
    """Certified toric Griffiths-Dwork telescoping identity for a rational diagonal."""

    def __new__(cls, _unconstructible: NoReturn, /) -> MultivariateDiagonalCertificate:
        """Obtain a certificate from ``diagonal(..., certificate=True)``."""

    @property
    def operator(self) -> list[tuple[int, int, Fraction]]:
        """Canonical ``(power_of_t, derivative_order, coefficient)`` triples."""

    @property
    def order(self) -> int:
        """Highest derivative order in the telescoping operator."""

    @property
    def certificates(self) -> list[Expr]:
        """Exact rational divergence certificates in eliminated-variable order."""

    @property
    def integrand(self) -> Expr:
        """Transformed rational integrand annihilated by the operator modulo divergences."""

    @property
    def function(self) -> HolonomicFunction:
        """The univariate diagonal series annihilated by the operator."""

    @property
    def variables(self) -> list[Expr]:
        """Ordered variable symbols, ending with the series parameter ``t``."""

    @property
    def macaulay_entries(self) -> int:
        """Number of nonzero Macaulay matrix entries assembled at the certified pole order."""

    def verify(self, /) -> bool:
        """Replay the exact unprojected rational divergence telescoping identity."""
    def _repr_html_(self, /) -> str: ...

class _HolonomicModule(Protocol):
    """Describe the native holonomic and q-hypergeometric namespace."""

    HolonomicFunction: type[_types.HolonomicFunction]
    HolonomicLimits: type[_types.HolonomicLimits]
    PRecursiveSequence: type[_types.PRecursiveSequence]
    CoefficientAsymptotic: type[_types.CoefficientAsymptotic]
    IsolatedReal: type[_types.IsolatedReal]
    QGosperCertificate: type[_types.QGosperCertificate]
    QZeilbergerCertificate: type[_types.QZeilbergerCertificate]
    MultivariateDiagonalCertificate: type[_types.MultivariateDiagonalCertificate]
    def diagonal(
        self, /, f: _Scalar, x: _SymbolLike, y: _SymbolLike, *, limits: _types.HolonomicLimits | None = None
    ) -> _types.HolonomicFunction:
        """Extract the diagonal of a bivariate rational power series."""

    def _diagonal_square_root(
        self, /, f: _Scalar, radicand: _Scalar, x: _SymbolLike, y: _SymbolLike, *, limits: _types.HolonomicLimits | None = None
    ) -> _types.HolonomicFunction:
        """Extract the diagonal of a rational function times a square root."""

    def _diagonal_multivariate(
        self,
        /,
        f: _Scalar,
        variables: Iterable[_SymbolLike],
        *,
        limits: _types.HolonomicLimits | None = None,
    ) -> _types.HolonomicFunction:
        """Extract the diagonal of a multivariate rational power series."""

    def _diagonal_multivariate_certificate(
        self,
        /,
        f: _Scalar,
        variables: Iterable[_SymbolLike],
        *,
        limits: _types.HolonomicLimits | None = None,
    ) -> _types.MultivariateDiagonalCertificate:
        """Compute a certified Griffiths-Dwork telescoping identity for a rational diagonal."""

    def rational_asymptotic(
        self,
        /,
        f: _Scalar,
        variable: _SymbolLike,
        *,
        limits: _types.HolonomicLimits | None = None,
    ) -> _types.CoefficientAsymptotic:
        """Find the leading coefficient asymptotic from a rational pole."""

    def square_root_asymptotic(
        self,
        /,
        a: _Scalar,
        b: _Scalar,
        c: _Scalar,
        d: _Scalar,
        variable: _SymbolLike,
        *,
        limits: _types.HolonomicLimits | None = None,
    ) -> _types.CoefficientAsymptotic:
        """Find the leading coefficient asymptotic at a square-root singularity."""

    def q_pochhammer(self, /, a: _Scalar, q: _SymbolLike, n: int) -> Expr:
        """Return the finite q-Pochhammer product ``(a; q)_n``."""

    def q_factorial(self, /, n: int, q: _SymbolLike) -> Expr:
        """Return the q-factorial as a polynomial."""

    def q_binomial(self, /, n: int, k: int, q: _SymbolLike) -> Expr:
        """Return the Gaussian binomial coefficient as a polynomial."""

    def q_gosper(
        self, /, ratio: _Scalar, q: _SymbolLike, k: _SymbolLike
    ) -> _types.QGosperCertificate | None:
        """Find a rational antidifference from a forward shift quotient."""

    def q_zeilberger(
        self, /, n_ratio: _Scalar, k_ratio: _Scalar, q: _SymbolLike, n: _SymbolLike, k: _SymbolLike
    ) -> _types.QZeilbergerCertificate:
        """Find a telescoping identity from two forward shift quotients."""

class SimpleLieAlgebra:
    """Represent a complex simple Lie algebra by its Cartan type.

    The Cartan type determines the root system. Simple-root coordinates
    specify linear combinations of simple roots; Dynkin labels instead
    record the pairings of a weight with the simple coroots.

    Parameters
    ----------
    cartan_type : str
        Cartan family and rank, for example ``"A2"`` or ``"E6"``.

    Examples
    --------
    >>> from symrs.lie import SimpleLieAlgebra
    >>> algebra = SimpleLieAlgebra("A2")
    >>> algebra.cartan_matrix
    [[2, -1], [-1, 2]]
    >>> algebra.dimension
    8
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __init__(self, /, cartan_type: str) -> None:
        """Construct the simple Lie algebra of the supplied Cartan type."""

    @staticmethod
    def A(rank: int) -> SimpleLieAlgebra:
        """Construct the classical algebra of type A.

        Parameters
        ----------
        rank : int
            Valid rank for this Cartan family.

        Returns
        -------
        SimpleLieAlgebra
            The algebra of type A with the given rank.
        """

    @staticmethod
    def B(rank: int) -> SimpleLieAlgebra:
        """Construct the classical algebra of type B.

        Parameters
        ----------
        rank : int
            Valid rank for this Cartan family.

        Returns
        -------
        SimpleLieAlgebra
            The algebra of type B with the given rank.
        """

    @staticmethod
    def C(rank: int) -> SimpleLieAlgebra:
        """Construct the classical algebra of type C.

        Parameters
        ----------
        rank : int
            Valid rank for this Cartan family.

        Returns
        -------
        SimpleLieAlgebra
            The algebra of type C with the given rank.
        """

    @staticmethod
    def D(rank: int) -> SimpleLieAlgebra:
        """Construct the classical algebra of type D.

        Parameters
        ----------
        rank : int
            Valid rank for this Cartan family.

        Returns
        -------
        SimpleLieAlgebra
            The algebra of type D with the given rank.
        """

    @staticmethod
    def G2() -> SimpleLieAlgebra:
        """Construct the exceptional simple Lie algebra of type G2."""

    @staticmethod
    def F4() -> SimpleLieAlgebra:
        """Construct the exceptional simple Lie algebra of type F4."""

    @staticmethod
    def E6() -> SimpleLieAlgebra:
        """Construct the exceptional simple Lie algebra of type E6."""

    @staticmethod
    def E7() -> SimpleLieAlgebra:
        """Construct the exceptional simple Lie algebra of type E7."""

    @staticmethod
    def E8() -> SimpleLieAlgebra:
        """Construct the exceptional simple Lie algebra of type E8."""

    @property
    def cartan_type(self) -> str:
        """Cartan family and rank, for example ``"A2"``."""

    @property
    def rank(self) -> int:
        """Number of simple roots."""

    @property
    def cartan_matrix(self) -> list[list[int]]:
        """Integer Cartan matrix in the algebra's basis of simple roots."""

    @property
    def dimension(self) -> int:
        """Dimension of the Lie algebra, equal to the rank plus the number of roots."""

    @property
    def positive_roots(self) -> list[Root]:
        """Positive roots relative to the chosen simple roots."""

    @property
    def weyl_vector(self) -> list[int]:
        """Half the sum of the positive roots, expressed in Dynkin labels."""

    def simple_reflection(self, /, weight: Sequence[int], node: int) -> list[int]:
        """Apply the simple Weyl reflection at ``node`` to a Dynkin-label weight."""

    def weyl_orbit(self, /, weight: Sequence[int]) -> list[list[int]]:
        """Return the distinct weights in the Weyl-group orbit of ``weight``."""

    def inner_product(self, /, left: Sequence[int], right: Sequence[int]) -> Fraction:
        """Return the invariant bilinear form of two Dynkin-label weights."""

    def __repr__(self, /) -> str:
        """Return the algebra's representation including its Cartan type."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class Root:
    """Describe a positive root in both simple-root coordinates and Dynkin labels."""

    def __new__(cls, _unconstructible: NoReturn, /) -> Root:
        """Use the ``positive_roots`` property of a simple Lie algebra to obtain a Root."""

    @property
    def simple_coordinates(self) -> list[int]:
        """Coefficients in the basis of simple roots."""

    @property
    def dynkin_labels(self) -> list[int]:
        """Integer pairings with the simple coroots."""

    @property
    def height(self) -> int:
        """Sum of the simple-root coefficients."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class Irrep:
    """Represent a finite-dimensional irreducible highest-weight module.

    The algebra and a dominant integral highest weight determine the
    representation. Highest weights are given as Dynkin labels, rather than
    coefficients of simple roots. Long roots have squared length two in the
    invariant form used for the Casimir and trace index.

    Parameters
    ----------
    algebra : SimpleLieAlgebra
        Simple Lie algebra acting on the module.
    highest_weight : sequence of int
        One nonnegative Dynkin label for each simple root.

    Examples
    --------
    >>> from symrs.lie import Irrep, SimpleLieAlgebra
    >>> algebra = SimpleLieAlgebra.A(1)
    >>> doublet = Irrep(algebra, [1])
    >>> doublet.dimension
    2
    >>> doublet.weight_multiplicities() == {(1,): 1, (-1,): 1}
    True
    """

    def __init__(self, /, algebra: SimpleLieAlgebra, highest_weight: Sequence[int]) -> None:
        """Construct an irrep with a dominant integral highest weight."""

    @staticmethod
    def fundamental(algebra: SimpleLieAlgebra, node: int) -> Irrep:
        """Construct the fundamental representation for a Dynkin diagram node.

        Parameters
        ----------
        algebra : SimpleLieAlgebra
            Simple Lie algebra containing the node.
        node : int
            Zero-based Dynkin diagram node.

        Returns
        -------
        Irrep
            The irreducible module whose highest weight has a one at the
            selected node and zeros elsewhere.
        """

    @staticmethod
    def adjoint(algebra: SimpleLieAlgebra) -> Irrep:
        """Construct the adjoint representation, whose highest weight is the highest root."""

    @property
    def algebra(self) -> SimpleLieAlgebra:
        """Simple Lie algebra acting on the module."""

    @property
    def highest_weight(self) -> list[int]:
        """Nonnegative Dynkin labels of the highest weight."""

    @property
    def dimension(self) -> int:
        """Dimension of the irreducible module from the Weyl dimension formula."""

    @property
    def casimir(self) -> Fraction:
        """Quadratic Casimir ``(lambda, lambda + 2*rho)`` in long-root-length-two normalization."""

    @property
    def dynkin_index(self) -> Fraction:
        """Trace index, equal to the Casimir times the representation dimension divided by the algebra dimension."""

    def weight_multiplicities(self, /) -> dict[tuple[int, ...], int]:
        """Compute the full weight system of the representation.

        Returns
        -------
        dict of tuple of int to int
            Each weight as a tuple of Dynkin labels, mapped to its positive
            integral multiplicity.
        """

    def tensor_product(self, /, other: Irrep) -> list[tuple[Irrep, int]]:
        """Decompose a tensor product into irreducible representations.

        Both factors must belong to the same simple Lie algebra. The dimensions
        of the summands, weighted by multiplicity, add up to the product of the
        input dimensions.

        Parameters
        ----------
        other : Irrep
            The right tensor factor.

        Returns
        -------
        list of (Irrep, int) pairs
            Each irreducible summand and its multiplicity.

        Examples
        --------
        >>> from symrs.lie import Irrep, SimpleLieAlgebra
        >>> doublet = Irrep.fundamental(SimpleLieAlgebra.A(1), 0)
        >>> sorted((part.dimension, copies) for part, copies in doublet.tensor_product(doublet))
        [(1, 1), (3, 1)]
        """

    def __mul__(self, other: Irrep, /) -> list[tuple[Irrep, int]]:
        """Decompose the tensor product with the right operand as the second factor."""

    def branch(self, /, embedding: RegularEmbedding) -> list[Branch]:
        """Restrict an irreducible representation along a regular embedding.

        Parameters
        ----------
        embedding : RegularEmbedding
            Projection onto semisimple factors and any central charge
            directions.

        Returns
        -------
        list of Branch
            The restricted summands with their central charges and
            multiplicities.
        """

    def dual(self, /) -> Irrep:
        """Return the contragredient (dual) irreducible representation."""

    def symmetric_square(self, /) -> list[tuple[Irrep, int]]:
        """Decompose the symmetric square Sym^2(V) into irreducible summands."""

    def exterior_square(self, /) -> list[tuple[Irrep, int]]:
        """Decompose the exterior square Alt^2(V) into irreducible summands."""

    def branch_orthogonal_stabilizer(self, /) -> list[Branch]:
        """Restrict a D_n representation along the orthogonal stabilizer embedding D_n -> B_{n-1}."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class RegularEmbedding:
    """Describe a regular restriction by a projection of weights.

    Rows of the projection matrix act on the source Dynkin-label vector. The
    semisimple blocks precede any rows for central charges.

    Parameters
    ----------
    source : SimpleLieAlgebra
        Simple algebra of the original representations.
    factors : sequence of SimpleLieAlgebra
        Simple factors of the target in projection-row order.
    projection : sequence of sequence of int
        Integer matrix taking source Dynkin labels to target labels and
        central charges.

    Examples
    --------
    >>> from symrs.lie import RegularEmbedding
    >>> RegularEmbedding.su5_to_sm().source.rank
    4
    """

    def __init__(
        self,
        /,
        source: SimpleLieAlgebra,
        factors: Sequence[SimpleLieAlgebra],
        projection: Sequence[Sequence[int]],
    ) -> None:
        """Validate and store the weight projection for a regular embedding."""

    @staticmethod
    def su5_to_sm() -> RegularEmbedding:
        """Construct the SU(5) restriction to SU(3) x SU(2) x U(1)."""

    @staticmethod
    def so10_to_su5() -> RegularEmbedding:
        """Construct the SO(10) restriction to SU(5) x U(1)."""

    @staticmethod
    def e6_to_so10() -> RegularEmbedding:
        """Construct the E6 restriction to SO(10) x U(1)."""

    @staticmethod
    def e7_to_e6_u1() -> RegularEmbedding:
        """Construct the E7 restriction to E6 x U(1)."""

    @staticmethod
    def e8_to_e7_su2() -> RegularEmbedding:
        """Construct the E8 restriction to E7 x SU(2)."""

    @staticmethod
    def e8_to_e6_su3() -> RegularEmbedding:
        """Construct the E8 restriction to E6 x SU(3)."""

    @staticmethod
    def e8_to_so16() -> RegularEmbedding:
        """Construct the E8 restriction to SO(16)."""

    @staticmethod
    def so10_to_pati_salam() -> RegularEmbedding:
        """Construct the SO(10) restriction to SU(4) x SU(2) x SU(2)."""

    @property
    def source(self) -> SimpleLieAlgebra:
        """Simple Lie algebra whose representations are restricted."""

    @property
    def projection_matrix(self) -> list[list[int]]:
        """Rows that take source Dynkin labels to target labels and central charges."""
    def _repr_latex_(self, /) -> str: ...

class Branch:
    """Represent one irreducible sector of a restricted representation."""

    def __new__(cls, _unconstructible: NoReturn, /) -> Branch:
        """Use ``branching_rule`` to obtain a Branch."""

    @property
    def factors(self) -> list[Irrep]:
        """Irreducible representations of the semisimple target factors."""

    @property
    def charges(self) -> list[int]:
        """Integer charges for the central directions of the embedding."""

    @property
    def multiplicity(self) -> int:
        """Number of copies of this restricted sector."""

    @property
    def dimension(self) -> int:
        """Dimension of one copy of this sector, excluding multiplicity."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class _LieModule(Protocol):
    """Native entry points for Cartan data and highest-weight representations."""

    SimpleLieAlgebra: type[_types.SimpleLieAlgebra]
    Root: type[_types.Root]
    Irrep: type[_types.Irrep]
    RegularEmbedding: type[_types.RegularEmbedding]
    Branch: type[_types.Branch]
    def tensor_product(
        self, /, left: _types.Irrep, right: _types.Irrep
    ) -> list[tuple[_types.Irrep, int]]:
        """Decompose the tensor product of two irreducible representations."""

    def branching_rule(
        self, /, irrep: _types.Irrep, embedding: _types.RegularEmbedding
    ) -> list[_types.Branch]:
        """Restrict an irreducible representation along a regular embedding."""

class IncidenceGraph:
    """Represent which variables occur in each equation.

    The equations and variables form the two sides of a bipartite graph.
    Matching them exposes the structure of the system without solving it.

    Parameters
    ----------
    equations : int
        Number of equation vertices.
    variables : int
        Number of variable vertices.
    edges : sequence of tuple of int
        Zero-based (equation, variable) incidence pairs.

    Examples
    --------
    >>> from symrs.mechanics import IncidenceGraph
    >>> graph = IncidenceGraph(2, 2, [(0, 0), (1, 0), (1, 1)])
    >>> graph.maximum_matching()
    [(0, 0), (1, 1)]
    """

    def __init__(
        self, /, equations: int, variables: int, edges: Sequence[tuple[int, int]]
    ) -> None:
        """Create a graph from zero-based equation and variable incidences."""

    def maximum_matching(self, /) -> list[tuple[int, int]]:
        """Find a maximum-cardinality matching of equations to variables.

        Every selected pair is an incidence edge, and no equation or
        variable occurs twice.

        Returns
        -------
        list of tuple of int
            Matched zero-based (equation, variable) pairs in equation order.
        """

    def blt_decompose(self, /) -> BltDecomposition:
        """Partition the graph and order its well-determined blocks.

        Returns
        -------
        BltDecomposition
            Structural partitions and causal blocks, including tearing data.

        Examples
        --------
        >>> from symrs.mechanics import IncidenceGraph
        >>> graph = IncidenceGraph(2, 2, [(0, 0), (1, 0), (1, 1)])
        >>> [block.evaluation_order for block in graph.blt_decompose().blocks]
        [[(0, 0)], [(1, 1)]]
        """

class BltDecomposition:
    """Hold the structural partitions and causal blocks of an incidence graph.

    Block lower triangular (BLT) decomposition orders the coupled blocks
    of the well-determined part of the graph by dependency. Obtain this
    result from `IncidenceGraph.blt_decompose`.

    Examples
    --------
    >>> from symrs.mechanics import IncidenceGraph
    >>> graph = IncidenceGraph(2, 2, [(0, 0), (1, 0), (1, 1)])
    >>> [block.evaluation_order for block in graph.blt_decompose().blocks]
    [[(0, 0)], [(1, 1)]]
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> BltDecomposition:
        """Disallow direct construction; use an incidence graph or reduced DAE."""

    @property
    def blocks(self) -> list[BltBlock]:
        """Return the well-determined blocks in causal order."""

    @property
    def underdetermined(self) -> list[tuple[str, int]]:
        """Return underdetermined vertices as (kind, index) pairs."""

    @property
    def overdetermined(self) -> list[tuple[str, int]]:
        """Return overdetermined vertices as (kind, index) pairs."""

class BltBlock:
    """Describe a coupled block and its evaluation order after tearing.

    Tearing temporarily treats selected variables as known to break cycles.
    The remaining equations can then be evaluated in order; the tear
    residuals constrain the selected variables.

    Examples
    --------
    >>> from symrs.mechanics import IncidenceGraph
    >>> block, = IncidenceGraph(1, 1, [(0, 0)]).blt_decompose().blocks
    >>> block.evaluation_order, block.tear_residuals
    ([(0, 0)], [])
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> BltBlock:
        """Disallow direct construction; access blocks through a BLT decomposition."""

    @property
    def evaluation_order(self) -> list[tuple[int, int]]:
        """Return ordered (equation, variable) pairs to evaluate after tearing."""

    @property
    def tear_residuals(self) -> list[tuple[int, int]]:
        """Return (equation, variable) pairs for the residual equations and tear variables."""

class DaeSystem:
    """Square residual system with one derivative chain per variable."""

    def __init__(
        self,
        /,
        residuals: Sequence[_Scalar],
        chains: Sequence[Sequence[_SymbolLike]],
        time: _SymbolLike | None = None,
    ) -> None: ...
    def reduce(self, /) -> ReducedDae: ...
    def reduce_at(self, /, point: dict[_SymbolKey, float]) -> IndexOneDae:
        """Select a locally regular dummy-derivative chart and compile a nonlinear BLT solve."""
    def _repr_html_(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...

class IndexOneDae:
    """Local first-order chart with independent rates and alias reconstruction."""

    def __init__(self, _unconstructible: NoReturn, /) -> None: ...
    @property
    def structural_index(self, /) -> int: ...
    @property
    def reduced_index(self, /) -> int: ...
    @property
    def state_derivatives(self, /) -> list[tuple[str, str]]: ...
    @property
    def dummy_derivatives(self, /) -> list[str]: ...
    @property
    def unknowns(self, /) -> list[str]: ...
    @property
    def residuals(self, /) -> list[Expr]: ...
    @property
    def aliases(self, /) -> dict[str, Expr]: ...
    @property
    def blt(self, /) -> BltDecomposition: ...
    def solve(
        self, /, point: dict[_SymbolKey, float], tolerance: float = 1e-12
    ) -> dict[str, float]:
        """Return a new point including solved rates, algebraic slots, and aliases."""
    def _repr_html_(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...

class LieGroup:
    """Active rotations, rigid transforms and scalar-first unit quaternions.

    Rotations are row-major. SE(3) stores rotation then translation; its tangent
    lists angular then linear components. Each kernel writes stage-major rows.
    """

    So3: ClassVar[LieGroup]
    Se3: ClassVar[LieGroup]
    UnitQuaternion: ClassVar[LieGroup]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __init__(self, _unconstructible: NoReturn, /) -> None: ...
    @property
    def storage_dimension(self, /) -> int: ...
    @property
    def tangent_dimension(self, /) -> int: ...
    def exp(self, /, stages: int = 1) -> StageProgram:
        """Compile Exp(xi), followed per stage by its row-major right Jacobian."""
    def log(self, /, stages: int = 1) -> StageProgram:
        """Compile principal Log(g), followed by the inverse right Jacobian."""
    def linearize(
        self,
        /,
        variables: Sequence[_SymbolLike],
        residuals: Sequence[_Scalar],
        stages: int = 1,
    ) -> StageProgram:
        """Compile f(g,p) and the derivative of f(g Exp(d),p) at d=0."""
    def _repr_html_(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...

class ReducedDae:
    """Hold a structurally index-reduced differential-algebraic system.

    Obtain this result from `pantelides_reduce`. The final residuals are
    matched against the highest derivatives in the chains. Earlier
    residuals still constrain consistent initial data. Structural
    matching alone does not establish analytic regularity.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import pantelides_reduce
    >>> reduced = pantelides_reduce(["ddx + lam", "x - 1"], [["x", "dx", "ddx"], ["lam"]])
    >>> reduced.structural_index, reduced.reduced_index
    (3, 1)
    >>> reduced.consistency_residuals(1) == [E("x - 1"), E("dx")]
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> ReducedDae:
        """Disallow direct construction; use `pantelides_reduce`."""

    @property
    def structural_index(self) -> int:
        """Return the input differentiation index under generic regularity."""

    @property
    def reduced_index(self) -> int:
        """Return the structural index of the matched highest-derivative system."""

    @property
    def residuals(self) -> list[Expr]:
        """Return the final residuals in original equation order."""

    @property
    def highest_jets(self) -> list[str]:
        """Return the highest derivatives used in the reduced system, as names in chain order."""

    @property
    def blt(self) -> BltDecomposition:
        """Return the BLT decomposition of the final highest-derivative incidence graph."""

    def consistency_residuals(self, /, equation: int) -> list[Expr] | None:
        """Return the residuals that precede an equation's final differentiation level.

        Parameters
        ----------
        equation : int
            Zero-based index in the original residual list.

        Returns
        -------
        list of Expr or None
            Earlier residuals in differentiation order, starting with the
            original; empty if no differentiation was needed, or `None`
            if the index is out of range.
        """

    def solve_regular_scalar(self, /) -> list[RealAlgebraic]:
        """Return exact isolated real roots of a regular scalar reduced residual."""

    def solve_affine(self, /) -> list[list[Expr]]:
        """Solve the final residuals for the highest derivatives.

        The equations must be affine in the highest derivatives and have
        a generically nonsingular coefficient matrix.

        Returns
        -------
        list of lists of Expr
            One column of exact expressions in `highest_jets` order.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.mechanics import pantelides_reduce
        >>> reduced = pantelides_reduce(["dx - x"], [["x", "dx"]])
        >>> reduced.highest_jets
        ['dx']
        >>> reduced.solve_affine() == [[E("x")]]
        True
        """

class LagrangianSystem:
    """Form equations of motion from a symbolic Lagrangian.

    Positions, velocities, and accelerations are supplied as separate
    symbols so total time derivatives can follow the coordinate chains.

    Parameters
    ----------
    lagrangian : Expr, str, int, or Fraction
        Lagrangian expression, typically kinetic minus potential energy.
    coordinates : sequence of tuple of Expr or str
        Ordered triples (position, velocity, acceleration) of distinct symbols.
    time : Expr or str
        Symbol for time, distinct from the coordinate symbols.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import LagrangianSystem
    >>> system = LagrangianSystem("dq**2 - 3*q**2", [("q", "dq", "ddq")], "t")
    >>> system.euler_lagrange([0]) == [E("2*ddq + 6*q")]
    True
    """

    def __init__(
        self,
        /,
        lagrangian: _Scalar,
        coordinates: Sequence[tuple[_SymbolLike, _SymbolLike, _SymbolLike]],
        time: _SymbolLike,
    ) -> None:
        """Create a Lagrangian system with ordered coordinate triples."""

    @staticmethod
    def from_lagrangian(
        lagrangian: _Scalar,
        coordinates: Sequence[tuple[_SymbolLike, _SymbolLike, _SymbolLike]],
        time: _SymbolLike,
    ) -> LagrangianSystem:
        """Construct a system from a Lagrangian and ordered coordinate triples.

        Parameters
        ----------
        lagrangian : Expr, str, int, or Fraction
            Lagrangian expression, typically kinetic minus potential energy.
        coordinates : sequence of tuple of Expr or str
            Ordered triples (position, velocity, acceleration) of distinct symbols.
        time : Expr or str
            Symbol for time, distinct from the coordinate symbols.

        Returns
        -------
        LagrangianSystem
            System ready for Euler-Lagrange or Hamiltonian calculations.
        """

    def euler_lagrange(self, /, applied: Sequence[_Scalar]) -> list[Expr]:
        """Form the Euler-Lagrange residuals with applied forces subtracted.

        Parameters
        ----------
        applied : sequence of scalar expressions
            Generalized forces, one per coordinate in the same order.

        Returns
        -------
        list of Expr
            Expressions to set to zero, in coordinate order.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.mechanics import LagrangianSystem
        >>> system = LagrangianSystem("dq**2 - 3*q**2", [("q", "dq", "ddq")], "t")
        >>> system.euler_lagrange([1]) == [E("2*ddq + 6*q - 1")]
        True
        """

    def manipulator_equations(
        self,
        /,
    ) -> tuple[list[list[Expr]], list[list[Expr]], list[list[Expr]]]:
        """Extract the standard mass, Coriolis, and gravity terms.

        The force has the form M(q) q̈ + C(q, q̇) q̇ + g(q). Models with
        additional time- or velocity-dependent forces are not supported.

        Returns
        -------
        tuple of three matrices
            Mass matrix, Christoffel-form Coriolis matrix, and gravity
            column, each represented as a list of rows of `Expr`.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.mechanics import LagrangianSystem
        >>> system = LagrangianSystem("dq**2 - 3*q**2", [("q", "dq", "ddq")], "t")
        >>> mass, coriolis, gravity = system.manipulator_equations()
        >>> (mass, coriolis, gravity) == ([[E(2)]], [[E(0)]], [[E("6*q")]])
        True
        """

    def to_hamiltonian(self, /, momenta: Sequence[_SymbolLike]) -> HamiltonianSystem:
        """Perform an exact Legendre transform.

        The Lagrangian must be at most quadratic in velocities, with an
        invertible velocity Hessian on the domain of the result.

        Parameters
        ----------
        momenta : sequence of Expr or str
            Fresh canonical momentum symbols, one per coordinate in the same order.

        Returns
        -------
        HamiltonianSystem
            Canonical system in the given momentum symbols.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.mechanics import LagrangianSystem
        >>> system = LagrangianSystem("dq**2 - 3*q**2", [("q", "dq", "ddq")], "t")
        >>> canonical = system.to_hamiltonian(["p"])
        >>> canonical.equations() == [[E("p/2")], [E("-6*q")]]
        True
        """

    def hamiltonian(self, /, momenta: Sequence[_SymbolLike]) -> Expr:
        """Return just the Hamiltonian expression from the Legendre transform.

        Parameters
        ----------
        momenta : sequence of Expr or str
            Fresh canonical momentum symbols, one per coordinate in the same order.

        Returns
        -------
        Expr
            Hamiltonian in the original coordinates and supplied momenta.
        """
    def _repr_latex_(self, /) -> str: ...

class HamiltonianSystem:
    """Represent canonical dynamics in positions and momenta.

    Obtain this system from `LagrangianSystem.to_hamiltonian`. The
    Hamiltonian generates the position rates by differentiation with
    respect to momenta, and the momentum rates by negative
    differentiation with respect to positions.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import LagrangianSystem
    >>> system = LagrangianSystem("dq**2 - 3*q**2", [("q", "dq", "ddq")], "t")
    >>> canonical = system.to_hamiltonian(["p"])
    >>> canonical.equations() == [[E("p/2")], [E("-6*q")]]
    True
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __new__(cls, _unconstructible: NoReturn, /) -> HamiltonianSystem:
        """Disallow direct construction; use `LagrangianSystem.to_hamiltonian`."""

    def hamiltonian(self, /) -> Expr:
        """Return the Hamiltonian expression in canonical variables."""

    def equations(self, /) -> list[list[Expr]]:
        """Return the right-hand sides of Hamilton's canonical equations.

        Returns
        -------
        list of lists of Expr
            One column containing all position rates followed by all
            momentum rates, each in coordinate order.
        """

class KaneBody:
    """Describe one rigid body for Kane's equations.

    Velocities, inertia, and the net applied force and moment are all
    expressed in the inertial coordinate basis.

    Parameters
    ----------
    mass : Expr, str, int, or Fraction
        Body mass.
    inertia : sequence of sequences of scalar expressions
        3-by-3 inertia tensor about the center of mass.
    com_velocity : sequence of scalar expressions
        Three Cartesian components of the center-of-mass velocity.
    angular_velocity : sequence of scalar expressions
        Three components of the angular velocity.
    moment : sequence of scalar expressions
        Three components of the net applied moment about the center of mass.
    force : sequence of scalar expressions
        Three components of the net applied force.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import KaneBody, kane_equations
    >>> inertia = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    >>> body = KaneBody(2, inertia, ("u", 0, 0), (0, 0, 0), (0, 0, 0), ("f", 0, 0))
    >>> equations = kane_equations(["q"], ["u"], [("u", "du")], [body], "t")
    >>> equations.residuals == [E("f - 2*du")]
    True
    """

    def __init__(
        self,
        /,
        mass: _Scalar,
        inertia: Sequence[Sequence[_Scalar]],
        com_velocity: Sequence[_Scalar],
        angular_velocity: Sequence[_Scalar],
        moment: Sequence[_Scalar],
        force: Sequence[_Scalar],
    ) -> None:
        """Create a body with center-of-mass kinematics, inertia, and applied wrench."""

class SerialLink:
    """Describe a serial-chain joint and its child link inertia.

    Parameters
    ----------
    screw : ScrewAxis
        Joint screw in the parent link frame.
    home : RigidTransform
        Transform from the child link frame to the parent at zero displacement.
    mass : Expr, str, int, or Fraction
        Child link mass.
    center : sequence of scalar expressions
        Center-of-mass position in the child link frame.
    inertia : sequence of sequences of scalar expressions
        Symmetric 3-by-3 inertia tensor about the center of mass,
        expressed in the child link frame.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import RigidTransform, ScrewAxis, SerialLink
    >>> from symrs.mechanics import newton_euler_inverse_dynamics
    >>> axis = ScrewAxis.prismatic((1, 0, 0))
    >>> inertia = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    >>> link = SerialLink(axis, RigidTransform.identity(), 2, (0, 0, 0), inertia)
    >>> newton_euler_inverse_dynamics([link], [0], [0], ["a"], (0, 0, 0)) == [E("2*a")]
    True
    """

    def __init__(
        self,
        /,
        screw: ScrewAxis,
        home: RigidTransform,
        mass: _Scalar,
        center: Sequence[_Scalar],
        inertia: Sequence[Sequence[_Scalar]],
    ) -> None:
        """Create a link with parent-frame joint geometry and child-frame inertia."""

class Rotation:
    """Represent an active three-dimensional rotation in SO(3).

    Construct a rotation about a coordinate axis, from a unit axis
    and angle, or from a matrix certified to be orthogonal with
    determinant +1. Composition applies the right operand first.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import Rotation
    >>> rotation = Rotation.from_matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    >>> rotation.apply((1, 0, 0)) == [E(0), E(1), E(0)]
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> Rotation:
        """Disallow direct construction; use a rotation factory."""

    @staticmethod
    def identity() -> Rotation:
        """Return the rotation that leaves every vector unchanged."""

    @staticmethod
    def rx(angle: _Scalar) -> Rotation:
        """Construct a rotation about the x-axis.

        Parameters
        ----------
        angle : Expr, str, int, or Fraction
            Right-handed rotation angle in radians.

        Returns
        -------
        Rotation
            Active rotation about the positive x-axis.
        """

    @staticmethod
    def ry(angle: _Scalar) -> Rotation:
        """Construct a rotation about the y-axis.

        Parameters
        ----------
        angle : Expr, str, int, or Fraction
            Right-handed rotation angle in radians.

        Returns
        -------
        Rotation
            Active rotation about the positive y-axis.
        """

    @staticmethod
    def rz(angle: _Scalar) -> Rotation:
        """Construct a rotation about the z-axis.

        Parameters
        ----------
        angle : Expr, str, int, or Fraction
            Right-handed rotation angle in radians.

        Returns
        -------
        Rotation
            Active rotation about the positive z-axis.
        """

    @staticmethod
    def from_axis_angle(axis: Sequence[_Scalar], angle: _Scalar) -> Rotation:
        """Construct a rotation about a certified unit axis.

        Uses Rodrigues' formula and does not normalize the input axis.

        Parameters
        ----------
        axis : sequence of scalar expressions
            Three Cartesian components of an axis whose unit length can be verified.
        angle : Expr, str, int, or Fraction
            Right-handed rotation angle in radians.

        Returns
        -------
        Rotation
            Active rotation about the given axis.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.mechanics import Rotation
        >>> rotation = Rotation.from_axis_angle((0, 0, 1), "theta")
        >>> rotation.apply((1, 0, 0)) == [E("cos(theta)"), E("sin(theta)"), E(0)]
        True
        """

    @staticmethod
    def from_matrix(rows: Sequence[Sequence[_Scalar]]) -> Rotation:
        """Construct a rotation from a certified 3-by-3 matrix.

        Parameters
        ----------
        rows : sequence of sequences of scalar expressions
            Matrix rows. Orthogonality and determinant +1 must be provable.

        Returns
        -------
        Rotation
            Active rotation represented by the input matrix.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.mechanics import Rotation
        >>> rotation = Rotation.from_matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        >>> rotation.apply((1, 0, 0)) == [E(0), E(1), E(0)]
        True
        """

    def matrix(self, /) -> list[list[Expr]]:
        """Return the 3-by-3 rotation matrix as a list of rows."""

    def inverse(self, /) -> Rotation:
        """Return the inverse rotation, represented by the matrix transpose."""

    def compose(self, /, other: Rotation) -> Rotation:
        """Compose two rotations, applying the other rotation first.

        Parameters
        ----------
        other : Rotation
            Rotation to apply before this one.

        Returns
        -------
        Rotation
            Product of the two rotation matrices in operand order.
        """

    def apply(self, /, vector: Sequence[_Scalar]) -> list[Expr]:
        """Rotate a vector without translating it.

        Parameters
        ----------
        vector : sequence of scalar expressions
            Three Cartesian components.

        Returns
        -------
        list of Expr
            Three components of the rotated vector.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.mechanics import Rotation
        >>> rotation = Rotation.from_matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        >>> rotation.apply((1, 0, 0)) == [E(0), E(1), E(0)]
        True
        """

class RigidTransform:
    """Represent a three-dimensional rotation followed by a translation.

    The transform acts on a point x as R x + t and can be represented
    by a homogeneous matrix in SE(3).

    Parameters
    ----------
    rotation : Rotation
        Rotation applied before translation.
    translation : sequence of scalar expressions
        Three components of the displacement, in the output frame.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import RigidTransform, Rotation
    >>> transform = RigidTransform(Rotation.identity(), (1, 2, 0))
    >>> transform.apply_point((2, 0, 0)) == [E(3), E(2), E(0)]
    True
    """

    def __init__(self, /, rotation: Rotation, translation: Sequence[_Scalar]) -> None:
        """Create a rigid transform from a rotation and translation."""

    @staticmethod
    def identity() -> RigidTransform:
        """Return the rigid transform that leaves every point unchanged."""

    def matrix(self, /) -> list[list[Expr]]:
        """Return the 4-by-4 homogeneous transform matrix as a list of rows."""

    def inverse(self, /) -> RigidTransform:
        """Return the rigid transform that undoes this one."""

    def compose(self, /, other: RigidTransform) -> RigidTransform:
        """Compose rigid transforms, applying the other transform first.

        Parameters
        ----------
        other : RigidTransform
            Transform to apply before this one.

        Returns
        -------
        RigidTransform
            Product of the two homogeneous matrices in operand order.
        """

    def apply_point(self, /, point: Sequence[_Scalar]) -> list[Expr]:
        """Apply the rotation and translation to a point.

        Parameters
        ----------
        point : sequence of scalar expressions
            Three Cartesian coordinates of the input point.

        Returns
        -------
        list of Expr
            Three Cartesian coordinates of the transformed point.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.mechanics import RigidTransform, Rotation
        >>> transform = RigidTransform(Rotation.identity(), (1, 2, 0))
        >>> transform.apply_point((2, 0, 0)) == [E(3), E(2), E(0)]
        True
        """
    def _repr_latex_(self, /) -> str: ...

class UnitQuaternion:
    """Represent an active rotation by a unit Hamilton quaternion.

    The constructor checks the norm rather than normalizing the input.
    Opposite quaternions represent the same rotation.

    Parameters
    ----------
    scalar : Expr, str, int, or Fraction
        Scalar component w.
    vector : sequence of scalar expressions
        Three imaginary components (x, y, z).

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import UnitQuaternion
    >>> half_turn = UnitQuaternion(0, (0, 0, 1))
    >>> half_turn.rotation().apply((1, 0, 0)) == [E(-1), E(0), E(0)]
    True
    """

    def __init__(self, /, scalar: _Scalar, vector: Sequence[_Scalar]) -> None:
        """Create a quaternion whose supplied components must have unit norm."""

    @staticmethod
    def from_axis_angle(axis: Sequence[_Scalar], angle: _Scalar) -> UnitQuaternion:
        """Construct a unit quaternion from a certified unit axis and an angle.

        Parameters
        ----------
        axis : sequence of scalar expressions
            Three Cartesian components of an axis whose unit length can be verified.
        angle : Expr, str, int, or Fraction
            Right-handed rotation angle in radians.

        Returns
        -------
        UnitQuaternion
            Quaternion with scalar part cos(angle/2) and vector part
            axis times sin(angle/2).

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.mechanics import UnitQuaternion
        >>> quaternion = UnitQuaternion.from_axis_angle((0, 0, 1), "theta")
        >>> quaternion.components == [E("cos(theta/2)"), E(0), E(0), E("sin(theta/2)")]
        True
        """

    @property
    def components(self) -> list[Expr]:
        """Return the components in scalar-first (w, x, y, z) order."""

    def rotation(self, /) -> Rotation:
        """Return the active rotation represented by the quaternion."""

    def inverse(self, /) -> UnitQuaternion:
        """Return the inverse unit quaternion, equal to its conjugate."""

    def compose(self, /, other: UnitQuaternion) -> UnitQuaternion:
        """Compose rotations by taking the Hamilton product.

        Parameters
        ----------
        other : UnitQuaternion
            Quaternion for the rotation applied first.

        Returns
        -------
        UnitQuaternion
            Hamilton product of this quaternion and `other`, in that order.
        """

class ScrewAxis:
    """Represent a revolute, prismatic, or helical joint axis.

    A screw specifies the angular and linear parts of a joint twist.
    The factories require unit direction vectors; they do not normalize
    the input.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import KinematicChain, RigidTransform, ScrewAxis
    >>> joint = ScrewAxis.prismatic((1, 0, 0))
    >>> chain = KinematicChain([joint], RigidTransform.identity())
    >>> chain.forward([3]).apply_point((0, 0, 0)) == [E(3), E(0), E(0)]
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> ScrewAxis:
        """Disallow direct construction; use a screw-axis factory."""

    @staticmethod
    def revolute(axis: Sequence[_Scalar], point: Sequence[_Scalar]) -> ScrewAxis:
        """Construct a joint screw for pure rotation.

        Parameters
        ----------
        axis : sequence of scalar expressions
            Three Cartesian components of an axis whose unit length can be verified.
        point : sequence of scalar expressions
            Coordinates of any point on the axis, in the same frame as the direction.

        Returns
        -------
        ScrewAxis
            Zero-pitch screw for rotation about the specified line.
        """

    @staticmethod
    def prismatic(axis: Sequence[_Scalar]) -> ScrewAxis:
        """Construct a joint screw for pure translation.

        Parameters
        ----------
        axis : sequence of scalar expressions
            Three Cartesian components of an axis whose unit length can be verified.

        Returns
        -------
        ScrewAxis
            Screw for translation along the specified direction.
        """

    @staticmethod
    def helical(axis: Sequence[_Scalar], point: Sequence[_Scalar], pitch: _Scalar) -> ScrewAxis:
        """Construct a screw that couples rotation and translation.

        Parameters
        ----------
        axis : sequence of scalar expressions
            Three Cartesian components of an axis whose unit length can be verified.
        point : sequence of scalar expressions
            Coordinates of any point on the axis, in the same frame as the direction.
        pitch : Expr, str, int, or Fraction
            Signed translation along the axis per radian of rotation.

        Returns
        -------
        ScrewAxis
            Helical joint screw with the requested pitch.
        """

class KinematicChain:
    """Represent serial-chain kinematics by the product of exponentials.

    Multiply the joint screw exponentials in order and then the home
    transform to obtain the tip pose. This base-frame convention differs
    from the parent-frame screws used by `SerialLink`.

    Parameters
    ----------
    joints : sequence of ScrewAxis
        Joint screws in base-to-tip order, expressed in the fixed
        base frame at the home configuration.
    home : RigidTransform
        Tip pose relative to the base when all joint coordinates are zero.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import KinematicChain, RigidTransform, ScrewAxis
    >>> joint = ScrewAxis.prismatic((1, 0, 0))
    >>> chain = KinematicChain([joint], RigidTransform.identity())
    >>> chain.forward([3]).apply_point((0, 0, 0)) == [E(3), E(0), E(0)]
    True
    """

    def __init__(self, /, joints: Sequence[ScrewAxis], home: RigidTransform) -> None:
        """Create a kinematic chain from base-frame joint screws and a home pose."""

    @staticmethod
    def from_joints(joints: Sequence[ScrewAxis], home: RigidTransform) -> KinematicChain:
        """Construct a kinematic chain from joint screws and a home pose.

        Parameters
        ----------
        joints : sequence of ScrewAxis
            Joint screws in base-to-tip order, expressed in the fixed
            base frame at the home configuration.
        home : RigidTransform
            Tip pose relative to the base when all joint coordinates are zero.

        Returns
        -------
        KinematicChain
            Product-of-exponentials model of the chain.
        """

    def forward(self, /, coordinates: Sequence[_Scalar]) -> RigidTransform:
        """Evaluate the tip pose at a joint configuration.

        Parameters
        ----------
        coordinates : sequence of scalar expressions
            One displacement per joint, in chain order: radians for rotary
            or helical joints, and distance for prismatic joints.

        Returns
        -------
        RigidTransform
            Transform from the tip frame to the base frame.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.mechanics import KinematicChain, RigidTransform, ScrewAxis
        >>> joint = ScrewAxis.prismatic((1, 0, 0))
        >>> chain = KinematicChain([joint], RigidTransform.identity())
        >>> chain.forward([3]).apply_point((0, 0, 0)) == [E(3), E(0), E(0)]
        True
        """

    def spatial_jacobian(self, /, coordinates: Sequence[_Scalar]) -> list[list[Expr]]:
        """Map joint rates to a twist in the fixed base frame.

        The linear part of this spatial twist is not, in general, the
        Cartesian velocity of the tip origin.

        Parameters
        ----------
        coordinates : sequence of scalar expressions
            One displacement per joint, in chain order: radians for rotary
            or helical joints, and distance for prismatic joints.

        Returns
        -------
        list of lists of Expr
            A 6-by-n Jacobian with one column per joint and three angular
            rows followed by three linear rows.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.mechanics import KinematicChain, RigidTransform, ScrewAxis
        >>> joint = ScrewAxis.prismatic((1, 0, 0))
        >>> chain = KinematicChain([joint], RigidTransform.identity())
        >>> expected = [[E(i)] for i in (0, 0, 0, 1, 0, 0)]
        >>> chain.spatial_jacobian([3]) == expected
        True
        """

    def geometric_jacobian(self, /, coordinates: Sequence[_Scalar]) -> list[list[Expr]]:
        """Map joint rates to spatial angular velocity and tip-origin linear velocity."""

    def body_jacobian(self, /, coordinates: Sequence[_Scalar]) -> list[list[Expr]]:
        """Map joint rates to a twist in the moving tip frame.

        Parameters
        ----------
        coordinates : sequence of scalar expressions
            One displacement per joint, in chain order: radians for rotary
            or helical joints, and distance for prismatic joints.

        Returns
        -------
        list of lists of Expr
            A 6-by-n Jacobian with one column per joint and three angular
            rows followed by three linear rows.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.mechanics import KinematicChain, RigidTransform, ScrewAxis
        >>> joint = ScrewAxis.prismatic((1, 0, 0))
        >>> chain = KinematicChain([joint], RigidTransform.identity())
        >>> expected = [[E(i)] for i in (0, 0, 0, 1, 0, 0)]
        >>> chain.body_jacobian([3]) == expected
        True
        """
    def _repr_html_(self, /) -> str: ...

class StageProgram:
    """Compile an affine stage loop to a flat binary64 evaluator or standalone source."""

    def __init__(self, _unconstructible: NoReturn, /) -> None: ...
    @staticmethod
    def compile(
        variables: Sequence[_SymbolLike],
        outputs: Sequence[_Scalar],
        inputs: Sequence[tuple[int, int]],
        stages: int,
    ) -> StageProgram:
        """Read variable i from offset + k * stride in stage k; zero stride broadcasts."""
    @property
    def input_len(self, /) -> int: ...
    @property
    def output_len(self, /) -> int: ...
    @property
    def instruction_count(self, /) -> int: ...
    @property
    def scratch_len(self, /) -> int: ...
    def evaluate(self, /, input: Sequence[float]) -> list[float]:
        """Evaluate all stages, returning flat stage-major output."""
    def emit_c(self, /, name: str) -> str: ...
    def emit_rust(self, /, name: str) -> str: ...
    def _repr_html_(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...

class StageArray:
    """Shared, fixed-shape symbolic array; stage outputs are flattened row-major."""

    def __init__(self, /, rows: Sequence[Sequence[_Scalar]]) -> None: ...
    @property
    def shape(self, /) -> tuple[int, int]: ...
    def __add__(self, other: StageArray, /) -> StageArray: ...
    def __matmul__(self, other: StageArray, /) -> StageArray: ...
    def apply(self, /, name: str) -> StageArray: ...
    def sum(self, /) -> StageArray: ...
    def expressions(self, /) -> list[Expr]: ...
    def _repr_latex_(self, /) -> str: ...

class StageMap:
    """Bind one local symbolic array to affine windows; differentiate the decision prefix."""

    def __init__(
        self,
        /,
        variables: Sequence[_SymbolLike],
        outputs: StageArray | Sequence[_Scalar],
        inputs: Sequence[tuple[int, int]],
        stages: int,
        decisions: int,
    ) -> None: ...
    @property
    def local_outputs(self, /) -> list[Expr]: ...
    def compile(self, /) -> StageProgram: ...
    def jacobian(self, /) -> MappedDerivative:
        """Differentiate the stacked vector of stage outputs."""
    def hessian(self, /) -> MappedDerivative:
        """Differentiate the sum of scalar stage costs twice."""
    def _repr_html_(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...

class MappedDerivative:
    """Local sparse derivative with a separately materialized global layout."""

    def __init__(self, _unconstructible: NoReturn, /) -> None: ...
    @property
    def local(self, /) -> SparseMatrix: ...
    def compile(self, /) -> StageProgram: ...
    def scatter_plan(self, /) -> ScatterPlan: ...
    def _repr_html_(self, /) -> str: ...

class ScatterPlan:
    """Accumulate stage contributions in global CSR order."""

    def __init__(self, _unconstructible: NoReturn, /) -> None: ...
    @property
    def pattern(self, /) -> SparsityPattern: ...
    def scatter(self, /, local: Sequence[float]) -> list[float]: ...
    def _repr_html_(self, /) -> str: ...
    def _repr_svg_(self, /) -> str: ...

class SimplexMesh:
    """Affine segments, triangles or tetrahedra with generated shared edge nodes for P2."""

    def __init__(
        self,
        /,
        vertices: Sequence[Sequence[float]],
        cells: Sequence[Sequence[int]],
        *,
        order: Literal[1, 2] = 1,
    ) -> None: ...
    @property
    def nodes(self, /) -> list[list[float]]: ...
    @property
    def cells(self, /) -> list[list[int]]: ...
    def _repr_html_(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...

_WeakField = int | tuple[int, int]

class WeakForm:
    """Use a component index for its value, (component, axis) for its partial derivative.

    Bilinear terms are (test, trial, coefficient); linear terms are (test, source).
    Indices are zero-based. Coefficient symbols except coordinates become parameters.
    """

    def __init__(
        self,
        /,
        components: int,
        bilinear: Sequence[tuple[_WeakField, _WeakField, _Scalar]],
        linear: Sequence[tuple[_WeakField, _Scalar]] = ...,
    ) -> None: ...
    def _repr_html_(self, /) -> str: ...

class FemAssembly:
    """Reuse a compiled Galerkin element tensor, geometry and global scatter slots."""

    def __init__(self, _unconstructible: NoReturn, /) -> None: ...
    @staticmethod
    def compile(
        mesh: SimplexMesh, coordinates: Sequence[_SymbolLike], form: WeakForm
    ) -> FemAssembly: ...
    @property
    def parameters(self, /) -> list[str]: ...
    @property
    def kernel(self, /) -> StageProgram: ...
    def assemble(
        self,
        /,
        parameters: Sequence[float] = ...,
        dirichlet: Sequence[tuple[int, float]] = ...,
        neumann: Sequence[tuple[Sequence[int], int, float]] = ...,
    ) -> LinearSystem:
        """Apply prescribed (DOF, value) pairs and (facet vertices, component, flux) triples."""
    def _repr_html_(self, /) -> str: ...
    def _repr_latex_(self, /) -> str: ...

class LinearSystem:
    """A sparse CSR Jacobian and its load vector after boundary elimination."""

    def __init__(self, _unconstructible: NoReturn, /) -> None: ...
    @property
    def pattern(self, /) -> SparsityPattern: ...
    @property
    def values(self, /) -> list[float]: ...
    @property
    def rhs(self, /) -> list[float]: ...
    def residual(self, /, state: Sequence[float]) -> list[float]: ...
    def _repr_html_(self, /) -> str: ...
    def _repr_svg_(self, /) -> str: ...

class SparsityPattern:
    """Represent sparse matrix coordinates in compressed sparse row (CSR) format.

    The pattern stores positions, not values. A column coloring can
    group differentiation directions without losing their individual entries.

    Parameters
    ----------
    rows : int
        Number of rows.
    columns : int
        Number of columns.
    row_offsets : sequence of int
        Nondecreasing offsets with length `rows + 1`, starting at zero
        and ending at the length of `column_indices`.
    column_indices : sequence of int
        Zero-based column indices, strictly increasing within each row.

    Examples
    --------
    >>> from symrs.sparse_ad import SparsityPattern
    >>> pattern = SparsityPattern(2, 3, [0, 2, 4], [0, 1, 1, 2])
    >>> colors = pattern.color_columns()
    >>> colors[0] == colors[2] != colors[1]
    True
    """

    def _repr_svg_(self, /) -> str:
        """Return SVG for notebook display."""

    def _repr_html_(self, /) -> str:
        """Return HTML for notebook display."""

    def __init__(
        self, /, rows: int, columns: int, row_offsets: Sequence[int], column_indices: Sequence[int]
    ) -> None:
        """Create a pattern from a matrix shape and validated CSR indices."""

    @property
    def shape(self) -> tuple[int, int]:
        """Return the (row count, column count)."""

    @property
    def row_offsets(self) -> list[int]:
        """Return the CSR offsets delimiting the entries for each row."""

    @property
    def column_indices(self) -> list[int]:
        """Return the zero-based column indices in CSR order."""

    def color_columns(self, /) -> list[int]:
        """Color columns so that columns sharing a row receive different colors.

        Returns
        -------
        list of int
            One zero-based color label per column.

        Examples
        --------
        >>> from symrs.sparse_ad import SparsityPattern
        >>> pattern = SparsityPattern(2, 3, [0, 2, 4], [0, 1, 1, 2])
        >>> colors = pattern.color_columns()
        >>> colors[0] == colors[2] != colors[1]
        True
        """

    def star_color(self, /) -> list[int]:
        """Star-color the graph of a square symmetric sparsity pattern.

        The diagonal does not create graph edges. The coloring is proper,
        and no path on four distinct vertices uses only two colors.

        Returns
        -------
        list of int
            One zero-based color label per column.
        """

class SparseMatrix:
    """Store exact symbolic matrix entries with their CSR pattern.

    Obtain a matrix from `sparse_jacobian`, `sparse_hessian`, or a KKT
    derivative method. Stored expressions follow the pattern
    row by row and can be emitted as numerical evaluation code.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.sparse_ad import sparse_jacobian
    >>> jacobian = sparse_jacobian(["x*y"], ["x", "y"])
    >>> jacobian.pattern.shape
    (1, 2)
    >>> jacobian.values == [E("y"), E("x")]
    True
    """

    def _repr_svg_(self, /) -> str:
        """Return SVG for notebook display."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SparseMatrix:
        """Disallow direct construction; use a sparse differentiation routine."""

    @property
    def pattern(self) -> SparsityPattern:
        """Return the CSR sparsity pattern for the stored values."""

    @property
    def values(self) -> list[Expr]:
        """Return the exact stored expressions in CSR order."""

    def emit_kernel(
        self, /, variables: Sequence[_SymbolLike], name: str, *, language: Literal["c99", "rust"] = "c99"
    ) -> str:
        """Emit standalone binary64 evaluators with CSR metadata.

        Parameters
        ----------
        variables : sequence of Expr or str
            Symbols in positional input order, including parameters used by
            the stored expressions.
        name : str
            Identifier suffix for `symrs_sparse_<name>`; start with a
            lowercase ASCII letter and use only lowercase letters, digits,
            and underscores (at most 48 characters).
        language : {'c99', 'rust'}, optional
            Target language. The default is `"c99"`.

        Returns
        -------
        str
            C99 or Rust source containing single-point and batch evaluators
            and the CSR coordinates.

        Examples
        --------
        >>> from symrs.sparse_ad import sparse_jacobian
        >>> jacobian = sparse_jacobian(["x*y"], ["x", "y"])
        >>> "symrs_sparse_jac_row_offsets" in jacobian.emit_kernel(["x", "y"], "jac")
        True
        """

    def compile_numeric(
        self,
        /,
        variables: Sequence[_SymbolLike],
        *,
        parameters: dict[_SymbolKey, _NlpParameterValue] | None = None,
    ) -> SparseMatrixEvaluator:
        """Compile the structurally nonzero entries for repeated numeric evaluation.

        Parameters
        ----------
        variables : sequence
            Decision symbols in the order expected by evaluator inputs.
        parameters : dict or None, optional
            Fixed numeric values keyed by symbol or name.
        """
    def _repr_html_(self, /) -> str: ...

class NlpProblem:
    """Represent a constrained symbolic minimization problem.

    Equalities have the form h(x) = 0 and inequalities g(x) <= 0.
    Symbols outside the declared decision coordinates are fixed parameters.

    Parameters
    ----------
    coordinates : sequence of Expr or str
        Distinct decision-variable symbols, in the chosen order.
    objective : Expr, str, int, or Fraction
        Scalar expression to minimize.
    equalities : sequence of scalar expressions, optional
        Expressions constrained to zero. Defaults to no equalities.
    inequalities : sequence of scalar expressions, optional
        Expressions constrained to be nonpositive. Defaults to no inequalities.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.sparse_ad import NlpProblem
    >>> problem = NlpProblem(["x"], "x**2", inequalities=["1 - x"])
    >>> kkt = problem.kkt_system(inequality_multipliers=["mu"])
    >>> kkt.residuals == [E("2*x - mu"), E("mu*(1 - x)")]
    True
    """

    def __init__(
        self,
        /,
        coordinates: Sequence[_SymbolLike],
        objective: _Scalar,
        equalities: Sequence[_Scalar] = ...,
        inequalities: Sequence[_Scalar] = ...,
    ) -> None:
        """Create a minimization problem with ordered constraints."""

    def kkt_system(
        self,
        /,
        equality_multipliers: Sequence[_SymbolLike] = ...,
        inequality_multipliers: Sequence[_SymbolLike] = ...,
    ) -> KktSystem:
        """Form the Karush-Kuhn-Tucker conditions.

        Parameters
        ----------
        equality_multipliers : sequence of Expr or str, optional
            One fresh multiplier per equality, in input order. Omit only
            when there are no equalities.
        inequality_multipliers : sequence of Expr or str, optional
            One fresh multiplier per inequality, in input order. Omit only
            when there are no inequalities.

        Returns
        -------
        KktSystem
            Symbolic residuals and separate primal and dual feasibility data.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.sparse_ad import NlpProblem
        >>> problem = NlpProblem(["x"], "x**2", inequalities=["1 - x"])
        >>> kkt = problem.kkt_system(inequality_multipliers=["mu"])
        >>> kkt.residuals == [E("2*x - mu"), E("mu*(1 - x)")]
        True
        """

    def compile_numeric(
        self, /, *, parameters: dict[_SymbolKey, _NlpParameterValue] | None = None
    ) -> NlpEvaluator:
        """Compile reusable objective, constraint, and sparse derivative callbacks.

        Parameters
        ----------
        parameters : dict or None, optional
            Fixed numeric values keyed by symbol or name.
        """

_SparseData = tuple[list[float], list[int], list[int], tuple[int, int]]

class SparseMatrixEvaluator:
    """Evaluate a compiled sparse matrix with a fixed structural nonzero pattern."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SparseMatrixEvaluator: ...

    def values(self, /, x: _FloatVector) -> list[float]:
        """Evaluate entries in structural row-major order."""

    def evaluate_coo(self, /, x: _FloatVector) -> _SparseData:
        """Return ``(data, rows, columns, shape)``."""

    def evaluate_csr(self, /, x: _FloatVector) -> _SparseData:
        """Return ``(data, indices, indptr, shape)``."""

class NlpEvaluator:
    """Evaluate compiled NLP callbacks in the declared variable order.

    Notes
    -----
    Equality residuals precede inequalities. The Jacobian uses structural
    row-major order; the weighted Lagrangian Hessian uses its lower triangle.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> NlpEvaluator: ...

    @property
    def shape(self) -> tuple[int, int]:
        """Constraint count and variable count, in that order."""

    def objective(self, /, x: _FloatVector) -> float:
        """Evaluate the scalar objective."""

    def gradient(self, /, x: _FloatVector) -> list[float]:
        """Evaluate the objective gradient."""

    def constraints(self, /, x: _FloatVector) -> list[float]:
        """Evaluate constraint residuals with their original signs."""

    def jacobian_values(self, /, x: _FloatVector) -> list[float]:
        """Evaluate entries in the order given by ``jacobian_structure``."""

    def jacobian_structure(self, /) -> tuple[list[int], list[int]]:
        """Return row and column indices for the constraint Jacobian."""

    def jacobian_coo(self, /, x: _FloatVector) -> _SparseData:
        """Return ``(data, rows, columns, shape)`` for the constraint Jacobian."""

    def jacobian_csr(self, /, x: _FloatVector) -> _SparseData:
        """Return ``(data, indices, indptr, shape)`` for the constraint Jacobian."""

    def hessian_values(
        self, /, x: _FloatVector, lagrange: _FloatVector, obj_factor: float
    ) -> list[float]:
        """Evaluate the lower-triangular Hessian of the weighted Lagrangian."""

    def hessian_structure(self, /) -> tuple[list[int], list[int]]:
        """Return row and column indices for the lower-triangular Hessian."""

    def hessian_coo(
        self, /, x: _FloatVector, lagrange: _FloatVector, obj_factor: float
    ) -> _SparseData:
        """Return ``(data, rows, columns, shape)`` for the weighted Hessian."""

_MpsVariable = tuple[str, float, float | None, float | None]
_MpsSense = Literal["L", "E", "G"]
_MpsConstraintInput = tuple[str, _MpsSense, float, Sequence[tuple[int, float]]]
_MpsConstraint = tuple[str, _MpsSense, float, list[tuple[int, float]]]

class MpsLinearProgram:
    """Continuous linear minimization problem in MPS column and row order.

    Parameters
    ----------
    name : str
        Problem name.
    variables : sequence of tuple
        ``(name, objective coefficient, lower bound, upper bound)`` per
        variable; None denotes an unbounded side.
    constraints : sequence of tuple
        ``(name, sense, rhs, entries)`` per row, with zero-based column
        indices and coefficients in ``entries``.
    objective_name : str, optional
        Name of the objective row.
    objective_offset : float, optional
        Constant added to the objective.
    """

    def __init__(
        self,
        /,
        name: str,
        variables: Sequence[_MpsVariable],
        constraints: Sequence[_MpsConstraintInput],
        objective_name: str = "OBJ",
        objective_offset: float = 0.0,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def objective_name(self) -> str: ...
    @property
    def objective_offset(self) -> float: ...
    @property
    def variables(self) -> list[_MpsVariable]: ...
    @property
    def constraints(self) -> list[_MpsConstraint]: ...

class KktSystem:
    """Hold symbolic first-order conditions for a constrained minimum.

    Obtain this result from `NlpProblem.kkt_system`. Residuals encode
    stationarity, equality feasibility, and complementarity. A candidate
    must also have nonpositive inequality values and nonnegative
    inequality multipliers. These conditions alone do not prove a minimum.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.sparse_ad import NlpProblem
    >>> problem = NlpProblem(["x"], "x**2", inequalities=["1 - x"])
    >>> kkt = problem.kkt_system(inequality_multipliers=["mu"])
    >>> kkt.residuals == [E("2*x - mu"), E("mu*(1 - x)")]
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> KktSystem:
        """Disallow direct construction; use `NlpProblem.kkt_system`."""

    @property
    def variables(self) -> list[str]:
        """Return symbol names in decision, equality-multiplier, then inequality-multiplier order."""

    @property
    def lagrangian(self) -> Expr:
        """Return the objective plus the sum of multiplier-weighted constraints."""

    @property
    def residuals(self) -> list[Expr]:
        """Return stationarity, equality, then complementarity residuals in order."""

    @property
    def inequalities(self) -> list[Expr]:
        """Return the expressions that must be nonpositive for primal feasibility."""

    @property
    def inequality_multipliers(self) -> list[str]:
        """Return the names of the multipliers that must be nonnegative."""

    def jacobian(self, /) -> SparseMatrix:
        """Differentiate the ordered KKT residual vector.

        Returns
        -------
        SparseMatrix
            Jacobian with residuals as rows and `variables` as columns.
        """

    def constraint_jacobian(self, /) -> SparseMatrix:
        """Differentiate the equality and inequality constraints.

        Returns
        -------
        SparseMatrix
            Equality rows followed by inequality rows, with columns in
            decision-variable order and no multiplier columns.
        """

    def lagrangian_hessian(self, /) -> SparseMatrix:
        """Differentiate the Lagrangian twice in the decision variables.

        Returns
        -------
        SparseMatrix
            Full symmetric Hessian, excluding multiplier coordinates.
        """

class NlpOptions:
    """Control termination of the local nonlinear solver.

    Parameters
    ----------
    tolerance : float, optional
        Positive tolerance on the maximum KKT residual norm.
    max_iterations : int, optional
        Iteration limit; zero only checks the initial iterate.
    """

    def __init__(self, /, *, tolerance: float = 1e-8, max_iterations: int = 200) -> None:
        """Set the residual tolerance and iteration limit."""

    @property
    def tolerance(self) -> float:
        """Return the KKT residual tolerance."""

    @property
    def max_iterations(self) -> int:
        """Return the iteration limit."""

class NlpSolution:
    """Hold the final primal and dual iterate from `solve_nlp`.

    Inspect `status` and `residuals` for convergence to a first-order
    point. Convergence does not certify a minimum.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> NlpSolution:
        """Disallow direct construction; use `solve_nlp`."""

    @property
    def primal(self) -> list[float]:
        """Return the final point in decision-variable order."""

    @property
    def equality_multipliers(self) -> list[float]:
        """Return the dual values in equality-constraint order."""

    @property
    def inequality_multipliers(self) -> list[float]:
        """Return the dual values in inequality-constraint order."""

    @property
    def slacks(self) -> list[float]:
        """Return the slack values in inequality-constraint order."""

    @property
    def objective(self) -> float:
        """Return the objective evaluated at the final point."""

    @property
    def status(
        self,
    ) -> Literal["converged", "iteration_limit", "linear_solve_failed", "line_search_failed"]:
        """Return the reason the solver stopped."""

    @property
    def iterations(self) -> int:
        """Return the number of completed solver iterations."""

    @property
    def residuals(self) -> KktResiduals:
        """Return the residual norms at the final iterate."""
    def _repr_html_(self, /) -> str: ...

class KktResiduals:
    """Hold infinity norms of the unperturbed KKT residuals."""

    def __new__(cls, _unconstructible: NoReturn, /) -> KktResiduals:
        """Disallow direct construction; use `NlpSolution.residuals`."""

    @property
    def stationarity(self) -> float:
        """Return the infinity norm of the Lagrangian gradient."""

    @property
    def equality(self) -> float:
        """Return the infinity norm of the equality residuals."""

    @property
    def inequality(self) -> float:
        """Return the infinity norm of the inequality values plus slacks."""

    @property
    def complementarity(self) -> float:
        """Return the infinity norm of the slack-multiplier products."""

class SeparableHamiltonian:
    """Integrate H(q, p) = T(p) + V(q) with fixed symplectic steps."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SeparableHamiltonian:
        """Disallow direct construction; use `compile`."""

    @staticmethod
    def compile(
        positions: Sequence[_SymbolLike],
        momenta: Sequence[_SymbolLike],
        kinetic: _Scalar,
        potential: _Scalar,
    ) -> SeparableHamiltonian:
        """Compile the two Hamiltonian terms and their gradients.

        Parameters
        ----------
        positions, momenta : sequence of Expr or str
            Distinct position and momentum symbols in canonical pair order.
        kinetic, potential : scalar expression
            T(p) and V(q), depending only on momenta and positions, respectively.
        """

    @property
    def dimension(self) -> int:
        """Return the number of canonical pairs."""

    def energy(self, /, q: Sequence[float], p: Sequence[float]) -> float:
        """Evaluate T(p) + V(q) at the supplied position and momentum."""

    def step(
        self,
        /,
        q: Sequence[float],
        p: Sequence[float],
        step: float,
        *,
        method: Literal["stormer_verlet", "yoshida4"] = "stormer_verlet",
    ) -> tuple[list[float], list[float]]:
        """Advance one signed step from the supplied position and momentum.

        Parameters
        ----------
        q, p : sequence of float
            Initial positions and momenta in canonical pair order.
        step : float
            Nonzero time increment; negative values step backwards.
        method : {"stormer_verlet", "yoshida4"}, optional
            Second-order Störmer-Verlet or fourth-order Yoshida composition.

        Returns
        -------
        tuple of two lists of float
            Updated positions and momenta, respectively.
        """

    def integrate(
        self,
        /,
        q: Sequence[float],
        p: Sequence[float],
        step: float,
        steps: int,
        *,
        method: Literal["stormer_verlet", "yoshida4"] = "stormer_verlet",
    ) -> tuple[list[float], list[float]]:
        """Repeat `step` a positive number of times at fixed step size.

        Returns
        -------
        tuple of two lists of float
            Final positions and momenta, not the intermediate trajectory.
        """

class GaussLegendre4:
    """Integrate y' = f(t, y) with the implicit fourth-order Gauss-Legendre method."""

    def __new__(cls, _unconstructible: NoReturn, /) -> GaussLegendre4:
        """Disallow direct construction; use `compile`."""

    @staticmethod
    def compile(
        state_variables: Sequence[_SymbolLike],
        rhs: Sequence[_Scalar],
        *,
        time_variable: _SymbolLike | None = None,
    ) -> GaussLegendre4:
        """Compile the right-hand side and its state Jacobian.

        Parameters
        ----------
        state_variables : sequence of Expr or str
            State symbols in component order.
        rhs : sequence of scalar expressions
            One time derivative per state component.
        time_variable : Expr or str, optional
            Time symbol; omit for an autonomous system.
        """

    @property
    def dimension(self) -> int:
        """Return the number of state components."""

    def evaluate(self, /, time: float, state: Sequence[float]) -> list[float]:
        """Return the time derivatives in state-component order."""

    def step(
        self,
        /,
        time: float,
        state: Sequence[float],
        step: float,
        *,
        absolute_tolerance: float = 1e-12,
        relative_tolerance: float = 1e-12,
        max_iterations: int = 16,
    ) -> list[float]:
        """Advance the supplied state from `time` to `time + step`.

        Parameters
        ----------
        time : float
            Initial time.
        state : sequence of float
            Initial values in state-component order.
        step : float
            Nonzero time increment; negative values step backwards.
        absolute_tolerance, relative_tolerance : float, optional
            Tolerances for convergence of the implicit stage equations.
        max_iterations : int, optional
            Maximum number of Newton corrections for the stages.

        Returns
        -------
        list of float
            Updated values in state-component order.
        """

class StateSpace:
    """Represent a continuous-time linear time-invariant system.

    The realization is ẋ = A x + B u and y = C x + D u. It supports
    internal stability checks, input-output analysis, and feedback design.

    Parameters
    ----------
    a : sequence of sequences of scalar expressions
        State matrix A, of shape (n, n).
    b : sequence of sequences of scalar expressions
        Input matrix B, of shape (n, m).
    c : sequence of sequences of scalar expressions
        Output matrix C, of shape (p, n).
    d : sequence of sequences of scalar expressions
        Feedthrough matrix D, of shape (p, m).

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.control import StateSpace
    >>> system = StateSpace([[-2]], [[1]], [[1]], [[0]])
    >>> system.charpoly("s") == E("s + 2")
    True
    >>> system.routh().is_hurwitz()
    True
    """

    def __init__(
        self,
        /,
        a: Sequence[Sequence[_Scalar]],
        b: Sequence[Sequence[_Scalar]],
        c: Sequence[Sequence[_Scalar]],
        d: Sequence[Sequence[_Scalar]],
    ) -> None:
        """Create a continuous-time realization from four compatible matrices."""

    @property
    def dimensions(self) -> tuple[int, int, int]:
        """Return the number of states, inputs, and outputs, in that order."""

    def transfer_matrix(self, /, variable: _SymbolLike) -> list[list[Expr]]:
        """Return the input-output transfer matrix C(sI - A)⁻¹B + D.

        The formula is defined where sI - A is invertible, even if an
        entry simplifies by cancellation.

        Parameters
        ----------
        variable : Expr or str
            Laplace variable s, distinct from all realization parameters.

        Returns
        -------
        list of lists of Expr
            Transfer matrix with one row per output and one column per input.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.control import StateSpace
        >>> system = StateSpace([[-2]], [[1]], [[1]], [[0]])
        >>> system.transfer_matrix("s")[0][0].eval_f64({E("s"): 2})
        0.25
        """

    def charpoly(self, /, variable: _SymbolLike) -> Expr:
        """Return the monic state characteristic polynomial det(sI - A).

        The polynomial includes all internal modes, even those absent
        from the transfer matrix.

        Parameters
        ----------
        variable : Expr or str
            Polynomial variable s, distinct from parameters in A.

        Returns
        -------
        Expr
            Exact symbolic characteristic polynomial.
        """

    def routh(self, /) -> RouthTable:
        """Build a Routh table for the full internal characteristic polynomial."""

    def controllability_rank(self, /) -> int:
        """Return the generic rank of the controllability matrix."""

    def observability_rank(self, /) -> int:
        """Return the generic rank of the observability matrix."""

    def ackermann_gain(self, /, desired: Sequence[_Scalar]) -> list[list[Expr]]:
        """Place the poles of a controllable single-input realization.

        Parameters
        ----------
        desired : sequence of scalar expressions
            Coefficients of a monic polynomial of degree equal to the
            state count, in descending order including the leading one.

        Returns
        -------
        list of lists of Expr
            One-row feedback gain K such that A - B K has the desired
            characteristic polynomial.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.control import StateSpace
        >>> system = StateSpace([[-2]], [[1]], [[1]], [[0]])
        >>> system.ackermann_gain([1, 5]) == [[E(3)]]
        True
        """

    def magnitude_response(
        self, /, variable: _SymbolLike, omega: _Scalar
    ) -> list[list[Expr]]:
        """Return the exact real Bode magnitude ``|H(i * omega)|`` of each transfer entry."""

    def solve_lyapunov(self, /, q: Sequence[Sequence[_Scalar]]) -> list[list[Expr]]:
        """Solve the continuous-time Lyapunov equation AᵀP + PA + Q = 0.

        An exact solution requires an invertible Lyapunov operator.

        Parameters
        ----------
        q : sequence of sequences of scalar expressions
            Right-hand term Q, the same shape as the state matrix.

        Returns
        -------
        list of lists of Expr
            Exact solution matrix P, returned as a list of rows.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.control import StateSpace
        >>> system = StateSpace([[-2]], [[1]], [[1]], [[0]])
        >>> system.solve_lyapunov([[8]]) == [[E(2)]]
        True
        """

    def solve_lqr(
        self, /, q: Sequence[Sequence[_Scalar]], r: Sequence[Sequence[_Scalar]]
    ) -> tuple[list[list[Expr]], list[list[Expr]]]:
        """Compute the stabilizing continuous-time LQR solution.

        The exact solver is limited to one or two states and rational
        state, input, and cost matrices.

        Parameters
        ----------
        q : sequence of sequences of scalar expressions
            Symmetric positive-semidefinite state cost matrix Q.
        r : sequence of sequences of scalar expressions
            Symmetric positive-definite input cost matrix R.

        Returns
        -------
        tuple of two matrices
            Riccati matrix P and feedback gain K for u = -K x, each as
            a list of rows of `Expr`.

        Examples
        --------
        >>> from symrs import E
        >>> from symrs.control import StateSpace
        >>> system = StateSpace([[-2]], [[1]], [[1]], [[0]])
        >>> system.solve_lqr([[5]], [[1]]) == ([[E(1)]], [[E(1)]])
        True
        """
    def _repr_latex_(self, /) -> str: ...

class RouthTable:
    """Analyze a characteristic polynomial with the Routh-Hurwitz criterion.

    Strict Hurwitz stability means every root has negative real part.
    Counting right-half-plane roots alone does not detect roots on
    the imaginary axis.

    Parameters
    ----------
    coefficients : sequence of scalar expressions
        Polynomial coefficients in descending degree order, with a
        nonzero leading coefficient.

    Examples
    --------
    >>> from symrs.control import RouthTable
    >>> stable = RouthTable([1, 3, 2])
    >>> stable.is_hurwitz(), stable.rhp_root_count()
    (True, 0)
    """

    def _repr_html_(self, /) -> str:
        """Return HTML for notebook display."""

    def __init__(self, /, coefficients: Sequence[_Scalar]) -> None:
        """Build the Routh array from descending polynomial coefficients."""

    @property
    def rows(self) -> list[list[Expr]]:
        """Return the Routh rows from highest to lowest power, with degeneracies treated."""

    def stability_inequalities(self, /) -> list[Expr]:
        """Return expressions that must all be strictly positive for stability.

        Returns
        -------
        list of Expr
            Hurwitz expressions for the normalized polynomial, valid on
            the degree-preserving coefficient domain.
        """

    def is_hurwitz(self, /) -> bool:
        """Test whether all roots of the specialized polynomial have negative real part.

        Supply parameter values before constructing the table. Roots on
        the imaginary axis are not strictly stable.

        Returns
        -------
        bool
            Whether the polynomial is strictly Hurwitz stable.

        Examples
        --------
        >>> from symrs.control import RouthTable
        >>> RouthTable([1, 0, 1]).is_hurwitz()
        False
        """

    def stability_region(self, /) -> RealFormula:
        """Return the exact semialgebraic region where the polynomial is strictly Hurwitz."""

    def rhp_root_count(self, /) -> int:
        """Count roots in the open right half-plane, with multiplicity.

        Build the table from specialized coefficients, since substituting
        parameters can change the degeneracies of its rows.

        Returns
        -------
        int
            Number of roots with strictly positive real part; roots on the
            imaginary axis do not count.

        Examples
        --------
        >>> from symrs.control import RouthTable
        >>> RouthTable([1, -1, -2]).rhp_root_count()
        1
        """

class FeedbackLinearization:
    """Hold certified local feedback for x' = f(x) + g(x)u, y = h(x).

    The feedback is valid where the stored domain conditions hold,
    including nonzero decoupling coefficient. It does not certify the
    stability of the internal dynamics.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> FeedbackLinearization:
        """Disallow direct construction; use `feedback_linearize`."""

    @property
    def relative_degree(self) -> int:
        """Return the first output derivative order at which the input appears."""

    @property
    def drift_lie_derivatives(self) -> list[Expr]:
        """Return the output followed by its drift derivatives through the relative degree."""

    @property
    def decoupling_coefficient(self) -> Expr:
        """Return the coefficient of the input in the relative-degree derivative."""

    @property
    def control_law(self) -> Expr:
        """Return the state feedback that sets that derivative to the command."""

    def closed_loop_residual(self, /, feedback: _Scalar) -> Expr:
        """Subtract the command from the output derivative under the given feedback.

        Returns
        -------
        Expr
            Reduced residual with domain conditions. Exact zero certifies
            cancellation on that domain.
        """

class HinfSolution:
    """Hold the exact Riccati matrix and gain for the law u = -Kx."""

    def __new__(cls, _unconstructible: NoReturn, /) -> HinfSolution:
        """Disallow direct construction; use `solve_hinf` or `HinfFamily.candidate`."""

    @property
    def riccati_matrix(self) -> list[list[Expr]]:
        """Return the state-by-state Riccati matrix P as rows."""

    @property
    def feedback_gain(self) -> list[list[Expr]]:
        """Return the control-by-state gain K as rows, empty without control inputs."""

class HinfHamiltonian:
    """Represent the exact normalized H∞ game Hamiltonian."""

    def __new__(cls, _unconstructible: NoReturn, /) -> HinfHamiltonian:
        """Disallow direct construction; use `hinf_hamiltonian`."""

    @property
    def matrix(self) -> list[list[Expr]]:
        """Return the Hamiltonian as rows, with twice the state dimension."""

    def has_imaginary_axis_eigenvalue(self, /) -> bool:
        """Test for an imaginary-axis eigenvalue, including zero.

        Absence of such eigenvalues alone does not certify attenuation.
        """

class HinfFamily:
    """Represent a parameter-dependent exact H∞ solution and its certificate."""

    def __new__(cls, _unconstructible: NoReturn, /) -> HinfFamily:
        """Disallow direct construction; use `hinf_family`."""

    def candidate(self, /) -> HinfSolution:
        """Return exact formulas valid on the certified attenuation region."""

    def attenuation_region(self, /, *, max_sylvester_dimension: int | None = None) -> RealFormula:
        """Eliminate the auxiliary algebraic variable from the certificate.

        Parameters
        ----------
        max_sylvester_dimension : int, optional
            Override the default Sylvester matrix dimension limit.

        Returns
        -------
        RealFormula
            Condition on the original real parameters for strict attenuation.
        """

class HopfDerivatives:
    """Differentiate a vector field through third order at a rational equilibrium.

    Parameters
    ----------
    states : sequence of Expr or str
        State symbols in component order.
    vector_field : sequence of scalar expressions
        One equation per state component.
    equilibrium : sequence of scalar expressions
        Exact rational coordinates at which the vector field vanishes.
    """

    def __init__(
        self,
        /,
        states: Sequence[_SymbolLike],
        vector_field: Sequence[_Scalar],
        equilibrium: Sequence[_Scalar],
    ) -> None:
        """Build the exact derivatives at the equilibrium."""

    def jacobian(self, /) -> list[list[Expr]]:
        """Return the linearization as rows in state-component order."""

    def bilinear(self, /, u: Sequence[_Scalar], v: Sequence[_Scalar]) -> list[Expr]:
        """Contract the second derivative with two real directions.

        Returns
        -------
        list of Expr
            One result per vector-field component in state order.
        """

    def trilinear(
        self, /, u: Sequence[_Scalar], v: Sequence[_Scalar], w: Sequence[_Scalar]
    ) -> list[Expr]:
        """Contract the third derivative with three real directions.

        Returns
        -------
        list of Expr
            One result per vector-field component in state order.
        """

    def first_lyapunov_coefficient(
        self, /, omega: _Scalar, mode: Sequence[Sequence[_Scalar]]
    ) -> HopfResult:
        """Compute the exact first Lyapunov coefficient for the supplied mode.

        Parameters
        ----------
        omega : scalar expression
            Positive rational Hopf frequency.
        mode : sequence of two-element sequences
            Rational real and imaginary parts per state of a right eigenvector
            at eigenvalue i omega. Scaling the mode changes the coefficient
            by the squared modulus of the scale.

        Returns
        -------
        HopfResult
            Coefficient and classification by sign.
        """

class HopfResult:
    """Hold the exact first Lyapunov coefficient and its sign classification."""

    def __new__(cls, _unconstructible: NoReturn, /) -> HopfResult:
        """Disallow direct construction; use `HopfDerivatives.first_lyapunov_coefficient`."""

    @property
    def coefficient(self) -> Expr:
        """Return the exact rational coefficient as an expression."""

    @property
    def criticality(self) -> Literal["supercritical", "subcritical", "degenerate"]:
        """Return the classification for a negative, positive, or zero coefficient."""
    def _repr_html_(self, /) -> str: ...

class UrdfModel:
    """Parsed URDF robot model with exact joint and link data."""

    def __new__(cls, _unconstructible: NoReturn, /) -> UrdfModel: ...

    @staticmethod
    def from_xml(xml: str) -> UrdfModel:
        """Parse a robot model from URDF XML text."""

    @staticmethod
    def from_file(path: str | PathLike[str]) -> UrdfModel:
        """Read a UTF-8 URDF document from a filesystem path."""

    @property
    def name(self) -> str: ...

    def joint_limits(self, /, name: str) -> UrdfJointLimits | None:
        """Return limits for the named joint, or None if absent."""

    def to_serial_chain(self, /) -> UrdfSerialChain:
        """Convert a nonbranching robot model to a serial chain."""

class UrdfJointLimits:
    """Exact limits declared by URDF; conversion does not enforce them."""

    def __new__(cls, _unconstructible: NoReturn, /) -> UrdfJointLimits: ...

    @property
    def position(self) -> tuple[Fraction, Fraction] | None:
        """Lower and upper position limits, if bounded."""

    @property
    def max_effort(self) -> Fraction:
        """Maximum joint effort."""

    @property
    def max_velocity(self) -> Fraction:
        """Maximum joint speed."""

class UrdfSerialChain:
    """Serial URDF robot with coordinates for movable joints only."""

    def __new__(cls, _unconstructible: NoReturn, /) -> UrdfSerialChain: ...

    @property
    def coordinate_names(self) -> list[str]:
        """Movable joint names in base-to-tip order."""

    def forward_kinematics(self, /, positions: Sequence[_Scalar]) -> RigidTransform:
        """Return the base-to-tip transform at the given positions."""

    def jacobian(self, /, positions: Sequence[_Scalar]) -> list[list[Expr]]:
        """Return the geometric Jacobian at the given positions."""

    def inverse_dynamics(
        self,
        /,
        positions: Sequence[_Scalar],
        velocities: Sequence[_Scalar],
        accelerations: Sequence[_Scalar],
        gravity: Sequence[_Scalar] | None = None,
        tip_load: tuple[Sequence[_Scalar], Sequence[_Scalar]] | None = None,
    ) -> list[Expr]:
        """Return joint efforts in coordinate order.

        Parameters
        ----------
        positions, velocities, accelerations : sequence
            Joint data in coordinate order.
        gravity : sequence or None, optional
            Base-frame gravity vector of length three; None uses zero.
        tip_load : tuple or None, optional
            Terminal-frame moment and force vectors, each of length three.
        """

    def lagrangian_system(
        self,
        /,
        coordinates: Sequence[tuple[_SymbolLike, _SymbolLike, _SymbolLike]],
        time: _SymbolLike | None = None,
        gravity: Sequence[_Scalar] | None = None,
    ) -> LagrangianSystem:
        """Build the symbolic Lagrangian with one state triple per movable joint."""

_NlpParameterValue = TypeVar("_NlpParameterValue", bound=float)

class _MechanicsModule(Protocol):
    """Describe the native mechanics types and functions used by the wrapper."""

    IncidenceGraph: type[_types.IncidenceGraph]
    BltDecomposition: type[_types.BltDecomposition]
    BltBlock: type[_types.BltBlock]
    DaeSystem: type[_types.DaeSystem]
    IndexOneDae: type[_types.IndexOneDae]
    LieGroup: type[_types.LieGroup]
    ReducedDae: type[_types.ReducedDae]
    LagrangianSystem: type[_types.LagrangianSystem]
    HamiltonianSystem: type[_types.HamiltonianSystem]
    KaneBody: type[_types.KaneBody]
    SerialLink: type[_types.SerialLink]
    Rotation: type[_types.Rotation]
    RigidTransform: type[_types.RigidTransform]
    UnitQuaternion: type[_types.UnitQuaternion]
    ScrewAxis: type[_types.ScrewAxis]
    KinematicChain: type[_types.KinematicChain]
    UrdfModel: type[_types.UrdfModel]
    UrdfJointLimits: type[_types.UrdfJointLimits]
    UrdfSerialChain: type[_types.UrdfSerialChain]
    FemAssembly: type[_types.FemAssembly]
    LinearSystem: type[_types.LinearSystem]
    MappedDerivative: type[_types.MappedDerivative]
    ScatterPlan: type[_types.ScatterPlan]
    SimplexMesh: type[_types.SimplexMesh]
    StageArray: type[_types.StageArray]
    StageMap: type[_types.StageMap]
    StageProgram: type[_types.StageProgram]
    WeakForm: type[_types.WeakForm]
    SparsityPattern: type[_types.SparsityPattern]
    SparseMatrix: type[_types.SparseMatrix]
    NlpProblem: type[_types.NlpProblem]
    NlpEvaluator: type[_types.NlpEvaluator]
    SparseMatrixEvaluator: type[_types.SparseMatrixEvaluator]
    MpsLinearProgram: type[_types.MpsLinearProgram]
    KktSystem: type[_types.KktSystem]
    NlpOptions: type[_types.NlpOptions]
    NlpSolution: type[_types.NlpSolution]
    KktResiduals: type[_types.KktResiduals]
    SeparableHamiltonian: type[_types.SeparableHamiltonian]
    GaussLegendre4: type[_types.GaussLegendre4]
    StateSpace: type[_types.StateSpace]
    RouthTable: type[_types.RouthTable]
    FeedbackLinearization: type[_types.FeedbackLinearization]
    HinfSolution: type[_types.HinfSolution]
    HinfHamiltonian: type[_types.HinfHamiltonian]
    HinfFamily: type[_types.HinfFamily]
    HopfDerivatives: type[_types.HopfDerivatives]
    HopfResult: type[_types.HopfResult]

    def pantelides_reduce(
        self,
        /,
        residuals: Sequence[_Scalar],
        chains: Sequence[Sequence[_SymbolLike]],
        time: _SymbolLike | None = None,
    ) -> _types.ReducedDae:
        """Reduce the structural index of a differential-algebraic system."""

    def kane_equations(
        self,
        /,
        coordinates: Sequence[_SymbolLike],
        coordinate_rates: Sequence[_Scalar],
        speeds: Sequence[tuple[_SymbolLike, _SymbolLike]],
        bodies: Sequence[_types.KaneBody],
        time: _SymbolLike,
    ) -> tuple[list[Expr], list[Expr], list[Expr]]:
        """Return the generalized active forces, inertia forces, and residuals."""

    def newton_euler_inverse_dynamics(
        self,
        /,
        links: Sequence[_types.SerialLink],
        coordinates: Sequence[_Scalar],
        velocities: Sequence[_Scalar],
        accelerations: Sequence[_Scalar],
        gravity: Sequence[_Scalar],
        tip_load: tuple[Sequence[_Scalar], Sequence[_Scalar]] | None = None,
    ) -> list[Expr]:
        """Compute joint efforts by recursive Newton-Euler inverse dynamics."""

    def planar_2r_ik(
        self, /, pose: Sequence[_Scalar], lengths: Sequence[_Scalar], branch: str = "positive"
    ) -> list[Expr]:
        """Solve a two-revolute-joint planar position on one elbow branch."""

    def planar_3r_ik(
        self, /, pose: Sequence[_Scalar], lengths: Sequence[_Scalar], branch: str = "positive"
    ) -> list[Expr]:
        """Solve a three-revolute-joint planar pose on one elbow branch."""

    def spherical_wrist_ik(
        self, /, rotation: _types.Rotation, branch: str = "positive"
    ) -> list[Expr]:
        """Recover the Z-Y-Z wrist angles for the chosen branch."""

    def jacobian_pattern(
        self, /, equations: Sequence[_Scalar], coordinates: Sequence[_SymbolLike]
    ) -> _types.SparsityPattern:
        """Find the structural sparsity pattern of a Jacobian."""

    def sparse_jacobian(
        self, /, equations: Sequence[_Scalar], coordinates: Sequence[_SymbolLike]
    ) -> _types.SparseMatrix:
        """Compute the exact sparse Jacobian using column coloring."""

    def sparse_hessian(
        self, /, objective: _Scalar, coordinates: Sequence[_SymbolLike]
    ) -> _types.SparseMatrix:
        """Compute the exact sparse Hessian using star coloring."""

    def color_columns(self, /, pattern: _types.SparsityPattern) -> list[int]:
        """Color columns that share a row with different labels."""

    def star_color_hessian(self, /, pattern: _types.SparsityPattern) -> list[int]:
        """Star-color the graph of a symmetric Hessian pattern."""

    def generate_sparse_kernel(
        self,
        /,
        matrix: _types.SparseMatrix,
        coordinates: Sequence[_SymbolLike],
        name: str,
        *,
        language: str = "c99",
        storage: str = "csr",
    ) -> str:
        """Emit binary64 evaluation source and sparse storage metadata."""

    def export_mps(self, /, problem: _types.MpsLinearProgram) -> str:
        """Export a continuous linear minimization problem as free-format MPS."""

    def parse_mps(self, /, text: str) -> _types.MpsLinearProgram:
        """Parse a continuous linear minimization problem from fixed- or free-format MPS."""

    def solve_nlp(
        self,
        /,
        problem: _types.NlpProblem,
        initial: Sequence[float],
        *,
        parameters: dict[_SymbolKey, _NlpParameterValue] | None = None,
        options: _types.NlpOptions | None = None,
    ) -> _types.NlpSolution:
        """Solve a local minimization problem with equalities and inequalities.

        Parameters
        ----------
        problem : NlpProblem
            Symbolic objective and constraints h = 0 and g ≤ 0.
        initial : sequence of float
            Starting point in decision-variable order.
        parameters : dict, optional
            Numeric values for all non-decision symbols, keyed by Expr or str.
        options : NlpOptions, optional
            Stopping criteria; use the default criteria if omitted.

        Returns
        -------
        NlpSolution
            Final iterate and termination status, even on nonconvergence.
        """

    def solve_lyapunov(
        self, /, a: Sequence[Sequence[_Scalar]], q: Sequence[Sequence[_Scalar]]
    ) -> list[list[Expr]]:
        """Solve the continuous-time Lyapunov equation exactly."""

    def solve_lqr(
        self,
        /,
        a: Sequence[Sequence[_Scalar]],
        b: Sequence[Sequence[_Scalar]],
        q: Sequence[Sequence[_Scalar]],
        r: Sequence[Sequence[_Scalar]],
    ) -> tuple[list[list[Expr]], list[list[Expr]]]:
        """Return the stabilizing Riccati solution and feedback gain."""

    def lie_derivative(
        self, /, output: _Scalar, vector: Sequence[_Scalar], states: Sequence[_SymbolLike]
    ) -> Expr:
        """Compute the exact directional derivative of the output.

        Parameters
        ----------
        output : scalar expression
            Scalar function to differentiate.
        vector : sequence of scalar expressions
            Vector field in state-component order.
        states : sequence of Expr or str
            Distinct state symbols.
        """

    def feedback_linearize(
        self,
        /,
        states: Sequence[_SymbolLike],
        drift: Sequence[_Scalar],
        input: Sequence[_Scalar],
        output: _Scalar,
        command: _SymbolLike,
    ) -> _types.FeedbackLinearization:
        """Certify local feedback linearization for a single input and output.

        Parameters
        ----------
        states : sequence of Expr or str
            Distinct state symbols in component order.
        drift, input : sequence of scalar expressions
            Drift and input vector fields f and g in x' = f(x) + g(x)u.
        output : scalar expression
            Measured output h(x).
        command : Expr or str
            New symbol for the commanded output derivative.
        """

    def hinf_hamiltonian(
        self,
        /,
        a: Sequence[Sequence[_Scalar]],
        b_control: Sequence[Sequence[_Scalar]],
        b_disturbance: Sequence[Sequence[_Scalar]],
        q: Sequence[Sequence[_Scalar]],
        gamma: _Scalar,
    ) -> _types.HinfHamiltonian:
        """Construct the exact game Hamiltonian, even at the attenuation boundary.

        Parameters
        ----------
        a : sequence of sequences of scalar expressions
            Rational state matrix with one or two states.
        b_control, b_disturbance : sequence of sequences of scalar expressions
            Rational input matrices with one row per state. Use an empty
            row per state in `b_control` for a fixed realization.
        q : sequence of sequences of scalar expressions
            Symmetric positive semidefinite rational state weight.
        gamma : scalar expression
            Positive rational attenuation threshold.
        """

    def solve_hinf(
        self,
        /,
        a: Sequence[Sequence[_Scalar]],
        b_control: Sequence[Sequence[_Scalar]],
        b_disturbance: Sequence[Sequence[_Scalar]],
        q: Sequence[Sequence[_Scalar]],
        gamma: _Scalar,
    ) -> _types.HinfSolution:
        """Certify stabilizing H∞ feedback with attenuation strictly below `gamma`.

        Inputs must specialize to exact rationals with one or two states,
        as in `hinf_hamiltonian`.

        Returns
        -------
        HinfSolution
            Exact positive semidefinite Riccati matrix and gain for u = -Kx.
        """

    def solve_bounded_real(
        self,
        /,
        a: Sequence[Sequence[_Scalar]],
        b_disturbance: Sequence[Sequence[_Scalar]],
        q: Sequence[Sequence[_Scalar]],
        gamma: _Scalar,
    ) -> list[list[Expr]]:
        """Certify strict bounded-real attenuation of a fixed rational realization.

        Returns
        -------
        list of lists of Expr
            Exact positive semidefinite Riccati matrix as rows, for a stable
            one- or two-state realization with attenuation below `gamma`.
        """

    def hinf_family(
        self,
        /,
        a: Sequence[Sequence[_Scalar]],
        b_control: Sequence[Sequence[_Scalar]],
        b_disturbance: Sequence[Sequence[_Scalar]],
        q: Sequence[Sequence[_Scalar]],
        gamma: _Scalar,
    ) -> _types.HinfFamily:
        """Construct a conditional H∞ solution for one or two states.

        Matrix entries and `gamma` may be rational functions in real
        parameters. Use one empty row per state in `b_control` for a fixed
        realization.

        Returns
        -------
        HinfFamily
            Candidate formulas and an exact attenuation certificate.
        """

class CharacteristicSolution:
    """Represent an explicit or implicit characteristic solution of a PDE.

    Obtain this result from ``solve_characteristics``. If the solution is
    implicit, set ``expression`` equal to zero; otherwise the expression
    evaluates to the dependent variable. The certificate is valid subject
    to ``domain_conditions``.

    Examples
    --------
    >>> from symrs.pde import solve_characteristics
    >>> solution = solve_characteristics((1, 1, 0), "x^2")
    >>> solution.is_implicit
    False
    >>> solution.expression.subs({"x": 4, "t": 1}).as_rational()
    Fraction(9, 1)
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __new__(cls, _unconstructible: NoReturn, /) -> CharacteristicSolution:
        """Obtain a characteristic solution from ``solve_characteristics``."""

    @property
    def expression(self) -> Expr:
        """The explicit solution value or an implicit relation to set equal to zero."""

    @property
    def is_implicit(self) -> bool:
        """Whether the expression is an implicit relation rather than a solution value."""

    @property
    def domain_conditions(self) -> list[tuple[str | None, list[Expr]]]:
        """Domain conditions as ``(predicate, arguments)`` pairs, with ``None`` for a nonzero test."""
    def _repr_html_(self, /) -> str: ...

class SeparatedEquation:
    """Represent the factor ODEs from separating a linear PDE.

    Obtain the operators from ``separate_pde`` and apply them to candidate
    factors with ``factor_residuals``. The first operator always has the
    form ``X'' + eigenvalue*X``; the second depends on the PDE family.

    Examples
    --------
    >>> from symrs.pde import separate_pde
    >>> separated = separate_pde("laplace", 4)
    >>> order, coefficient = separated.second_factor_operator
    >>> order, coefficient.as_rational()
    (2, Fraction(-4, 1))
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> SeparatedEquation:
        """Obtain the separated operators from ``separate_pde``."""

    @property
    def eigenvalue(self) -> Expr:
        """The coefficient of ``X`` in the first factor equation."""

    @property
    def second_factor_operator(self) -> tuple[int, Expr]:
        """The derivative order and coefficient of ``Y`` in the second factor equation."""

    def factor_residuals(self, /, first: _Scalar, second: _Scalar) -> tuple[Expr, Expr]:
        """Apply the separated ODE operators to two candidate factors.

        Parameters
        ----------
        first, second : Expr, str, int, or Fraction
            Expressions for the factors, each in its own coordinate.

        Returns
        -------
        tuple of Expr
            First and second ODE residuals in coordinate order. Both must
            vanish for the factors to solve their respective ODEs.

        Examples
        --------
        >>> from symrs.pde import separate_pde
        >>> residuals = separate_pde("wave", 1).factor_residuals("cos(x)", "sin(t)")
        >>> [residual.as_rational() for residual in residuals]
        [Fraction(0, 1), Fraction(0, 1)]
        """
    def _repr_latex_(self, /) -> str: ...

class SolvedJetEquation:
    """Represent a scalar PDE solved for one principal derivative.

    Use formal symbols for partial derivatives, such as ``u_x`` and
    ``u_xx``. These jet coordinates stand for the derivatives of the
    dependent variable, rather than evaluated function calls.

    Parameters
    ----------
    rhs : Expr, str, int, or Fraction
        Right-hand side of the PDE, in the formal coordinates.
    principal : {"x", "t", "xx", "xt", "tt"}, optional
        Derivative solved for, defaulting to ``"t"``.
    coordinates : sequence of Expr or str or None, optional
        Symbols for the first coordinate, second coordinate, and dependent
        variable, defaulting to ``("x", "t", "u")``. Change the prefix of
        the derivative symbols if the dependent variable is renamed.

    Examples
    --------
    >>> from symrs.pde import SolvedJetEquation
    >>> heat = SolvedJetEquation("u_xx")
    >>> heat.order
    2
    >>> heat.verify_conservation_law("u", "-u_x")
    True
    """

    def __init__(
        self,
        /,
        rhs: _Scalar,
        *,
        principal: str = "t",
        coordinates: Sequence[_SymbolLike] | None = None,
    ) -> None:
        """Construct a jet equation by equating a principal derivative to an expression."""

    @property
    def order(self) -> int:
        """The highest derivative order on either side of the PDE."""

    @property
    def residual(self) -> Expr:
        """The principal derivative minus the right-hand side, in formal coordinates."""

    def conservation_residual(self, /, density: _Scalar, flux: _Scalar) -> Expr:
        """Reduce the total divergence of a proposed conservation law.

        Reduce ``D_t(density) + D_x(flux)`` using the PDE and its
        differential consequences.

        Parameters
        ----------
        density, flux : Expr, str, int, or Fraction
            Density and spatial flux in formal derivative coordinates.

        Returns
        -------
        Expr
            Reduced divergence with its domain conditions.

        Examples
        --------
        >>> from symrs.pde import SolvedJetEquation
        >>> heat = SolvedJetEquation("u_xx")
        >>> heat.conservation_residual("u", "-u_x").as_rational()
        Fraction(0, 1)
        """

    def point_symmetries(self, /, degree: int = 2) -> list[LiePointSymmetry]:
        """Find a verified basis of polynomial Lie point generators.

        Parameters
        ----------
        degree : int, optional
            Maximum total degree in the two independent variables and the
            dependent variable. Supported values are zero through three;
            the default is two.

        Returns
        -------
        list of LiePointSymmetry
            Basis of the polynomial solutions of the determining equations.
        """

    def verify_conservation_law(self, /, density: _Scalar, flux: _Scalar) -> bool:
        """Test whether a density and flux have zero divergence on the PDE.

        Parameters
        ----------
        density, flux : Expr, str, int, or Fraction
            Proposed density and flux in formal derivative coordinates.

        Returns
        -------
        bool
            Whether ``D_t(density) + D_x(flux)`` reduces to exact zero.
        """

    def similarity_reduction(
        self,
        /,
        symmetry: LiePointSymmetry,
        ansatz: SimilarityAnsatz,
        *,
        section: Sequence[_Scalar],
        factor: _Scalar = 1,
    ) -> SimilarityReduction:
        """Certify the ansatz and derive the reduced ODE.

        See ``symrs.pde_discretize.similarity_reduction`` for the function form.

        Parameters
        ----------
        symmetry : LiePointSymmetry
            Generator of the invariance required of the ansatz.
        ansatz : SimilarityAnsatz
            Graph and similarity variable to test.
        section : sequence of Expr, str, int, or Fraction
            A pair ``(x(z), t(z))`` where the similarity variable is ``z``
            and the multiplier ``factor`` evaluates to one.
        factor : Expr, str, int, or Fraction, optional
            Nonzero multiplier that recovers the PDE residual from the
            embedded ODE residual; defaults to one.

        Returns
        -------
        SimilarityReduction
            Certified ansatz, ODE residual, and domain conditions.

        Examples
        --------
        >>> from symrs.pde import LiePointSymmetry, SimilarityAnsatz, SolvedJetEquation
        >>> heat = SolvedJetEquation("u_xx")
        >>> translation = LiePointSymmetry(0, 1, 0)
        >>> result = heat.similarity_reduction(translation, SimilarityAnsatz("x"), section=("z", 0))
        >>> result.ode_residual.subs({"Fpp": 2}).as_rational()
        Fraction(-2, 1)
        """
    def _repr_latex_(self, /) -> str: ...

class LiePointSymmetry:
    """Represent a Lie point generator on the coordinates ``(x, t, u)``.

    The vector field has components ``xi``, ``tau``, and ``eta`` along
    the space, time, and dependent coordinates. Constructing it does not
    check invariance for a particular PDE.

    Parameters
    ----------
    xi, tau, eta : Expr, str, int, or Fraction
        Infinitesimal displacements along the three coordinates,
        respectively.

    Examples
    --------
    >>> from symrs.pde import LiePointSymmetry, SolvedJetEquation
    >>> translation = LiePointSymmetry(1, 0, 0)
    >>> translation.invariance_residual(SolvedJetEquation("u_xx")).as_rational()
    Fraction(0, 1)
    """

    def __init__(self, /, xi: _Scalar, tau: _Scalar, eta: _Scalar) -> None:
        """Construct a point generator from its three infinitesimals."""

    @property
    def infinitesimals(self) -> tuple[Expr, Expr, Expr]:
        """The vector field components ``(xi, tau, eta)`` in coordinate order."""

    def invariance_residual(self, /, equation: SolvedJetEquation) -> Expr:
        """Evaluate the prolonged generator on the PDE residual.

        Parameters
        ----------
        equation : SolvedJetEquation
            PDE that determines the prolongation order and the equation manifold.

        Returns
        -------
        Expr
            Residual restricted to the PDE. Zero certifies invariance on
            the expression and equation domains.
        """
    def _repr_latex_(self, /) -> str: ...

class SimilarityAnsatz:
    """Represent a similarity profile ``u = offset + amplitude*F(variable)``.

    During reduction the profile and its first two derivatives are kept as
    formal symbols. The similarity variable supplies the argument of the
    profile, not an explicit expression for it.

    Parameters
    ----------
    variable : Expr, str, int, or Fraction
        Similarity variable as an expression in the independent coordinates.
    amplitude, offset : Expr, str, int, Fraction, or None, optional
        Multiplicative and additive terms, defaulting to one and zero.
    profile_symbols : sequence of Expr or str or None, optional
        Symbols for the reduced coordinate, profile, first derivative, and
        second derivative. Defaults to ``("z", "F", "Fp", "Fpp")``.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.pde import SimilarityAnsatz
    >>> ansatz = SimilarityAnsatz("x/t", amplitude=2, offset=1)
    >>> ansatz.graph == E("1 + 2*F")
    True
    """

    def __init__(
        self,
        /,
        variable: _Scalar,
        *,
        amplitude: _Scalar | None = None,
        offset: _Scalar | None = None,
        profile_symbols: Sequence[_SymbolLike] | None = None,
    ) -> None:
        """Construct the profile graph and choose symbols for its reduced jets."""

    @property
    def variable(self) -> Expr:
        """The similarity variable written in the independent coordinates of the PDE."""

    @property
    def graph(self) -> Expr:
        """The graph expression with the formal symbol for the profile value."""
    def _repr_latex_(self, /) -> str: ...

class SimilarityReduction:
    """Represent a certified reduction of a PDE to an ODE.

    Obtain this result from ``similarity_reduction``. Setting
    ``ode_residual`` equal to zero ensures the proposed ansatz solves
    the PDE on the certified domain.

    Examples
    --------
    >>> from symrs.pde import LiePointSymmetry, SimilarityAnsatz, SolvedJetEquation
    >>> wave = SolvedJetEquation("4*u_xx", principal="tt")
    >>> scaling = LiePointSymmetry("x", "t", 0)
    >>> result = wave.similarity_reduction(
    ...     scaling, SimilarityAnsatz("x/t"), section=("z", 1), factor="t^-2",
    ... )
    >>> from symrs import E
    >>> (None, [E("t")]) in result.domain_conditions
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> SimilarityReduction:
        """Obtain a certified reduction from ``similarity_reduction``."""

    @property
    def ansatz(self) -> SimilarityAnsatz:
        """The profile ansatz verified by the reduction."""

    @property
    def ode_residual(self) -> Expr:
        """The reduced ODE residual in the formal profile symbols."""

    @property
    def domain_conditions(self) -> list[tuple[str | None, list[Expr]]]:
        """Domain conditions as ``(predicate, arguments)`` pairs, with ``None`` for a nonzero test."""
    def _repr_latex_(self, /) -> str: ...

class FiniteDifferenceStencil:
    """Represent an exact finite-difference formula on one-dimensional nodes.

    Use ``fd_stencil`` to compute rational weights on distinct nodes.
    The approximation is the dot product of the weights with samples
    ordered as in the input. The first nonzero Taylor error determines
    the accuracy under uniform rescaling of the offsets.

    Examples
    --------
    >>> from symrs.pde import fd_stencil
    >>> stencil = fd_stencil((-1, 0, 1), 2)
    >>> stencil.weights == [1, -2, 1]
    True
    >>> stencil.truncation_order
    2
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> FiniteDifferenceStencil:
        """Construct stencils with ``fd_stencil`` rather than instantiating directly."""

    @property
    def offsets(self) -> list[Fraction]:
        """The exact node displacements from the evaluation point, in input order."""

    @property
    def weights(self) -> list[Fraction]:
        """The exact sample weights in the input node order."""

    @property
    def truncation_order(self) -> int | None:
        """The leading error order under offset rescaling, or ``None`` for exact evaluation."""

    @property
    def leading_error(self) -> tuple[int, Fraction] | None:
        """The derivative degree and coefficient of the leading error, or ``None`` if exact."""

    def taylor_coefficient(self, /, degree: int) -> Fraction:
        """Return the exact Taylor moment divided by the factorial of its degree.

        For degree ``m``, this is the weighted sum of the offsets raised to
        ``m``, divided by ``m!``.

        Parameters
        ----------
        degree : int
            Nonnegative derivative degree in the Taylor expansion.

        Returns
        -------
        Fraction
            Coefficient of the derivative of the given degree.

        Examples
        --------
        >>> from symrs.pde import fd_stencil
        >>> stencil = fd_stencil((-1, 0, 1), 1)
        >>> [stencil.taylor_coefficient(i) == j for i, j in enumerate((0, 1, 0))]
        [True, True, True]
        """

    def emit_kernel(self, /, target: str) -> str:
        """Emit a binary64 kernel for applying the stencil to samples.

        Parameters
        ----------
        target : {"c99", "rust"}
            Language of the generated kernel.

        Returns
        -------
        str
            Source for ``symrs_apply_stencil``. It takes one sample per node
            in input order and returns their weighted sum.
        """
    def _repr_latex_(self, /) -> str: ...
    def _repr_html_(self, /) -> str: ...

class FemAffineMap:
    """Map reference finite-element nodes to physical coordinates.

    Use ``FemAffineMap.interval`` for a segment or ``FemAffineMap.plane``
    for a planar cell. The affine map has exact rational coefficients and
    a nonsingular linear part.

    Examples
    --------
    >>> from symrs.pde import FemAffineMap, fem_element
    >>> geometry = FemAffineMap.interval(0, 1)
    >>> fem_element("interval_p1", affine=geometry).stiffness[0][0].as_rational()
    Fraction(1, 1)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> FemAffineMap:
        """Use ``interval`` or ``plane`` to construct a map."""

    @staticmethod
    def interval(first: _Scalar, second: _Scalar) -> FemAffineMap:
        """Map the reference interval ``[-1, 1]`` to two physical endpoints.

        Parameters
        ----------
        first, second : Expr, str, int, or Fraction
            Distinct exact rational images of ``-1`` and ``1``, respectively.

        Returns
        -------
        FemAffineMap
            Exact affine map of the interval.

        Examples
        --------
        >>> from symrs.pde import FemAffineMap, fem_element
        >>> geometry = FemAffineMap.interval(0, 2)
        >>> fem_element("interval_p1", affine=geometry).mass[0][0].as_rational()
        Fraction(2, 3)
        """

    @staticmethod
    def plane(origin: Sequence[_Scalar], jacobian: Sequence[Sequence[_Scalar]]) -> FemAffineMap:
        """Construct the planar map ``physical = origin + jacobian*reference``.

        Parameters
        ----------
        origin : sequence of Expr, str, int, or Fraction
            Two exact rational coordinates of the image of the origin.
        jacobian : sequence of sequences of Expr, str, int, or Fraction
            Nonsingular two-by-two matrix with exact rational entries, in row order.

        Returns
        -------
        FemAffineMap
            Exact affine map for a planar cell.

        Examples
        --------
        >>> from symrs.pde import FemAffineMap, fem_element
        >>> geometry = FemAffineMap.plane((0, 0), ((2, 0), (0, 3)))
        >>> fem_element("triangle_p1", affine=geometry).mass[0][0].as_rational()
        Fraction(1, 2)
        """

class FemElement:
    """Store the exact local matrices of an affine finite element.

    Obtain an element from ``fem_element``. The rows and columns correspond
    to the reference nodes. Matrices may retain symbolic material parameters;
    kernels evaluate their entries in binary64 arithmetic.

    Examples
    --------
    >>> from symrs.pde import fem_element
    >>> element = fem_element("interval_p1")
    >>> [[entry.as_rational() for entry in row] for row in element.stiffness]
    [[Fraction(1, 2), Fraction(-1, 2)], [Fraction(-1, 2), Fraction(1, 2)]]
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> FemElement:
        """Assemble an element with ``fem_element`` rather than instantiating directly."""

    @property
    def nodes(self) -> list[list[Fraction]]:
        """Reference coordinates of the degrees of freedom in matrix row and column order."""

    @property
    def mass(self) -> list[list[Expr]]:
        """The exact local mass matrix as a list of rows."""

    @property
    def stiffness(self) -> list[list[Expr]]:
        """The exact local stiffness matrix as a list of rows."""

    def load(self, /, source: _Scalar) -> list[Expr]:
        """Assemble the exact local load vector for a polynomial physical source."""

    def parameters(self, /, form: str = "mass") -> list[str]:
        """Return the material parameter names for a selected form.

        Parameters
        ----------
        form : {"mass", "stiffness"}, optional
            Matrix form, defaulting to ``"mass"``.

        Returns
        -------
        list of str
            Parameter names in the generated kernel's input order.
        """

    def emit_kernel(
        self, /, target: str, *, form: str = "mass", name: str | None = None
    ) -> str:
        """Emit a binary64 kernel for a selected local matrix.

        Parameters
        ----------
        target : {"c99", "rust"}
            Language of the generated kernel.
        form : {"mass", "stiffness"}, optional
            Matrix form, defaulting to ``"mass"``.
        name : str or None, optional
            Suffix in the exported name ``symrs_fem_<name>``; defaults to ``form``.

        Returns
        -------
        str
            Source for a kernel that writes (C99) or returns (Rust) the matrix
            entries in row-major order.

        Examples
        --------
        >>> from symrs.pde import fem_element
        >>> element = fem_element("interval_p1")
        >>> "symrs_fem_stiffness" in element.emit_kernel("rust", form="stiffness")
        True
        """
    def _repr_latex_(self, /) -> str: ...

class JetSpace:
    """Formal jet coordinates through order three for one dependent variable ``u(x, t)``."""

    def __init__(self, /, x: _SymbolLike, t: _SymbolLike, u: _SymbolLike) -> None:
        """Construct the jet space from two independent symbols and one dependent symbol."""

    def coordinate(self, /, name: str) -> Expr:
        """Return ``u`` itself or a formal derivative by suffix, such as ``"xt"``."""

    def total_derivative(self, /, expression: _Scalar, axis: Literal["x", "t"]) -> Expr:
        """Apply the chosen total derivative to an expression containing jets through order two."""
    def _repr_latex_(self, /) -> str: ...

class NoetherCurrent:
    """A first-jet Lagrangian's current from a point divergence symmetry.

    Its off-shell identity is ``D_t(density) + D_x(flux) = -characteristic * euler_lagrange``
    on the reported domain.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> NoetherCurrent:
        """Disallow direct construction; use ``noether_conservation_law``."""

    @property
    def density(self) -> Expr:
        """Return the component differentiated with respect to time."""

    @property
    def flux(self) -> Expr:
        """Return the component differentiated with respect to space."""

    @property
    def characteristic(self) -> Expr:
        """Return the evolutionary characteristic ``eta - tau*u_t - xi*u_x``."""

    @property
    def euler_lagrange(self) -> Expr:
        """Return the Euler-Lagrange expression for the supplied Lagrangian."""

    @property
    def domain_conditions(self) -> list[tuple[str | None, list[Expr]]]:
        """Return predicate names and arguments; None names a nonzero test."""
    def _repr_latex_(self, /) -> str: ...

class ExponentialTerm:
    """An exact term ``amplitude * exp(k*x + omega*t)``."""

    def __init__(self, /, amplitude: _Scalar, k: _Scalar, omega: _Scalar) -> None:
        """Construct a term from a rational amplitude and rational phase slopes."""

    @property
    def amplitude(self) -> Fraction:
        """Return the exact term coefficient."""

    @property
    def phase(self) -> tuple[Fraction, Fraction]:
        """Return the exact spatial and temporal slopes ``(k, omega)``."""

    def to_expr(self, /, x: _SymbolLike, t: _SymbolLike) -> Expr:
        """Return the symbolic exponential term in the given coordinates."""
    def _repr_latex_(self, /) -> str: ...

class FieldJetSpace:
    """Symmetric derivatives of multiple fields in arbitrary dimension."""

    def __init__(self, axes: Iterable[_SymbolLike], fields: Iterable[_SymbolLike], order: int, *, parameters: Iterable[_SymbolLike] | None = None) -> None: ...
    @property
    def axes(self) -> list[Expr]: ...
    @property
    def fields(self) -> list[Expr]: ...
    @property
    def order(self) -> int: ...
    def coordinate(self, field: int, orders: Sequence[int]) -> Expr: ...
    def total_derivative(self, expression: _Scalar, orders: Sequence[int]) -> Expr: ...
    def divergence(self, components: Sequence[_Scalar]) -> Expr: ...
    def _repr_html_(self) -> str: ...

class JetSystem:
    """Equations solved for distinct principal derivatives."""

    def __init__(self, jet: FieldJetSpace, equations: Sequence[tuple[_Scalar, _Scalar]]) -> None: ...
    @property
    def residuals(self) -> list[Expr]: ...
    def invariance_residuals(self, base: Sequence[_Scalar], vertical: Sequence[_Scalar]) -> list[Expr]: ...
    def point_determining(self, unknowns: Iterable[_SymbolLike], *, degree: int | None = None) -> DeterminingSystem: ...
    def contact_determining(self, h: _SymbolLike, momenta: Iterable[_SymbolLike], *, degree: int | None = None) -> DeterminingSystem: ...
    def _repr_html_(self) -> str: ...

class DeterminingSystem:
    """Linear equations for point or contact symmetries and an optional polynomial basis."""

    def __new__(cls, _unconstructible: NoReturn, /) -> DeterminingSystem: ...
    @property
    def functions(self) -> FieldJetSpace: ...
    @property
    def equations(self) -> list[Expr]: ...
    @property
    def basis(self) -> list[tuple[list[Expr], list[Expr]]] | None: ...
    def _repr_html_(self) -> str: ...

class _PdeDiscretizeModule(Protocol):
    """Describe the native PDE analysis and discretization namespace."""

    CharacteristicSolution: type[_types.CharacteristicSolution]
    SeparatedEquation: type[_types.SeparatedEquation]
    SolvedJetEquation: type[_types.SolvedJetEquation]
    LiePointSymmetry: type[_types.LiePointSymmetry]
    SimilarityAnsatz: type[_types.SimilarityAnsatz]
    SimilarityReduction: type[_types.SimilarityReduction]
    FiniteDifferenceStencil: type[_types.FiniteDifferenceStencil]
    FemAffineMap: type[_types.FemAffineMap]
    FemElement: type[_types.FemElement]
    DeterminingSystem: type[_types.DeterminingSystem]
    FieldJetSpace: type[_types.FieldJetSpace]
    JetSystem: type[_types.JetSystem]
    JetSpace: type[_types.JetSpace]
    NoetherCurrent: type[_types.NoetherCurrent]
    ExponentialTerm: type[_types.ExponentialTerm]
    def solve_characteristics(
        self, /, velocity: Sequence[_Scalar], profile: _Scalar, coordinates: Sequence[_SymbolLike]
    ) -> _types.CharacteristicSolution:
        """Solve a supported first-order PDE by characteristics."""

    def classify_pde(
        self, /, equation: _types.SolvedJetEquation, *, at: Sequence[_Scalar] | None = None
    ) -> tuple[Literal["elliptic", "parabolic", "hyperbolic", "degenerate", "undetermined"], Expr]:
        """Classify a second-order PDE and return ``(kind, discriminant)``."""

    def separate_pde(
        self,
        /,
        kind: str,
        eigenvalue: _Scalar,
        coordinates: Sequence[_SymbolLike],
        coefficient: _Scalar | None,
    ) -> _types.SeparatedEquation:
        """Separate the heat, wave, or Laplace equation into two factor ODEs."""

    def polynomial_point_symmetries(
        self, /, equation: _types.SolvedJetEquation, degree: int
    ) -> list[_types.LiePointSymmetry]:
        """Find a basis of polynomial Lie point symmetries of a PDE."""

    def verify_conservation_law(
        self, /, equation: _types.SolvedJetEquation, density: _Scalar, flux: _Scalar
    ) -> bool:
        """Check whether a density and flux satisfy a local conservation law."""

    def similarity_reduction(
        self,
        /,
        equation: _types.SolvedJetEquation,
        symmetry: _types.LiePointSymmetry,
        ansatz: _types.SimilarityAnsatz,
        section: Sequence[_Scalar],
        factor: _Scalar,
    ) -> _types.SimilarityReduction:
        """Certify a similarity ansatz and derive its reduced ODE."""

    def fd_stencil(
        self, /, nodes: Sequence[_Scalar], derivative: int, at: _Scalar
    ) -> _types.FiniteDifferenceStencil:
        """Construct an exact one-dimensional Fornberg stencil."""

    def fem_element(
        self,
        /,
        element: str,
        coordinates: Sequence[_SymbolLike] | None,
        affine: _types.FemAffineMap | None,
        density: Polynomial | _Scalar | None,
        conductivity: Polynomial | _Scalar | None,
    ) -> _types.FemElement:
        """Assemble exact local mass and stiffness matrices on an affine cell."""

    def noether_conservation_law(
        self,
        /,
        jet_space: _types.JetSpace,
        lagrangian: _Scalar,
        symmetry: _types.LiePointSymmetry,
        boundary_flux: Sequence[_Scalar] | None = None,
    ) -> _types.NoetherCurrent:
        """Certify the Noether current, with optional boundary flux in time-space order."""

    def hirota_d(
        self,
        /,
        f: _Scalar,
        g: _Scalar,
        t: _SymbolLike,
        x: _SymbolLike,
        m: int,
        n: int,
    ) -> Expr:
        """Apply the exact bilinear derivative ``D_t**m D_x**n(f · g)``."""

    def soliton_one(
        self,
        /,
        equation: Literal["kdv", "boussinesq"],
        term: _types.ExponentialTerm,
    ) -> list[_types.ExponentialTerm]:
        """Return the unit and wave terms of a regular one-soliton tau function."""

    def soliton_two(
        self,
        /,
        equation: Literal["kdv", "boussinesq"],
        term1: _types.ExponentialTerm,
        term2: _types.ExponentialTerm,
    ) -> list[_types.ExponentialTerm]:
        """Return the unit, two wave, and interaction terms of a regular two-soliton tau function."""

    def soliton_bilinear_residual(
        self,
        /,
        equation: Literal["kdv", "boussinesq"],
        terms: Sequence[_types.ExponentialTerm],
    ) -> list[_types.ExponentialTerm]:
        """Collect the nonzero exponential terms in the exact bilinear residual."""

class Orbital:
    """Label a concrete, free, or summed spin orbital.

    An orbital also carries a space label: general, occupied, or
    virtual. Construct it with ``concrete``, ``free``, or ``dummy``.

    Examples
    --------
    >>> from symrs.quantum import Orbital, SqExpr
    >>> orbital = Orbital.concrete(0)
    >>> a = SqExpr.annihilate(orbital)
    >>> a_dag = SqExpr.create(orbital)
    >>> str((a * a_dag).wick_vev().scalar_value())
    '1'
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> Orbital:
        """Disallow direct construction; use a concrete, free, or dummy orbital factory."""

    @staticmethod
    def concrete(index: int, space: str = "general") -> Orbital:
        """Label a specific spin orbital by integer index.

        Parameters
        ----------
        index : int
            Nonnegative orbital index.
        space : {"general", "occupied", "virtual"}, optional
            Orbital subspace; defaults to the full space.

        Returns
        -------
        Orbital
            Orbital in the specified space.

        Examples
        --------
        >>> from symrs.quantum import Orbital, SqExpr
        >>> orbital = Orbital.concrete(0, "occupied")
        >>> SqExpr.create(orbital).term_count
        1
        """

    @staticmethod
    def free(label: str, space: str = "general") -> Orbital:
        """Label an external orbital index that is not summed.

        Parameters
        ----------
        label : str
            Name of the external index.
        space : {"general", "occupied", "virtual"}, optional
            Orbital subspace; defaults to the full space.

        Returns
        -------
        Orbital
            Orbital in the specified space.
        """

    @staticmethod
    def dummy(label: str, space: str = "general") -> Orbital:
        """Label an orbital index to be summed over its space.

        Parameters
        ----------
        label : str
            Name of the summed index.
        space : {"general", "occupied", "virtual"}, optional
            Orbital subspace; defaults to the full space.

        Returns
        -------
        Orbital
            Orbital in the specified space.
        """

class SqExpr:
    """Represent an exact second-quantized operator polynomial.

    Creation and annihilation operators are ordered noncommutative
    factors. Use Wick expansion to express products relative to an
    empty or Fermi vacuum.

    Parameters
    ----------
    coefficient : rational scalar or None, optional
        Coefficient of the identity operator. ``None`` gives zero.
    statistics : {"fermion", "boson"}, optional
        Statistics of the ladder operators.

    Examples
    --------
    >>> from symrs.quantum import Orbital, SqExpr
    >>> orbital = Orbital.concrete(0)
    >>> a = SqExpr.annihilate(orbital)
    >>> a_dag = SqExpr.create(orbital)
    >>> str((a * a_dag).wick_vev().scalar_value())
    '1'
    """

    def __init__(
        self, /, coefficient: _Scalar | None = None, *, statistics: str = "fermion"
    ) -> None:
        """Construct a scalar multiple of the identity in the given statistics."""

    @staticmethod
    def create(orbital: Orbital, *, statistics: str = "fermion") -> SqExpr:
        """Construct the creation operator for one orbital.

        Parameters
        ----------
        orbital : Orbital
            Spin orbital of the ladder operator.
        statistics : {"fermion", "boson"}, optional
            Statistics of the ladder operators.

        Returns
        -------
        SqExpr
            One-term creation operator with unit coefficient.

        Examples
        --------
        >>> from symrs.quantum import Orbital, SqExpr
        >>> SqExpr.create(Orbital.concrete(0)).term_count
        1
        """

    @staticmethod
    def annihilate(orbital: Orbital, *, statistics: str = "fermion") -> SqExpr:
        """Construct the annihilation operator for one orbital.

        Parameters
        ----------
        orbital : Orbital
            Spin orbital of the ladder operator.
        statistics : {"fermion", "boson"}, optional
            Statistics of the ladder operators.

        Returns
        -------
        SqExpr
            One-term annihilation operator with unit coefficient.

        Examples
        --------
        >>> from symrs.quantum import Orbital, SqExpr
        >>> SqExpr.annihilate(Orbital.concrete(0)).term_count
        1
        """

    @property
    def is_zero(self) -> bool:
        """Test whether the operator polynomial has no nonzero terms."""

    @property
    def term_count(self) -> int:
        """Return the number of terms in the current representation."""

    def scalar_value(self, /) -> Expr | None:
        """Return the exact scalar coefficient, or ``None`` if operators or indexed factors remain."""

    def scale(self, /, coefficient: _Scalar) -> SqExpr:
        """Multiply all coefficients by an exact rational scalar.

        Parameters
        ----------
        coefficient : rational scalar
            Factor applied to every term.

        Returns
        -------
        SqExpr
            Scaled polynomial.
        """

    def __add__(self, value: SqExpr, /) -> SqExpr:
        """Add two operator polynomials with the same statistics."""

    def __radd__(self, value: SqExpr, /) -> SqExpr:
        """Add this polynomial to an operator polynomial with the same statistics."""

    def __sub__(self, value: SqExpr, /) -> SqExpr:
        """Subtract another operator polynomial with the same statistics."""

    def __rsub__(self, value: SqExpr, /) -> SqExpr:
        """Subtract this polynomial from the polynomial on the left."""

    def __mul__(self, value: SqExpr, /) -> SqExpr:
        """Multiply two operator polynomials in operand order."""

    def __rmul__(self, value: SqExpr, /) -> SqExpr:
        """Multiply the polynomial on the left by this polynomial on the right."""

    def normal_order(self, /, vacuum: str = "true") -> SqExpr:
        """Normal order the expression relative to the selected vacuum.

        The Wick contractions generated while reordering are retained.
        General-space ladders left uncontracted in the Fermi reference
        remain in formally reference-normal-ordered blocks.

        Parameters
        ----------
        vacuum : {"true", "fermi"}, optional
            Use the empty vacuum or the occupied-orbital Fermi reference.

        Returns
        -------
        SqExpr
            Reference-normal-ordered polynomial.

        Examples
        --------
        >>> from symrs.quantum import Orbital, SqExpr
        >>> i = Orbital.concrete(0)
        >>> product = SqExpr.annihilate(i) * SqExpr.create(i)
        >>> product.normal_order().term_count
        2
        """

    def wick_expand(self, /, vacuum: str = "true") -> SqExpr:
        """Expand the operator products into normal-ordered terms and contractions.

        Parameters
        ----------
        vacuum : {"true", "fermi"}, optional
            Use the empty vacuum or the occupied-orbital Fermi reference.

        Returns
        -------
        SqExpr
            Reference-normal-ordered polynomial including partial contractions.
        """

    def wick_vev(self, /, vacuum: str = "true") -> SqExpr:
        """Compute the vacuum expectation using complete Wick contractions.

        Parameters
        ----------
        vacuum : {"true", "fermi"}, optional
            Use the empty vacuum or the occupied-orbital Fermi reference.

        Returns
        -------
        SqExpr
            Expectation with no remaining ladder operators; indexed factors
            may still remain.

        Examples
        --------
        >>> from symrs.quantum import Orbital, SqExpr
        >>> orbital = Orbital.concrete(0)
        >>> a = SqExpr.annihilate(orbital)
        >>> a_dag = SqExpr.create(orbital)
        >>> str((a * a_dag).wick_vev().scalar_value())
        '1'
        """

    def canonicalize_contractions(self, /) -> SqExpr:
        """Eliminate summed equality constraints and combine equivalent index terms.

        Constraints on external indices and disconnected orbital dimension
        traces remain explicit. This step does not perform Wick contractions
        of raw ladder-operator words.

        Returns
        -------
        SqExpr
            Polynomial with canonicalized index contractions.
        """
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class SchriefferWolff:
    """Store perturbative generator and effective Hamiltonian coefficients.

    Use :func:`schrieffer_wolff` to compute the coefficients in the
    original eigenbasis.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> SchriefferWolff:
        """Disallow direct construction; use :func:`schrieffer_wolff`."""

    def generators(self, /) -> tuple[list[list[Expr]], list[list[Expr]]]:
        """Return the first- and second-order generator matrices.

        The block-diagonal parts vanish in the chosen gauge.
        """

    def effective(
        self, /
    ) -> tuple[list[list[Expr]], list[list[Expr]], list[list[Expr]], list[list[Expr]]]:
        """Return the effective Hamiltonian matrices in order zero through three."""

    @property
    def domain_conditions(self) -> list[tuple[str | None, list[Expr]]]:
        """Return guard pairs of predicate name and arguments.

        A name of ``None`` denotes a nonzero test on its sole argument.
        """

class CcsdSimilarity:
    """Project a coupled-cluster similarity transform for a Fermi reference.

    Use :func:`ccsd` to construct the transform.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> CcsdSimilarity:
        """Disallow direct construction; use :func:`ccsd`."""

    def reference(self, /) -> SqExpr:
        """Return the reference projection of the similarity transform."""

    def single(self, /, hole: Orbital, particle: Orbital) -> SqExpr:
        """Project onto a single excitation.

        Parameters
        ----------
        hole, particle : Orbital
            Occupied and virtual non-dummy orbitals, respectively.
        """

    def double(
        self, /, holes: tuple[Orbital, Orbital], particles: tuple[Orbital, Orbital]
    ) -> SqExpr:
        """Project onto a double excitation; swapping either pair flips the sign.

        Parameters
        ----------
        holes, particles : tuple of Orbital
            Ordered occupied and virtual pairs, respectively, with no dummy orbitals.
        """

class PauliString:
    """Represent a phased tensor product of Pauli operators.

    The first letter corresponds to qubit zero. Multiplication tracks
    the phase from multiplying Pauli operators on each qubit.

    Parameters
    ----------
    letters : str
        One of ``I``, ``X``, ``Y``, or ``Z`` per qubit.
    phase : {"1", "i", "-1", "-i"}, optional
        Overall multiplicative phase.

    Examples
    --------
    >>> from symrs.quantum import PauliString
    >>> product = PauliString("X") * PauliString("Y")
    >>> product.letters, product.phase
    ('Z', 'i')
    """

    def __init__(self, /, letters: str, phase: str = "1") -> None:
        """Construct a Pauli string from its letters and phase."""

    @property
    def letters(self) -> str:
        """Return the Pauli letters in increasing qubit index order."""

    @property
    def phase(self) -> str:
        """Return the overall phase as a string."""

    def __mul__(self, value: PauliString, /) -> PauliString:
        """Multiply two Pauli strings in operand order, retaining the phase."""

    def __rmul__(self, value: PauliString, /) -> PauliString:
        """Multiply the Pauli string on the left by this string on the right."""

    def commutes_with(self, /, other: PauliString) -> bool:
        """Test whether two Pauli strings commute, ignoring their global phases."""

    def conjugate(self, /, gate: str, qubit: int, target: int | None = None) -> PauliString:
        """Conjugate a Pauli string by a Clifford gate.

        Parameters
        ----------
        gate : str
            One-qubit ``h``, ``s``, ``sdg``, ``x``, ``y``, ``z`` or two-qubit
            ``cnot``, ``cz``, ``swap``.
        qubit : int
            Zero-based qubit index; the control for ``cnot``.
        target : int or None, optional
            Second qubit for a two-qubit gate; omit for a one-qubit gate.

        Returns
        -------
        PauliString
            Conjugated operator ``U P U†``, including its phase.

        Examples
        --------
        >>> from symrs.quantum import PauliString
        >>> PauliString("X").conjugate("h", 0).letters
        'Z'
        """
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self, /) -> str: ...

class PauliExpansion:
    """Represent a sparse, exact sum of phased Pauli strings.

    Use :func:`jordan_wigner` or :func:`bravyi_kitaev` to map a fermionic operator.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> PauliExpansion:
        """Disallow direct construction; encode a fermionic operator."""

    @property
    def qubit_count(self) -> int:
        """Return the number of qubits in the encoding."""

    def terms(self, /) -> list[tuple[PauliString, Expr]]:
        """Return ``(Pauli string, coefficient)`` pairs.

        Each coefficient multiplies the whole string, including its phase.
        """

class StabilizerTableau:
    """Represent a pure stabilizer state and evolve it with Clifford gates.

    The tableau starts in the all-zero computational basis state.
    Its generators are commuting phased Pauli strings with eigenvalue
    +1 on the represented state.

    Parameters
    ----------
    qubits : int
        Number of qubits.

    Examples
    --------
    >>> from symrs.quantum import PauliString, StabilizerTableau
    >>> state = StabilizerTableau(1)
    >>> state.apply("h", 0)
    >>> state.measurement(PauliString("X"))
    1
    >>> state.measurement(PauliString("Z")) is None
    True
    """

    def __init__(self, /, qubits: int) -> None:
        """Initialize a stabilizer tableau for the all-zero state."""

    @property
    def stabilizers(self) -> list[PauliString]:
        """Return the generators that stabilize the current state."""

    def apply(self, /, gate: str, qubit: int, target: int | None = None) -> None:
        """Apply a Clifford gate to the tableau in place.

        Parameters
        ----------
        gate : str
            One-qubit ``h``, ``s``, ``sdg``, ``x``, ``y``, ``z`` or two-qubit
            ``cnot``, ``cz``, ``swap``.
        qubit : int
            Zero-based qubit index; the control for ``cnot``.
        target : int or None, optional
            Second qubit for a two-qubit gate; omit for a one-qubit gate.

        Returns
        -------
        None
            The tableau is updated in place.
        """

    def measurement(self, /, observable: PauliString) -> int | None:
        """Determine a Pauli measurement outcome without collapsing the state.

        Parameters
        ----------
        observable : PauliString
            Hermitian Pauli string on the same register.

        Returns
        -------
        int or None
            +1 or -1 for a deterministic outcome, or ``None`` for
            equiprobable outcomes.
        """

class StabilizerCode:
    """Represent the common +1 eigenspace of commuting signed Pauli strings."""

    def __new__(cls, _unconstructible: NoReturn, /) -> StabilizerCode:
        """Disallow direct construction; use ``from_stabilizers`` or ``from_css``."""

    @staticmethod
    def from_stabilizers(qubits: int, generators: Sequence[PauliString]) -> StabilizerCode:
        """Construct the code from signed Pauli generators.

        Parameters
        ----------
        qubits : int
            Number of physical qubits.
        generators : sequence of PauliString
            Mutually commuting Hermitian strings on the physical qubits.
        """

    @staticmethod
    def from_css(
        qubits: int, x_checks: Sequence[Sequence[int]], z_checks: Sequence[Sequence[int]]
    ) -> StabilizerCode:
        """Construct a Calderbank-Shor-Steane code from binary checks.

        Parameters
        ----------
        qubits : int
            Number of physical qubits.
        x_checks, z_checks : sequence of sequence of int
            Binary X and Z parity-check rows, each with one entry per qubit.
        """

    @property
    def qubit_count(self) -> int:
        """Return the number of physical qubits."""

    @property
    def logical_qubit_count(self) -> int:
        """Return the number of encoded logical qubits."""

    @property
    def stabilizers(self) -> list[PauliString]:
        """Return an independent signed generator basis, not necessarily input generators."""

    @property
    def logical_pairs(self) -> list[tuple[PauliString, PauliString]]:
        """Return a logical ``(X, Z)`` representative pair for each encoded qubit."""

    def distance(self, /) -> int | None:
        """Return the minimum nontrivial logical Pauli weight.

        Return ``None`` if there are no encoded qubits. The search is
        exponential in the worst case.
        """

    def to_stim(self, /, basis: Literal["X", "Z"] = "Z") -> str:
        """Export a two-round noiseless Stim memory experiment.

        Parameters
        ----------
        basis : {"X", "Z"}, optional
            Logical memory basis.
        """

class Circuit:
    """Represent a time-ordered symbolic quantum circuit.

    Gates act in insertion order. Qubit zero is the least significant
    qubit in computational-basis indices. Rotation angles are exact
    expressions in radians.

    Parameters
    ----------
    qubits : int
        Number of qubits in the initially empty circuit.

    Examples
    --------
    >>> from symrs.quantum import Circuit
    >>> circuit = Circuit(1)
    >>> circuit.x(0)
    >>> [str(a) for a in circuit.statevector()]
    ['0', '1']
    """

    def _repr_svg_(self, /) -> str:
        """Return SVG for notebook display."""

    def __init__(self, /, qubits: int) -> None:
        """Construct an empty circuit on the specified register."""

    @property
    def qubit_count(self) -> int:
        """Return the number of qubits."""

    @property
    def gate_count(self) -> int:
        """Return the number of appended gates."""

    def h(self, /, qubit: int) -> None:
        """Append a Hadamard gate on the given qubit."""

    def x(self, /, qubit: int) -> None:
        """Append a Pauli X gate on the given qubit."""

    def y(self, /, qubit: int) -> None:
        """Append a Pauli Y gate on the given qubit."""

    def z(self, /, qubit: int) -> None:
        """Append a Pauli Z gate on the given qubit."""

    def cnot(self, /, control: int, target: int) -> None:
        """Append a controlled X gate."""

    def cz(self, /, control: int, target: int) -> None:
        """Append a controlled Z gate."""

    def rx(self, /, qubit: int, angle: _Scalar) -> None:
        """Append a rotation about the X axis.

        Parameters
        ----------
        qubit : int
            Zero-based qubit index.
        angle : Expr, str, int or fractions.Fraction
            Real angle in radians.

        Returns
        -------
        None
            The gate is appended in place.
        """

    def ry(self, /, qubit: int, angle: _Scalar) -> None:
        """Append a rotation about the Y axis.

        Parameters
        ----------
        qubit : int
            Zero-based qubit index.
        angle : Expr, str, int or fractions.Fraction
            Real angle in radians.

        Returns
        -------
        None
            The gate is appended in place.
        """

    def rz(self, /, qubit: int, angle: _Scalar) -> None:
        """Append a rotation about the Z axis.

        Parameters
        ----------
        qubit : int
            Zero-based qubit index.
        angle : Expr, str, int or fractions.Fraction
            Real angle in radians.

        Returns
        -------
        None
            The gate is appended in place.
        """

    def phase(self, /, qubit: int, angle: _Scalar) -> None:
        """Append a phase gate that multiplies the one-state by ``exp(i*angle)``.

        Parameters
        ----------
        qubit : int
            Zero-based qubit index.
        angle : Expr, str, int or fractions.Fraction
            Real angle in radians.

        Returns
        -------
        None
            The gate is appended in place.
        """

    def crz(self, /, control: int, target: int, angle: _Scalar) -> None:
        """Append a controlled Z rotation.

        Parameters
        ----------
        control, target : int
            Distinct zero-based indices for the control and target qubits.
        angle : Expr, str, int or fractions.Fraction
            Real angle in radians.

        Returns
        -------
        None
            The gate is appended in place.
        """

    def add_global_phase(self, /, angle: _Scalar) -> None:
        """Accumulate a global phase angle on the circuit in place.

        Parameters
        ----------
        angle : Expr, str, int or fractions.Fraction
            Real angle in radians.

        Returns
        -------
        None
            The circuit phase is updated by the supplied angle.
        """

    def simplify(self, /) -> Circuit:
        """Return a simplified circuit without modifying this one."""

    def to_zx(self, /) -> ZxDiagram:
        """Convert the circuit to a ZX diagram."""

    def statevector(self, /) -> list[Expr]:
        """Evolve the all-zero state and return exact amplitudes in computational-basis order."""

    def unitary(self, /) -> list[list[Expr]]:
        """Return the exact circuit matrix in computational-basis order."""

    def expectation(self, /, observable: Sequence[Sequence[_Scalar]]) -> Expr:
        """Evaluate the operator expectation in the circuit output state.

        Parameters
        ----------
        observable : sequence of sequences of scalar
            Square operator matrix in computational-basis order.

        Returns
        -------
        Expr
            Exact expectation after applying the circuit to the all-zero state.

        Examples
        --------
        >>> from symrs.quantum import Circuit
        >>> circuit = Circuit(1)
        >>> circuit.x(0)
        >>> str(circuit.expectation([[1, 0], [0, -1]]))
        '-1'
        """

    def parameter_shift_gradient(
        self, /, observable: Sequence[Sequence[_Scalar]], variable: _SymbolLike
    ) -> Expr:
        """Differentiate an exact expectation by shifting gate angles.

        Each occurrence of a gate angle that depends on the variable
        contributes separately, with the chain rule for symbolic angles.

        Parameters
        ----------
        observable : sequence of sequences of scalar
            Square operator matrix in computational-basis order.
        variable : Expr or str
            Differentiation symbol. The observable must not depend on it.

        Returns
        -------
        Expr
            Analytic derivative of the circuit expectation.

        Examples
        --------
        >>> from symrs.quantum import Circuit
        >>> circuit = Circuit(1)
        >>> circuit.ry(0, "theta")
        >>> str(circuit.parameter_shift_gradient([[1, 0], [0, -1]], "theta"))
        '-sin(theta)'
        """

    def to_openqasm3(self, /) -> str:
        """Export the circuit as straight-line OpenQASM 3.0."""

    @staticmethod
    def from_openqasm3(source: str) -> Circuit:
        """Import supported unitary gates from OpenQASM 3 or 2.

        Notes
        -----
        Measurements and classical control flow are unsupported.
        """

    def to_stim(self, /) -> str:
        """Export Clifford gates to Stim, ignoring global phase."""

class ZxDiagram:
    """Represent an exact ZX-calculus diagram obtained from a circuit.

    Construct diagrams from circuits with ``from_circuit`` or ``Circuit.to_zx``,
    or from PyZX graphs with ``from_pyzx_json``.
    Its graph can be simplified by rewrite rules, then contracted to
    an exact matrix.

    Examples
    --------
    >>> from symrs.quantum import Circuit
    >>> circuit = Circuit(1)
    >>> circuit.x(0)
    >>> diagram = circuit.to_zx()
    >>> [[str(x) for x in row] for row in diagram.to_matrix()]
    [['0', '1'], ['1', '0']]
    """

    def _repr_svg_(self, /) -> str:
        """Return SVG for notebook display."""

    def __new__(cls, _unconstructible: NoReturn, /) -> ZxDiagram:
        """Disallow direct construction; convert a circuit to a ZX diagram."""

    @staticmethod
    def from_circuit(circuit: Circuit) -> ZxDiagram:
        """Translate a circuit into a ZX diagram.

        Parameters
        ----------
        circuit : Circuit
            Symbolic circuit to translate.

        Returns
        -------
        ZxDiagram
            ZX representation of the circuit.

        Examples
        --------
        >>> from symrs.quantum import Circuit, ZxDiagram
        >>> circuit = Circuit(1)
        >>> str(ZxDiagram.from_circuit(circuit).to_matrix()[0][0])
        '1'
        """

    def simplify(self, /, max_steps: int | None = None) -> int:
        """Rewrite the diagram in place.

        A failed rewrite leaves the original diagram unchanged.

        Parameters
        ----------
        max_steps : int or None, optional
            Rewrite-step budget. ``None`` uses the native default budget.

        Returns
        -------
        int
            Number of rewrites applied.
        """

    def simplify_zx(self, /, max_steps: int = 100) -> int:
        """Rewrite the diagram in place.

        A failed rewrite leaves the original diagram unchanged.

        Parameters
        ----------
        max_steps : int, optional
            Rewrite-step budget, defaulting to 100.

        Returns
        -------
        int
            Number of rewrites applied.
        """

    def to_matrix(self, /) -> list[list[Expr]]:
        """Contract the diagram to an exact computational-basis matrix."""

    def t_count(self, /) -> int:
        """Count spiders with phases that are odd multiples of pi/4.

        This diagram cost excludes the global phase. All spider phases must
        be exact multiples of pi/4.
        """

    def clifford_t_tensor_eq(self, /, rhs: ZxDiagram) -> bool:
        """Compare ordered Clifford+T boundary tensors, including global scalars.

        Parameters
        ----------
        rhs : ZxDiagram
            Diagram to compare against this one.
        """

    def optimize_t_count(self, /, max_steps: int = 100) -> ZxTCountOptimization:
        """Rewrite in place without increasing the diagram T-count.

        A failed rewrite or tensor certification leaves the diagram unchanged.
        The optimizer does not guarantee a global minimum.

        Parameters
        ----------
        max_steps : int, optional
            Rewrite-step budget, defaulting to 100.

        Returns
        -------
        ZxTCountOptimization
            Certified cost before and after the rewrite, and the step count.
        """

    def to_pyzx_json(self, /) -> str:
        """Export a PyZX-compatible Quantomatic graph with its scalar."""

    @staticmethod
    def from_pyzx_json(json: str) -> ZxDiagram:
        """Import a PyZX graph with ordered ports and exact rational multiples of pi."""

class ZxTCountOptimization:
    """Record a certified non-increasing change in ZX diagram T-count."""

    def __new__(cls, _unconstructible: NoReturn, /) -> ZxTCountOptimization:
        """Disallow direct construction; use ``ZxDiagram.optimize_t_count``."""

    @property
    def t_before(self) -> int:
        """Return the T-count before optimization."""

    @property
    def t_after(self) -> int:
        """Return the T-count after optimization."""

    @property
    def rewrite_steps(self) -> int:
        """Return the number of applied rewrite steps."""

class DensityMatrix:
    """Represent a normalized quantum state with exact matrix entries.

    A density matrix is positive semidefinite with unit trace. Use
    ``from_pure`` to form a pure-state projector or ``werner`` for a
    mixture of a singlet and the maximally mixed two-qubit state.

    Examples
    --------
    >>> from symrs.quantum import DensityMatrix
    >>> state = DensityMatrix.werner(1)
    >>> str(state.purity())
    '1'
    >>> str(state.partial_trace([2, 2], [1]).purity())
    '1/2'
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __new__(cls, _unconstructible: NoReturn, /) -> DensityMatrix:
        """Disallow direct construction; use a density-matrix factory."""

    @staticmethod
    def from_pure(
        real: Sequence[_Scalar], imaginary: Sequence[_Scalar] | None = None
    ) -> DensityMatrix:
        """Form the projector of a normalized pure-state vector.

        Parameters
        ----------
        real : sequence of scalar
            Real amplitudes in computational-basis order.
        imaginary : sequence of scalar or None, optional
            Imaginary amplitudes of the same length, or all zero if omitted.
            The combined squared norm must be exactly one.

        Returns
        -------
        DensityMatrix
            Rank-one projector onto the supplied state.

        Examples
        --------
        >>> from symrs.quantum import DensityMatrix
        >>> state = DensityMatrix.from_pure([0, 1])
        >>> str(state.entry(1, 1)[0])
        '1'
        """

    @staticmethod
    def werner(p: _Scalar) -> DensityMatrix:
        """Construct a two-qubit Werner state.

        Parameters
        ----------
        p : Expr, str, int or fractions.Fraction
            Probability in [0, 1] assigned to the singlet, the antisymmetric
            combination of the basis states 01 and 10.

        Returns
        -------
        DensityMatrix
            Mixture of the singlet projector with weight ``p`` and the
            maximally mixed state with weight ``1 - p``.

        Examples
        --------
        >>> from symrs.quantum import DensityMatrix
        >>> str(DensityMatrix.werner(0).purity())
        '1/4'
        """

    @property
    def dimension(self) -> int:
        """Return the dimension of the state space."""

    def entry(self, /, row: int, column: int) -> tuple[Expr, Expr]:
        """Read a computational-basis density matrix entry.

        Parameters
        ----------
        row, column : int
            Zero-based row and column in computational-basis order.

        Returns
        -------
        tuple[Expr, Expr]
            Exact real and imaginary parts, with state domain conditions.
        """

    def partial_trace(
        self, /, dimensions: Sequence[int], traced: Sequence[int]
    ) -> DensityMatrix:
        """Trace out the specified subsystems.

        The leftmost subsystem is most significant and the retained
        subsystems keep their order.

        Parameters
        ----------
        dimensions : sequence of int
            Dimensions of all subsystems in order; their product must match
            the dimension of the state.
        traced : sequence of int
            Zero-based subsystem indices to remove.

        Returns
        -------
        DensityMatrix
            Reduced state, of dimension one if all subsystems are traced.

        Examples
        --------
        >>> from symrs.quantum import DensityMatrix
        >>> state = DensityMatrix.from_pure([1, 0, 0, 0])
        >>> state.partial_trace([2, 2], [0]).dimension
        2
        """

    def apply_channel(self, /, channel: KrausMap) -> DensityMatrix:
        """Apply a certified trace-preserving Kraus map to this state.

        Parameters
        ----------
        channel : KrausMap
            Map with compatible input dimension and certified trace preservation.

        Returns
        -------
        DensityMatrix
            Output state on the channel output space.
        """

    def purity(self, /) -> Expr:
        """Return the exact trace of the squared density matrix."""

class KrausMap:
    """Represent a completely positive map by its Kraus operators.

    The map acts on a density matrix by summing ``K rho K†`` over
    its Kraus operators. Operators can be rectangular. Applying the
    map to a normalized state requires certified trace preservation.

    Parameters
    ----------
    operators : sequence of pairs
        Pairs of exact real and imaginary matrices, one pair for each
        Kraus operator. All operators share the same rectangular shape.

    Examples
    --------
    >>> from symrs.quantum import DensityMatrix, KrausMap
    >>> channel = KrausMap.amplitude_damping(1)
    >>> state = DensityMatrix.from_pure([0, 1])
    >>> str(channel.apply(state).entry(0, 0)[0])
    '1'
    """

    def __init__(
        self,
        /,
        operators: Sequence[tuple[Sequence[Sequence[_Scalar]], Sequence[Sequence[_Scalar]]]],
    ) -> None:
        """Construct a completely positive map from Kraus operators."""

    @staticmethod
    def depolarizing(p: _Scalar) -> KrausMap:
        """Construct a qubit depolarizing channel.

        Parameters
        ----------
        p : Expr, str, int or fractions.Fraction
            Probability in [0, 1].

        Returns
        -------
        KrausMap
            Replace the input by the maximally mixed state with probability
            ``p``, otherwise leave it unchanged.

        Examples
        --------
        >>> from symrs.quantum import DensityMatrix, KrausMap
        >>> state = DensityMatrix.from_pure([1, 0])
        >>> str(KrausMap.depolarizing(1).apply(state).purity())
        '1/2'
        """

    @staticmethod
    def dephasing(p: _Scalar) -> KrausMap:
        """Construct a qubit dephasing channel.

        Parameters
        ----------
        p : Expr, str, int or fractions.Fraction
            Probability in [0, 1].

        Returns
        -------
        KrausMap
            Delete the off-diagonal entries in the computational basis with
            probability ``p``, otherwise leave the input unchanged.

        Examples
        --------
        >>> from symrs.quantum import KrausMap
        >>> KrausMap.dephasing(0).is_trace_preserving()
        True
        """

    @staticmethod
    def amplitude_damping(p: _Scalar) -> KrausMap:
        """Construct a qubit amplitude-damping channel.

        Parameters
        ----------
        p : Expr, str, int or fractions.Fraction
            Probability in [0, 1].

        Returns
        -------
        KrausMap
            Damp the excited basis state ``|1>`` to ``|0>`` with probability
            ``p``; the ground state is unchanged.

        Examples
        --------
        >>> from symrs.quantum import KrausMap
        >>> KrausMap.amplitude_damping(0).is_trace_preserving()
        True
        """

    @staticmethod
    def bit_flip(p: _Scalar) -> KrausMap:
        """Construct a qubit bit-flip channel.

        Parameters
        ----------
        p : Expr, str, int or fractions.Fraction
            Probability in [0, 1].

        Returns
        -------
        KrausMap
            Apply Pauli X with probability ``p``, otherwise do nothing.

        Examples
        --------
        >>> from symrs.quantum import KrausMap
        >>> KrausMap.bit_flip(0).is_trace_preserving()
        True
        """

    @staticmethod
    def phase_flip(p: _Scalar) -> KrausMap:
        """Construct a qubit phase-flip channel.

        Parameters
        ----------
        p : Expr, str, int or fractions.Fraction
            Probability in [0, 1].

        Returns
        -------
        KrausMap
            Apply Pauli Z with probability ``p``, otherwise do nothing.

        Examples
        --------
        >>> from symrs.quantum import KrausMap
        >>> KrausMap.phase_flip(0).is_trace_preserving()
        True
        """

    def is_trace_preserving(self, /) -> bool | None:
        """Check whether the sum of ``K† K`` equals the input-space identity.

        Returns
        -------
        bool or None
            True when equality is certified, False for a known mismatch,
            and ``None`` when the exact check cannot decide.
        """

    def apply(self, /, state: DensityMatrix) -> DensityMatrix:
        """Apply the certified trace-preserving map to a density matrix.

        Parameters
        ----------
        state : DensityMatrix
            Normalized state on the map input space.

        Returns
        -------
        DensityMatrix
            Exact output state.
        """

class SymbolicLindbladian:
    """Construct an exact symbolic Lindblad generator with unit jump rates.

    The Hamiltonian must be certified Hermitian under the construction
    assumptions. Returned expressions carry the matrix-wide domain conditions.

    Parameters
    ----------
    hamiltonian : sequence of sequence of Expr or str or int or Fraction
        Square Hamiltonian in row-major order.
    jumps : sequence of matrices
        Jump matrices of the same shape as the Hamiltonian.
    assumptions : Assumptions or None, optional
        Scoped facts used to establish Hermiticity and simplify the generator.
    """

    def __init__(
        self,
        /,
        hamiltonian: Sequence[Sequence[_Scalar]],
        jumps: Sequence[Sequence[Sequence[_Scalar]]],
        assumptions: _Assumptions | None = None,
    ) -> None:
        """Build the generator from the Hamiltonian and unit-rate jumps."""

    @staticmethod
    def with_rates(
        hamiltonian: Sequence[Sequence[_Scalar]],
        jumps: Sequence[tuple[_Scalar, Sequence[Sequence[_Scalar]]]],
        assumptions: _Assumptions | None = None,
    ) -> SymbolicLindbladian:
        """Construct a generator with rates multiplying the jump dissipators.

        Parameters
        ----------
        hamiltonian : matrix
            Square Hermitian Hamiltonian in row-major order.
        jumps : sequence of tuple
            ``(rate, jump matrix)`` pairs. A nonrational rate adds a domain
            condition requiring it to be real and nonnegative.
        assumptions : Assumptions or None, optional
            Scoped facts used to establish Hermiticity and simplify the generator.
        """

    def superoperator(self, /) -> list[list[Expr]]:
        """Return the Liouville matrix, flattening operator entries in row-major order."""

    def apply(self, /, operator: Sequence[Sequence[_Scalar]]) -> list[list[Expr]]:
        """Apply the generator to an operator of the same shape as the Hamiltonian."""

    def steady_state(self, /) -> list[list[Expr]]:
        """Return the unique symbolic trace-one steady-state density matrix."""

_ExactLindbladInput = Sequence[Sequence[_Scalar | tuple[_Scalar, _Scalar]]]
_ExactLindbladRows = list[list[tuple[Expr, Expr]]]

class ExactLindbladian:
    """Construct a Lindblad generator over complex rationals with unit jump rates.

    Matrix entries are unconditional exact rational scalars or
    ``(real, imaginary)`` tuples of such scalars. Returned matrices always
    use pairs of exact expressions.

    Parameters
    ----------
    hamiltonian : matrix
        Square Hermitian Hamiltonian in row-major order.
    jumps : sequence of matrices
        Jump matrices of the same shape as the Hamiltonian.
    """

    def __init__(
        self, /, hamiltonian: _ExactLindbladInput, jumps: Sequence[_ExactLindbladInput]
    ) -> None:
        """Build the generator from exact matrices and unit-rate jumps."""

    @staticmethod
    def with_rates(
        hamiltonian: _ExactLindbladInput,
        jumps: Sequence[tuple[_Scalar, _ExactLindbladInput]],
    ) -> ExactLindbladian:
        """Construct a generator with nonnegative exact rational rates.

        Parameters
        ----------
        hamiltonian : matrix
            Square Hermitian Hamiltonian in row-major order.
        jumps : sequence of tuple
            ``(rate, jump matrix)`` pairs; each rate multiplies its dissipator.
        """

    def superoperator(self, /) -> _ExactLindbladRows:
        """Return the Liouville matrix, flattening operator entries in row-major order."""

    def apply(self, /, operator: _ExactLindbladInput) -> _ExactLindbladRows:
        """Apply the generator to an operator of the same shape as the Hamiltonian."""

    def steady_state(
        self, /
    ) -> (
        tuple[Literal["unique"], _ExactLindbladRows]
        | tuple[Literal["non_unique"], int]
        | tuple[Literal["inconsistent"], None]
    ):
        """Solve the stationary equations with trace one, without testing positivity.

        Returns
        -------
        tuple
            ``("unique", rows)``, ``("non_unique", free_parameter_count)``,
            or ``("inconsistent", None)``. Free parameters are complex.
        """

class NpaMatrix:
    """Construct a symbolic moment matrix for the NPA hierarchy.

    This is the Navascues-Pironio-Acin relaxation in the basis of
    products of dichotomic observables. Alice and Bob have separate
    settings and their operators commute across parties.

    Parameters
    ----------
    level : {"1", "1+AB", "2"}, optional
        Level of the NPA hierarchy, defaulting to ``"1+AB"``.
    alice_settings, bob_settings : int, optional
        Number of dichotomic settings for each party, defaulting to two.

    Examples
    --------
    >>> from symrs.quantum import NpaMatrix
    >>> matrix = NpaMatrix.for_chsh("1")
    >>> matrix.dimension
    5
    """

    def __init__(
        self, /, level: str = "1+AB", alice_settings: int = 2, bob_settings: int = 2
    ) -> None:
        """Build the moment matrix basis for the specified hierarchy level and settings."""

    @staticmethod
    def for_chsh(level: str = "1+AB") -> NpaMatrix:
        """Construct the hierarchy matrix for two CHSH settings per party.

        Parameters
        ----------
        level : {"1", "1+AB", "2"}, optional
            Level of the NPA hierarchy, defaulting to ``"1+AB"``.

        Returns
        -------
        NpaMatrix
            The matrix model for the CHSH scenario.

        Examples
        --------
        >>> from symrs.quantum import NpaMatrix
        >>> NpaMatrix.for_chsh().dimension
        9
        """

    @property
    def dimension(self) -> int:
        """Return the number of moment matrix rows or columns."""

    def symbolic_matrix(self, /, prefix: str = "m") -> list[list[Expr]]:
        """Return the moment matrix as exact symbolic rows.

        Parameters
        ----------
        prefix : str, optional
            Prefix for symbols representing independent real moment coordinates.

        Returns
        -------
        list[list[Expr]]
            Hermitian matrix with the identity-word moment normalized to one.

        Examples
        --------
        >>> from symrs.quantum import NpaMatrix
        >>> str(NpaMatrix.for_chsh("1").symbolic_matrix()[0][0])
        '1'
        """

class SdpProblem:
    """Minimize a linear objective over real positive semidefinite matrices.

    Parameters
    ----------
    dimension : int
        Number of rows or columns of the matrix variable.
    objective : sequence of float
        Symmetric objective matrix as flat row-major coefficients.
    constraints : sequence of tuple
        ``(coefficients, target)`` pairs for Frobenius inner-product
        equalities, with symmetric matrices in the same row-major layout.
    """

    def __init__(
        self,
        /,
        dimension: int,
        objective: Sequence[float],
        constraints: Sequence[tuple[Sequence[float], float]],
    ) -> None:
        """Build a dense semidefinite program with linear equality constraints."""

    def solve(self, /, tolerance: float = 1e-8, max_iterations: int = 200) -> SdpSolution:
        """Compute numerical primal and dual witnesses.

        This solver does not certify infeasibility or unboundedness.

        Parameters
        ----------
        tolerance : float, optional
            Absolute tolerance on residuals, duality gap and complementarity.
        max_iterations : int, optional
            Positive limit on solver updates, defaulting to 200.
        """

    def to_sdpa_sparse(self, /) -> str:
        """Export the semidefinite program as SDPA sparse problem text."""

    @staticmethod
    def from_sdpa_sparse(text: str) -> SdpProblem:
        """Read a semidefinite program from SDPA sparse problem text."""

class SdpSolution:
    """Store numerical primal and dual witnesses and convergence diagnostics."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SdpSolution:
        """Disallow direct construction; solve an SDP or an NPA relaxation."""

    @property
    def dimension(self) -> int:
        """Return the number of primal or slack matrix rows or columns."""

    @property
    def primal(self) -> list[float]:
        """Return the primal matrix as a flat row-major list."""

    @property
    def dual(self) -> list[float]:
        """Return the equality-constraint multipliers."""

    @property
    def slack(self) -> list[float]:
        """Return the dual slack matrix as a flat row-major list."""

    @property
    def primal_objective(self) -> float:
        """Return the primal objective in the minimization convention."""

    @property
    def dual_objective(self) -> float:
        """Return the dual objective in the minimization convention."""

    @property
    def duality_gap(self) -> float:
        """Return the absolute difference between the two objectives."""

    @property
    def primal_residual(self) -> float:
        """Return the Euclidean norm of the primal equality residual."""

    @property
    def dual_residual(self) -> float:
        """Return the Frobenius norm of the dual feasibility residual."""

    @property
    def iterations(self) -> int:
        """Return the number of solver updates performed."""

class SdpaSolution:
    """Numerical SDPA report translated to SymRS minimization conventions.

    Notes
    -----
    Parsing an optimal report does not certify its numerical witnesses.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> SdpaSolution: ...

    @property
    def dimension(self) -> int:
        """Dimension of the primal and slack matrices."""

    @property
    def primal(self) -> list[float]:
        """Flattened row-major primal matrix."""

    @property
    def dual(self) -> list[float]:
        """Dual multiplier vector."""

    @property
    def slack(self) -> list[float]:
        """Flattened row-major dual slack matrix."""

    @property
    def primal_objective(self) -> float:
        """Primal objective in the SymRS minimization convention."""

    @property
    def dual_objective(self) -> float:
        """Dual objective in the SymRS minimization convention."""

    @property
    def duality_gap(self) -> float: ...
    @property
    def primal_feasibility_error(self) -> float: ...
    @property
    def dual_feasibility_error(self) -> float: ...
    @property
    def iterations(self) -> int: ...

_BellFunctional = Sequence[tuple[Sequence[tuple[Literal["A", "B"], int]], float]]
_BellTerms = list[tuple[list[tuple[Literal["A", "B"], int]], float]]

class _QuantumModule(Protocol):
    """Describe the native quantum algebra and information namespace."""

    Orbital: type[_types.Orbital]
    SqExpr: type[_types.SqExpr]
    PauliString: type[_types.PauliString]
    StabilizerTableau: type[_types.StabilizerTableau]
    Circuit: type[_types.Circuit]
    ZxDiagram: type[_types.ZxDiagram]
    DensityMatrix: type[_types.DensityMatrix]
    KrausMap: type[_types.KrausMap]
    NpaMatrix: type[_types.NpaMatrix]
    PauliExpansion: type[_types.PauliExpansion]
    SchriefferWolff: type[_types.SchriefferWolff]
    CcsdSimilarity: type[_types.CcsdSimilarity]
    StabilizerCode: type[_types.StabilizerCode]
    ZxTCountOptimization: type[_types.ZxTCountOptimization]
    SymbolicLindbladian: type[_types.SymbolicLindbladian]
    ExactLindbladian: type[_types.ExactLindbladian]
    SdpProblem: type[_types.SdpProblem]
    SdpSolution: type[_types.SdpSolution]
    SdpaSolution: type[_types.SdpaSolution]
    def bch(
        self, /, a: _SymbolLike, b: _SymbolLike, order: int, *, steps: int = 1_000_000
    ) -> list[tuple[list[str], Expr]]:
        """Return right-nested commutators and coefficients of a truncated BCH expansion."""

    def magnus(self, /, order: int) -> list[tuple[list[int], Expr]]:
        """Return indexed time-dependent commutators and coefficients of the Magnus integrands."""

    def hausdorff(
        self, /, h: _types.SqExpr, t: _types.SqExpr, order: int, vacuum: str = "true"
    ) -> _types.SqExpr:
        """Expand a similarity transform and normal order the result."""

    def jordan_wigner(self, /, expr: _types.SqExpr, qubits: int) -> _types.PauliExpansion:
        """Map fermionic words with concrete orbitals to occupation qubits."""

    def bravyi_kitaev(self, /, expr: _types.SqExpr, qubits: int) -> _types.PauliExpansion:
        """Map fermionic words with concrete orbitals to Fenwick-parity qubits."""

    def schrieffer_wolff(
        self, /, energies: Sequence[_Scalar], v: Sequence[Sequence[_Scalar]], blocks: Sequence[int]
    ) -> _types.SchriefferWolff:
        """Block-diagonalize ``diag(energies) + lambda * v`` through third order.

        Parameters
        ----------
        energies : sequence of scalars
            Unperturbed energies in the original eigenbasis.
        v : sequence of sequence of scalars
            Perturbation matrix in that basis.
        blocks : sequence of int
            Block label per eigenstate; equal labels form a block.
        """

    def ccsd(self, /, h: _types.SqExpr, t: _types.SqExpr) -> _types.CcsdSimilarity:
        """Compute the Fermi-reference transform ``exp(-t) h exp(t)``.

        Parameters
        ----------
        h : SqExpr
            Hamiltonian with at most two-body terms.
        t : SqExpr
            Pure single and double excitations.
        """

    def wigner_3j(self, /, twice_j: Sequence[int], twice_m: Sequence[int]) -> Expr:
        """Evaluate a Wigner 3j symbol from doubled quantum numbers."""

    def clebsch_gordan(
        self, /, twice_j: Sequence[_Scalar], twice_m: Sequence[_Scalar]
    ) -> Expr:
        """Evaluate a Clebsch-Gordan coefficient from doubled quantum numbers (numeric or symbolic spin-half)."""

    def wigner_6j(self, /, rows: Sequence[Sequence[int]]) -> Expr:
        """Evaluate a Wigner 6j symbol from doubled angular momenta."""

    def wigner_9j(self, /, rows: Sequence[Sequence[int]]) -> Expr:
        """Evaluate a Wigner 9j symbol from doubled angular momenta."""

    def bb84_key_rate(self, /, qber: _Scalar) -> Expr:
        """Return the unclipped asymptotic BB84 secret fraction."""

    def six_state_key_rate(self, /, qber: _Scalar) -> Expr:
        """Return the unclipped asymptotic six-state secret fraction."""

    def e91_key_rate(self, /, qber: _Scalar, chsh_score: _Scalar) -> Expr:
        """Return the unclipped CHSH-based E91 secret fraction."""

    def decoy_state_bounds(
        self,
        /,
        signal: tuple[_Scalar, _Scalar, _Scalar],
        weak: tuple[_Scalar, _Scalar, _Scalar],
        vacuum_yield: _Scalar,
        sifting_factor: _Scalar,
        error_correction: _Scalar,
    ) -> tuple[Expr, Expr, Expr, Expr]:
        """Return single-photon bounds and an unclipped asymptotic BB84 rate."""

    def cv_qkd_holevo(
        self, /, a: _Scalar, b: _Scalar, c_q: _Scalar, c_p: _Scalar, quadrature: str = "q"
    ) -> Expr:
        """Return Holevo information for Bob's ideal homodyne measurement."""

    def solve_npa_bound(
        self,
        /,
        moments: _types.NpaMatrix,
        terms: _BellFunctional,
        tolerance: float = 1e-8,
        max_iterations: int = 200,
    ) -> _types.SdpSolution:
        """Maximize a real Bell functional on an NPA relaxation.

        Each term is a ``(word, weight)`` pair with zero-based observable
        settings. Negate the dual objective for the approximate upper bound.
        """

    def solve_npa_bound_with_constraints(
        self,
        /,
        moments: _types.NpaMatrix,
        terms: _BellFunctional,
        observations: Sequence[tuple[_BellFunctional, float]],
        tolerance: float = 1e-8,
        max_iterations: int = 200,
    ) -> _types.SdpSolution:
        """Maximize a real Bell functional with additional linear equalities.

        Each observation is a ``(terms, target)`` pair in the same word format
        as ``solve_npa_bound``. Negate the dual objective for the bound estimate.
        """

    def npa_to_sdpa_sparse(
        self,
        /,
        moments: _types.NpaMatrix,
        terms: _BellFunctional,
        constraints: Sequence[tuple[_BellFunctional, float]] = ...,
    ) -> str:
        """Export an NPA relaxation as an SDPA sparse minimization problem.

        Notes
        -----
        The minimized objective is the negative of the Bell value.
        """

    def parse_sdpa_solution(self, /, text: str) -> _types.SdpaSolution:
        """Read a ``pdOPT`` report without certifying the reported solution."""

    def tilted_chsh_terms(self, /, tilt: float) -> _BellTerms:
        """Return weighted moment words for ``tilt * <A0> + CHSH``."""

    def i3322_terms(self, /) -> _BellTerms:
        """Return weighted moment words for I3322, including the empty-word constant."""

    def verify_tsirelson_sos(self, /) -> bool:
        """Verify the exact sum-of-squares certificate for the Tsirelson bound."""

class RealFormula:
    """Represent a first-order polynomial formula over the real numbers.

    Build atoms from rational polynomial comparisons, combine them with
    Boolean connectives, and bind variables with ``exists`` or ``forall``.
    Evaluate a quantifier-free formula at exact coordinates or decide a
    closed sentence.

    Examples
    --------
    >>> from symrs.real_geometry import RealFormula
    >>> equation = RealFormula.eq("x^2", 2)
    >>> RealFormula.exists("x", equation).decide().is_true
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> RealFormula:
        """Use the static atom, comparison, or connective constructors to obtain a RealFormula."""

    def __str__(self, /) -> str: ...
    def __repr__(self, /) -> str: ...
    def to_latex(self, /) -> str:
        """Return the LaTeX representation of this real formula."""

    @staticmethod
    def atom(polynomial: _Scalar, relation: str) -> RealFormula:
        """Compare a rational polynomial to zero.

        Parameters
        ----------
        polynomial : Expr, str, int or Fraction
            Rational polynomial to compare with zero.
        relation : str
            One of ``"=="``, ``"!="``, ``"<"``, ``"<="``, ``">"``, or ``">="``.

        Returns
        -------
        RealFormula
            Atomic polynomial comparison.

        Examples
        --------
        >>> from symrs.real_geometry import RealFormula
        >>> RealFormula.atom("x^2 - 2", "<").evaluate({"x": 1})
        True
        """

    @staticmethod
    def eq(lhs: _Scalar, rhs: _Scalar = 0) -> RealFormula:
        """Form an equality of rational polynomials.

        Parameters
        ----------
        lhs : Expr, str, int or Fraction
            Polynomial expression on the left.
        rhs : Expr, str, int or Fraction, optional
            Polynomial expression on the right, defaulting to zero.

        Returns
        -------
        RealFormula
            An atom comparing the two exact polynomial expressions.
        """

    @staticmethod
    def ne(lhs: _Scalar, rhs: _Scalar = 0) -> RealFormula:
        """Form an inequality asserting that two rational polynomials differ.

        Parameters
        ----------
        lhs : Expr, str, int or Fraction
            Polynomial expression on the left.
        rhs : Expr, str, int or Fraction, optional
            Polynomial expression on the right, defaulting to zero.

        Returns
        -------
        RealFormula
            An atom comparing the two exact polynomial expressions.
        """

    @staticmethod
    def lt(lhs: _Scalar, rhs: _Scalar = 0) -> RealFormula:
        """Assert that the left polynomial is strictly less than the right.

        Parameters
        ----------
        lhs : Expr, str, int or Fraction
            Polynomial expression on the left.
        rhs : Expr, str, int or Fraction, optional
            Polynomial expression on the right, defaulting to zero.

        Returns
        -------
        RealFormula
            An atom comparing the two exact polynomial expressions.
        """

    @staticmethod
    def le(lhs: _Scalar, rhs: _Scalar = 0) -> RealFormula:
        """Assert that the left polynomial is at most the right.

        Parameters
        ----------
        lhs : Expr, str, int or Fraction
            Polynomial expression on the left.
        rhs : Expr, str, int or Fraction, optional
            Polynomial expression on the right, defaulting to zero.

        Returns
        -------
        RealFormula
            An atom comparing the two exact polynomial expressions.
        """

    @staticmethod
    def gt(lhs: _Scalar, rhs: _Scalar = 0) -> RealFormula:
        """Assert that the left polynomial is strictly greater than the right.

        Parameters
        ----------
        lhs : Expr, str, int or Fraction
            Polynomial expression on the left.
        rhs : Expr, str, int or Fraction, optional
            Polynomial expression on the right, defaulting to zero.

        Returns
        -------
        RealFormula
            An atom comparing the two exact polynomial expressions.
        """

    @staticmethod
    def ge(lhs: _Scalar, rhs: _Scalar = 0) -> RealFormula:
        """Assert that the left polynomial is at least the right.

        Parameters
        ----------
        lhs : Expr, str, int or Fraction
            Polynomial expression on the left.
        rhs : Expr, str, int or Fraction, optional
            Polynomial expression on the right, defaulting to zero.

        Returns
        -------
        RealFormula
            An atom comparing the two exact polynomial expressions.
        """

    @staticmethod
    def and_(*formulas: RealFormula) -> RealFormula:
        """Construct the logical conjunction of the supplied formulas."""

    @staticmethod
    def or_(*formulas: RealFormula) -> RealFormula:
        """Construct the logical disjunction of the supplied formulas."""

    def not_(self, /) -> RealFormula:
        """Construct the logical negation of the formula."""

    def __and__(self, value: RealFormula, /) -> RealFormula:
        """Conjoin this formula with the right operand."""

    def __rand__(self, value: RealFormula, /) -> RealFormula:
        """Conjoin the left operand with this formula."""

    def __or__(self, value: RealFormula, /) -> RealFormula:
        """Disjoin this formula with the right operand."""

    def __ror__(self, value: RealFormula, /) -> RealFormula:
        """Disjoin the left operand with this formula."""

    def __invert__(self, /) -> RealFormula:
        """Construct the logical negation using the ``~`` operator."""

    def implies(self, /, other: RealFormula) -> RealFormula:
        """Construct the implication from this formula to the other formula."""

    def iff(self, /, other: RealFormula) -> RealFormula:
        """Construct the logical equivalence of the two formulas."""

    @staticmethod
    def exists(variable: _SymbolLike, formula: RealFormula) -> RealFormula:
        """Bind a variable existentially in a real formula.

        Parameters
        ----------
        variable : Expr or str
            Symbol or name bound by the quantifier.
        formula : RealFormula
            Body of the quantifier.

        Returns
        -------
        RealFormula
            A formula asserting that the body holds for some real value.
        """

    @staticmethod
    def forall(variable: _SymbolLike, formula: RealFormula) -> RealFormula:
        """Bind a variable universally in a real formula.

        Parameters
        ----------
        variable : Expr or str
            Symbol or name bound by the quantifier.
        formula : RealFormula
            Body of the quantifier.

        Returns
        -------
        RealFormula
            A formula asserting that the body holds for every real value.
        """

    def decide(
        self,
        /,
        *,
        max_cells: int | None = None,
        max_steps: int | None = None,
        max_sylvester_dimension: int | None = None,
        limits: RealGeometryLimits | None = None,
    ) -> RealDecision:
        """Decide whether a closed formula holds over the real numbers.

        A closed formula has no free variables. For an open formula, use
        quantifier elimination or evaluate it at an exact sample.

        Returns
        -------
        RealDecision
            Truth value and, when available, an exact witness or counterexample
            path.
        """

    def eliminate_quantifiers(
        self,
        /,
        *,
        max_cells: int | None = None,
        max_steps: int | None = None,
        max_sylvester_dimension: int | None = None,
        limits: RealGeometryLimits | None = None,
    ) -> RealFormula:
        """Eliminate real quantifiers while preserving the free-variable conditions.

        Returns
        -------
        RealFormula
            Equivalent quantifier-free formula over the real numbers.
        """

    @property
    def free_variables(self) -> list[str]:
        """Names of variables not bound by a quantifier."""

    def evaluate(self, /, sample: dict[_SymbolKey, _CoordinateValue]) -> bool:
        """Evaluate a quantifier-free formula at exact coordinates.

        Parameters
        ----------
        sample : dict
            Map from free variable names or symbols to rational or RealAlgebraic
            coordinates.

        Returns
        -------
        bool
            Truth value of the formula at the sample.

        Examples
        --------
        >>> from symrs.real_geometry import Ge
        >>> Ge("x^2", 1).evaluate({"x": 2})
        True
        """

    def __bool__(self, /) -> bool:
        """Return the truth value of a Boolean constant and reject symbolic formulas."""
    def _repr_latex_(self, /) -> str: ...

class RealAlgebraic:
    """Specify a real algebraic coordinate by a polynomial and isolating interval.

    The rational bounds identify one real root of the defining polynomial.
    CAD samples use these coordinates so signs can be determined exactly.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> RealAlgebraic:
        """Use an exact CAD sample or decision witness to obtain a RealAlgebraic."""

    @property
    def defining_polynomial(self) -> Expr:
        """A polynomial having this coordinate as a root."""

    @property
    def isolating_interval(self) -> tuple[Fraction, Fraction]:
        """Exact rational lower and upper endpoints isolating this root."""

    def to_float(self, /) -> float:
        """Refine the isolating interval to IEEE-754 double precision."""

    def __float__(self, /) -> float:
        """Convert this real algebraic number to a Python float."""

    def __str__(self, /) -> str:
        """Return a readable string representation such as ``RootOf(...)``."""

    def __repr__(self, /) -> str:
        """Return a readable representation such as ``RootOf(...)``."""
    def _repr_latex_(self, /) -> str: ...

class CadTree:
    """Store the cells of a cylindrical algebraic decomposition.

    Each level adds one coordinate. A stack over a base cell alternates root
    sections with the intervening sectors. At full depth the signs of the
    input polynomials are constant on each cell.

    Examples
    --------
    >>> from symrs.real_geometry import cad
    >>> tree = cad(["x^2 - 2"], ["x"])
    >>> [cell.signs[0] for cell in tree.cells_at(1)]
    [1, 0, -1, 0, 1]
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> CadTree:
        """Use ``cad`` to obtain a CadTree."""

    @property
    def variable_order(self) -> list[str]:
        """Variable names in base-to-fiber order."""

    @property
    def root(self) -> CadCell:
        """Root cell over zero coordinates."""

    def cells_at(self, /, depth: int) -> list[CadCell]:
        """Enumerate the cells at a fixed coordinate depth.

        Parameters
        ----------
        depth : int
            Number of coordinates, with zero denoting the root level.

        Returns
        -------
        list of CadCell
            Cells in stack order, or an empty list beyond the last variable.
        """
    def _repr_html_(self, /) -> str: ...
    def _repr_svg_(self, /) -> str: ...

class CadCell:
    """Represent a connected cell in the cylindrical decomposition tree."""

    def __new__(cls, _unconstructible: NoReturn, /) -> CadCell:
        """Use the root or cells of a CadTree to obtain a CadCell."""

    @property
    def kind(self) -> str:
        """Cell type: ``"root"``, ``"section"`` at a root, or ``"sector"`` between roots."""

    @property
    def dimension(self) -> int:
        """Geometric dimension, the number of sectors on the path from the root."""

    @property
    def sample(self) -> list[tuple[str, RealAlgebraic]]:
        """Ordered pairs of coordinate name and exact algebraic sample value."""

    @property
    def signs(self) -> list[int | None]:
        """Signs of input polynomials (-1, 0, or 1), with None for unavailable signs."""

    @property
    def children(self) -> list[CadCell]:
        """Cells of the next stack in left-to-right order."""
    def _repr_html_(self, /) -> str: ...

class RealDecision:
    """Store the exact result of deciding a closed real formula.

    A true existential sentence can include a witness and a false universal
    sentence can include a counterexample. Evidence is not present for every
    decision.

    Examples
    --------
    >>> from symrs.real_geometry import Eq, exists
    >>> result = exists("x", Eq("x^2", -1)).decide()
    >>> result.is_false
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> RealDecision:
        """Use ``decide_real_sentence`` or ``RealFormula.decide`` to obtain a RealDecision."""

    @property
    def is_true(self) -> bool:
        """Whether the sentence holds in the ordered real field."""

    @property
    def is_false(self) -> bool:
        """Whether the sentence is false in the ordered real field."""

    @property
    def evidence(self) -> list[tuple[str, RealAlgebraic]] | None:
        """Exact witness or counterexample path, or None if absent."""

    @property
    def witness(self) -> dict[str, RealAlgebraic] | None:
        """Exact witness assignment for a true outer-existential sentence, or None."""

    @property
    def counterexample(self) -> dict[str, RealAlgebraic] | None:
        """Exact counterexample assignment for a false outer-universal sentence, or None."""

    def __bool__(self, /) -> bool:
        """Return whether the sentence holds over the real numbers."""
    def _repr_html_(self, /) -> str: ...

class CharacteristicSet:
    """Store a triangular Ritt-Wu characteristic set with nondegeneracy conditions."""

    def __new__(cls, _unconstructible: NoReturn, /) -> CharacteristicSet:
        """Use ``characteristic_set`` to obtain a CharacteristicSet."""

    @property
    def equations(self) -> list[Expr]:
        """Polynomials set equal to zero, in increasing leader rank."""

    @property
    def non_degeneracy_conditions(self) -> list[Expr]:
        """Polynomial initials that must be nonzero for the pseudo-reduction implication."""
    def _repr_latex_(self, /) -> str: ...

class WuProofResult:
    """Report a bounded Wu proof attempt on the nondegenerate hypothesis locus."""

    def __new__(cls, _unconstructible: NoReturn, /) -> WuProofResult:
        """Use ``wu_prove_theorem`` to obtain a WuProofResult."""

    @property
    def status(self) -> str:
        """Proof outcome: ``"proved"``, ``"disproved"``, or ``"undetermined"``."""

    @property
    def characteristic_set(self) -> CharacteristicSet | None:
        """Characteristic set of a successful proof, or None otherwise."""

    @property
    def non_degeneracy_conditions(self) -> list[Expr] | None:
        """Polynomial initials required to be nonzero by a successful proof, or None otherwise."""

    @property
    def counterexample(self) -> list[tuple[str, RealAlgebraic]] | None:
        """Certified real counterexample, or None if no counterexample was established."""
    def _repr_html_(self, /) -> str: ...

class RealGeometryLimits:
    """Resource limits for CAD, quantifier elimination, and real-algebraic arithmetic."""

    def __init__(
        self,
        *,
        max_cells: int | None = None,
        max_steps: int | None = None,
        max_sylvester_dimension: int | None = None,
        max_variables: int | None = None,
        max_input_terms: int | None = None,
        max_intermediate_terms: int | None = None,
        max_degree: int | None = None,
        max_coefficient_bits: int | None = None,
        max_polynomial_steps: int | None = None,
        max_root_intervals: int | None = None,
        max_refinements: int | None = None,
    ) -> None: ...
    def _repr_html_(self, /) -> str: ...

class _RealGeometryModule(Protocol):
    """Native entry points for polynomial formulas, CAD, and Wu proofs."""

    RealFormula: type[_types.RealFormula]
    RealAlgebraic: type[_types.RealAlgebraic]
    CadTree: type[_types.CadTree]
    CadCell: type[_types.CadCell]
    RealDecision: type[_types.RealDecision]
    RealGeometryLimits: type[_types.RealGeometryLimits]
    CharacteristicSet: type[_types.CharacteristicSet]
    WuProofResult: type[_types.WuProofResult]
    def sturm_habicht_count(
        self,
        /,
        polynomial: _Scalar,
        variable: _SymbolLike,
        *,
        lower: _Scalar | None = None,
        upper: _Scalar | None = None,
    ) -> int:
        """Count the distinct real roots of a univariate polynomial.

        Parameters
        ----------
        polynomial : Expr, str, int or Fraction
            Nonzero univariate polynomial with rational coefficients.
        variable : Expr or str
            Univariate indeterminate.

        Returns
        -------
        int
            Number of distinct real roots, without multiplicities.

        Examples
        --------
        >>> from symrs.real_geometry import sturm_habicht_count
        >>> sturm_habicht_count("(x + 2)^2*x*(x - 1)", "x")
        3
        """

    def tarski_query(
        self, /, polynomial: _Scalar, query: _Scalar, variable: _SymbolLike
    ) -> int:
        """Sum the signs of a query polynomial at distinct real roots.

        Parameters
        ----------
        polynomial : Expr, str, int or Fraction
            Nonzero univariate polynomial with rational coefficients.
        query : Expr, str, int or Fraction
            Polynomial whose sign is evaluated at each root.
        variable : Expr or str
            Univariate indeterminate.

        Returns
        -------
        int
            Number of strictly positive signs minus the number of strictly
            negative signs.

        Examples
        --------
        >>> from symrs.real_geometry import tarski_query
        >>> tarski_query("x*(x - 1)", "x", "x")
        1
        """

    def cad(
        self,
        /,
        polynomials: Iterable[_Scalar],
        variable_order: Iterable[_SymbolLike],
        *,
        max_cells: int | None = None,
        max_steps: int | None = None,
        max_sylvester_dimension: int | None = None,
        limits: _types.RealGeometryLimits | None = None,
    ) -> _types.CadTree:
        """Compute a sign-invariant cylindrical algebraic decomposition.

        At full depth every input polynomial has constant sign on each cell. The
        variable order gives the coordinate order from the base to the fibers.

        Parameters
        ----------
        polynomials : iterable of Expr, str, int or Fraction
            Polynomials with rational coefficients in the listed variables.
        variable_order : iterable of Expr or str
            Ordered symbols, from the first projected coordinate to the last
            lifted coordinate (base to fiber).

        Returns
        -------
        CadTree
            A tree of cells with exact sample coordinates and sign data.

        Examples
        --------
        >>> from symrs.real_geometry import cad
        >>> tree = cad(["x^2 - 2"], ["x"])
        >>> [cell.signs[0] for cell in tree.cells_at(1)]
        [1, 0, -1, 0, 1]
        """

    def decide_real_sentence(
        self,
        /,
        formula: _types.RealFormula,
        *,
        max_cells: int | None = None,
        max_steps: int | None = None,
        max_sylvester_dimension: int | None = None,
        limits: _types.RealGeometryLimits | None = None,
    ) -> _types.RealDecision:
        """Decide whether a closed formula holds over the real numbers.

        A closed formula has no free variables. For an open formula, use
        quantifier elimination or evaluate it at an exact sample.

        Parameters
        ----------
        formula : RealFormula
            Formula with all variables bound.

        Returns
        -------
        RealDecision
            Truth value and, when available, an exact witness or counterexample
            path.
        """

    def eliminate_quantifiers(
        self,
        /,
        formula: _types.RealFormula,
        *,
        max_cells: int | None = None,
        max_steps: int | None = None,
        max_sylvester_dimension: int | None = None,
        limits: _types.RealGeometryLimits | None = None,
    ) -> _types.RealFormula:
        """Eliminate real quantifiers while preserving the free-variable conditions.

        Parameters
        ----------
        formula : RealFormula
            Formula whose quantifiers are to be eliminated.

        Returns
        -------
        RealFormula
            Equivalent quantifier-free formula over the real numbers.
        """

    def characteristic_set(
        self, /, hypotheses: Iterable[_Scalar], variable_order: Iterable[_SymbolLike]
    ) -> _types.CharacteristicSet:
        """Construct an ascending Ritt-Wu characteristic set.

        Parameters
        ----------
        hypotheses : iterable of Expr, str, int or Fraction
            Polynomials assumed equal to zero.
        variable_order : iterable of Expr or str
            Variables from lowest to highest rank.

        Returns
        -------
        CharacteristicSet
            Triangular equations and required nonzero initials.

        Examples
        --------
        >>> from symrs.real_geometry import characteristic_set
        >>> chain = characteristic_set(["x*y"], ["x", "y"])
        >>> len(chain.equations)
        1
        """

    def wu_prove_theorem(
        self,
        /,
        hypotheses: Iterable[_Scalar],
        conclusion: _Scalar,
        variable_order: Iterable[_SymbolLike],
    ) -> _types.WuProofResult:
        """Try to prove a polynomial equality on the nondegenerate real hypothesis locus.

        Parameters
        ----------
        hypotheses : iterable of Expr, str, int or Fraction
            Polynomials assumed equal to zero.
        conclusion : Expr, str, int or Fraction
            Polynomial asserted to vanish.
        variable_order : iterable of Expr or str
            Variables from lowest to highest rank.

        Returns
        -------
        WuProofResult
            Proof status, with nondegeneracy conditions or counterexample as
            applicable.

        Examples
        --------
        >>> from symrs.real_geometry import wu_prove_theorem
        >>> result = wu_prove_theorem(["x^2 - 1"], "x^4 - 1", ["x"])
        >>> result.status
        'proved'
        """

_CrntScalar = TypeVar("_CrntScalar", bound=_Scalar)


class ReactionNetwork:
    """Represent a directed mass-action reaction network.

    Each reaction contributes its stoichiometric change multiplied by its rate constant and the
    reactant concentration monomial. The network also exposes graph and steady-state analyses.

    Parameters
    ----------
    reactions : sequence of (str, Expr, str, int, or Fraction) pairs
        Directed reactions such as ``"2*A -> B"`` paired with rate constants.

    Examples
    --------
    >>> from symrs import crnt as s
    >>> from symrs import E
    >>> network = s.ReactionNetwork([("A -> B", 2), ("B -> A", 1)])
    >>> network.mass_action_odes() == [E("-2*A+B"), E("2*A-B")]
    True
    >>> network.deficiency()
    0
    """

    def _repr_svg_(self, /) -> str:
        """Return SVG for notebook display."""

    def __init__(self, /, reactions: Sequence[tuple[str, _Scalar]]) -> None:
        """Create a mass-action network from reaction strings and rate constants."""

    @property
    def species(self) -> list[str]:
        """Names of the species, in the order used by the ODEs and stoichiometric rows."""

    def mass_action_odes(self, /) -> list[Expr]:
        """Return the right-hand sides of the concentration ODEs in species order."""

    def stoichiometric_matrix(self, /) -> list[list[Expr]]:
        """Return the matrix of product-minus-reactant coefficients, with species as rows and reactions as columns."""

    def deficiency(self, /) -> int:
        """Return the number of complexes minus the linkage-class count and stoichiometric rank."""

    def deficiency_analysis(self, /) -> DeficiencyAnalysis:
        """Compute the structural statistics and conservation laws used by deficiency theorems."""

    def conservation_laws(self, /) -> list[Expr]:
        """Return a basis of conserved linear forms in the species concentrations."""

    def jacobian(self, /) -> list[list[Expr]]:
        """Return the Jacobian of the mass-action vector field in species order."""

    def reduced_jacobian(self, /) -> list[list[Expr]]:
        """Return the Jacobian restricted to the stoichiometric subspace."""

    def steady_state_equations(self, /) -> list[Expr]:
        """Return the polynomials that must vanish at a steady state."""

    def minimal_siphons(self, /, max_siphons: int | None = None) -> list[list[str]]:
        """Find inclusion-minimal siphons of the network.

        A siphon is a nonempty species set such that every reaction producing a member also
        consumes a member. Once all its species are absent, they remain absent.

        Parameters
        ----------
        max_siphons : int or None, optional
            Limit on candidate siphons examined, not the number returned.

        Returns
        -------
        list[list[str]]
            Species names in each minimal siphon.
        """

    def decide_boundary_equilibria(
        self, /, totals: Sequence[_Scalar], zero_species: Sequence[str]
    ) -> bool:
        """Decide whether a specified boundary face contains an equilibrium.

        The equilibrium must share its stoichiometric compatibility class with a strictly
        positive point.

        Parameters
        ----------
        totals : sequence of Expr, str, int, or Fraction
            One total per conservation law, in the order returned by ``conservation_laws()`` .
            Rational totals are fixed; independent symbolic totals are existentially quantified.
        zero_species : sequence of str
            Exactly the species whose concentrations must vanish.

        Returns
        -------
        bool
            Whether such an equilibrium exists.
        """

    def decide_multistationarity(self, /) -> RealDecision:
        """Decide whether one positive compatibility class can have two distinct positive
        equilibria.

        The equilibria must share the same rates. Symbolic rates are existentially quantified
        over positive values.

        Returns
        -------
        RealDecision
            Exact real-algebraic decision, including an unknown outcome when the decision does
            not complete.
        """

    def is_complex_balanced(self, /, point: Mapping[str, _Scalar]) -> bool:
        """Test whether incoming and outgoing mass-action fluxes balance at every complex.

        Parameters
        ----------
        point : mapping of str to Expr, str, int, or Fraction
            Exact rational values for the species concentrations and any rate parameters.

        Returns
        -------
        bool
            Whether all complex fluxes balance at the supplied point.
        """

    def count_positive_steady_states(self, /) -> int:
        """Return the exact number of positive real steady states when finite."""

    def hurwitz_hopf_analysis(self, /, lambda_: _SymbolLike | None = None) -> HurwitzAnalysis:
        """Form the characteristic polynomial and Hurwitz determinants of the reduced Jacobian.

        Parameters
        ----------
        lambda_ : Expr or str or None, optional
            Spectral variable; ``None`` uses ``"lambda"``.

        Returns
        -------
        HurwitzAnalysis
            Symbolic data for testing spectral Hopf conditions.
        """

    def shinar_feinberg_candidates(self, /) -> list[ShinarFeinbergCandidate]:
        """Find deficiency-one nonterminal pairs differing by one species copy.

        Candidates alone do not prove existence of a positive equilibrium.

        Returns
        -------
        list[ShinarFeinbergCandidate]
            Structural candidates, empty when the hypotheses fail.
        """

    def certify_shinar_feinberg(
        self, /, species: str, point: dict[str, _CrntScalar]
    ) -> ShinarFeinbergCertificate | None:
        """Prove structural ACR with a verified positive steady-state witness.

        Parameters
        ----------
        species : str
            Name of the candidate species.
        point : dict of str to exact rational
            Complete strictly positive assignment of all species and rate parameters.

        Returns
        -------
        ShinarFeinbergCertificate | None
            Certificate with a guarded invariant and witness, or ``None`` if no structural pair qualifies.

        Raises
        ------
        ValueError
            A required assignment is missing, nonpositive, or not a steady state; the species is
            unknown; or a native limit is exhausted.
        """

    def certify_algebraic_acr(
        self, /, species: str, point: dict[str, _CrntScalar] | None = None
    ) -> AlgebraicAcrResult:
        """Extract a guarded linear concentration invariant from a saturated steady-state ideal.

        Without a witness, an invariant is conditional and asserts no positive steady-state existence.
        Failure to extract a linear invariant does not disprove ACR.

        Parameters
        ----------
        species : str
            Name of the target species.
        point : dict of str to exact rational or None, optional
            Complete positive assignment of species and rates, checked exactly when provided.

        Returns
        -------
        AlgebraicAcrResult
            Typed analysis outcome, with a guarded invariant and witness when available.

        Raises
        ------
        ValueError
            The target is unknown, the supplied witness is invalid, or the native calculation
            cannot complete within its limits.
        """

    def multistationarity_region(self, /, totals: Sequence[_Scalar] = ()) -> BifurcationRegion:
        """Find the rates and totals allowing distinct positive equilibria in one class.

        Parameters
        ----------
        totals : sequence of exact rational values or symbols, optional
            One total per conservation law, in the order returned by ``conservation_laws()``.

        Returns
        -------
        BifurcationRegion
            Exact parameter region, with positive equilibrium evidence available by sampling.
        """

    def saddle_node_region(
        self, /, varying_rate: _SymbolLike, totals: Sequence[_Scalar] = ()
    ) -> BifurcationRegion:
        """Find simple equilibrium folds along a chosen rate, at fixed class totals.

        The test checks a simple zero eigenvalue and nonzero fold contractions.
        It does not exclude other imaginary eigenvalues.

        Parameters
        ----------
        varying_rate : Expr or str
            Rate parameter varied independently of the conservation totals.
        totals : sequence of exact rational values or symbols, optional
            One total per conservation law, in the order returned by ``conservation_laws()``.

        Returns
        -------
        BifurcationRegion
            Exact fold locus in rate and total parameters.
        """

    def spectral_hopf_region(self, /, totals: Sequence[_Scalar] = ()) -> BifurcationRegion:
        """Find positive equilibria with a simple imaginary pair and otherwise stable spectrum.

        The Jacobian is restricted to the stoichiometric subspace. This spectral
        condition does not prove transversality, nonlinear nondegeneracy, or cycles.

        Parameters
        ----------
        totals : sequence of exact rational values or symbols, optional
            One total per conservation law, in the order returned by ``conservation_laws()``.

        Returns
        -------
        BifurcationRegion
            Exact spectral Hopf locus in rate and total parameters.
        """

    def positive_steady_states(
        self, /, parameters: dict[str, _CrntScalar] | None = None, totals: Sequence[_Scalar] = ()
    ) -> PositiveSteadyStates:
        """Count and isolate the positive equilibrium fiber at exact rational parameters.

        Parameters
        ----------
        parameters : dict of str to exact rational or None, optional
            Complete assignment of the symbolic rates and any symbolic totals.
        totals : sequence of exact rational values or symbols, optional
            One total per conservation law, in the order returned by ``conservation_laws()``.

        Returns
        -------
        PositiveSteadyStates
            All distinct finite states, or an exact sample of a positive-dimensional fiber.

        Raises
        ------
        ValueError
            A parameter is missing or unknown, totals are invalid, or the native calculation
            cannot complete.
        """

    def minimum_net_pathway(
        self, /, target: Sequence[int], *, max_reaction_uses: int | None = None
    ) -> PathwayResult:
        """Minimize directed reaction uses subject to a specified net species change.

        This solves a net integer balance, not a firing order or a reactor inventory problem.
        Each direction of a reversible reaction must be supplied separately.

        Parameters
        ----------
        target : sequence of int
            Product-minus-reactant change in ``species`` order.
        max_reaction_uses : int or None, keyword-only
            Optional nonnegative cap on the sum of directed reaction uses.

        Returns
        -------
        PathwayResult
            Optimal multiplicities, global infeasibility, or infeasibility under the cap.

        Raises
        ------
        ValueError
            The target has the wrong number of species or the native search budget is exhausted.
        """

    def fast_slow_system(self, /, fast_species: Sequence[str]) -> FastSlowSystem:
        """Apply a formal epsilon to the derivatives of the named species.

        Parameters
        ----------
        fast_species : sequence of str
            Species to treat as fast, with no duplicates. Other coordinates remain slow.

        Returns
        -------
        FastSlowSystem
            Coordinate-scaled chart with positive concentrations and rate parameters.
        """
    def _repr_html_(self, /) -> str: ...


class DeficiencyAnalysis:
    """Hold structural data for applying reaction-network deficiency theorems.

    Obtain this result from ``ReactionNetwork.deficiency_analysis()``.

    Examples
    --------
    >>> from symrs import crnt as s
    >>> network = s.ReactionNetwork([("A -> B", 2), ("B -> A", 1)])
    >>> result = network.deficiency_analysis()
    >>> result.stoichiometric_rank, result.weakly_reversible
    (1, True)
    >>> result.classify_deficiency_theorems()
    'deficiency_zero_complex_balanced'
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> DeficiencyAnalysis:
        """Disallow direct construction; use ``ReactionNetwork.deficiency_analysis()``."""

    @property
    def deficiency(self) -> int:
        """Number of complexes minus the linkage-class count and stoichiometric rank."""

    @property
    def stoichiometric_rank(self) -> int:
        """Dimension of the span of the reaction change vectors."""

    @property
    def linkage_classes(self) -> list[LinkageClass]:
        """Per-linkage deficiency and terminal strongly connected component summaries."""

    @property
    def terminal_class_count(self) -> int:
        """Number of strongly connected components with no outgoing edges to other components."""

    @property
    def weakly_reversible(self) -> bool:
        """Whether every directed reaction belongs to a cycle."""

    @property
    def conservation_laws(self) -> list[Expr]:
        """Basis of conserved linear forms in the species concentrations."""

    def classify_deficiency_theorems(self, /) -> str:
        """Classify the network using deficiency-zero and deficiency-one criteria.

        Returns
        -------
        str
            One of ``"deficiency_zero_complex_balanced"`` ,
            ``"deficiency_zero_no_positive_steady_state"`` , ``"deficiency_one_unique"`` ,
            ``"deficiency_one_conditional"`` or ``"inconclusive"`` .
        """
    def _repr_html_(self, /) -> str: ...

class LinkageClass:
    """One connected component of the undirected complex graph."""

    def __new__(cls, _unconstructible: NoReturn, /) -> LinkageClass:
        """Disallow direct construction; read ``DeficiencyAnalysis.linkage_classes``."""

    @property
    def deficiency(self) -> int:
        """Deficiency of this linkage class."""

    @property
    def terminal_class_count(self) -> int:
        """Number of terminal strongly connected components in this linkage class."""

    @property
    def strongly_connected(self) -> bool:
        """Whether this linkage class is strongly connected (weakly reversible)."""

    @property
    def complexes(self) -> list[str]:
        """Complex labels in the order they occur in the owning network."""

    @property
    def terminal_classes(self) -> list[list[str]]:
        """Terminal strongly connected components as lists of complex labels."""
    def _repr_html_(self, /) -> str: ...

class HurwitzAnalysis:
    """Hold characteristic-polynomial data for spectral Hopf analysis.

    Obtain the reduced-Jacobian analysis from ``ReactionNetwork.hurwitz_hopf_analysis()`` . A
    spectral test alone does not establish a nonlinear Hopf bifurcation.

    Examples
    --------
    >>> from symrs import crnt as s
    >>> from symrs import E
    >>> network = s.ReactionNetwork([("A -> B", 2), ("B -> A", 1)])
    >>> network.hurwitz_hopf_analysis().coefficients == [E(1), E(3)]
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> HurwitzAnalysis:
        """Disallow direct construction; use ``ReactionNetwork.hurwitz_hopf_analysis()``."""

    @property
    def characteristic_polynomial(self) -> Expr:
        """Monic characteristic polynomial of the reduced Jacobian."""

    @property
    def coefficients(self) -> list[Expr]:
        """Characteristic-polynomial coefficients in descending powers."""

    @property
    def determinants(self) -> list[Expr]:
        """Leading principal Hurwitz determinants of orders one through the polynomial degree minus one."""

    def is_spectral_hopf(self, /, point: Mapping[str, _Scalar]) -> bool:
        """Check the spectral Hopf conditions at an exact point.

        This check does not establish that the point is an equilibrium, nor does it test
        transversality or nonlinear nondegeneracy.

        Parameters
        ----------
        point : mapping of str to Expr, str, int, or Fraction
            Exact rational values of the variables in the spectral conditions.

        Returns
        -------
        bool
            Whether the spectral conditions hold at the supplied point.
        """
    def _repr_latex_(self, /) -> str: ...

class ShinarFeinbergCandidate:
    """A nonterminal complex pair satisfying the structural ACR hypotheses.

    This result does not establish that the network has a positive steady state.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> ShinarFeinbergCandidate:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def species(self) -> str:
        """Species whose multiplicity differs by one."""

    @property
    def complex_indices(self) -> tuple[int, int]:
        """Zero-based indices of the lower- and higher-multiplicity complexes."""

    @property
    def complexes(self) -> tuple[str, str]:
        """Labels of the lower- and higher-multiplicity complexes."""

    def _repr_html_(self, /) -> str:
        """Render the HTML notebook representation."""


class AcrInvariant:
    """Guarded concentration formula for positive steady states.

    The invariant holds at positive equilibria wherever ``guard != 0``. It does
    not assert existence at any given rate assignment.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> AcrInvariant:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def species(self) -> str:
        """Species whose steady-state concentration is constrained."""

    @property
    def value(self) -> Expr:
        """Rational rate formula for the concentration."""

    @property
    def guard(self) -> Expr:
        """Polynomial that must not vanish, including any canceled factors."""

    def evaluate(self, /, rates: dict[str, _CrntScalar]) -> Fraction | None:
        """Evaluate the invariant at supplied exact rates.

        Parameters
        ----------
        rates : dict of str to exact rational
            Values of the rate parameters used in the formula and guard.

        Returns
        -------
        Fraction or None
            Concentration implied by the invariant, or ``None`` if the guard is zero.
        """

    def _repr_latex_(self, /) -> str:
        """Render the LaTeX notebook representation."""


class PositiveSteadyState:
    """Verified positive rational equilibrium at one rate point.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> PositiveSteadyState:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def point(self) -> dict[str, Fraction]:
        """Exact values for all species and rate parameters."""

    def _repr_html_(self, /) -> str:
        """Render the HTML notebook representation."""


class ShinarFeinbergCertificate:
    """Structural ACR invariant with exact positive steady-state evidence.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> ShinarFeinbergCertificate:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def candidate(self) -> ShinarFeinbergCandidate:
        """Structural species and nonterminal pair."""

    @property
    def invariant(self) -> AcrInvariant:
        """Guarded formula shared by all positive equilibria in its rate domain."""

    @property
    def witness(self) -> PositiveSteadyState:
        """Verified state establishing nonvacuity at its rate assignment."""

    def _repr_html_(self, /) -> str:
        """Render the HTML notebook representation."""


class AlgebraicAcrResult:
    """Outcome of exact species-product saturation and elimination.

    ``"certified"`` includes a witness off the guard-zero locus; ``"conditional"`` has
    no witness. ``"exceptional_witness"`` proves positivity and stationarity of the
    supplied witness, but the invariant guard vanishes there. ``"empty_torus"``
    certifies no positive steady states; ``"no_linear_invariant"`` is inconclusive.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> AlgebraicAcrResult:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def status(
        self,
    ) -> Literal["certified", "conditional", "exceptional_witness", "empty_torus", "no_linear_invariant"]:
        """Outcome of elimination and witness verification."""

    @property
    def invariant(self) -> AcrInvariant | None:
        """Guarded rate formula if a linear consequence was found."""

    @property
    def witness(self) -> PositiveSteadyState | None:
        """Verified witness if one is associated with the extracted invariant."""

    def _repr_html_(self, /) -> str:
        """Render the HTML notebook representation."""


class BifurcationRegion:
    """Exact semialgebraic parameter region of positive equilibria.

    Obtain the region with ``multistationarity_region``, ``saddle_node_region``,
    or ``spectral_hopf_region``. Sampling the lifted locus also reconstructs
    exact equilibrium coordinates.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> BifurcationRegion:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def kind(self) -> Literal["multistationarity", "saddle_node", "spectral_hopf"]:
        """The equilibrium property defining the region."""

    @property
    def parameters(self) -> list[str]:
        """Names of the free rate parameters and symbolic conservation totals."""

    @property
    def lifted_locus(self) -> RealFormula:
        """Joint parameter and state constraints before projecting the species."""

    @property
    def predicate(self) -> RealFormula:
        """Parameter-only predicate, potentially with existential state quantifiers."""

    def quantifier_free(self, /) -> RealFormula:
        """Eliminate remaining state quantifiers using exact real arithmetic.

        Returns
        -------
        RealFormula
            Quantifier-free predicate over the rates and symbolic totals.
        """

    def witness(self, /) -> BifurcationWitness | None:
        """Sample the joint locus, or return ``None`` if the locus is empty."""

    def witness_at(self, /, parameters: dict[str, _CrntScalar]) -> BifurcationWitness | None:
        """Test membership and sample the positive state locus at given parameters.

        Parameters
        ----------
        parameters : dict of str to exact rational
            Complete assignment of the symbolic rates and totals.

        Returns
        -------
        BifurcationWitness or None
            Exact witness if the point belongs to the region; otherwise ``None``.
        """

    def _repr_html_(self, /) -> str:
        """Render the HTML notebook representation."""


class BifurcationWitness:
    """Exact sample of a bifurcation region and its positive equilibria.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> BifurcationWitness:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def parameters(self) -> dict[str, RealAlgebraic]:
        """Exact rate and total coordinates, keyed by parameter name."""

    @property
    def states(self) -> list[dict[str, RealAlgebraic]]:
        """One equilibrium, or two distinct equilibria for multistationarity."""

    def _repr_html_(self, /) -> str:
        """Render the HTML notebook representation."""


class PositiveSteadyStates:
    """Complete positive equilibrium fiber, finite or infinite.

    The finite count is the number of distinct equilibria: multiplicities and
    boundary equilibria are not counted. An infinite fiber includes a witness
    in a positive-dimensional real cell.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> PositiveSteadyStates:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def count(self) -> int | None:
        """Number of distinct positive equilibria, or ``None`` for an infinite fiber."""

    @property
    def states(self) -> list[dict[str, RealAlgebraic]] | None:
        """All finite states in original species coordinates; ``None`` for an infinite fiber."""

    @property
    def sample(self) -> dict[str, RealAlgebraic] | None:
        """An exact sample for an infinite fiber, or ``None`` for a finite fiber."""

    def _repr_html_(self, /) -> str:
        """Render the HTML notebook representation."""


class FastSlowSystem:
    """Rational slow and fast vector fields in independent scaled coordinates.

    Write the equations as ``dx/dt = f(x, z)`` and ``epsilon dz/dt = g(x, z)``.
    Supply ``f`` and ``g`` without epsilon: the time-scale separation is a model
    assumption, not inferred from coefficients or reaction rates.

    Parameters
    ----------
    slow : sequence of (Expr or str, exact scalar)
        Ordered slow coordinates and their right-hand sides.
    fast : sequence of (Expr or str, exact scalar)
        Ordered fast coordinates and their right-hand sides, with at least one coordinate.
    positive : sequence of exact scalars, optional
        Expressions constrained to be strictly positive, such as concentrations and rates.
        No implicit positivity is assumed in this constructor.
    """

    def __init__(
        self,
        /,
        slow: Sequence[tuple[_SymbolLike, _Scalar]],
        fast: Sequence[tuple[_SymbolLike, _Scalar]],
        positive: Sequence[_Scalar] = (),
    ) -> None:
        """Create an explicitly scaled fast-slow chart."""

    @property
    def slow_equations(self) -> list[tuple[str, Expr]]:
        """Ordered pairs of slow coordinate names and right-hand sides."""

    @property
    def fast_equations(self) -> list[tuple[str, Expr]]:
        """Ordered pairs of fast coordinate names and right-hand sides."""

    @property
    def parameters(self) -> list[str]:
        """Fixed parameters: free symbols other than the coordinates."""

    @staticmethod
    def from_network(network: ReactionNetwork, fast_species: Sequence[str]) -> FastSlowSystem:
        """Scale the derivatives of named network species, leaving others slow.

        Parameters
        ----------
        network : ReactionNetwork
            Mass-action equations to reuse.
        fast_species : sequence of str
            Species whose derivatives get the formal scale.

        Returns
        -------
        FastSlowSystem
            Coordinate-scaled chart with all concentrations and rates positive.
        """

    def reduce(self, /) -> ReducedSystem:
        """Eliminate the fast coordinates and substitute their graph in the slow equations.

        Returns
        -------
        ReducedSystem
            Regular rational graph, slow dynamics, and their exact domain.

        Raises
        ------
        ValueError
            The fast numerator equations are nonaffine, singular, or exceed an exact limit.
        """

    def _repr_latex_(self, /) -> str:
        """Render the LaTeX notebook representation."""


class ReducedSystem:
    """Exact rational critical graph and reduced slow vector field.

    Use the equations only on ``domain``, which preserves source definedness,
    fast nonsingularity, and requested positivity. Fast Hurwitz stability is
    a pointwise linear result; it is not a finite-epsilon approximation theorem.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> ReducedSystem:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def fast_graph(self) -> dict[str, Expr]:
        """Fast coordinates as rational functions of slow coordinates and parameters."""

    @property
    def slow_odes(self) -> dict[str, Expr]:
        """Reduced slow right-hand sides after substitution of the fast graph."""

    @property
    def coordinates(self) -> list[str]:
        """Names of all retained slow coordinates and fixed parameters."""

    @property
    def domain(self) -> RealFormula:
        """Admissible exact domain of the critical graph."""

    @property
    def conservation_laws(self) -> list[ScaledConservationLaw]:
        """Exact linear laws of the scaled system and their slow limits."""

    def fast_hurwitz_locus(self, /) -> RealFormula:
        """Return the admissible subset where the frozen fast Jacobian is Hurwitz."""

    def fast_hurwitz_at(self, /, point: dict[str, _CrntScalar]) -> bool:
        """Test fast linear attraction at a complete exact rational assignment.

        Raises
        ------
        ValueError
            The assignment is incomplete or does not satisfy the admissible domain.
        """

    def fast_hurwitz_on(
        self, /, region: RealFormula
    ) -> Literal["empty_domain", "hurwitz_everywhere", "not_hurwitz_everywhere"]:
        """Classify fast Hurwitz stability on the admissible part of a region.

        Parameters
        ----------
        region : RealFormula
            A region whose free variables are retained coordinates or parameters.

        Returns
        -------
        str
            ``"empty_domain"`` if the admissible intersection is empty,
            ``"hurwitz_everywhere"`` if nonempty and every point is fast Hurwitz,
            and ``"not_hurwitz_everywhere"`` if the intersection has a counterexample.
        """

    def _repr_latex_(self, /) -> str:
        """Render the LaTeX notebook representation."""


class ScaledConservationLaw:
    """Exact conserved linear form with epsilon multiplying its fast part.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> ScaledConservationLaw:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def slow_weights(self) -> dict[str, Fraction]:
        """Coefficients of the unscaled slow coordinates."""

    @property
    def fast_weights(self) -> dict[str, Fraction]:
        """Coefficients of the fast coordinates before multiplying by epsilon."""

    @property
    def slow_limit_form(self) -> Expr:
        """Conserved linear form at epsilon zero."""

    def _repr_html_(self, /) -> str:
        """Render the HTML notebook representation."""

    def _repr_latex_(self, /) -> str:
        """Render the LaTeX notebook representation."""


class MolecularFormula:
    """Element counts and signed electric charge of a molecular formula.

    Parameters
    ----------
    formula : str
        ASCII formula with grouped positive subscripts and an optional final charge.
        Parentheses, brackets, and braces may nest. Use ``Fe^3+`` for charge
        +3, ``NH4+`` for unit charge with a hydrogen subscript, and ``e-``
        for an electron. Whitespace, phase labels, and hydrate dots are unsupported.
    """

    def __init__(self, /, formula: str) -> None:
        """Parse an exact molecular formula."""

    @property
    def elements(self) -> dict[str, int]:
        """Element counts in lexicographic symbol order."""

    @property
    def charge(self) -> int:
        """Signed electric charge in units of the elementary charge."""

    def __str__(self, /) -> str:
        """Return the original formula text."""

    def _repr_latex_(self, /) -> str:
        """Render the LaTeX notebook representation."""


class BalancedEquation:
    """Minimum-sum positive integer coefficients conserving elements and charge.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> BalancedEquation:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def reactants(self) -> list[int]:
        """Coefficients in the original reactant order."""

    @property
    def products(self) -> list[int]:
        """Coefficients in the original product order."""

    def _repr_html_(self, /) -> str:
        """Render the HTML notebook representation."""


class NetPathway:
    """Minimum directed reaction counts attaining a target net change.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> NetPathway:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def reaction_uses(self) -> list[int]:
        """Nonnegative integer multiplicities in network reaction order."""

    @property
    def total_uses(self) -> int:
        """Sum of the directed reaction multiplicities."""

    def _repr_html_(self, /) -> str:
        """Render the HTML notebook representation."""


class PathwayResult:
    """Typed result of exact minimum net pathway search.
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> PathwayResult:
        """Obtain this result from the corresponding CRNT calculation."""

    @property
    def status(self) -> Literal["minimum", "infeasible", "infeasible_within_limit"]:
        """Whether a minimum exists, no solution exists, or none fits the use cap."""

    @property
    def pathway(self) -> NetPathway | None:
        """Optimal multiplicities if the result is a minimum, otherwise ``None``."""

    @property
    def max_reaction_uses(self) -> int | None:
        """Failed use cap for ``"infeasible_within_limit"`` only."""

    def _repr_html_(self, /) -> str:
        """Render the HTML notebook representation."""


def shinar_feinberg_candidates(network: ReactionNetwork) -> list[ShinarFeinbergCandidate]:
    """Find deficiency-one nonterminal pairs differing by one species copy.

    Candidates alone do not prove existence of a positive equilibrium.

    Parameters
    ----------
    network : ReactionNetwork
        Mass-action network to analyze.

    Returns
    -------
    list[ShinarFeinbergCandidate]
        Structural candidates, empty when the hypotheses fail.
    """


def certify_shinar_feinberg(
    network: ReactionNetwork, species: str, point: dict[str, _CrntScalar]
) -> ShinarFeinbergCertificate | None:
    """Prove structural ACR with a verified positive steady-state witness.

    Parameters
    ----------
    network : ReactionNetwork
        Mass-action network to analyze.
    species : str
        Name of the candidate species.
    point : dict of str to exact rational
        Complete strictly positive assignment of all species and rate parameters.

    Returns
    -------
    ShinarFeinbergCertificate | None
        Certificate with a guarded invariant and witness, or ``None`` if no structural pair qualifies.

    Raises
    ------
    ValueError
        A required assignment is missing, nonpositive, or not a steady state; the species is
        unknown; or a native limit is exhausted.
    """


def certify_algebraic_acr(
    network: ReactionNetwork, species: str, point: dict[str, _CrntScalar] | None = None
) -> AlgebraicAcrResult:
    """Extract a guarded linear concentration invariant from a saturated steady-state ideal.

    Without a witness, an invariant is conditional and asserts no positive steady-state existence.
    Failure to extract a linear invariant does not disprove ACR.

    Parameters
    ----------
    network : ReactionNetwork
        Mass-action network to analyze.
    species : str
        Name of the target species.
    point : dict of str to exact rational or None, optional
        Complete positive assignment of species and rates, checked exactly when provided.

    Returns
    -------
    AlgebraicAcrResult
        Typed analysis outcome, with a guarded invariant and witness when available.

    Raises
    ------
    ValueError
        The target is unknown, the supplied witness is invalid, or the native calculation
        cannot complete within its limits.
    """


def multistationarity_region(
    network: ReactionNetwork, totals: Sequence[_Scalar] = ()
) -> BifurcationRegion:
    """Find the rates and totals allowing distinct positive equilibria in one class.

    Parameters
    ----------
    network : ReactionNetwork
        Mass-action network to analyze.
    totals : sequence of exact rational values or symbols, optional
        One total per conservation law, in the order returned by ``conservation_laws()``.

    Returns
    -------
    BifurcationRegion
        Exact parameter region, with positive equilibrium evidence available by sampling.
    """


def saddle_node_region(
    network: ReactionNetwork, varying_rate: _SymbolLike, totals: Sequence[_Scalar] = ()
) -> BifurcationRegion:
    """Find simple equilibrium folds along a chosen rate, at fixed class totals.

    The test checks a simple zero eigenvalue and nonzero fold contractions.
    It does not exclude other imaginary eigenvalues.

    Parameters
    ----------
    network : ReactionNetwork
        Mass-action network to analyze.
    varying_rate : Expr or str
        Rate parameter varied independently of the conservation totals.
    totals : sequence of exact rational values or symbols, optional
        One total per conservation law, in the order returned by ``conservation_laws()``.

    Returns
    -------
    BifurcationRegion
        Exact fold locus in rate and total parameters.
    """


def spectral_hopf_region(
    network: ReactionNetwork, totals: Sequence[_Scalar] = ()
) -> BifurcationRegion:
    """Find positive equilibria with a simple imaginary pair and otherwise stable spectrum.

    The Jacobian is restricted to the stoichiometric subspace. This spectral
    condition does not prove transversality, nonlinear nondegeneracy, or cycles.

    Parameters
    ----------
    network : ReactionNetwork
        Mass-action network to analyze.
    totals : sequence of exact rational values or symbols, optional
        One total per conservation law, in the order returned by ``conservation_laws()``.

    Returns
    -------
    BifurcationRegion
        Exact spectral Hopf locus in rate and total parameters.
    """


def positive_steady_states(
    network: ReactionNetwork, parameters: dict[str, _CrntScalar] | None = None, totals: Sequence[_Scalar] = ()
) -> PositiveSteadyStates:
    """Count and isolate the positive equilibrium fiber at exact rational parameters.

    Parameters
    ----------
    network : ReactionNetwork
        Mass-action network to analyze.
    parameters : dict of str to exact rational or None, optional
        Complete assignment of the symbolic rates and any symbolic totals.
    totals : sequence of exact rational values or symbols, optional
        One total per conservation law, in the order returned by ``conservation_laws()``.

    Returns
    -------
    PositiveSteadyStates
        All distinct finite states, or an exact sample of a positive-dimensional fiber.

    Raises
    ------
    ValueError
        A parameter is missing or unknown, totals are invalid, or the native calculation
        cannot complete.
    """


def minimum_net_pathway(
    network: ReactionNetwork, target: Sequence[int], *, max_reaction_uses: int | None = None
) -> PathwayResult:
    """Minimize directed reaction uses subject to a specified net species change.

    This solves a net integer balance, not a firing order or a reactor inventory problem.
    Each direction of a reversible reaction must be supplied separately.

    Parameters
    ----------
    network : ReactionNetwork
        Mass-action network to analyze.
    target : sequence of int
        Product-minus-reactant change in ``network.species`` order.
    max_reaction_uses : int or None, keyword-only
        Optional nonnegative cap on the sum of directed reaction uses.

    Returns
    -------
    PathwayResult
        Optimal multiplicities, global infeasibility, or infeasibility under the cap.

    Raises
    ------
    ValueError
        The target has the wrong number of species or the native search budget is exhausted.
    """


def balance_equation(reactants: Sequence[str], products: Sequence[str]) -> BalancedEquation | None:
    """Balance an equation with strictly positive integers conserving atoms and charge.

    The result minimizes the sum of coefficients. Any minimum may be returned on ties.

    Parameters
    ----------
    reactants : sequence of str
        Molecular formulae on the reactant side.
    products : sequence of str
        Molecular formulae on the product side.

    Returns
    -------
    BalancedEquation | None
        Coefficients in input order on each side, or ``None`` if no positive balance exists.

    Raises
    ------
    ValueError
        A side is empty, a molecular formula is invalid, or the native search budget is
        exhausted.
    """


class CausalSequence:
    """Represent a standard discrete-time sequence supported at nonnegative indices.

    Use a named constructor for a delta, step, ramp, geometric sequence, or damped sinusoid. The
    unilateral Z transform sums the samples against descending powers of the transform variable.

    Examples
    --------
    >>> from symrs import systems as s
    >>> transform = s.CausalSequence.geometric("1/2").z_transform()
    >>> transform.roc_radius.as_rational()
    Fraction(1, 2)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> CausalSequence:
        """Disallow direct construction; use a named sequence constructor."""

    @staticmethod
    def delta(delay: int = 0) -> CausalSequence:
        """Construct an impulse that is one at the given delay and zero elsewhere.

        Parameters
        ----------
        delay : int, optional
            Nonnegative index of the impulse; defaults to zero.

        Returns
        -------
        CausalSequence
            A sequence that is zero at negative indices.
        """

    @staticmethod
    def step() -> CausalSequence:
        """Construct the unit step, equal to one at every nonnegative index."""

    @staticmethod
    def ramp() -> CausalSequence:
        """Construct the ramp, equal to the sample index at nonnegative indices."""

    @staticmethod
    def geometric(ratio: _Scalar) -> CausalSequence:
        """Construct the sequence ``ratio**n`` for nonnegative ``n``.

        Parameters
        ----------
        ratio : Expr, str, int, or Fraction
            Geometric factor raised to the sample index.

        Returns
        -------
        CausalSequence
            A sequence that is zero at negative indices.
        """

    @staticmethod
    def power_geometric(ratio: _Scalar, power: int) -> CausalSequence:
        """Construct the sequence ``n**power * ratio**n`` for nonnegative ``n``.

        Parameters
        ----------
        ratio : Expr, str, int, or Fraction
            Geometric factor raised to the sample index.
        power : int
            Nonnegative exponent on the sample index.

        Returns
        -------
        CausalSequence
            A sequence that is zero at negative indices.
        """

    @staticmethod
    def damped_cosine(ratio: _Scalar, omega: _Scalar) -> CausalSequence:
        """Construct the sequence ``ratio**n * cos(n * omega)`` for nonnegative ``n``.

        Parameters
        ----------
        ratio : Expr, str, int, or Fraction
            Geometric factor raised to the sample index.
        omega : Expr, str, int, or Fraction
            Real angular frequency in radians per sample.

        Returns
        -------
        CausalSequence
            A sequence that is zero at negative indices.
        """

    @staticmethod
    def index_weighted_damped_cosine(ratio: _Scalar, omega: _Scalar) -> CausalSequence:
        """Construct the sequence ``n * ratio**n * cos(n * omega)`` for nonnegative ``n``."""

    @staticmethod
    def index_weighted_damped_sine(ratio: _Scalar, omega: _Scalar) -> CausalSequence:
        """Construct the sequence ``n * ratio**n * sin(n * omega)`` for nonnegative ``n``."""

    @staticmethod
    def damped_sine(ratio: _Scalar, omega: _Scalar) -> CausalSequence:
        """Construct the sequence ``ratio**n * sin(n * omega)`` for nonnegative ``n``.

        Parameters
        ----------
        ratio : Expr, str, int, or Fraction
            Geometric factor raised to the sample index.
        omega : Expr, str, int, or Fraction
            Real angular frequency in radians per sample.

        Returns
        -------
        CausalSequence
            A sequence that is zero at negative indices.
        """

    def z_transform(self, /, variable: _SymbolLike = "z") -> ZTransform:
        """Compute the unilateral Z transform of this sequence.

        Parameters
        ----------
        variable : Expr or str, optional
            Transform symbol, defaulting to ``"z"``.

        Returns
        -------
        ZTransform
            Symbolic transform and its convergence radius.

        Examples
        --------
        >>> from symrs import systems as s
        >>> s.CausalSequence.step().z_transform().roc_radius.as_rational()
        Fraction(1, 1)
        """

class ZTransform:
    """Hold a unilateral Z-transform expression and its convergence region.

    Obtain this result from ``z_transform`` or ``CausalSequence.z_transform()``.

    Examples
    --------
    >>> from symrs import systems as s
    >>> result = s.CausalSequence.delta().z_transform()
    >>> result.expression.as_rational(), result.roc_radius
    (Fraction(1, 1), None)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> ZTransform:
        """Disallow direct construction; transform a ``CausalSequence`` instead."""

    @property
    def expression(self) -> Expr:
        """Symbolic expression in the transform variable."""

    @property
    def roc_radius(self) -> Expr | None:
        """Radius of the exterior region ``|z| > radius``, or ``None`` for the entire plane."""

class InverseZTransform:
    """Represent the causal inverse of a rational Z transform.

    Obtain this result from ``inverse_z_transform`` . It describes the right-sided expansion
    with the exterior region of convergence.

    Examples
    --------
    >>> from symrs import systems as s
    >>> result = s.inverse_z_transform("z/(z-1/2)")
    >>> result.sample(2).as_rational()
    Fraction(1, 4)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> InverseZTransform:
        """Disallow direct construction; use ``inverse_z_transform``."""

    @property
    def roc_radius(self) -> Expr | None:
        """Radius of the exterior region ``|z| > radius``, or ``None`` for the entire plane."""

    def partial_fractions(self, /) -> Expr:
        """Return the rational Z transform in its partial-fraction representation."""

    def sample(self, /, index: int) -> Expr:
        """Return a sample of the causal inverse transform.

        Parameters
        ----------
        index : int
            Nonnegative sample index.

        Returns
        -------
        Expr
            Exact symbolic sample value.
        """

class DigitalFilter:
    """Represent a causal linear time-invariant filter defined by a recurrence.

    The feedforward and feedback coefficients define the numerator and denominator polynomials
    in the unit delay. The Jury test uses the declared recurrence, so it detects even unstable
    modes cancelled from the transfer function.

    Parameters
    ----------
    feedforward : sequence of Expr, str, int, or Fraction
        Input coefficients in increasing delay order, starting at delay zero. An empty sequence
        gives zero input gain.
    feedback : sequence of Expr, str, int, or Fraction
        Output coefficients in increasing delay order. The zero-delay coefficient must be
        nonzero.
    variable : Expr or str or None, optional
        Transform variable; ``None`` uses ``"z"``. Coefficients must not depend on it.

    Examples
    --------
    >>> from symrs import systems as s
    >>> from symrs import E
    >>> filt = s.DigitalFilter([1], [1, "-1/2"])
    >>> filt.is_strictly_stable()
    True
    >>> filt.impulse_response(3) == [E(1), E("1/2"), E("1/4")]
    True
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __init__(
        self,
        /,
        feedforward: Sequence[_Scalar],
        feedback: Sequence[_Scalar],
        variable: _SymbolLike | None = None,
    ) -> None:
        """Construct a filter from the input and output recurrence coefficients."""

    def transfer_function(self, /) -> Expr:
        """Return the reduced rational transfer function in the Z variable."""

    def jury_margins(self, /) -> list[Expr]:
        """Return symbolic Jury margins; strict recurrence stability requires every margin to be positive."""

    def is_strictly_stable(self, /) -> bool:
        """Test strict Jury stability of the declared recurrence with rational feedback coefficients."""

    def poles(self, /) -> list[tuple[Expr, int]]:
        """Return finite poles and their multiplicities for the reduced, rationally specialized transfer."""

    def zeros(self, /) -> list[tuple[Expr, int]]:
        """Return finite zeros and their multiplicities for the reduced, rationally specialized transfer."""

    def impulse_response(self, /, count: int) -> list[Expr]:
        """Compute exact zero-state response samples for a unit impulse.

        Parameters
        ----------
        count : int
            Number of samples to return, starting at index zero.

        Returns
        -------
        list[Expr]
            Response samples for a rationally specialized transfer.
        """

    def frequency_response(self, /, omega: _Scalar) -> Expr:
        """Evaluate the reduced transfer function on the unit circle.

        Parameters
        ----------
        omega : Expr, str, int, or Fraction
            Real angular frequency in radians per sample.

        Returns
        -------
        Expr
            Transfer value at ``z = cos(omega) + i*sin(omega)``.
        """

    @staticmethod
    def from_analog(
        transfer: _Scalar, s: _SymbolLike, z: _SymbolLike, period: _Scalar
    ) -> DigitalFilter:
        """Discretize a rational analog transfer by the bilinear Tustin transform.

        Parameters
        ----------
        transfer : Expr, str, int, or Fraction
            Rational transfer function in the Laplace variable.
        s : Expr or str
            Laplace variable.
        z : Expr or str
            Digital transform variable.
        period : Expr, str, int, or Fraction
            Positive exact rational sampling period.

        Returns
        -------
        DigitalFilter
            Causal filter obtained by substituting ``s = (2/period)*(z-1)/(z+1)``.

        Examples
        --------
        >>> from symrs import systems as s
        >>> from symrs import E
        >>> filt = s.DigitalFilter.from_analog("1/(s+1)", "s", "z", 1)
        >>> filt.to_analog("s", 1) == E("1/(s+1)")
        True
        """

    def to_analog(self, /, s: _SymbolLike, period: _Scalar) -> Expr:
        """Map the digital transfer back to the Laplace domain by inverse Tustin substitution.

        Parameters
        ----------
        s : Expr or str
            Laplace variable in the result.
        period : Expr, str, int, or Fraction
            Positive exact rational sampling period.

        Returns
        -------
        Expr
            Analog rational transfer function.
        """
    def _repr_html_(self, /) -> str: ...

class Distribution:
    """Represent an exact symbolic probability law.

    Use a named constructor to specify a continuous or discrete distribution. Exact scalar
    inputs may be symbolic; results can retain parameter conditions and return ordered branches
    when support cannot be resolved.

    Examples
    --------
    >>> from symrs import systems as s
    >>> law = s.Distribution.binomial(4, "1/2")
    >>> law.mean().as_rational(), law.pmf(2).as_rational()
    (Fraction(2, 1), Fraction(3, 8))
    >>> s.Distribution.normal(0, 1).cdf(0).as_rational()
    Fraction(1, 2)
    """

    def _repr_html_(self, /) -> str:
        """Return HTML for notebook display."""

    def __new__(cls, _unconstructible: NoReturn, /) -> Distribution:
        """Disallow direct construction; use a named probability-law constructor."""

    @staticmethod
    def normal(mean: _Scalar, variance: _Scalar) -> Distribution:
        """Construct a normal distribution parameterized by variance.

        Parameters
        ----------
        mean : Expr, str, int, or Fraction
            Real mean of the distribution.
        variance : Expr, str, int, or Fraction
            Positive variance, not the standard deviation.

        Returns
        -------
        Distribution
            Symbolic probability law.
        """

    @staticmethod
    def log_normal(log_mean: _Scalar, log_variance: _Scalar) -> Distribution:
        """Construct a log-normal distribution.

        Parameters
        ----------
        log_mean : Expr, str, int, or Fraction
            Mean of the natural logarithm of the random variable.
        log_variance : Expr, str, int, or Fraction
            Positive variance of the natural logarithm of the random variable.

        Returns
        -------
        Distribution
            Symbolic probability law.
        """

    @staticmethod
    def exponential(rate: _Scalar) -> Distribution:
        """Construct an exponential distribution with the specified rate.

        Parameters
        ----------
        rate : Expr, str, int, or Fraction
            Positive rate (the reciprocal of the mean).

        Returns
        -------
        Distribution
            Symbolic probability law.
        """

    @staticmethod
    def gamma(shape: _Scalar, rate: _Scalar) -> Distribution:
        """Construct a gamma distribution in shape-rate form.

        Parameters
        ----------
        shape : Expr, str, int, or Fraction
            Positive shape.
        rate : Expr, str, int, or Fraction
            Positive rate (the reciprocal of the scale).

        Returns
        -------
        Distribution
            Symbolic probability law.
        """

    @staticmethod
    def beta(alpha: _Scalar, beta: _Scalar) -> Distribution:
        """Construct a beta distribution on the unit interval.

        Parameters
        ----------
        alpha : Expr, str, int, or Fraction
            Positive first shape parameter.
        beta : Expr, str, int, or Fraction
            Positive second shape parameter.

        Returns
        -------
        Distribution
            Symbolic probability law.
        """

    @staticmethod
    def uniform(lower: _Scalar, upper: _Scalar) -> Distribution:
        """Construct a continuous uniform distribution.

        Parameters
        ----------
        lower : Expr, str, int, or Fraction
            Lower endpoint.
        upper : Expr, str, int, or Fraction
            Upper endpoint, strictly greater than ``lower``.

        Returns
        -------
        Distribution
            Symbolic probability law.
        """

    @staticmethod
    def chi_squared(degrees_of_freedom: _Scalar) -> Distribution:
        """Construct a chi-squared distribution.

        Parameters
        ----------
        degrees_of_freedom : Expr, str, int, or Fraction
            Positive degrees of freedom.

        Returns
        -------
        Distribution
            Symbolic probability law.
        """

    @staticmethod
    def cauchy(location: _Scalar, scale: _Scalar) -> Distribution:
        """Construct a Cauchy distribution.

        Parameters
        ----------
        location : Expr, str, int, or Fraction
            Real location.
        scale : Expr, str, int, or Fraction
            Positive scale.

        Returns
        -------
        Distribution
            Symbolic probability law.
        """

    @staticmethod
    def poisson(rate: _Scalar) -> Distribution:
        """Construct a Poisson count distribution.

        Parameters
        ----------
        rate : Expr, str, int, or Fraction
            Nonnegative rate (also the mean).

        Returns
        -------
        Distribution
            Symbolic probability law.
        """

    @staticmethod
    def geometric(p: _Scalar) -> Distribution:
        """Construct the geometric law counting trials through the first success.

        Parameters
        ----------
        p : Expr, str, int, or Fraction
            Success probability in ``(0, 1]``. The support starts at one.

        Returns
        -------
        Distribution
            Symbolic probability law.
        """

    @staticmethod
    def binomial(trials: int, p: _Scalar) -> Distribution:
        """Construct the law of the number of successes in independent Bernoulli trials.

        Parameters
        ----------
        trials : int
            Nonnegative number of trials.
        p : Expr, str, int, or Fraction
            Success probability between zero and one, inclusive.

        Returns
        -------
        Distribution
            Symbolic probability law.
        """

    @staticmethod
    def bernoulli(p: _Scalar) -> Distribution:
        """Construct a law with mass ``p`` at one and ``1 - p`` at zero.

        Parameters
        ----------
        p : Expr, str, int, or Fraction
            Success probability between zero and one, inclusive.

        Returns
        -------
        Distribution
            Symbolic probability law.
        """

    def pdf(self, /, x: _Scalar) -> Expr | PiecewiseValue:
        """Evaluate the probability density of a continuous law.

        Use ``pmf`` for discrete laws. Gamma and beta densities are taken to be zero at their
        finite support endpoints.

        Parameters
        ----------
        x : Expr, str, int, or Fraction
            Real argument at which to evaluate the law.

        Returns
        -------
        Expr or PiecewiseValue
            An expression if the applicable support branch is known, or an ordered piecewise
            value otherwise.
        """

    def cdf(self, /, x: _Scalar) -> Expr | PiecewiseValue:
        """Evaluate the right-continuous cumulative probability ``P(X <= x)``.

        For discrete laws, the real argument is rounded down to the nearest integer.

        Parameters
        ----------
        x : Expr, str, int, or Fraction
            Real argument at which to evaluate the law.

        Returns
        -------
        Expr or PiecewiseValue
            An expression if the applicable support branch is known, or an ordered piecewise
            value otherwise.
        """

    def pmf(self, /, x: _Scalar) -> Expr | PiecewiseValue:
        """Evaluate the probability mass of a discrete law.

        Noninteger arguments have zero mass.

        Parameters
        ----------
        x : Expr, str, int, or Fraction
            Real argument at which to evaluate the law.

        Returns
        -------
        Expr or PiecewiseValue
            An expression if the applicable support branch is known, or an ordered piecewise
            value otherwise.
        """

    def mgf(self, /, t: _Scalar) -> Expr:
        """Evaluate the moment-generating function where it exists.

        Parameters
        ----------
        t : Expr, str, int, or Fraction
            Argument of the moment-generating function.

        Returns
        -------
        Expr
            Exact symbolic transform value with any retained domain conditions.
        """

    def cf(self, /, t: _Scalar) -> Expr:
        """Evaluate the characteristic function.

        Parameters
        ----------
        t : Expr, str, int, or Fraction
            Real argument of the characteristic function.

        Returns
        -------
        Expr
            Exact symbolic transform value with any retained domain conditions.
        """

    def mean(self, /) -> Expr:
        """Return the expectation when it exists."""

    def variance(self, /) -> Expr:
        """Return the second central moment when it exists."""

    def skewness(self, /) -> Expr:
        """Return the standardized third central moment when defined."""

    def kurtosis(self, /) -> Expr:
        """Return the standardized fourth central moment, without subtracting three."""

    def entropy(self, /) -> Expr:
        """Compute the Shannon or differential entropy of this law.

        Returns
        -------
        Expr
            Entropy in natural logarithm units.
        """

    def kl_divergence(self, /, reference: Distribution) -> Expr:
        """Compute the Kullback-Leibler divergence from this law to a reference law.

        Parameters
        ----------
        reference : Distribution
            Second law in ``KL(self || reference)``; the ordered pair must be supported.

        Returns
        -------
        Expr
            Kullback-Leibler divergence using natural logarithms.
        """

    def fisher_information(self, /) -> list[list[Expr]]:
        """Return the per-observation Fisher information matrix in the law's parameter order."""

    def transformed_pdf(
        self,
        /,
        variable: _SymbolLike,
        inverse: _Scalar,
        *,
        lower: _Scalar | None = None,
        upper: _Scalar | None = None,
    ) -> Expr | PiecewiseValue:
        """Compute the density after a monotone change of variable.

        Substitute the inverse map into the original density and multiply by the absolute
        derivative of that inverse.

        Parameters
        ----------
        variable : Expr or str
            Symbol of the transformed variable.
        inverse : Expr, str, int, or Fraction
            Inverse transformation expressed in ``variable``.
        lower, upper : Expr, str, int, or Fraction, or None, optional
            Lower and upper bounds in the image; ``None`` leaves that side unbounded.

        Returns
        -------
        Expr or PiecewiseValue
            An expression if the applicable support branch is known, or an ordered piecewise
            value otherwise.

        Examples
        --------
        >>> from symrs import systems as s
        >>> law = s.Distribution.uniform(0, 1)
        >>> density = law.transformed_pdf("y", "y/2", lower=0, upper=2)
        >>> density.default.as_rational()
        Fraction(1, 2)
        """

    def independent_sum(self, /, other: Distribution) -> Distribution:
        """Return a closed-form convolution of two independent laws.

        Supported pairs are two normal laws, two Poisson laws, or gamma/exponential laws with
        equal rates.

        Parameters
        ----------
        other : Distribution
            Law of the second, independent summand.

        Returns
        -------
        Distribution
            Law of the sum.
        """

    def independent_ratio(self, /, denominator: Distribution) -> Distribution:
        """Return the exact law of the ratio of two independent distributions when supported."""

    def __truediv__(self, denominator: Distribution, /) -> Distribution:
        """Return the exact law of the independent ratio with ``denominator``."""

    def predictive_pmf(self, /, count: int) -> Expr:
        """Return the exact posterior predictive probability mass at ``count`` for a conjugate count posterior."""
    def _repr_latex_(self, /) -> str: ...

class PiecewiseValue:
    """Represent a probability value with unresolved support conditions.

    Use the value of the first matching branch, or the default if no branch matches.

    Examples
    --------
    >>> from symrs import systems as s
    >>> density = s.Distribution.uniform(0, 2).pdf("x")
    >>> density.default.as_rational()
    Fraction(1, 2)
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __new__(cls, _unconstructible: NoReturn, /) -> PiecewiseValue:
        """Disallow direct construction; probability operations return piecewise values as needed."""

    @property
    def branches(self) -> list[tuple[Expr, str, Expr, Expr | None]]:
        """Branch tuples ``(value, predicate, left, right)`` in first-match order; unary predicates have ``right=None``."""

    @property
    def default(self) -> Expr | None:
        """Value used if no branch matches, or ``None`` if there is no default."""

class NormalInverseGamma:
    """Represent a joint conjugate posterior for an unknown normal mean and variance.

    The variance has an inverse-gamma marginal law. Conditional on it, the mean has a normal
    distribution. Construct the posterior with ``normal_inverse_gamma`` .

    Examples
    --------
    >>> from symrs import systems as s
    >>> posterior = s.normal_inverse_gamma(0, 1, 2, 1, [2])
    >>> posterior.mean().as_rational()
    Fraction(1, 1)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> NormalInverseGamma:
        """Disallow direct construction; use ``normal_inverse_gamma``."""

    def mean(self, /) -> Expr:
        """Return the posterior expectation of the unknown normal mean, when finite."""

    def variance(self, /) -> Expr:
        """Return the posterior variance of the unknown normal mean, when finite."""

    def variance_mean(self, /) -> Expr:
        """Return the posterior expectation of the unknown observation variance, when finite."""

    def variance_variance(self, /) -> Expr:
        """Return the posterior variance of the unknown observation variance, when finite."""

    def predictive_mean(self, /) -> Expr:
        """Return the predictive expectation for a new normal observation, when finite."""

    def predictive_variance(self, /) -> Expr:
        """Return the predictive variance for a new normal observation, when finite."""

    def predictive_pdf(self, /, x: _Scalar) -> Expr | PiecewiseValue:
        """Evaluate the Student's t posterior predictive density for a new observation.

        Parameters
        ----------
        x : Expr, str, int, or Fraction
            Real argument of the predictive density.

        Returns
        -------
        Expr or PiecewiseValue
            An expression if the applicable support branch is known, or an ordered piecewise
            value otherwise.
        """
    def _repr_latex_(self, /) -> str: ...

class MultivariateNormal:
    """A Gaussian law with a positive-definite covariance matrix."""

    def __init__(self, /, mean: Sequence[_Scalar], covariance: Sequence[Sequence[_Scalar]]) -> None:
        """Construct the law from a mean vector and covariance rows."""

    @property
    def mean(self) -> list[Expr]:
        """Return the mean in coordinate order."""

    @property
    def covariance(self) -> list[list[Expr]]:
        """Return the covariance matrix by rows."""

    def log_pdf(self, /, x: Sequence[_Scalar]) -> Expr:
        """Evaluate the natural log density at a point in coordinate order."""

    def marginal(self, /, indices: Sequence[int]) -> MultivariateNormal:
        """Keep the given zero-based coordinates in the requested order."""

    def condition(
        self,
        /,
        observed: Sequence[int],
        values: Sequence[_Scalar],
    ) -> MultivariateNormal:
        """Condition on the given zero-based coordinates and their observation values."""

    def affine_pushforward(
        self,
        /,
        linear: Sequence[Sequence[_Scalar]],
        offset: Sequence[_Scalar],
    ) -> MultivariateNormal:
        """Return the law of ``linear @ x + offset`` for a full-row-rank transformation."""

    def entropy(self, /) -> Expr:
        """Return the differential entropy in nats."""

    def kl_divergence(self, /, reference: MultivariateNormal) -> Expr:
        """Return the directed divergence from this law to ``reference`` in nats."""
    def _repr_latex_(self, /) -> str: ...

class Dirichlet:
    """A Dirichlet law with one positive concentration per category."""

    def __init__(self, /, concentration: Sequence[_Scalar]) -> None:
        """Construct the law in the supplied category order."""

    @property
    def concentration(self) -> list[Expr]:
        """Return the positive concentration parameters."""

    def mean(self, /) -> list[Expr]:
        """Return the category means."""

    def variance(self, /) -> list[Expr]:
        """Return the category variances."""

    def covariance(self, /) -> list[list[Expr]]:
        """Return the covariance matrix by rows."""

    def entropy(self, /) -> Expr:
        """Return differential entropy in nats on the first ``k - 1`` simplex coordinates."""

    def observe_counts(self, /, counts: Sequence[int]) -> Dirichlet:
        """Return the posterior from one nonnegative count per category."""
    def _repr_latex_(self, /) -> str: ...

class Wishart:
    """A real Wishart law over positive-definite matrices."""

    def __init__(self, /, degrees_of_freedom: _Scalar, scale: Sequence[Sequence[_Scalar]]) -> None:
        """Supply a positive-definite scale and degrees of freedom above ``d - 1``."""

    def mean(self, /) -> list[list[Expr]]:
        """Return the mean matrix."""

    def variance(self, /) -> list[list[Expr]]:
        """Return the matrix of componentwise variances."""

    def log_normalizer(self, /) -> Expr:
        """Return the natural logarithm of the density denominator."""
    def _repr_latex_(self, /) -> str: ...

class NormalInverseWishart:
    """The conjugate joint law for a Gaussian mean and covariance."""

    def __init__(
        self,
        /,
        location: Sequence[_Scalar],
        kappa: _Scalar,
        degrees_of_freedom: _Scalar,
        scale: Sequence[Sequence[_Scalar]],
    ) -> None:
        """Construct the joint law from its location, precision factor, and scale parameters."""

    @property
    def location(self) -> list[Expr]:
        """Return the mean-location vector."""

    @property
    def kappa(self) -> Expr:
        """Return the scalar precision factor for the conditional Gaussian."""

    @property
    def degrees_of_freedom(self) -> Expr:
        """Return the inverse-Wishart degrees of freedom."""

    @property
    def scale(self) -> list[list[Expr]]:
        """Return the inverse-Wishart scale matrix."""

    def observe(self, /, samples: Sequence[Sequence[_Scalar]]) -> NormalInverseWishart:
        """Return the posterior from independent observation rows."""
    def _repr_latex_(self, /) -> str: ...

class Factor:
    """A table of nonnegative weights over discrete variables.

    Each scope entry gives a variable ID and its cardinality. Values are row-major
    (the last axis varies fastest), and states are zero-based.
    """

    def __init__(self, /, scope: Sequence[tuple[int, int]], values: Sequence[_Scalar]) -> None:
        """Construct the factor from its ordered axes and flattened table."""

    @property
    def scope(self) -> list[tuple[int, int]]:
        """Return the ordered (variable ID, cardinality) axes."""

    @property
    def values(self) -> list[Expr]:
        """Return the row-major table of exact weights."""
    def _repr_html_(self, /) -> str: ...

class FactorGraph:
    """A product of factors whose weights need not be normalized."""

    def __init__(self, /, factors: Sequence[Factor]) -> None:
        """Construct the product of the supplied factors."""

    def eliminate(
        self,
        /,
        query: Sequence[int],
        evidence: Sequence[tuple[int, int]],
        order: Sequence[int],
    ) -> tuple[Factor, Expr]:
        """Return the posterior and the sum of compatible product weights.

        Evidence entries pair variable IDs with states. The posterior axes follow
        ``query``; ``order`` must list every other unobserved variable exactly once.
        """
    def _repr_latex_(self, /) -> str: ...
    def _repr_html_(self, /) -> str: ...
    def _repr_svg_(self, /) -> str: ...

class SdeSystem:
    """Represent a symbolic system of stochastic differential equations.

    A drift vector describes the deterministic part of the differential; the diffusion matrix
    multiplies the increments of independent Brownian drivers. Use Itô or Stratonovich
    coefficients and convert between the two conventions as needed.

    Parameters
    ----------
    states : sequence of Expr or str
        State symbols, in drift and diffusion-row order.
    time : Expr or str
        Time symbol, distinct from the state symbols.
    drift : sequence of Expr, str, int, or Fraction
        One drift expression per state coordinate.
    diffusion : sequence of sequences of Expr, str, int, or Fraction
        Matrix with one row per state and one column per independent Brownian driver.
    convention : {"ito", "stratonovich"}, optional
        Stochastic convention of the supplied drift; defaults to ``"ito"``.

    Examples
    --------
    >>> from symrs import systems as s
    >>> from symrs import E
    >>> process = s.SdeSystem.scalar("x", "t", "x", "2*x")
    >>> drift, brownian = process.ito_lemma("x**2")
    >>> drift == E("6*x**2") and brownian == [E("4*x**2")]
    True
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __init__(
        self,
        /,
        states: Sequence[_SymbolLike],
        time: _SymbolLike,
        drift: Sequence[_Scalar],
        diffusion: Sequence[Sequence[_Scalar]],
        *,
        convention: str = "ito",
    ) -> None:
        """Create a stochastic differential system from drift and diffusion coefficients."""

    @staticmethod
    def scalar(
        state: _SymbolLike,
        time: _SymbolLike,
        drift: _Scalar,
        diffusion: _Scalar,
        *,
        convention: str = "ito",
    ) -> SdeSystem:
        """Create a system with one state and one Brownian driver.

        Parameters
        ----------
        state : Expr or str
            State symbol.
        time : Expr or str
            Time symbol, distinct from the state.
        drift : Expr, str, int, or Fraction
            Scalar drift coefficient.
        diffusion : Expr, str, int, or Fraction
            Scalar diffusion coefficient.
        convention : {"ito", "stratonovich"}, optional
            Stochastic convention of the supplied drift; defaults to ``"ito"``.

        Returns
        -------
        SdeSystem
            Stochastic differential equation in the specified convention.
        """

    @property
    def drift(self) -> list[Expr]:
        """Drift coefficients in state order and in the current stochastic convention."""

    def in_convention(self, /, convention: str) -> SdeSystem:
        """Express the same process in a different stochastic convention.

        Parameters
        ----------
        convention : {"ito", "stratonovich"}
            Target convention for the drift.

        Returns
        -------
        SdeSystem
            Equivalent system with the convention-dependent drift correction.
        """

    def covariance(self, /) -> list[list[Expr]]:
        """Return the instantaneous covariance matrix ``B B.T``, where ``B`` is the diffusion matrix."""

    def ito_lemma(self, /, observable: _Scalar) -> tuple[Expr, list[Expr]]:
        """Apply Itô's formula to the differential of an observable.

        Parameters
        ----------
        observable : Expr, str, int, or Fraction
            State- and optionally time-dependent expression to differentiate.

        Returns
        -------
        tuple[Expr, list[Expr]]
            Drift including the time derivative, followed by the coefficients of the independent
            Brownian increments.

        Examples
        --------
        >>> from symrs import systems as s
        >>> from symrs import E
        >>> process = s.SdeSystem.scalar("x", "t", 0, 1)
        >>> process.ito_lemma("x**2") == (E(1), [E("2*x")])
        True
        """

    def infinitesimal_generator(self, /, observable: _Scalar) -> Expr:
        """Apply the spatial Itô generator to an observable.

        Parameters
        ----------
        observable : Expr, str, int, or Fraction
            State- and optionally time-dependent expression to differentiate.

        Returns
        -------
        Expr
            Drift and diffusion contributions, excluding the explicit time derivative.
        """

    def backward_equation(self, /) -> SdePde:
        """Return the undiscounted Kolmogorov backward PDE for an observable field."""

    def fokker_planck(self, /) -> SdePde:
        """Return the forward Kolmogorov PDE for the evolving probability density."""

    def feynman_kac(self, /, discount_rate: _Scalar) -> SdePde:
        """Form the discounted Feynman-Kac backward PDE.

        Parameters
        ----------
        discount_rate : Expr, str, int, or Fraction
            Rate multiplying the field in the discount term.

        Returns
        -------
        SdePde
            Backward equation with the specified discount rate.
        """

    def moment_ode_system(self, /, order: int) -> MomentSystem:
        """Form a closed system of ODEs for raw moments.

        Requires polynomial Itô drift and covariance and closure at the requested order; omitted
        higher moments are not approximated.

        Parameters
        ----------
        order : int
            Maximum total degree of the raw monomials.

        Returns
        -------
        MomentSystem
            Dynkin moment equations up to the requested order.
        """
    def _repr_html_(self, /) -> str: ...

class SdePde:
    """Hold a symbolic PDE derived from a stochastic differential system.

    Obtain a forward, backward, or discounted backward equation using the corresponding
    ``SdeSystem`` method.

    Examples
    --------
    >>> from symrs import systems as s
    >>> process = s.SdeSystem.scalar("x", "t", 0, 1)
    >>> process.backward_equation().symbolic_equation("u") == (
    ...     process.feynman_kac(0).symbolic_equation("u")
    ... )
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> SdePde:
        """Disallow direct construction; derive a PDE from an ``SdeSystem``."""

    def symbolic_equation(self, /, field_name: str) -> tuple[Expr, Expr]:
        """Render the PDE as two symbolic expressions.

        Parameters
        ----------
        field_name : str
            Name of the unknown field.

        Returns
        -------
        tuple[Expr, Expr]
            Left- and right-hand sides of the PDE.
        """

    def residual(self, /, field: _Scalar) -> Expr:
        """Evaluate the PDE residual (LHS - RHS) on a concrete candidate field expression."""
    def _repr_latex_(self, /) -> str: ...

class MomentSystem:
    """Hold closed ODEs for the raw moments of an Itô process.

    Obtain this system from ``SdeSystem.moment_ode_system()``.

    Examples
    --------
    >>> from symrs import systems as s
    >>> process = s.SdeSystem.scalar("x", "t", 0, 1)
    >>> lhs, rhs = process.moment_ode_system(2).equation([2])
    >>> rhs.as_rational()
    Fraction(1, 1)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> MomentSystem:
        """Disallow direct construction; use ``SdeSystem.moment_ode_system()``."""

    def equation(self, /, powers: Sequence[int]) -> tuple[Expr, Expr] | None:
        """Look up a raw-moment equation by its monomial exponents.

        Parameters
        ----------
        powers : sequence of int
            One nonnegative exponent per state coordinate.

        Returns
        -------
        tuple[Expr, Expr] or None
            Raw moment and its time derivative, or ``None`` if the moment is outside the
            computed basis.
        """

    def variance_equation(self, /, coordinate: int) -> tuple[Expr, Expr] | None:
        """Look up the variance equation of one state coordinate.

        Parameters
        ----------
        coordinate : int
            Zero-based index in the state list.

        Returns
        -------
        tuple[Expr, Expr] or None
            Variance and its time derivative, or ``None`` if the coordinate is out of range or
            the needed moments are absent.
        """
    def _repr_html_(self, /) -> str: ...

class MalliavinVariation:
    """Itô linearization of a diffusion with respect to its Brownian drivers."""

    def __new__(cls, _unconstructible: NoReturn, /) -> MalliavinVariation:
        """Disallow direct construction; use ``malliavin_variation``."""

    @property
    def jump(self) -> list[list[Expr]]:
        """Return the noise-time initial value in state-by-driver order."""

    @property
    def drift_jacobian(self) -> list[list[Expr]]:
        """Return the state Jacobian of the Itô drift."""

    @property
    def diffusion_jacobians(self) -> list[list[list[Expr]]]:
        """Return the state Jacobian of each diffusion column in driver order."""

    def scalar_affine_derivative(
        self,
        /,
        elapsed: _Scalar,
        brownian_increment: _Scalar,
        state_at_noise_time: _Scalar,
        noise_time: _Scalar,
    ) -> PiecewiseValue | None:
        """Solve the scalar affine Malliavin derivative as ordered branches.

        Measure elapsed time and Brownian increment from the noise time.
        Return None if no scalar affine solution is recognized.
        """
    def _repr_latex_(self, /) -> str: ...

class BelDeltaWeight:
    """A directional Bismut-Elworthy-Li Delta weight in Itô integrand form."""

    def __new__(cls, _unconstructible: NoReturn, /) -> BelDeltaWeight:
        """Disallow direct construction; use ``bel_delta_weight``."""

    @property
    def integrand(self) -> list[list[Expr]]:
        """Return the driver-by-one column to integrate against the Brownian drivers."""
    def _repr_latex_(self, /) -> str: ...

class SdeScheme:
    """Numerical scheme used to derive a symbolic SDE step."""

    EulerMaruyama: ClassVar[SdeScheme]
    Milstein: ClassVar[SdeScheme]
    StratonovichHeun: ClassVar[SdeScheme]
    WeakTaylor2: ClassVar[SdeScheme]

    def __repr__(self, /) -> str:
        """Return the qualified name of the member."""

    def __int__(self, /) -> int:
        """Return the integer discriminant."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SdeScheme:
        """Disallow direct construction; use a named class member."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class SymbolicStep:
    """Simultaneous symbolic next-state expressions for a diffusion."""

    def __init__(
        self,
        /,
        system: SdeSystem,
        scheme: SdeScheme,
        dt: _SymbolLike,
        increments: Sequence[_SymbolLike],
    ) -> None:
        """Derive a symbolic step for the chosen numerical scheme.

        Use distinct, fresh symbols for the time step and Brownian increments.
        """

    @property
    def expressions(self) -> list[Expr]:
        """Return the next-state expressions in state order."""
    def _repr_latex_(self, /) -> str: ...

class TerminalPayoff:
    """A scalar payoff in terminal state, terminal time, and model parameters."""

    def __new__(cls, _unconstructible: NoReturn, /) -> TerminalPayoff:
        """Disallow direct construction; use one of the payoff constructors."""

    @staticmethod
    def expression(expression: _Scalar) -> TerminalPayoff:
        """Use the expression itself, including negative values."""

    @staticmethod
    def positive_part(expression: _Scalar) -> TerminalPayoff:
        """Use the maximum of the expression and zero."""

    @staticmethod
    def indicator_positive(expression: _Scalar) -> TerminalPayoff:
        """Pay one where the expression is strictly positive and zero otherwise."""
    def _repr_latex_(self, /) -> str: ...

class TerminalWeight:
    """A multiplier of the discounted terminal payoff, such as a Greek weight."""

    def __init__(
        self,
        /,
        expression: _Scalar,
        initial: Sequence[_SymbolLike],
        elapsed: _SymbolLike,
        brownian: Sequence[_SymbolLike],
    ) -> None:
        """Bind initial-state, elapsed-time, and total Brownian increment symbols.

        The expression can also use terminal state, terminal time, and model parameters.
        """
    def _repr_latex_(self, /) -> str: ...

class FeynmanKacKernel:
    """A compiled diffusion step, discount rate, terminal payoff, and optional weight."""

    def __init__(
        self,
        /,
        step: SymbolicStep,
        parameters: Sequence[_SymbolLike],
        discount_rate: _Scalar,
        payoff: TerminalPayoff,
        *,
        weight: TerminalWeight | None = None,
    ) -> None:
        """Compile the model and set the order of the runtime parameters."""

    def run(
        self,
        /,
        initial: Sequence[float],
        parameters: Sequence[float],
        time: tuple[float, float],
        steps: int,
        paths: int,
        seed: int,
    ) -> tuple[float, float | None]:
        """Simulate discounted terminal payoffs over the supplied time interval.

        Parameters
        ----------
        time : tuple of float
            Start and end times. Runtime parameters follow compilation order.

        Returns
        -------
        tuple of float and float or None
            Mean discounted payoff and optional mean weighted discounted payoff.
        """

    def emit_rust(self, /) -> str:
        """Emit standalone Rust source defining ``symrs_feynman_kac``."""

    def emit_c99(self, /) -> str:
        """Emit a C99 translation unit defining ``symrs_feynman_kac``."""
    def _repr_html_(self, /) -> str: ...

class Component:
    """Represent an ideal linear circuit element.

    Use a named constructor for a passive element, independent source, dependent source, or
    ideal op-amp. Each terminal pair is ordered positive then negative; node zero is ground.

    Examples
    --------
    >>> from symrs import systems as s
    >>> source = s.Component.voltage_source((1, 0), 6)
    >>> resistor = s.Component.resistor((1, 0), 3)
    >>> circuit = s.Netlist([("V", source), ("R", resistor)])
    >>> circuit.solve([s.Probe.current("R")])[0].as_rational()
    Fraction(2, 1)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> Component:
        """Disallow direct construction; use a named component constructor."""

    @staticmethod
    def resistor(terminals: tuple[int, int], value: _Scalar) -> Component:
        """Construct a resistor.

        Parameters
        ----------
        terminals : tuple[int, int]
            Positive and negative node numbers, with zero denoting ground.
        value : Expr, str, int, or Fraction
            Resistance.

        Returns
        -------
        Component
            Element to include in a named netlist branch.
        """

    @staticmethod
    def capacitor(
        terminals: tuple[int, int],
        value: _Scalar,
        initial_voltage: _Scalar | None = None,
    ) -> Component:
        """Construct a capacitor.

        Parameters
        ----------
        terminals : tuple[int, int]
            Positive and negative node numbers, with zero denoting ground.
        value : Expr, str, int, or Fraction
            Capacitance.

        Returns
        -------
        Component
            Element to include in a named netlist branch.
        """

    @staticmethod
    def inductor(
        terminals: tuple[int, int],
        value: _Scalar,
        initial_current: _Scalar | None = None,
    ) -> Component:
        """Construct an inductor.

        Parameters
        ----------
        terminals : tuple[int, int]
            Positive and negative node numbers, with zero denoting ground.
        value : Expr, str, int, or Fraction
            Inductance.

        Returns
        -------
        Component
            Element to include in a named netlist branch.
        """

    @staticmethod
    def voltage_source(terminals: tuple[int, int], value: _Scalar) -> Component:
        """Construct an independent voltage source.

        Parameters
        ----------
        terminals : tuple[int, int]
            Positive and negative node numbers, with zero denoting ground.
        value : Expr, str, int, or Fraction
            Laplace-domain voltage of the positive node relative to the negative node.

        Returns
        -------
        Component
            Element to include in a named netlist branch.
        """

    @staticmethod
    def current_source(terminals: tuple[int, int], value: _Scalar) -> Component:
        """Construct an independent current source.

        Parameters
        ----------
        terminals : tuple[int, int]
            Positive and negative node numbers, with zero denoting ground.
        value : Expr, str, int, or Fraction
            Laplace-domain current directed from the positive node to the negative node.

        Returns
        -------
        Component
            Element to include in a named netlist branch.
        """

    @staticmethod
    def vccs(output: tuple[int, int], control: tuple[int, int], gain: _Scalar) -> Component:
        """Construct a voltage-controlled current source.

        Parameters
        ----------
        output : tuple[int, int]
            Positive and negative output node numbers.
        control : tuple[int, int]
            Positive and negative nodes defining the control voltage.
        gain : Expr, str, int, or Fraction
            Transconductance multiplying the control voltage.

        Returns
        -------
        Component
            Element to include in a named netlist branch.
        """

    @staticmethod
    def vcvs(output: tuple[int, int], control: tuple[int, int], gain: _Scalar) -> Component:
        """Construct a voltage-controlled voltage source.

        Parameters
        ----------
        output : tuple[int, int]
            Positive and negative output node numbers.
        control : tuple[int, int]
            Positive and negative nodes defining the control voltage.
        gain : Expr, str, int, or Fraction
            Gain multiplying the control voltage.

        Returns
        -------
        Component
            Element to include in a named netlist branch.
        """

    @staticmethod
    def cccs(output: tuple[int, int], control: _SymbolLike, gain: _Scalar) -> Component:
        """Construct a current-controlled current source.

        Parameters
        ----------
        output : tuple[int, int]
            Positive and negative output node numbers.
        control : Expr or str
            Name of the branch supplying its oriented current.
        gain : Expr, str, int, or Fraction
            Gain multiplying the control current.

        Returns
        -------
        Component
            Element to include in a named netlist branch.
        """

    @staticmethod
    def ccvs(output: tuple[int, int], control: _SymbolLike, gain: _Scalar) -> Component:
        """Construct a current-controlled voltage source.

        Parameters
        ----------
        output : tuple[int, int]
            Positive and negative output node numbers.
        control : Expr or str
            Name of the branch supplying its oriented current.
        gain : Expr, str, int, or Fraction
            Transresistance multiplying the control current.

        Returns
        -------
        Component
            Element to include in a named netlist branch.
        """

    @staticmethod
    def ideal_opamp(output: tuple[int, int], input: tuple[int, int]) -> Component:
        """Construct an ideal op-amp with zero input current and zero differential input voltage.

        Parameters
        ----------
        output : tuple[int, int]
            Positive and negative output node numbers.
        input : tuple[int, int]
            Positive and negative input node numbers.

        Returns
        -------
        Component
            Element to include in a named netlist branch.
        """

class Probe:
    """Specify a voltage difference or a directed branch-current measurement.

    Create probes with ``Probe.voltage`` or ``Probe.current`` and pass them to a ``Netlist``
    calculation.

    Examples
    --------
    >>> from symrs import systems as s
    >>> circuit = s.Netlist([("V", s.Component.voltage_source((1, 0), 3))])
    >>> circuit.solve([s.Probe.voltage(1)])[0].as_rational()
    Fraction(3, 1)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> Probe:
        """Disallow direct construction; use ``Probe.voltage`` or ``Probe.current``."""

    @staticmethod
    def voltage(positive: int, negative: int = 0) -> Probe:
        """Measure the positive node voltage minus the negative node voltage.

        Parameters
        ----------
        positive : int
            Positive node number.
        negative : int, optional
            Negative node number; defaults to ground (zero).

        Returns
        -------
        Probe
            Differential voltage probe.
        """

    @staticmethod
    def current(branch: _SymbolLike) -> Probe:
        """Measure the current directed from a branch's positive terminal to its negative terminal.

        Parameters
        ----------
        branch : Expr or str
            Name of the component branch to measure.

        Returns
        -------
        Probe
            Directed current probe.
        """

class Netlist:
    """Analyze a linear circuit symbolically in the Laplace domain.

    Modified nodal analysis solves for node voltages and branch currents. The circuit uses node
    zero as ground and identifies branches by name.

    Parameters
    ----------
    components : sequence of (Expr or str, Component) pairs
        Uniquely named components, including any referenced control branches.
    laplace : Expr or str or None, optional
        Laplace variable; ``None`` uses ``"s"``.

    Examples
    --------
    >>> from symrs import systems as s
    >>> circuit = s.Netlist([
    ...     ("V", s.Component.voltage_source((1, 0), 2)),
    ...     ("R1", s.Component.resistor((1, 2), 1)),
    ...     ("R2", s.Component.resistor((2, 0), 1)),
    ... ])
    >>> circuit.transfer_function("V", s.Probe.voltage(2)).as_rational()
    Fraction(1, 2)
    """

    def _repr_html_(self, /) -> str:
        """Return HTML for notebook display."""

    def _repr_svg_(self, /) -> str:
        """Return SVG for notebook display."""

    def __init__(
        self,
        /,
        components: Sequence[tuple[_SymbolLike, Component]],
        laplace: _SymbolLike | None = None,
    ) -> None:
        """Create a Laplace-domain netlist from named circuit elements."""

    def solve(self, /, probes: Sequence[Probe]) -> list[Expr]:
        """Solve once and return the nominal readings for the requested probes.

        Parameters
        ----------
        probes : sequence of Probe
            Measurements to extract with all sources at their declared values.

        Returns
        -------
        list[Expr]
            Laplace-domain readings in probe order.
        """

    def transfer_function(self, /, input: _SymbolLike, output: Probe) -> Expr:
        """Compute the response to a unit independent input source.

        Other independent sources are suppressed and dependent devices remain active.

        Parameters
        ----------
        input : Expr or str
            Name of the independent source used as the input.
        output : Probe
            Output voltage or branch-current measurement.

        Returns
        -------
        Expr
            Transfer function from the input source to the output probe.
        """

    def port_impedance(self, /, terminals: tuple[int, int]) -> Expr:
        """Compute the driving-point impedance at a port.

        Independent voltage sources are shorted and independent current sources are opened. The
        test current enters the positive terminal and leaves the negative one.

        Parameters
        ----------
        terminals : tuple[int, int]
            Positive and negative node numbers, with zero denoting ground.

        Returns
        -------
        Expr
            Port voltage per unit test current.
        """

    def bode_sensitivity(
        self, /, input: _SymbolLike, output: Probe, frequency: _SymbolLike, parameter: _SymbolLike
    ) -> tuple[Expr, Expr]:
        """Differentiate log magnitude and phase with respect to a circuit parameter.

        The derivatives are multiplied by the parameter and are defined away from zeros and
        poles of the response. The phase derivative is local and does not unwrap phase.

        Parameters
        ----------
        input : Expr or str
            Name of the independent source used as the input.
        output : Probe
            Output voltage or branch-current measurement.
        frequency : Expr or str
            Fresh symbol for real angular frequency on the imaginary axis.
        parameter : Expr or str
            Real circuit parameter with respect to which to differentiate.

        Returns
        -------
        tuple[Expr, Expr]
            Normalized sensitivities of natural log magnitude and phase in radians, in that
            order.
        """

    @staticmethod
    def from_spice(text: str) -> SpiceNetlist:
        """Parse a SPICE deck with its node, source, and parameter names."""

    def to_spice(self, /, title: str) -> str:
        """Serialize the netlist to a SPICE deck with the given title."""

class SpiceNetlist:
    """SPICE deck with the circuit and its source-format names."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SpiceNetlist: ...

    @property
    def title(self) -> str: ...
    @property
    def params(self) -> dict[str, Expr]:
        """Parameter expressions by normalized lowercase name."""

    @property
    def laplace(self) -> str:
        """Laplace symbol used in the circuit."""

    @property
    def netlist(self) -> Netlist:
        """Underlying circuit netlist."""

    def node(self, /, name: str) -> int:
        """Return the integer node index for a case-insensitive SPICE name."""

    def node_name(self, /, node: int) -> str:
        """Return the original name for the given node index."""

    def source(self, /, name: str) -> str:
        """Resolve a case-insensitive source name to a netlist label."""

    def to_spice(self, /, title: str | None = None) -> str:
        """Serialize the deck, preserving its original title when omitted."""

class _SystemsModule(Protocol):
    """Define the interface of the native systems namespace."""

    ReactionNetwork: type[_types.ReactionNetwork]
    DeficiencyAnalysis: type[_types.DeficiencyAnalysis]
    LinkageClass: type[_types.LinkageClass]
    HurwitzAnalysis: type[_types.HurwitzAnalysis]
    AcrInvariant: type[_types.AcrInvariant]
    AlgebraicAcrResult: type[_types.AlgebraicAcrResult]
    BalancedEquation: type[_types.BalancedEquation]
    BifurcationRegion: type[_types.BifurcationRegion]
    BifurcationWitness: type[_types.BifurcationWitness]
    FastSlowSystem: type[_types.FastSlowSystem]
    MolecularFormula: type[_types.MolecularFormula]
    NetPathway: type[_types.NetPathway]
    PathwayResult: type[_types.PathwayResult]
    PositiveSteadyState: type[_types.PositiveSteadyState]
    PositiveSteadyStates: type[_types.PositiveSteadyStates]
    ReducedSystem: type[_types.ReducedSystem]
    ScaledConservationLaw: type[_types.ScaledConservationLaw]
    ShinarFeinbergCandidate: type[_types.ShinarFeinbergCandidate]
    ShinarFeinbergCertificate: type[_types.ShinarFeinbergCertificate]
    CausalSequence: type[_types.CausalSequence]
    ZTransform: type[_types.ZTransform]
    InverseZTransform: type[_types.InverseZTransform]
    DigitalFilter: type[_types.DigitalFilter]
    Distribution: type[_types.Distribution]
    PiecewiseValue: type[_types.PiecewiseValue]
    NormalInverseGamma: type[_types.NormalInverseGamma]
    MultivariateNormal: type[_types.MultivariateNormal]
    Dirichlet: type[_types.Dirichlet]
    Wishart: type[_types.Wishart]
    NormalInverseWishart: type[_types.NormalInverseWishart]
    Factor: type[_types.Factor]
    FactorGraph: type[_types.FactorGraph]
    SdeSystem: type[_types.SdeSystem]
    SdePde: type[_types.SdePde]
    MomentSystem: type[_types.MomentSystem]
    MalliavinVariation: type[_types.MalliavinVariation]
    BelDeltaWeight: type[_types.BelDeltaWeight]
    SdeScheme: type[_types.SdeScheme]
    SymbolicStep: type[_types.SymbolicStep]
    TerminalPayoff: type[_types.TerminalPayoff]
    TerminalWeight: type[_types.TerminalWeight]
    FeynmanKacKernel: type[_types.FeynmanKacKernel]
    Component: type[_types.Component]
    Probe: type[_types.Probe]
    Netlist: type[_types.Netlist]
    SpiceNetlist: type[_types.SpiceNetlist]

    def shinar_feinberg_candidates(
        self, /, network: _types.ReactionNetwork
    ) -> list[_types.ShinarFeinbergCandidate]:
        """Find deficiency-one nonterminal pairs differing by one species copy."""

    def certify_shinar_feinberg(
        self, /, network: _types.ReactionNetwork, species: str, point: dict[str, _CrntScalar]
    ) -> _types.ShinarFeinbergCertificate | None:
        """Prove structural ACR with a verified positive steady-state witness."""

    def certify_algebraic_acr(
        self, /, network: _types.ReactionNetwork, species: str, point: dict[str, _CrntScalar] | None = None
    ) -> _types.AlgebraicAcrResult:
        """Extract a guarded linear concentration invariant from a saturated steady-state ideal."""

    def multistationarity_region(
        self, /, network: _types.ReactionNetwork, totals: Sequence[_Scalar] = ()
    ) -> _types.BifurcationRegion:
        """Find the rates and totals allowing distinct positive equilibria in one class."""

    def saddle_node_region(
        self, /, network: _types.ReactionNetwork, varying_rate: _SymbolLike, totals: Sequence[_Scalar] = ()
    ) -> _types.BifurcationRegion:
        """Find simple equilibrium folds along a chosen rate, at fixed class totals."""

    def spectral_hopf_region(
        self, /, network: _types.ReactionNetwork, totals: Sequence[_Scalar] = ()
    ) -> _types.BifurcationRegion:
        """Find positive equilibria with a simple imaginary pair and otherwise stable spectrum."""

    def positive_steady_states(
        self, /, network: _types.ReactionNetwork, parameters: dict[str, _CrntScalar] | None = None, totals: Sequence[_Scalar] = ()
    ) -> _types.PositiveSteadyStates:
        """Count and isolate the positive equilibrium fiber at exact rational parameters."""

    def minimum_net_pathway(
        self, /, network: _types.ReactionNetwork, target: Sequence[int], *, max_reaction_uses: int | None = None
    ) -> _types.PathwayResult:
        """Minimize directed reaction uses subject to a specified net species change."""

    def balance_equation(
        self, /, reactants: Sequence[str], products: Sequence[str]
    ) -> _types.BalancedEquation | None:
        """Balance an equation with strictly positive integers conserving atoms and charge."""

    def z_transform(
        self, /, sequence: _types.CausalSequence, variable: _SymbolLike | None = None
    ) -> _types.ZTransform:
        """Compute the unilateral Z transform of a causal sequence."""

    def inverse_z_transform(
        self, /, transfer: _Scalar, variable: _SymbolLike | None = None
    ) -> _types.InverseZTransform:
        """Invert a rational Z transform as a causal sequence."""

    def beta_binomial(
        self, /, alpha: _Scalar, beta: _Scalar, successes: int, trials: int
    ) -> _types.Distribution:
        """Update a beta prior with a binomial observation."""

    def gamma_poisson(
        self, /, shape: _Scalar, rate: _Scalar, total: int, observations: int
    ) -> _types.Distribution:
        """Update a gamma prior with independent unit-exposure Poisson counts."""

    def normal_normal(
        self,
        /,
        mean: _Scalar,
        variance: _Scalar,
        observation_variance: _Scalar,
        samples: Sequence[_Scalar],
    ) -> _types.Distribution:
        """Update a normal prior for a mean with known observation variance."""

    def normal_inverse_gamma(
        self,
        /,
        location: _Scalar,
        kappa: _Scalar,
        shape: _Scalar,
        scale: _Scalar,
        samples: Sequence[_Scalar],
    ) -> _types.NormalInverseGamma:
        """Update a joint conjugate prior for an unknown normal mean and variance."""

    def entropy(self, /, distribution: _types.Distribution) -> Expr:
        """Compute Shannon entropy or differential entropy for a probability law."""

    def kl_divergence(
        self, /, distribution: _types.Distribution, reference: _types.Distribution
    ) -> Expr:
        """Compute the Kullback-Leibler divergence from one law to a reference law."""

    def fisher_information(self, /, distribution: _types.Distribution) -> list[list[Expr]]:
        """Compute the per-observation Fisher information matrix."""

    def shannon_entropy(self, /, probabilities: Sequence[_Scalar]) -> Expr:
        """Compute Shannon entropy for an exact finite probability vector."""

    def order_statistic_pmf(
        self, /, law: _types.Distribution, sample_size: int, rank: int, k: int
    ) -> Expr:
        """Compute the exact PMF of an integer-valued order statistic."""

    def malliavin_variation(self, /, system: _types.SdeSystem) -> _types.MalliavinVariation:
        """Form the Malliavin variational equation, converting to Itô first."""

    def bel_delta_weight(
        self,
        /,
        system: _types.SdeSystem,
        initial_state_jacobian: Sequence[Sequence[_Scalar]],
        direction: Sequence[_Scalar],
        horizon: _Scalar,
    ) -> _types.BelDeltaWeight:
        """Build a BEL Delta integrand from a flow Jacobian and a direction.

        The caller supplies the actual flow Jacobian and ensures the hypotheses
        for the BEL identity.
        """

    def gbm_vega_weight(
        self,
        /,
        volatility: _Scalar,
        horizon: _Scalar,
        brownian_increment: _Scalar,
    ) -> Expr:
        """Return the exact terminal Vega weight for scalar geometric Brownian motion.

        The horizon must be positive, the volatility nonzero, and the payoff
        must have no explicit volatility dependence.
        """

class _SupportsSmtFormula(Protocol):
    """Define the conversion protocol for inputs to symbolic verification."""

    def to_smt_formula(self, /) -> SmtFormula:
        """Return this object's quantifier-free ``SmtFormula`` representation."""


class Transition:
    """Represent a deterministic simultaneous polynomial state update.

    Every right-hand side is evaluated in the old state. A coordinate not assigned by the update
    keeps its value.

    Parameters
    ----------
    coordinates : sequence of Expr or str
        Distinct symbols of the polynomial ring.
    assignments : sequence of (Expr or str, Expr, str, int, or Fraction) pairs
        Target coordinates and their new values as polynomials in the declared coordinates.

    Examples
    --------
    >>> from symrs import verify as v
    >>> step = v.Transition(["x"], [("x", "x-1")])
    >>> step.verify_ranking(v.Ge("x", 1), "x").status
    'verified'
    """

    def __init__(
        self,
        /,
        coordinates: Sequence[_SymbolLike],
        assignments: Sequence[tuple[_SymbolLike, _Scalar]],
    ) -> None:
        """Create a simultaneous update in the polynomial ring of the given coordinates."""

    @property
    def coordinates(self) -> list[str]:
        """Declared coordinate names in canonical symbol order."""

    def synthesize_invariants(
        self, /, initial: Sequence[_Scalar], max_degree: int, *, mode: str = "fixed"
    ) -> list[Expr]:
        """Find degree-bounded polynomial invariants of this update.

        Parameters
        ----------
        initial : sequence of Expr, str, int, or Fraction
            Polynomials generating the ideal of initial equalities.
        max_degree : int
            Maximum total degree of the returned generators.
        mode : {"fixed", "inductive"}, optional
            In ``"fixed"`` mode each polynomial is unchanged by substitution of the update. In
            ``"inductive"`` mode the update pulls each polynomial back into the ideal generated
            by the returned family.

        Returns
        -------
        list[Expr]
            Basis of polynomial invariants in the initial ideal over the rationals.

        Examples
        --------
        >>> from symrs import verify as v
        >>> transition = v.Transition(["x", "y"], [("x", "x+1"), ("y", "y+1")])
        >>> basis = transition.synthesize_invariants(["x-y"], 1)
        >>> len(basis), v.smt_solve(~v.Eq(basis[0]).iff(v.Eq("x-y"))).status
        (1, 'unsat')
        """

    def ideal_fixpoint(self, /, initial: Sequence[_Scalar]) -> list[Expr]:
        """Compute the subideal of the initial ideal stabilized by pullback.

        Parameters
        ----------
        initial : sequence of Expr, str, int, or Fraction
            Polynomials generating the ideal of initial equalities.

        Returns
        -------
        list[Expr]
            Generators of the largest pullback-stable subideal of the initial ideal, if the
            chain stabilizes within the limits.
        """

    def verify_ranking(self, /, domain: _SmtFormulaInput, ranking: _Scalar) -> RankingResult:
        """Check nonnegativity and unit decrease of a polynomial ranking.

        On each enabled state, the current ranking must be nonnegative and at least one greater
        than the ranking after the simultaneous update.

        Parameters
        ----------
        domain : SmtFormula, RealFormula, or object with to_smt_formula
            Set of states at which the update may run.
        ranking : Expr, str, int, or Fraction
            Polynomial candidate ranking in the transition coordinates.

        Returns
        -------
        RankingResult
            Proof status, exact countermodel on failure, or reason the check is inconclusive.
        """

    def synthesize_linear_ranking(self, /, domain: _SmtFormulaInput) -> Expr | None:
        """Find an affine ranking using exact linear programming.

        This method requires affine updates and searches for a nonnegative function that drops
        by at least one on every enabled step.

        Parameters
        ----------
        domain : SmtFormula, RealFormula, or object with to_smt_formula
            Conjunction of affine comparisons (not disequalities) describing enabled states.

        Returns
        -------
        Expr or None
            A rational affine ranking, or ``None`` if no such ranking exists.
        """

class RankingResult:
    """Report whether a candidate ranking proves termination.

    The outcome distinguishes a proof, an exact counterexample to an obligation, and an
    inconclusive check.

    Examples
    --------
    >>> from symrs import verify as v
    >>> step = v.Transition(["x"], [("x", "x-1")])
    >>> result = step.verify_ranking(v.Ge("x", 1), "-x")
    >>> result.status, result.obligation
    ('counterexample', 'nonnegative')
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> RankingResult:
        """Disallow direct construction; verify a candidate ranking instead."""

    @property
    def status(self) -> str:
        """One of ``"verified"``, ``"counterexample"`` or ``"unknown"``."""

    @property
    def obligation(self) -> str | None:
        """Unproved obligation (``"nonnegative"`` or ``"unit_decrease"``), or ``None`` on success."""

    @property
    def model(self) -> SmtModel | None:
        """Exact counterexample model, or ``None`` if no counterexample was returned."""

    @property
    def reason(self) -> str | None:
        """Explanation of an unknown outcome, or ``None`` for a conclusive outcome."""
    def _repr_html_(self, /) -> str: ...

class SmtFormula:
    """Represent a quantifier-free Boolean formula over exact polynomial comparisons.

    Atomic formulas can be Boolean propositions or relations between real polynomials with
    rational coefficients. Use ``&`` , ``|`` and ``~`` to combine formulas, and ``solve()`` to
    check satisfiability. Python truth coercion is not supported.

    Examples
    --------
    >>> from symrs import verify as v
    >>> formula = v.Eq("x**2", 2) & v.Gt("x", 0)
    >>> result = formula.solve()
    >>> result.is_sat and result.model.satisfies(formula)
    True
    """

    def _repr_latex_(self, /) -> str:
        """Return LaTeX for notebook display."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SmtFormula:
        """Disallow direct construction; use a named formula constructor or a logical operator."""

    @staticmethod
    def truth(value: bool) -> SmtFormula:
        """Construct a constant Boolean formula.

        Parameters
        ----------
        value : bool
            Truth value of the constant formula.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    @staticmethod
    def proposition(name: str) -> SmtFormula:
        """Construct a named Boolean proposition independent of the real variables.

        Parameters
        ----------
        name : str
            Name of the Boolean proposition.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    @staticmethod
    def compare(left: _Scalar, relation: str, right: _Scalar | None = None) -> SmtFormula:
        """Construct an exact comparison between polynomial expressions.

        Parameters
        ----------
        left : Expr, str, int, or Fraction
            Left polynomial expression.
        relation : str
            One of ``"=="``, ``"!="``, ``"<"``, ``"<="``, ``">"`` and ``">="``.
        right : Expr, str, int, or Fraction, or None, optional
            Right polynomial expression; ``None`` compares to zero.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.

        Examples
        --------
        >>> from symrs import verify as v
        >>> v.SmtFormula.compare("x*x", "<", 0).solve().status
        'unsat'
        """

    @staticmethod
    def eq(lhs: _Scalar, rhs: _Scalar = 0) -> SmtFormula:
        """Construct the equality ``lhs == rhs``.

        Parameters
        ----------
        lhs : Expr, str, int, or Fraction
            Left polynomial expression.
        rhs : Expr, str, int, or Fraction, optional
            Right polynomial expression; defaults to zero.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    @staticmethod
    def ne(lhs: _Scalar, rhs: _Scalar = 0) -> SmtFormula:
        """Construct the disequality ``lhs != rhs``.

        Parameters
        ----------
        lhs : Expr, str, int, or Fraction
            Left polynomial expression.
        rhs : Expr, str, int, or Fraction, optional
            Right polynomial expression; defaults to zero.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    @staticmethod
    def lt(lhs: _Scalar, rhs: _Scalar = 0) -> SmtFormula:
        """Construct the strict inequality ``lhs < rhs``.

        Parameters
        ----------
        lhs : Expr, str, int, or Fraction
            Left polynomial expression.
        rhs : Expr, str, int, or Fraction, optional
            Right polynomial expression; defaults to zero.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    @staticmethod
    def le(lhs: _Scalar, rhs: _Scalar = 0) -> SmtFormula:
        """Construct the weak inequality ``lhs <= rhs``.

        Parameters
        ----------
        lhs : Expr, str, int, or Fraction
            Left polynomial expression.
        rhs : Expr, str, int, or Fraction, optional
            Right polynomial expression; defaults to zero.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    @staticmethod
    def gt(lhs: _Scalar, rhs: _Scalar = 0) -> SmtFormula:
        """Construct the strict inequality ``lhs > rhs``.

        Parameters
        ----------
        lhs : Expr, str, int, or Fraction
            Left polynomial expression.
        rhs : Expr, str, int, or Fraction, optional
            Right polynomial expression; defaults to zero.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    @staticmethod
    def ge(lhs: _Scalar, rhs: _Scalar = 0) -> SmtFormula:
        """Construct the weak inequality ``lhs >= rhs``.

        Parameters
        ----------
        lhs : Expr, str, int, or Fraction
            Left polynomial expression.
        rhs : Expr, str, int, or Fraction, optional
            Right polynomial expression; defaults to zero.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    @staticmethod
    def all(formulas: Sequence[_SmtFormulaInput]) -> SmtFormula:
        """Construct the conjunction of a sequence of formulas.

        Parameters
        ----------
        formulas : sequence of SmtFormula, RealFormula, or object with to_smt_formula inputs
            Operands; an empty sequence represents truth.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    def __and__(self, value: _SmtFormulaInput, /) -> SmtFormula:
        """Construct the conjunction ``self & value``."""

    def __rand__(self, value: SmtFormula, /) -> SmtFormula:
        """Construct the reflected conjunction ``value & self``."""

    @staticmethod
    def any(formulas: Sequence[_SmtFormulaInput]) -> SmtFormula:
        """Construct the disjunction of a sequence of formulas.

        Parameters
        ----------
        formulas : sequence of SmtFormula, RealFormula, or object with to_smt_formula inputs
            Operands; an empty sequence represents falsehood.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    def __or__(self, value: _SmtFormulaInput, /) -> SmtFormula:
        """Construct the disjunction ``self | value``."""

    def __ror__(self, value: SmtFormula, /) -> SmtFormula:
        """Construct the reflected disjunction ``value | self``."""

    def __invert__(self, /) -> SmtFormula:
        """Construct the negation ``~self``."""

    def implies(self, /, other: _SmtFormulaInput) -> SmtFormula:
        """Construct a logical implication from this formula to another.

        Parameters
        ----------
        other : SmtFormula, RealFormula, or object with to_smt_formula
            Other formula to combine with this one.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    def iff(self, /, other: _SmtFormulaInput) -> SmtFormula:
        """Construct a logical equivalence between this formula and another.

        Parameters
        ----------
        other : SmtFormula, RealFormula, or object with to_smt_formula
            Other formula to combine with this one.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    @staticmethod
    def from_real_formula(formula: RealFormula) -> SmtFormula:
        """Convert a quantifier-free real formula without eliminating quantifiers.

        Parameters
        ----------
        formula : RealFormula
            Real formula with no quantified variables.

        Returns
        -------
        SmtFormula
            Symbolic formula for the requested relation or logical operation.
        """

    def solve(self, /, *, max_theory_checks: int = 65_536) -> SmtResult:
        """Check whether this formula is satisfiable over the reals and Booleans.

        Parameters
        ----------
        max_theory_checks : int, optional
            Maximum number of real-arithmetic theory checks. Defaults to 65_536.

        Returns
        -------
        SmtResult
            Satisfiable with an exact model, unsatisfiable, or unknown if the solver cannot
            decide within its limits.
        """

    def __bool__(self, /) -> bool:
        """Raise ``TypeError`` instead of coercing a symbolic formula to a Python Boolean."""

_SmtFormulaInput = SmtFormula | RealFormula | _SupportsSmtFormula

class SmtResult:
    """Record the outcome of an exact satisfiability query.

    A satisfiable result supplies a model. An unknown result is neither a model nor a proof of
    unsatisfiability.

    Examples
    --------
    >>> from symrs import verify as v
    >>> result = v.smt_solve(v.Lt("x*x", 0))
    >>> result.status, result.model
    ('unsat', None)
    """

    def _repr_html_(self, /) -> str:
        """Return HTML for notebook display."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SmtResult:
        """Disallow direct construction; solve an SMT formula to obtain a result."""

    @property
    def status(self) -> str:
        """One of ``"sat"``, ``"unsat"`` or ``"unknown"``."""

    @property
    def is_sat(self) -> bool:
        """Whether the solver found a satisfying model."""

    @property
    def is_unsat(self) -> bool:
        """Whether the solver proved unsatisfiability."""

    @property
    def is_unknown(self) -> bool:
        """Whether the solver did not decide satisfiability."""

    @property
    def model(self) -> SmtModel | None:
        """Exact satisfying model, or ``None`` when the result is not satisfiable."""

    @property
    def reason(self) -> str | None:
        """Explanation of an unknown outcome, or ``None`` for a conclusive outcome."""

    @property
    def conflicts(self) -> list[NlsatConflict]:
        """Return learned theory clauses, populated only for NlsatSolver UNSAT results."""

class NlsatLimits:
    """Variable, cell, and work limits for one NLSAT theory check."""

    def __init__(
        self,
        /,
        *,
        max_variables: int | None = None,
        max_cells: int | None = None,
        max_steps: int | None = None,
        geometry: RealGeometryLimits | None = None,
    ) -> None:
        """Set the per-check problem and work limits."""

class NlsatConflict:
    """A learned theory clause represented by the signed atoms it rules out jointly."""

    def __new__(cls, _unconstructible: NoReturn, /) -> NlsatConflict:
        """Disallow direct construction; use ``SmtResult.conflicts``."""

    @property
    def constraints(self) -> list[SmtFormula]:
        """Return signed atoms that cannot hold together."""

    @property
    def learned_cells(self) -> int:
        """Return the number of learned cells for this conflict."""

    @property
    def skipped_stages(self) -> int:
        """Return the number of stages skipped while learning the conflict."""

class SmtLib2Script:
    """Parsed assertions and command metadata from a standalone SMT-LIB 2 script."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SmtLib2Script: ...

    @property
    def logic(self) -> str | None:
        """Declared logic, if the script selects one."""

    @property
    def declarations(self) -> dict[str, str]:
        """Declared symbols mapped to their SMT-LIB sorts."""

    @property
    def assertions(self) -> list[SmtFormula]:
        """Assertions in script order."""

    @property
    def check_sat(self) -> bool: ...
    @property
    def include_get_model(self) -> bool: ...

class SmtLimits:
    """Resource limits for SMT-NRA solving across CAD and NLSAT backends."""

    def __init__(
        self,
        *,
        max_formula_nodes: int | None = None,
        max_theory_checks: int | None = None,
        cad_limits: RealGeometryLimits | None = None,
        nlsat_limits: NlsatLimits | None = None,
        virtual_substitution: bool = True,
    ) -> None: ...
    def _repr_html_(self, /) -> str: ...

class SmtSolver:
    """Exact nonlinear SMT with a selectable real-arithmetic backend."""

    def __init__(
        self,
        /,
        *,
        backend: Literal["cad", "nlsat"] = "cad",
        max_theory_checks: int | None = None,
        nlsat_limits: NlsatLimits | None = None,
        cad_limits: RealGeometryLimits | None = None,
        limits: SmtLimits | None = None,
    ) -> None:
        """Choose a backend and set its theory-check budget."""

    def solve(self, /, formula: _SmtFormulaInput) -> SmtResult:
        """Check a formula for satisfiability over the reals and Booleans."""

    def solve_all(self, /, formulas: Iterable[_SmtFormulaInput]) -> SmtResult:
        """Check the conjunction with one model and theory-check budget."""

    def solve_smtlib2(self, /, script: str) -> SmtResult:
        """Solve a supported SMT-LIB 2 script with this solver backend and its limits."""

class NlsatSolver:
    """Conflict-driven exact nonlinear SMT that reports learned clauses on UNSAT."""

    def __init__(
        self,
        /,
        *,
        limits: NlsatLimits | None = None,
        max_theory_checks: int = 65_536,
    ) -> None:
        """Set the per-check limits and total theory-check budget."""

    def solve(self, /, formula: _SmtFormulaInput) -> SmtResult:
        """Check a formula for satisfiability and retain learned UNSAT clauses."""

    def solve_all(self, /, formulas: Iterable[_SmtFormulaInput]) -> SmtResult:
        """Check the conjunction and retain learned UNSAT clauses."""

class SmtModel:
    """Hold exact real and Boolean assignments for a witness or counterexample.

    Real assignments are algebraic numbers represented by certified roots. A model can be
    checked against a formula without running another satisfiability search.

    Examples
    --------
    >>> from symrs import verify as v
    >>> formula = v.SmtFormula.proposition("p") & v.Eq("x", 2)
    >>> model = v.smt_solve(formula).model
    >>> model.proposition("p"), model.satisfies(formula)
    (True, True)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> SmtModel:
        """Disallow direct construction; obtain a model from a solver or verifier result."""

    def real(self, /, variable: _SymbolLike) -> AlgebraicWitness | None:
        """Look up the exact real value assigned to a variable.

        Parameters
        ----------
        variable : Expr or str
            Real variable to look up.

        Returns
        -------
        AlgebraicWitness or None
            Certified assignment, or ``None`` if the variable is absent.
        """

    def proposition(self, /, name: str) -> bool | None:
        """Look up a Boolean proposition in the model.

        Parameters
        ----------
        name : str
            Name of the proposition to look up.

        Returns
        -------
        bool or None
            Assigned truth value, or ``None`` if the proposition is absent.
        """

    def satisfies(self, /, formula: _SmtFormulaInput) -> bool:
        """Evaluate a formula at this exact model, without a new solver search.

        Parameters
        ----------
        formula : SmtFormula, RealFormula, or object with to_smt_formula
            Formula to evaluate; assignments needed to evaluate it must be present.

        Returns
        -------
        bool
            Whether the model satisfies the formula.
        """
    def _repr_html_(self, /) -> str: ...

class AlgebraicWitness:
    """Represent an exact real algebraic root with an isolating certificate.

    A defining polynomial and rational interval single out the selected root. Obtain the witness
    with ``SmtModel.real()`` .

    Examples
    --------
    >>> from symrs import verify as v
    >>> formula = v.Eq("x**2", 2) & v.Gt("x", 0)
    >>> root = v.smt_solve(formula).model.real("x")
    >>> root.verify_certificate()
    >>> lower, upper = root.isolating_interval
    >>> lower >= 0 and upper > lower
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> AlgebraicWitness:
        """Disallow direct construction; retrieve a root from an ``SmtModel``."""

    @property
    def polynomial(self) -> Expr:
        """Defining polynomial of the represented root."""

    @property
    def isolating_interval(self) -> tuple[Fraction, Fraction]:
        """Exact rational lower and upper endpoints isolating the represented root."""

    def verify_certificate(self, /) -> None:
        """Check the root certificate, raising an error if it is invalid."""

    def __repr__(self, /) -> str:
        """Return the symbolic ``RootOf`` representation of the certified root."""
    def _repr_latex_(self, /) -> str: ...

class Stmt:
    """Represent a statement for Hoare-style partial-correctness verification.

    Build statements from polynomial assignments, sequences, branches, assertions, and loops
    annotated with invariants. Verification proves the postcondition if execution terminates; it
    does not prove termination.

    Examples
    --------
    >>> from symrs import verify as v
    >>> stmt = v.Stmt.assign("x", "x+1")
    >>> stmt.verify(v.Ge("x", 0), v.Ge("x", 1)).is_verified
    True
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> Stmt:
        """Disallow direct construction; use a named statement constructor."""

    @staticmethod
    def skip() -> Stmt:
        """Construct a statement that leaves the state unchanged."""

    @staticmethod
    def assign(variable: _SymbolLike, value: _Scalar) -> Stmt:
        """Construct an assignment to one real program variable.

        Parameters
        ----------
        variable : Expr or str
            Target coordinate.
        value : Expr, str, int, or Fraction
            Polynomial expression evaluated in the current state.

        Returns
        -------
        Stmt
            Symbolic program statement.
        """

    @staticmethod
    def sequence(statements: Sequence[Stmt]) -> Stmt:
        """Construct a sequence that runs statements in order.

        Parameters
        ----------
        statements : sequence of Stmt
            Statements in execution order.

        Returns
        -------
        Stmt
            Symbolic program statement.
        """

    @staticmethod
    def if_else(condition: _SmtFormulaInput, then_branch: Stmt, else_branch: Stmt) -> Stmt:
        """Construct a conditional with two branches.

        Parameters
        ----------
        condition : SmtFormula, RealFormula, or object with to_smt_formula
            Symbolic condition that controls execution.
        then_branch : Stmt
            Statement executed when the condition is true.
        else_branch : Stmt
            Statement executed when the condition is false.

        Returns
        -------
        Stmt
            Symbolic program statement.
        """

    @staticmethod
    def while_loop(condition: _SmtFormulaInput, invariant: _SmtFormulaInput, body: Stmt) -> Stmt:
        """Construct a while loop with an explicit invariant.

        Parameters
        ----------
        condition : SmtFormula, RealFormula, or object with to_smt_formula
            Symbolic condition that controls execution.
        invariant : SmtFormula, RealFormula, or object with to_smt_formula
            Condition intended to hold before each guard test.
        body : Stmt
            Statement executed while the condition holds.

        Returns
        -------
        Stmt
            Symbolic program statement.

        Examples
        --------
        >>> from symrs import verify as v
        >>> invariant = v.Ge("x", 0)
        >>> guard = v.Ge("x", 1)
        >>> loop = v.Stmt.while_loop(guard, invariant, v.Stmt.assign("x", "x-1"))
        >>> loop.verify(invariant, invariant & ~guard).is_verified
        True
        """

    @staticmethod
    def assert_(formula: SmtFormula) -> Stmt:
        """Construct an assertion requiring a formula to hold at this point.

        Parameters
        ----------
        formula : SmtFormula
            Condition to assert in the current state.

        Returns
        -------
        Stmt
            Symbolic program statement.
        """

    def weakest_precondition(self, /, post: _SmtFormulaInput) -> SmtFormula:
        """Compute the liberal weakest precondition relative to the annotated invariants.

        Parameters
        ----------
        post : SmtFormula, RealFormula, or object with to_smt_formula
            Desired condition after the statement finishes.

        Returns
        -------
        SmtFormula
            Condition required before executing the statement for partial correctness.
        """

    def generate_vcs(
        self, /, pre: _SmtFormulaInput, post: _SmtFormulaInput
    ) -> list[VerificationCondition]:
        """Generate proof obligations without solving them.

        Parameters
        ----------
        pre : SmtFormula, RealFormula, or object with to_smt_formula
            Assumed condition before the statement begins.
        post : SmtFormula, RealFormula, or object with to_smt_formula
            Desired condition after the statement finishes.

        Returns
        -------
        list[VerificationCondition]
            Formulas whose validity establishes partial correctness.
        """

    def verify(self, /, pre: _SmtFormulaInput, post: _SmtFormulaInput) -> VerificationReport:
        """Try to prove that the statement is partially correct.

        Parameters
        ----------
        pre : SmtFormula, RealFormula, or object with to_smt_formula
            Assumed condition before the statement begins.
        post : SmtFormula, RealFormula, or object with to_smt_formula
            Desired condition after the statement finishes.

        Returns
        -------
        VerificationReport
            Verification outcomes and countermodels for invalid obligations.
        """

class VerificationCondition:
    """Represent one formula that must be valid in a partial-correctness proof.

    Entry conditions relate the precondition to what the statement requires. Loop conditions
    establish invariants at entry, maintain them across an iteration, and ensure the
    postcondition on exit.

    Examples
    --------
    >>> from symrs import verify as v
    >>> stmt = v.Stmt.assign("x", "x+1")
    >>> (condition,) = stmt.generate_vcs(v.Ge("x", 0), v.Ge("x", 1))
    >>> condition.kind, v.smt_solve(~condition.formula).is_unsat
    ('entry', True)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> VerificationCondition:
        """Disallow direct construction; generate proof obligations from a statement."""

    @property
    def kind(self) -> str:
        """Obligation kind: ``"entry"``, ``"loop_initialization"``, ``"loop_preservation"`` or ``"loop_exit"``."""

    @property
    def loop_id(self) -> int | None:
        """Loop identifier for a preservation or exit condition, otherwise ``None``."""

    @property
    def formula(self) -> SmtFormula:
        """Symbolic formula whose validity is required."""
    def _repr_latex_(self, /) -> str: ...

class VerificationReport:
    """Collect the outcomes of a Hoare partial-correctness check.

    A report verifies the triple only if every proof obligation is discharged.

    Examples
    --------
    >>> from symrs import verify as v
    >>> stmt = v.Stmt.assign("x", "x+1")
    >>> report = stmt.verify(v.Ge("x", 0), v.Ge("x", 1))
    >>> report.is_verified, [item.status for item in report.obligations]
    (True, ['valid'])
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> VerificationReport:
        """Disallow direct construction; verify a Hoare triple to obtain a report."""

    @property
    def is_verified(self) -> bool:
        """Whether every generated proof obligation is valid."""

    @property
    def obligations(self) -> list[VcResult]:
        """Generated conditions and their individual verification outcomes."""
    def _repr_html_(self, /) -> str: ...

class VcResult:
    """Record the solver outcome of one verification condition.

    A countermodel falsifies the condition, but its state need not be reachable by the program.

    Examples
    --------
    >>> from symrs import verify as v
    >>> stmt = v.Stmt.assign("x", "x+1")
    >>> report = stmt.verify(v.Eq("x", 0), v.Eq("x", 2))
    >>> (failure,) = report.obligations
    >>> failure.status, failure.countermodel is not None
    ('counterexample', True)
    """

    def __new__(cls, _unconstructible: NoReturn, /) -> VcResult:
        """Disallow direct construction; extract the result from a verification report."""

    @property
    def condition(self) -> VerificationCondition:
        """Verification condition that was checked."""

    @property
    def status(self) -> str:
        """One of ``"valid"``, ``"counterexample"`` or ``"unknown"``."""

    @property
    def countermodel(self) -> SmtModel | None:
        """Exact model falsifying this condition, or ``None`` if not found."""

    @property
    def reason(self) -> str | None:
        """Explanation of an unknown outcome, or ``None`` for a conclusive outcome."""
    def _repr_html_(self, /) -> str: ...

class SosOptions:
    """Resource and rational reconstruction limits for SOS certificate searches."""

    def __init__(
        self,
        /,
        *,
        max_columns: int | None = None,
        max_iterations: int | None = None,
        max_denominator: int | None = None,
        max_steps: int | None = None,
        tssos: bool | Literal["auto", "chordal", "components", "dense"] | None = None,
        preordering: bool = False,
    ) -> None:
        """Set the search and reconstruction bounds."""

class VerifySosCertificate:
    """An exact weighted-square identity shared by verification and real geometry."""

    def __new__(cls, _unconstructible: NoReturn, /) -> VerifySosCertificate:
        """Disallow direct construction; use ``decompose_sos``."""

    @staticmethod
    def from_gram(
        variables: Iterable[_SymbolLike],
        monomials: Sequence[Sequence[int]],
        gram: Iterable[Iterable[_Scalar]],
    ) -> VerifySosCertificate | None:
        """Factor a rational Gram matrix on the given exponent vectors, or return None if not PSD."""

    @property
    def weighted_squares(self) -> list[tuple[Fraction, Expr]]:
        """Return the exact positive weights and polynomials to square."""

    @property
    def basis_size(self) -> int:
        """Return the size of the monomial basis used for the certificate."""

    def verify(self, /, polynomial: _SosTarget) -> bool:
        """Check the exact weighted-square identity against the polynomial."""
    def _repr_html_(self, /) -> str: ...

class PutinarCertificate:
    """A bounded-degree identity with SOS inequality and polynomial equality multipliers."""

    def __new__(cls, _unconstructible: NoReturn, /) -> PutinarCertificate:
        """Disallow direct construction; use ``putinar_certificate``."""

    @property
    def sigma0(self) -> VerifySosCertificate:
        """Return the unmultiplied sum of squares."""

    @property
    def inequality_multipliers(self) -> list[VerifySosCertificate]:
        """Return the SOS multipliers in the original inequality order."""

    @property
    def equality_multipliers(self) -> list[Expr]:
        """Return the polynomial multipliers in the original equality order."""

    @property
    def product_multipliers(self) -> list[tuple[list[int], VerifySosCertificate]]:
        """Return preordering product multipliers paired with zero-based inequality indices."""

    @property
    def degree_bound(self) -> int:
        """Return the degree bound for terms in the certificate."""

    def verify(
        self,
        /,
        polynomial: _SosTarget,
        inequalities: Iterable[_Scalar],
        equalities: Iterable[_Scalar],
    ) -> bool:
        """Check the exact identity against the polynomial and original ordered constraints."""
    def _repr_html_(self, /) -> str: ...

class LyapunovCertificate:
    """A polynomial Lyapunov function with exact value and non-strict decrease certificates."""

    def __new__(cls, _unconstructible: NoReturn, /) -> LyapunovCertificate:
        """Disallow direct construction; use ``synthesize_lyapunov``."""

    @property
    def function(self) -> Expr:
        """Return the Lyapunov function."""

    @property
    def value_sos(self) -> VerifySosCertificate:
        """Return the SOS certificate for the positive-definiteness bound."""

    @property
    def decrease_sos(self) -> VerifySosCertificate:
        """Return the SOS certificate for the nonpositive derivative along the dynamics."""

    def verify(
        self,
        /,
        variables: Iterable[_SymbolLike],
        dynamics: Iterable[_Scalar],
        epsilon: _Scalar,
    ) -> bool:
        """Check the origin equilibrium and both exact polynomial identities."""
    def _repr_html_(self, /) -> str: ...

class PresburgerInductiveReport:
    """Exact outcomes of the integer initiation and consecution obligations."""

    def __new__(cls, _unconstructible: NoReturn, /) -> PresburgerInductiveReport: ...
    @property
    def initiation(self, /) -> bool:
        """Whether every integer initial state satisfies the invariant."""
    @property
    def consecution(self, /) -> bool:
        """Whether the transition preserves the invariant over integer states."""
    def is_inductive(self, /) -> bool:
        """Return whether both integer obligations hold."""
    def _repr_html_(self, /) -> str: ...


class _VerifyModule(Protocol):
    """Define the interface of the native verification namespace."""

    Transition: type[_types.Transition]
    RankingResult: type[_types.RankingResult]
    SmtFormula: type[_types.SmtFormula]
    SmtLib2Script: type[_types.SmtLib2Script]
    SmtResult: type[_types.SmtResult]
    SmtModel: type[_types.SmtModel]
    AlgebraicWitness: type[_types.AlgebraicWitness]
    Stmt: type[_types.Stmt]
    VerificationCondition: type[_types.VerificationCondition]
    VerificationReport: type[_types.VerificationReport]
    VcResult: type[_types.VcResult]
    SmtSolver: type[_types.SmtSolver]
    SmtLimits: type[_types.SmtLimits]
    NlsatSolver: type[_types.NlsatSolver]
    NlsatLimits: type[_types.NlsatLimits]
    NlsatConflict: type[_types.NlsatConflict]
    SosOptions: type[_types.SosOptions]
    SosCertificate: type[_types.VerifySosCertificate]
    PresburgerInductiveReport: type[_types.PresburgerInductiveReport]
    PutinarCertificate: type[_types.PutinarCertificate]
    LyapunovCertificate: type[_types.LyapunovCertificate]

    def decide_presburger_lia(
        self,
        /,
        formula: _SmtFormulaInput,
        quantified: Sequence[tuple[Literal["exists", "forall"], _SymbolLike]],
        *,
        limits: _LogicLimits | None = None,
    ) -> bool:
        """Decide the truth of a closed integer sentence."""

    def eliminate_presburger_lia(
        self,
        /,
        formula: _SmtFormulaInput,
        quantified: Sequence[tuple[Literal["exists", "forall"], _SymbolLike]],
        *,
        limits: _LogicLimits | None = None,
    ) -> _LogicQe.PresburgerFormula:
        """Return an equivalent formula over the remaining integer variables."""

    def check_integer_inductive(
        self,
        /,
        transition: _types.Transition,
        init: _SmtFormulaInput,
        invariant: _SmtFormulaInput,
        *,
        limits: _LogicLimits | None = None,
    ) -> _types.PresburgerInductiveReport:
        """Check integer initiation and preservation for a simultaneous update."""

    def craig_interpolant_smt(
        self,
        /,
        premise: _SmtFormulaInput,
        conclusion: _SmtFormulaInput,
        *,
        unsat_conjunction: bool = False,
        limits: _LogicLimits | None = None,
    ) -> _types.SmtFormula:
        """Project a propositional implication or unsatisfiable conjunction onto shared atoms."""

    def export_smtlib2(
        self,
        /,
        formulas: Iterable[_SmtFormulaInput],
        *,
        logic: str = "QF_NRA",
        include_get_model: bool = False,
    ) -> str:
        """Export real-arithmetic assertions to a standalone SMT-LIB 2 script."""

    def parse_smtlib2(self, /, script: str) -> _types.SmtLib2Script:
        """Read supported SMT-LIB 2 real-arithmetic assertions and command metadata."""

    def synthesize_invariants(
        self,
        /,
        initial: Sequence[_Scalar],
        transition: _types.Transition,
        max_degree: int,
        *,
        mode: str = "fixed",
    ) -> list[Expr]:
        """Find degree-bounded polynomial invariants in the initial ideal."""

    def ideal_fixpoint(
        self, /, initial: Sequence[_Scalar], transition: _types.Transition
    ) -> list[Expr]:
        """Find the largest pullback-stable subideal of the initial ideal when the chain stabilizes."""

    def verify_ranking_function(
        self, /, domain: _SmtFormulaInput, transition: _types.Transition, ranking: _Scalar
    ) -> _types.RankingResult:
        """Test nonnegativity and unit decrease of a polynomial candidate ranking."""

    def synthesize_linear_ranking(
        self, /, domain: _SmtFormulaInput, transition: _types.Transition
    ) -> Expr | None:
        """Search for a rational affine ranking for an affine transition."""

    def smt_solve(
        self, /, formula: _SmtFormulaInput, *, max_theory_checks: int = 65_536
    ) -> _types.SmtResult:
        """Check satisfiability of a quantifier-free formula over the reals and Booleans."""

    def smt_solve_all(
        self, /, formulas: Iterable[_SmtFormulaInput], *, max_theory_checks: int = 65_536
    ) -> _types.SmtResult:
        """Check a conjunction with one model and theory-check budget."""

    def weakest_precondition(
        self, /, statement: _types.Stmt, post: _SmtFormulaInput
    ) -> _types.SmtFormula:
        """Compute the liberal weakest precondition for an annotated statement."""

    def generate_vcs(
        self, /, pre: _SmtFormulaInput, statement: _types.Stmt, post: _SmtFormulaInput
    ) -> list[_types.VerificationCondition]:
        """Generate proof obligations without discharging them."""

    def verify_hoare_triple(
        self, /, pre: _SmtFormulaInput, statement: _types.Stmt, post: _SmtFormulaInput
    ) -> _types.VerificationReport:
        """Try to prove partial correctness by checking the generated obligations."""

    def decompose_sos(
        self,
        /,
        target: _SosTarget,
        *,
        options: _types.SosOptions | None = None,
    ) -> _types.VerifySosCertificate | None:
        """Search for an exact SOS of a real polynomial or a symmetric/Hermitian matrix.

        Supply a Matrix or nested rows to certify its quadratic form on fresh
        vector coordinates. None means the search was inconclusive.
        """

    def tssos_blocks(
        self,
        /,
        polynomial: _SosTarget,
        *,
        options: _types.SosOptions | None = None,
    ) -> list[list[Expr]]:
        """Return the chordal/component monomial basis blocks selected by TSSOS."""

    def putinar_certificate(
        self,
        /,
        polynomial: _SosTarget,
        inequalities: Iterable[_Scalar],
        equalities: Iterable[_Scalar],
        max_degree: int,
        *,
        options: _types.SosOptions | None = None,
    ) -> _types.PutinarCertificate | None:
        """Certify nonnegativity on the set defined by the supplied constraints.

        Inequality polynomials are nonnegative and equality polynomials vanish.
        None means the search was inconclusive.
        """

    def synthesize_lyapunov(
        self,
        /,
        variables: Iterable[_SymbolLike],
        dynamics: Iterable[_Scalar],
        degree_bound: int,
        epsilon: _Scalar,
        *,
        options: _types.SosOptions | None = None,
    ) -> _types.LyapunovCertificate | None:
        """Search for a polynomial Lyapunov function about the origin.

        The certificate proves ``V(0) = 0``, ``V >= epsilon * ||x||²`` and
        ``grad(V) * f <= 0``. Supply one dynamic per variable in the same order.
        None means the search was inconclusive.
        """


class MarkovChain:
    """Finite discrete-time Markov chain with exact transition probabilities."""

    def __init__(self, rows: Sequence[Sequence[_Scalar]]) -> None:
        """Validate the matrix and determine its communicating classes.

        Parameters
        ----------
        rows : Sequence[Sequence[_Scalar]]
            Square row-normalized transition or generator matrix.
        """
    def classes(self) -> list[tuple[list[int], bool, int | None]]:
        """Classify the zero-based states by mutual reachability.

        Returns
        -------
        list[tuple[list[int], bool, int | None]]
            State list, closed flag and optional discrete period per class.
        """
    def stationary_distribution(self) -> list[Expr]:
        """Find the unique stationary distribution.

        Returns
        -------
        list[Expr]
            Stationary probabilities in original state order.
        """
    def stationary_distributions(self) -> list[list[Expr]]:
        """Find the extremal stationary distributions.

        Returns
        -------
        list[list[Expr]]
            One probability vector per closed communicating class.
        """
    def hitting_times(self, target: int) -> list[Expr | None]:
        """Compute unconditional expected times to hit a state.

        Parameters
        ----------
        target : int
            Zero-based destination state.

        Returns
        -------
        list[Expr | None]
            Mean times in state order; None denotes an infinite mean.
        """
    def absorption_probabilities(self) -> tuple[list[int], list[int], list[list[Expr]]]:
        """Compute absorption probabilities from every transient state.

        Returns
        -------
        tuple[list[int], list[int], list[list[Expr]]]
            Transient states, absorbing states, and probabilities aligned to those orders.
        """
    def fundamental_matrix(self) -> list[list[Expr]]:
        """Compute the fundamental matrix of the transient subsystem.

        Returns
        -------
        list[list[Expr]]
            Transient-state matrix of expected visits or occupation times.
        """
    def closed_class_absorption_probabilities(
        self, /
    ) -> tuple[list[int], list[list[int]], list[list[Expr]]]:
        """Return transient states, closed communicating classes, and exact absorption probabilities."""
    def _repr_latex_(self) -> str:
        """Render the symbolic object for Jupyter.

        Returns
        -------
        str
            Inline TeX markup for the object.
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
    def transition_matrix(self, steps: int) -> list[list[Expr]]:
        """Compute exact multistep transition probabilities.

        Parameters
        ----------
        steps : int
            Nonnegative number of steps.

        Returns
        -------
        list[list[Expr]]
            The transition matrix raised to the specified power.
        """

class Ctmc:
    """Finite continuous-time Markov chain with an exact generator."""

    def __init__(self, rows: Sequence[Sequence[_Scalar]]) -> None:
        """Validate the matrix and determine its communicating classes.

        Parameters
        ----------
        rows : Sequence[Sequence[_Scalar]]
            Square row-normalized transition or generator matrix.
        """
    def classes(self) -> list[tuple[list[int], bool, int | None]]:
        """Classify the zero-based states by mutual reachability.

        Returns
        -------
        list[tuple[list[int], bool, int | None]]
            State list, closed flag and optional discrete period per class.
        """
    def stationary_distribution(self) -> list[Expr]:
        """Find the unique stationary distribution.

        Returns
        -------
        list[Expr]
            Stationary probabilities in original state order.
        """
    def stationary_distributions(self) -> list[list[Expr]]:
        """Find the extremal stationary distributions.

        Returns
        -------
        list[list[Expr]]
            One probability vector per closed communicating class.
        """
    def hitting_times(self, target: int) -> list[Expr | None]:
        """Compute unconditional expected times to hit a state.

        Parameters
        ----------
        target : int
            Zero-based destination state.

        Returns
        -------
        list[Expr | None]
            Mean times in state order; None denotes an infinite mean.
        """
    def absorption_probabilities(self) -> tuple[list[int], list[int], list[list[Expr]]]:
        """Compute absorption probabilities from every transient state.

        Returns
        -------
        tuple[list[int], list[int], list[list[Expr]]]
            Transient states, absorbing states, and probabilities aligned to those orders.
        """
    def fundamental_matrix(self) -> list[list[Expr]]:
        """Compute the fundamental matrix of the transient subsystem.

        Returns
        -------
        list[list[Expr]]
            Transient-state matrix of expected visits or occupation times.
        """
    def closed_class_absorption_probabilities(
        self, /
    ) -> tuple[list[int], list[list[int]], list[list[Expr]]]:
        """Return transient states, closed communicating classes, and exact absorption probabilities."""
    def _repr_latex_(self) -> str:
        """Render the symbolic object for Jupyter.

        Returns
        -------
        str
            Inline TeX markup for the object.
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
    def transition_matrix(self, time: _SymbolLike) -> list[list[Expr]]:
        """Compute the continuous-time transition semigroup.

        Parameters
        ----------
        time : _SymbolLike
            Fresh symbol representing nonnegative elapsed time.

        Returns
        -------
        list[list[Expr]]
            Exact matrix exponential of time times the generator when the spectrum is supported.
        """

class CumulantGeneratingFunction:
    """Exact scalar log moment-generating function with convergence conditions."""

    def __init__(self, expression: _Scalar, tilt: _SymbolLike, *, lower: _Scalar | None = None, upper: _Scalar | None = None) -> None:
        """Construct a normalized CGF from a symbolic expression.

        Parameters
        ----------
        expression : _Scalar
            Normalized log moment expression.
        tilt : _SymbolLike
            Tilt symbol appearing in the expression.
        lower : _Scalar | None, optional
            Open lower endpoint of the tilt domain.
        upper : _Scalar | None, optional
            Open upper endpoint of the tilt domain.
        """
    @staticmethod
    def from_distribution(law: Distribution, tilt: _SymbolLike) -> CumulantGeneratingFunction:
        """Obtain the CGF of a supported probability law.

        Parameters
        ----------
        law : Distribution
            Base probability law.
        tilt : _SymbolLike
            Fresh symbol used for tilting.

        Returns
        -------
        CumulantGeneratingFunction
            CGF with its native convergence domain.
        """
    @property
    def expression(self) -> Expr:
        """Return the symbolic CGF carrying its domain conditions.

        Returns
        -------
        Expr
            Return the symbolic CGF carrying its domain conditions.
        """
    def at(self, tilt: _Scalar) -> Expr:
        """Evaluate the CGF at a tilt.

        Parameters
        ----------
        tilt : _Scalar
            Exact tilt value within the convergence domain.

        Returns
        -------
        Expr
            Log moment at the requested tilt.
        """
    def cramer_rate(self, x: _Scalar) -> Expr | PiecewiseValue:
        """Evaluate the Fenchel-Legendre rate where the convex conjugate can be certified.

        Parameters
        ----------
        x : _Scalar
            Mean argument for the convex conjugate.

        Returns
        -------
        Expr | PiecewiseValue
            Cramér rate at x or a conditional piecewise expression.
        """
    def _repr_latex_(self) -> str:
        """Render the symbolic object for Jupyter.

        Returns
        -------
        str
            Inline TeX markup for the object.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class SufficientFactorization:
    """Canonical Neyman-Fisher factorization of an exponential-family sample."""

    @property
    def statistics(self) -> list[Expr]:
        """Return sample sufficient statistics in natural-coordinate order.

        Returns
        -------
        list[Expr]
            Return sample sufficient statistics in natural-coordinate order.
        """
    @property
    def natural_parameters(self) -> list[Expr]:
        """Return the natural parameters of the original law.

        Returns
        -------
        list[Expr]
            Return the natural parameters of the original law.
        """
    @property
    def log_carrier(self) -> Expr:
        """Return the parameter-independent log carrier.

        Returns
        -------
        Expr
            Return the parameter-independent log carrier.
        """
    @property
    def log_partition(self) -> Expr:
        """Return the per-observation log partition in natural coordinates.

        Returns
        -------
        Expr
            Return the per-observation log partition in natural coordinates.
        """
    def log_likelihood(self) -> Expr:
        """Evaluate the factorization at the original natural parameters.

        Returns
        -------
        Expr
            Exact sample likelihood on a logarithmic scale.
        """
    def log_partition_derivatives(self) -> tuple[list[list[Expr]], list[list[Expr]]]:
        """Differentiate the log partition once and twice.

        Returns
        -------
        tuple[list[list[Expr]], list[list[Expr]]]
            Mean column and covariance matrix of one observation's sufficient statistics.
        """
    def _repr_latex_(self) -> str:
        """Render the symbolic object for Jupyter.

        Returns
        -------
        str
            Inline TeX markup for the object.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class GlmFamily:
    """Canonical generalized linear model response family."""

    @staticmethod
    def gaussian() -> GlmFamily:
        """Choose the canonical gaussian family.

        Returns
        -------
        GlmFamily
            The gaussian response family.
        """
    @staticmethod
    def poisson() -> GlmFamily:
        """Choose the canonical poisson family.

        Returns
        -------
        GlmFamily
            The poisson response family.
        """
    @staticmethod
    def gamma() -> GlmFamily:
        """Choose the canonical gamma family.

        Returns
        -------
        GlmFamily
            The gamma response family.
        """
    @staticmethod
    def binomial(trials: int) -> GlmFamily:
        """Choose the canonical binomial family.

        Parameters
        ----------
        trials : int
            Positive trial count shared by every observation.

        Returns
        -------
        GlmFamily
            The binomial count-response family.
        """
    def canonical_link(self, mean: _Scalar) -> Expr:
        """Apply the family's canonical link.

        Parameters
        ----------
        mean : _Scalar
            Mean response in the family domain.

        Returns
        -------
        Expr
            Corresponding canonical predictor.
        """
    def inverse_link(self, predictor: _Scalar) -> Expr:
        """Apply the inverse canonical link.

        Parameters
        ----------
        predictor : _Scalar
            Linear predictor in the link range.

        Returns
        -------
        Expr
            Mean response obtained by inversion.
        """
    def deviance(self, response: Sequence[_Scalar], means: Sequence[_Scalar]) -> Expr:
        """Compare fitted and saturated log likelihoods.

        Parameters
        ----------
        response : Sequence[_Scalar]
            Observed responses.
        means : Sequence[_Scalar]
            Fitted response means in observation order.

        Returns
        -------
        Expr
            Total deviance with unit dispersion.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

def log_likelihood(log_density: _Scalar, observation: _SymbolLike, sample: Sequence[_Scalar]) -> Expr:
    """Compute the exact independent-sample log likelihood.

    Parameters
    ----------
    log_density : _Scalar
        Single-observation log density or mass.
    observation : _SymbolLike
        Symbol to replace by each observation.
    sample : Sequence[_Scalar]
        Independent observations in sample order.

    Returns
    -------
    Expr
        Sum of the observed log densities.
    """

def score(likelihood: _Scalar, parameters: Sequence[_SymbolLike]) -> list[Expr]:
    """Differentiate the log likelihood.

    Parameters
    ----------
    likelihood : _Scalar
        Sample log likelihood.
    parameters : Sequence[_SymbolLike]
        Distinct symbols in differentiation order.

    Returns
    -------
    list[Expr]
        Score entries in parameter order.
    """

def observed_fisher_information(likelihood: _Scalar, parameters: Sequence[_SymbolLike]) -> list[list[Expr]]:
    """Compute observed Fisher information.

    Parameters
    ----------
    likelihood : _Scalar
        Sample log likelihood.
    parameters : Sequence[_SymbolLike]
        Distinct symbols in differentiation order.

    Returns
    -------
    list[list[Expr]]
        Negative Hessian in parameter order.
    """

def cramer_rao_bound(information: Sequence[Sequence[_Scalar]]) -> list[list[Expr]]:
    """Compute the Cramér-Rao covariance bound.

    Parameters
    ----------
    information : Sequence[Sequence[_Scalar]]
        Square invertible information matrix.

    Returns
    -------
    list[list[Expr]]
        Inverse information matrix.
    """

def sufficient_factorization(law: Distribution, sample: Sequence[_Scalar], coordinates: Sequence[_SymbolLike]) -> SufficientFactorization:
    """Construct a canonical exponential-family factorization.

    Parameters
    ----------
    law : Distribution
        Base probability law.
    sample : Sequence[_Scalar]
        Independent observations in sample order.
    coordinates : Sequence[_SymbolLike]
        Distinct natural-coordinate symbols.

    Returns
    -------
    SufficientFactorization
        Sample statistics, carrier term and log partition.
    """

def normal_mle(sample: Sequence[_Scalar]) -> Distribution:
    """Fit the normal distribution by maximum likelihood.

    Parameters
    ----------
    sample : Sequence[_Scalar]
        Independent observations in sample order.

    Returns
    -------
    Distribution
        Fitted normal probability law.
    """

def exponential_mle(sample: Sequence[_Scalar]) -> Distribution:
    """Fit the exponential distribution by maximum likelihood.

    Parameters
    ----------
    sample : Sequence[_Scalar]
        Independent observations in sample order.

    Returns
    -------
    Distribution
        Fitted exponential probability law.
    """

def poisson_mle(sample: Sequence[int]) -> Distribution:
    """Fit the poisson distribution by maximum likelihood.

    Parameters
    ----------
    sample : Sequence[int]
        Independent observations in sample order.

    Returns
    -------
    Distribution
        Fitted poisson probability law.
    """

def bernoulli_mle(sample: Sequence[bool]) -> Distribution:
    """Fit the bernoulli distribution by maximum likelihood.

    Parameters
    ----------
    sample : Sequence[bool]
        Independent observations in sample order.

    Returns
    -------
    Distribution
        Fitted bernoulli probability law.
    """

def gamma_rate_mle(shape: _Scalar, sample: Sequence[_Scalar]) -> Distribution:
    """Fit a Gamma rate with fixed shape.

    Parameters
    ----------
    shape : _Scalar
        Known positive shape parameter.
    sample : Sequence[_Scalar]
        Independent observations in sample order.

    Returns
    -------
    Distribution
        Fitted Gamma probability law.
    """

def likelihood_ratio_statistic(full: _Scalar, null: _Scalar) -> Expr:
    """Compute the likelihood-ratio statistic.

    Parameters
    ----------
    full : _Scalar
        Maximized full-model log likelihood.
    null : _Scalar
        Maximized null-model log likelihood.

    Returns
    -------
    Expr
        Twice the difference of the maximized log likelihoods.
    """

def wald_statistic(vector: Sequence[_Scalar], covariance_or_information: Sequence[Sequence[_Scalar]]) -> Expr:
    """Compute the wald test statistic.

    Parameters
    ----------
    vector : Sequence[_Scalar]
        Parameter displacement.
    covariance_or_information : Sequence[Sequence[_Scalar]]
        Covariance matrix in vector order.

    Returns
    -------
    Expr
        Inverse quadratic form.
    """

def score_statistic(vector: Sequence[_Scalar], covariance_or_information: Sequence[Sequence[_Scalar]]) -> Expr:
    """Compute the score test statistic.

    Parameters
    ----------
    vector : Sequence[_Scalar]
        Score under the null hypothesis.
    covariance_or_information : Sequence[Sequence[_Scalar]]
        Information matrix in vector order.

    Returns
    -------
    Expr
        Inverse quadratic form.
    """

def order_statistic_cdf(law: Distribution, sample_size: int, rank: int, x: _Scalar) -> Expr | PiecewiseValue:
    """Compute the CDF of an order statistic.

    Parameters
    ----------
    law : Distribution
        Base probability law.
    sample_size : int
        Positive number of independent draws.
    rank : int
        One-based rank in increasing order.
    x : _Scalar
        Value at which to evaluate the result.

    Returns
    -------
    Expr | PiecewiseValue
        Exact CDF value, possibly conditional.
    """

def order_statistic_pdf(law: Distribution, sample_size: int, rank: int, x: _Scalar) -> Expr | PiecewiseValue:
    """Compute the PDF of an order statistic.

    Parameters
    ----------
    law : Distribution
        Base probability law.
    sample_size : int
        Positive number of independent draws.
    rank : int
        One-based rank in increasing order.
    x : _Scalar
        Value at which to evaluate the result.

    Returns
    -------
    Expr | PiecewiseValue
        Exact PDF value, possibly conditional.
    """

def order_statistic_pmf(
    law: Distribution, sample_size: int, rank: int, k: int
) -> Expr:
    """Compute the exact PMF of an integer-valued order statistic."""

def sanov_rate(empirical: Sequence[_Scalar], reference: Sequence[_Scalar]) -> Expr:
    """Compute the Sanov rate.

    Parameters
    ----------
    empirical : Sequence[_Scalar]
        Empirical probability vector.
    reference : Sequence[_Scalar]
        Reference probabilities in the same alphabet order.

    Returns
    -------
    Expr
        Exact relative entropy of the empirical distribution.
    """

def gartner_ellis_rate(limit: CumulantGeneratingFunction, x: _Scalar) -> Expr | PiecewiseValue:
    """Evaluate the Gärtner-Ellis rate.

    Parameters
    ----------
    limit : CumulantGeneratingFunction
        Limiting scaled cumulant-generating function.
    x : _Scalar
        Value at which to evaluate the result.

    Returns
    -------
    Expr | PiecewiseValue
        Certified convex-conjugate rate.
    """

def ctmc_occupation_cgf(tilt: _SymbolLike, switching: Sequence[_Scalar], rewards: Sequence[_Scalar]) -> CumulantGeneratingFunction:
    """Tilt the two-state CTMC reward operator and extract its dominant eigenvalue.

    Parameters
    ----------
    tilt : _SymbolLike
        Fresh tilt symbol.
    switching : Sequence[_Scalar]
        Two positive jump rates in 0-to-1 then 1-to-0 order.
    rewards : Sequence[_Scalar]
        Rewards in state order.

    Returns
    -------
    CumulantGeneratingFunction
        Limiting scaled CGF for the mean state reward.
    """

def dtmc_occupation_cgf(tilt: _SymbolLike, switching: Sequence[_Scalar], rewards: Sequence[_Scalar]) -> CumulantGeneratingFunction:
    """Tilt the two-state DTMC reward operator and extract its dominant eigenvalue.

    Parameters
    ----------
    tilt : _SymbolLike
        Fresh tilt symbol.
    switching : Sequence[_Scalar]
        Two positive switching probabilities in 0-to-1 then 1-to-0 order.
    rewards : Sequence[_Scalar]
        Rewards in state order.

    Returns
    -------
    CumulantGeneratingFunction
        Limiting scaled CGF for the mean state reward.
    """

class SymplecticForm:
    """A closed, nondegenerate local 2-form."""

    def __init__(self, form: DifferentialForm) -> None:
        """Certify a local symplectic structure.

        Parameters
        ----------
        form : DifferentialForm
            Candidate closed nondegenerate 2-form.
        """
    @staticmethod
    def canonical(chart: Chart) -> SymplecticForm:
        """Construct the canonical form with q coordinates followed by p coordinates.

        Parameters
        ----------
        chart : Chart
            Chart fixing the coordinate order.

        Returns
        -------
        SymplecticForm
            Canonical sum of dq_i wedge dp_i.
        """
    @property
    def form(self) -> DifferentialForm:
        """Return the certified differential two-form.

        Returns
        -------
        DifferentialForm
            Return the certified differential two-form.
        """
    @property
    def poisson_bivector(self) -> PoissonBivector:
        """Return the inverse Poisson bivector with the Hamiltonian sign convention.

        Returns
        -------
        PoissonBivector
            Return the inverse Poisson bivector with the Hamiltonian sign convention.
        """
    def hamiltonian_vector_field(self, hamiltonian: _Scalar) -> list[Expr]:
        """Solve the contraction equation i_X omega = dH.

        Parameters
        ----------
        hamiltonian : _Scalar
            Hamiltonian scalar function on the chart.

        Returns
        -------
        list[Expr]
            Coordinate components of the Hamiltonian vector field.
        """
    def _repr_latex_(self) -> str:
        """Render the symbolic object for Jupyter.

        Returns
        -------
        str
            Inline TeX markup for the object.
        """

class PoissonBivector:
    """A local alternating bivector whose Jacobi identity has been certified."""

    def __init__(self, chart: Chart, terms: Sequence[tuple[Sequence[int], _Scalar]]) -> None:
        """Construct a sparse bivector and check the Jacobi identity.

        Parameters
        ----------
        chart : Chart
            Chart fixing the coordinate order.
        terms : Sequence[tuple[Sequence[int], _Scalar]]
            Pairs of coordinate axes and their bivector coefficients.
        """
    @staticmethod
    def canonical(chart: Chart) -> PoissonBivector:
        """Construct the canonical Poisson bivector.

        Parameters
        ----------
        chart : Chart
            Chart fixing the coordinate order.

        Returns
        -------
        PoissonBivector
            Darboux-coordinate Poisson bivector.
        """
    @staticmethod
    def so3(chart: Chart) -> PoissonBivector:
        """Construct the so(3) Lie-Poisson structure.

        Parameters
        ----------
        chart : Chart
            Chart fixing the coordinate order.

        Returns
        -------
        PoissonBivector
            The three-dimensional rotation Lie-Poisson bivector.
        """
    def component(self, i: int, j: int) -> Expr:
        """Read an ordered bivector component.

        Parameters
        ----------
        i : int
            First coordinate index.
        j : int
            Second coordinate index.

        Returns
        -------
        Expr
            Antisymmetric component with domain restrictions.
        """
    def bracket(self, f: _Scalar, g: _Scalar) -> Expr:
        """Compute the local Poisson bracket.

        Parameters
        ----------
        f : _Scalar
            First operand.
        g : _Scalar
            Second operand.

        Returns
        -------
        Expr
            Poisson bracket of the two operands.
        """
    def _repr_latex_(self) -> str:
        """Render the symbolic object for Jupyter.

        Returns
        -------
        str
            Inline TeX markup for the object.
        """

class ContactForm:
    """A contact one-form on an odd-dimensional chart."""

    def __init__(self, form: DifferentialForm) -> None:
        """Certify a local contact structure.

        Parameters
        ----------
        form : DifferentialForm
            Candidate contact one-form.
        """
    @property
    def form(self) -> DifferentialForm:
        """Return the certified differential one-form.

        Returns
        -------
        DifferentialForm
            Return the certified differential one-form.
        """
    def reeb_vector_field(self) -> list[Expr]:
        """Return the Reeb vector field in chart order.

        Returns
        -------
        list[Expr]
            Components normalized by alpha(R) = 1 and i_R d alpha = 0.
        """
    def _repr_latex_(self) -> str:
        """Render the symbolic object for Jupyter.

        Returns
        -------
        str
            Inline TeX markup for the object.
        """

class ChartMap:
    """A coordinate map with symbolic Jacobian and pullbacks."""

    def __init__(self, source: Chart, target: Chart, coordinates: Sequence[_Scalar]) -> None:
        """Construct a symbolic map between charts.

        Parameters
        ----------
        source : Chart
            Domain chart.
        target : Chart
            Codomain chart.
        coordinates : Sequence[_Scalar]
            Target coordinates expressed in source variables.
        """
    def pullback(self, form: DifferentialForm) -> DifferentialForm:
        """Pull a differential form back along the map.

        Parameters
        ----------
        form : DifferentialForm
            Form on the target chart.

        Returns
        -------
        DifferentialForm
            Pulled-back exterior form on the source chart.
        """
    def pullback_scalar(self, value: _Scalar) -> Expr:
        """Pull back a scalar along the map.

        Parameters
        ----------
        value : _Scalar
            Scalar expression on the target chart.

        Returns
        -------
        Expr
            Expression after simultaneous coordinate substitution.
        """
    def certify_darboux(self, target: SymplecticForm) -> DifferentialForm:
        """Check that this map realizes a Darboux chart.

        Parameters
        ----------
        target : SymplecticForm
            Target symplectic structure.

        Returns
        -------
        DifferentialForm
            Pulled-back form certified to coincide with the canonical source form.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class MomentMap:
    """A local moment map with certified infinitesimal equivariance."""

    def __init__(self, symplectic: SymplecticForm, target: PoissonBivector, components: Sequence[_Scalar]) -> None:
        """Check the infinitesimal equivariance identities.

        Parameters
        ----------
        symplectic : SymplecticForm
            Source symplectic structure.
        target : PoissonBivector
            Target Lie-Poisson structure.
        components : Sequence[_Scalar]
            Moment-map components in target coordinate order.
        """
    def reduce_to_point(self, value: Sequence[_Scalar], inclusion: ChartMap) -> LocalReduction:
        """Certify reduction to a point.

        Parameters
        ----------
        value : Sequence[_Scalar]
            Constant target level.
        inclusion : ChartMap
            Chart immersion parametrizing the level set.

        Returns
        -------
        LocalReduction
            Regular-level, immersion, and quotient descent certificate.
        """
    def reduce_local(self, value: Sequence[_Scalar], inclusion: ChartMap, projection: ChartMap, reduced_form: SymplecticForm) -> LocalReduction:
        """Certify local descent of the level form.

        Parameters
        ----------
        value : Sequence[_Scalar]
            Constant target level.
        inclusion : ChartMap
            Immersion parametrizing the level.
        projection : ChartMap
            Candidate quotient projection from the level.
        reduced_form : SymplecticForm
            Candidate symplectic form on the quotient.

        Returns
        -------
        LocalReduction
            Conditional local Marsden-Weinstein reduction certificate.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class LocalReduction:
    """Local reduction certificate on its stated chart domain."""

    @property
    def level_form(self) -> DifferentialForm:
        """Return the pullback of the symplectic form to the level.

        Returns
        -------
        DifferentialForm
            Return the pullback of the symplectic form to the level.
        """
    @property
    def regular_minor(self) -> Expr:
        """Return the nonzero moment-map Jacobian minor.

        Returns
        -------
        Expr
            Return the nonzero moment-map Jacobian minor.
        """
    @property
    def immersion_minor(self) -> Expr:
        """Return the nonzero level-immersion minor.

        Returns
        -------
        Expr
            Return the nonzero level-immersion minor.
        """
    @property
    def projection_minor(self) -> Expr | None:
        """Return the nonzero quotient-projection minor, if required.

        Returns
        -------
        Expr | None
            Return the nonzero quotient-projection minor, if required.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class MatrixForm:
    """Square matrix with differential form entries of a common degree."""

    def __init__(self, rows: Sequence[Sequence[DifferentialForm]]) -> None:
        """Construct a matrix-valued differential form.

        Parameters
        ----------
        rows : Sequence[Sequence[DifferentialForm]]
            Square matrix of compatible differential forms.
        """
    @property
    def rank(self) -> int:
        """Return the matrix size.

        Returns
        -------
        int
            Return the matrix size.
        """
    @property
    def degree(self) -> int:
        """Return the common exterior degree.

        Returns
        -------
        int
            Return the common exterior degree.
        """
    def entry(self, row: int, column: int) -> DifferentialForm:
        """Read a matrix form entry.

        Parameters
        ----------
        row : int
            Zero-based row index.
        column : int
            Zero-based column index.

        Returns
        -------
        DifferentialForm
            Entry at the requested position.
        """
    def is_zero(self) -> bool:
        """Test the zero matrix form.

        Returns
        -------
        bool
            Whether every matrix entry vanishes identically.
        """
    def wedge(self, other: MatrixForm) -> MatrixForm:
        """Compute the ordered matrix wedge product.

        Parameters
        ----------
        other : MatrixForm
            Compatible right operand.

        Returns
        -------
        MatrixForm
            Matrix product formed with exterior products.
        """
    def exterior_derivative(self) -> MatrixForm:
        """Apply the exterior derivative entrywise.

        Returns
        -------
        MatrixForm
            Exterior derivative of each matrix entry.
        """
    def trace(self) -> DifferentialForm:
        """Take the matrix trace.

        Returns
        -------
        DifferentialForm
            Sum of the diagonal forms.
        """
    def _repr_latex_(self) -> str:
        """Render the symbolic object for Jupyter.

        Returns
        -------
        str
            Inline TeX markup for the object.
        """

class GaugeTransform:
    """An invertible matrix-valued function defining a change of gauge."""

    def __init__(self, matrix: MatrixForm) -> None:
        """Certify and invert the change-of-frame matrix.

        Parameters
        ----------
        matrix : MatrixForm
            Square degree-zero form matrix.
        """
    @staticmethod
    def from_functions(chart: Chart, rows: Sequence[Sequence[_Scalar]]) -> GaugeTransform:
        """Construct a change of gauge from coordinates.

        Parameters
        ----------
        chart : Chart
            Chart fixing the coordinate order.
        rows : Sequence[Sequence[_Scalar]]
            Matrix of scalar functions on the chart.

        Returns
        -------
        GaugeTransform
            Change of frame and its exact inverse.
        """
    @property
    def matrix(self) -> MatrixForm:
        """Return the original change-of-frame matrix.

        Returns
        -------
        MatrixForm
            Return the original change-of-frame matrix.
        """
    @property
    def inverse(self) -> MatrixForm:
        """Return the exact matrix inverse.

        Returns
        -------
        MatrixForm
            Return the exact matrix inverse.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class GaugeConnection:
    """A local matrix-valued gauge connection with exact curvature."""

    def __init__(self, potential: MatrixForm, group: Literal["gl", "u1", "su2"] = "gl") -> None:
        """Validate the potential in its matrix representation.

        Parameters
        ----------
        potential : MatrixForm
            Matrix of one-forms.
        group : Literal["gl", "u1", "su2"], optional
            Defining matrix representation.
        """
    @property
    def potential(self) -> MatrixForm:
        """Return the connection potential.

        Returns
        -------
        MatrixForm
            Return the connection potential.
        """
    def curvature(self) -> MatrixForm:
        """Compute the gauge curvature.

        Returns
        -------
        MatrixForm
            Curvature two-form dA + A wedge A.
        """
    def bianchi_residual(self) -> MatrixForm:
        """Evaluate the Bianchi identity residual.

        Returns
        -------
        MatrixForm
            Covariant exterior derivative of the curvature.
        """
    def covariant_derivative(self, form: MatrixForm) -> MatrixForm:
        """Differentiate a form in this connection.

        Parameters
        ----------
        form : MatrixForm
            Compatible matrix-valued form.

        Returns
        -------
        MatrixForm
            Gauge-covariant exterior derivative.
        """
    def gauge_transform(self, change: GaugeTransform) -> GaugeConnection:
        """Apply a change of gauge.

        Parameters
        ----------
        change : GaugeTransform
            Compatible change of gauge.

        Returns
        -------
        GaugeConnection
            Gauge potential in the new frame.
        """
    def first_chern_form(self) -> DifferentialForm:
        """Compute the first Chern form.

        Returns
        -------
        DifferentialForm
            The first Chern form of this connection.
        """
    def second_chern_form(self) -> DifferentialForm:
        """Compute the second Chern form.

        Returns
        -------
        DifferentialForm
            The second Chern form of this connection.
        """
    def first_pontryagin_form(self) -> DifferentialForm:
        """Compute the first Pontryagin form.

        Returns
        -------
        DifferentialForm
            The first Pontryagin form of this connection.
        """
    def euler_form(self) -> DifferentialForm:
        """Compute the Euler form.

        Returns
        -------
        DifferentialForm
            The Euler form of this connection.
        """
    def chern_simons_3(self) -> DifferentialForm:
        """Compute the Chern-Simons three-form.

        Returns
        -------
        DifferentialForm
            The Chern-Simons three-form of this connection.
        """
    def chern_simons_residual(self) -> DifferentialForm:
        """Compute the Chern-Simons transgression residual.

        Returns
        -------
        DifferentialForm
            The Chern-Simons transgression residual of this connection.
        """
    def chern_character(self, order: int) -> list[DifferentialForm]:
        """Compute the truncated Chern character.

        Parameters
        ----------
        order : int
            Largest component index to return.

        Returns
        -------
        list[DifferentialForm]
            Chern character components from index zero to order.
        """
    def yang_mills_residual(self, metric: MetricTensor) -> MatrixForm:
        """Compute the Yang-Mills equation residual.

        Parameters
        ----------
        metric : MetricTensor
            Background metric on the same chart.

        Returns
        -------
        MatrixForm
            The covariant exterior derivative of the dual curvature.
        """
    def self_duality_residual(self, metric: MetricTensor, *, anti: bool = False) -> MatrixForm:
        """Evaluate a four-dimensional instanton equation residual.

        Parameters
        ----------
        metric : MetricTensor
            Four-dimensional background metric.
        anti : bool, optional
            Use the anti-self-dual sign.

        Returns
        -------
        MatrixForm
            F minus star F, or F plus star F when anti is true.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

def parallel_transport_equations(connection: Connection, parameter: _SymbolLike, coordinates: Sequence[_Scalar], field: Sequence[_Scalar]) -> list[Expr]:
    """Construct the parallel transport equations along a parametrized curve.

    Parameters
    ----------
    connection : Connection
        Levi-Civita connection on the curve's chart.
    parameter : _SymbolLike
        Affine curve parameter.
    coordinates : Sequence[_Scalar]
        Parametrized curve components.
    field : Sequence[_Scalar]
        Components of the field along the parametrized curve.

    Returns
    -------
    list[Expr]
        Residuals in chart coordinate order.
    """

def jacobi_equations(connection: Connection, parameter: _SymbolLike, coordinates: Sequence[_Scalar], field: Sequence[_Scalar]) -> list[Expr]:
    """Construct the Jacobi geodesic deviation equations along a parametrized curve.

    Parameters
    ----------
    connection : Connection
        Levi-Civita connection on the curve's chart.
    parameter : _SymbolLike
        Affine curve parameter.
    coordinates : Sequence[_Scalar]
        Parametrized curve components.
    field : Sequence[_Scalar]
        Components of the field along the parametrized curve.

    Returns
    -------
    list[Expr]
        Residuals in chart coordinate order.
    """

def maurer_cartan_form(group: GaugeTransform, side: Literal["left", "right"]) -> MatrixForm:
    """Compute the invariant Maurer-Cartan form.

    Parameters
    ----------
    group : GaugeTransform
        Invertible local group-valued coordinate map.
    side : Literal["left", "right"]
        Use left or right translation to the identity.

    Returns
    -------
    MatrixForm
        Invariant matrix-valued Maurer-Cartan one-form.
    """

def maurer_cartan_residual(group: GaugeTransform, side: Literal["left", "right"]) -> MatrixForm:
    """Evaluate the Maurer-Cartan identity.

    Parameters
    ----------
    group : GaugeTransform
        Invertible local group-valued coordinate map.
    side : Literal["left", "right"]
        Use left or right translation to the identity.

    Returns
    -------
    MatrixForm
        Maurer-Cartan equation residual.
    """

class CyclicCode:
    """Cyclic linear code described by its monic generator polynomial."""

    def __init__(self, characteristic: int, length: int, generator: Sequence[int]) -> None:
        """Construct a cyclic code with a generator dividing X^n - 1.

        Parameters
        ----------
        characteristic : int
            Prime characteristic of the coefficient field.
        length : int
            Block length.
        generator : Sequence[int]
            Generator coefficients in ascending degree order.
        """
    @staticmethod
    def bch(extension: FiniteExtField, root: ExtFieldElem, length: int, distance: int) -> CyclicCode:
        """Construct a narrow-sense BCH code from field roots.

        Parameters
        ----------
        extension : FiniteExtField
            Extension containing the chosen primitive root.
        root : ExtFieldElem
            Root of multiplicative order length.
        length : int
            Block length.
        distance : int
            Designed distance.

        Returns
        -------
        CyclicCode
            Narrow-sense BCH code.
        """
    @property
    def linear_code(self) -> LinearCode:
        """Return the underlying linear code.

        Returns
        -------
        LinearCode
            Return the underlying linear code.
        """
    @property
    def generator(self) -> list[int]:
        """Return generator coefficients in ascending degree order.

        Returns
        -------
        list[int]
            Return generator coefficients in ascending degree order.
        """
    @property
    def parity_check(self) -> list[int]:
        """Return check polynomial coefficients in ascending degree order.

        Returns
        -------
        list[int]
            Return check polynomial coefficients in ascending degree order.
        """
    @property
    def designed_distance(self) -> int | None:
        """Return the BCH designed distance, if supplied.

        Returns
        -------
        int | None
            Return the BCH designed distance, if supplied.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class ReedMullerCode:
    """A binary Reed-Muller code from evaluations on the Boolean cube."""

    def __init__(self, order: int, variables: int) -> None:
        """Construct a binary Reed-Muller code.

        Parameters
        ----------
        order : int
            Maximum degree of squarefree monomials.
        variables : int
            Dimension of the Boolean cube.
        """
    @property
    def linear_code(self) -> LinearCode:
        """Return the underlying linear code.

        Returns
        -------
        LinearCode
            Return the underlying linear code.
        """
    @property
    def minimum_distance(self) -> int:
        """Return the exact minimum Hamming distance.

        Returns
        -------
        int
            Return the exact minimum Hamming distance.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class TannerCode:
    """Edge-symbol code on a simple balanced regular bipartite graph."""

    def __init__(self, vertices_per_side: int, edges: Sequence[tuple[int, int]], local: LinearCode) -> None:
        """Construct a Tanner code with ordered incident-edge constraints.

        Parameters
        ----------
        vertices_per_side : int
            Number of vertices in each part.
        edges : Sequence[tuple[int, int]]
            Left and right endpoint indices in input order.
        local : LinearCode
            Constituent code at each vertex.
        """
    @property
    def linear_code(self) -> LinearCode:
        """Return the underlying linear code.

        Returns
        -------
        LinearCode
            Return the underlying linear code.
        """
    def mixing_distance_bound(self, local_distance: int, second_singular_value: _Scalar) -> int:
        """Apply the expander mixing distance bound.

        Parameters
        ----------
        local_distance : int
            Certified lower bound on local distance.
        second_singular_value : _Scalar
            Certified upper bound on the second singular value.

        Returns
        -------
        int
            Lower bound on the global distance.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class WeightEnumerator:
    """Exact homogeneous Hamming weight enumerator of a linear code."""

    def __init__(self, linear_code: LinearCode, max_codewords: int) -> None:
        """Enumerate the codewords by Hamming weight.

        Parameters
        ----------
        linear_code : LinearCode
            Code to enumerate.
        max_codewords : int
            Upper bound on the number of enumerated codewords.
        """
    @property
    def coefficients(self) -> list[int]:
        """Return the count at each successive Hamming weight.

        Returns
        -------
        list[int]
            Return the count at each successive Hamming weight.
        """
    def macwilliams_dual(self) -> WeightEnumerator:
        """Apply the MacWilliams transform.

        Returns
        -------
        WeightEnumerator
            Exact weight enumerator of the dual code.
        """
    def verifies_duality(self, dual: WeightEnumerator) -> bool:
        """Check weight-enumerator duality.

        Parameters
        ----------
        dual : WeightEnumerator
            Candidate dual weight enumerator.

        Returns
        -------
        bool
            Whether the MacWilliams transform equals the candidate.
        """
    def _repr_latex_(self) -> str:
        """Render the symbolic object for Jupyter.

        Returns
        -------
        str
            Inline TeX markup for the object.
        """

class KzgSrs:
    """Research-grade KZG structured reference string over prime-order groups."""

    @staticmethod
    def setup(g1: PrimePoint, g2: PrimePoint, characteristic: int, tau: int, max_degree: int, max_points: int) -> KzgSrs:
        """Perform trusted setup and check pairing nondegeneracy.

        Parameters
        ----------
        g1 : PrimePoint
            First nonzero torsion generator.
        g2 : PrimePoint
            Independent torsion generator.
        characteristic : int
            Common prime order and scalar characteristic.
        tau : int
            Trusted setup scalar. Never reuse production secrets.
        max_degree : int
            Largest polynomial degree supported.
        max_points : int
            Largest number of distinct opening points.

        Returns
        -------
        KzgSrs
            Structured reference string, excluding the trapdoor.
        """
    def commit(self, coefficients: Sequence[int]) -> PrimePoint:
        """Commit to an exact finite-field polynomial.

        Parameters
        ----------
        coefficients : Sequence[int]
            Polynomial coefficients in ascending degree order.

        Returns
        -------
        PrimePoint
            Curve point committing to the polynomial.
        """
    def open(self, coefficients: Sequence[int], points: Sequence[int]) -> KzgOpening:
        """Open a commitment at one or multiple points.

        Parameters
        ----------
        coefficients : Sequence[int]
            Polynomial coefficients in ascending degree order.
        points : Sequence[int]
            Distinct field points at which to open.

        Returns
        -------
        KzgOpening
            Evaluation values and one quotient proof.
        """
    def verify(self, commitment: PrimePoint, points: Sequence[int], opening: KzgOpening) -> bool:
        """Verify a batched KZG opening.

        Parameters
        ----------
        commitment : PrimePoint
            Original polynomial commitment.
        points : Sequence[int]
            Distinct requested evaluation points.
        opening : KzgOpening
            Opening to verify against those points.

        Returns
        -------
        bool
            Whether all evaluations satisfy the pairing check.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class KzgOpening:
    """Evaluation claims and a quotient commitment for a KZG opening."""

    def __init__(self, values: Sequence[int], proof: PrimePoint) -> None:
        """Assemble an opening from separately supplied claims and proof.

        Parameters
        ----------
        values : Sequence[int]
            Claimed evaluations in point order.
        proof : PrimePoint
            Quotient commitment.
        """
    @property
    def values(self) -> list[int]:
        """Return evaluation claims in point order.

        Returns
        -------
        list[int]
            Return evaluation claims in point order.
        """
    @property
    def proof(self) -> PrimePoint:
        """Return the quotient commitment.

        Returns
        -------
        PrimePoint
            Return the quotient commitment.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class FriDomain:
    """Power-of-two evaluation coset used by FRI."""

    def __init__(self, characteristic: int, size: int, offset: int, generator: int) -> None:
        """Validate the folding domain parameters.

        Parameters
        ----------
        characteristic : int
            Prime characteristic of the coefficient field.
        size : int
            Power-of-two coset size.
        offset : int
            Nonzero multiplicative coset offset.
        generator : int
            Field element of exact order size.
        """
    def points(self) -> list[int]:
        """Enumerate the evaluation domain.

        Returns
        -------
        list[int]
            Points in coset generator order.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class FriProof:
    """SHA-256 authenticated folding proof for a low-degree word."""

    @property
    def round_commitments(self) -> list[bytes]:
        """Return the 32-byte Merkle root for every round.

        Returns
        -------
        list[bytes]
            Return the 32-byte Merkle root for every round.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class LinearSecretSharing:
    """Matrix-based linear sharing over a prime field."""

    def __init__(self, characteristic: int, rows: Sequence[Sequence[int]]) -> None:
        """Construct a linear secret sharing scheme.

        Parameters
        ----------
        characteristic : int
            Prime characteristic of the coefficient field.
        rows : Sequence[Sequence[int]]
            Share matrix with the secret in column zero and masks in the remaining columns.
        """
    def share(self, secret: int, masks: Sequence[int]) -> list[int]:
        """Compute the linear shares.

        Parameters
        ----------
        secret : int
            Canonical field element to share.
        masks : Sequence[int]
            Independent uniform mask for every mask column.

        Returns
        -------
        list[int]
            Field shares in row order.
        """
    def is_private(self, coalition: Sequence[int]) -> bool:
        """Test privacy by comparing linear spans.

        Parameters
        ----------
        coalition : Sequence[int]
            Zero-based party indices.

        Returns
        -------
        bool
            Whether the coalition learns nothing under uniform masks.
        """
    def reconstruct(self, coalition: Sequence[tuple[int, int]]) -> int | None:
        """Reconstruct the secret from an authorized coalition.

        Parameters
        ----------
        coalition : Sequence[tuple[int, int]]
            Zero-based party and share value pairs.

        Returns
        -------
        int | None
            Recovered secret, or None for an unauthorized coalition.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class Shamir:
    """Prime-field threshold scheme at the consecutive nonzero party points."""

    def __init__(self, characteristic: int, threshold: int, parties: int) -> None:
        """Construct the threshold scheme.

        Parameters
        ----------
        characteristic : int
            Prime characteristic of the coefficient field.
        threshold : int
            Minimum authorized share count.
        parties : int
            Number of shares to generate.
        """
    def share(self, secret: int, masks: Sequence[int]) -> list[tuple[int, int]]:
        """Create a set of Shamir shares.

        Parameters
        ----------
        secret : int
            Canonical field element to share.
        masks : Sequence[int]
            Independent uniform coefficients for nonconstant terms.

        Returns
        -------
        list[tuple[int, int]]
            Evaluation point and share value for each party.
        """
    def reconstruct(self, shares: Sequence[tuple[int, int]]) -> int:
        """Interpolate the Shamir secret.

        Parameters
        ----------
        shares : Sequence[tuple[int, int]]
            Distinct evaluation point and share pairs.

        Returns
        -------
        int
            Reconstructed field secret.
        """
    def verifies_uniform_privacy(self, points: Sequence[int]) -> bool:
        """Check perfect privacy under uniform masks.

        Parameters
        ----------
        points : Sequence[int]
            Distinct points held by a coalition.

        Returns
        -------
        bool
            Whether those points form an unauthorized coalition.
        """
    def beaver_triple(self, a: int, b: int, masks: Sequence[Sequence[int]]) -> BeaverTriple:
        """Prepare a Beaver triple with trusted dealer inputs.

        Parameters
        ----------
        a : int
            First independent uniformly random field element.
        b : int
            Second independent uniformly random field element.
        masks : Sequence[Sequence[int]]
            Three independent mask vectors for a, b and their product.

        Returns
        -------
        BeaverTriple
            Opaque single-use multiplication preprocessing.
        """
    def multiply_with_triple(self, triple: BeaverTriple, x: Sequence[tuple[int, int]], y: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        """Consume preprocessing to multiply two shared secrets.

        Parameters
        ----------
        triple : BeaverTriple
            Single-use triple from this scheme.
        x : Sequence[tuple[int, int]]
            Point-value shares of the first factor.
        y : Sequence[tuple[int, int]]
            Point-value shares of the second factor.

        Returns
        -------
        list[tuple[int, int]]
            Point-value shares of the product.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

class BeaverTriple:
    """Opaque single-use preprocessing from a trusted dealer."""

    @property
    def consumed(self) -> bool:
        """Return whether this triple has already been consumed.

        Returns
        -------
        bool
            Return whether this triple has already been consumed.
        """
    def _repr_html_(self) -> str:
        """Render the report for Jupyter.

        Returns
        -------
        str
            Escaped HTML containing the report.
        """

def sudan_list_decode(reed_solomon: ReedSolomonCode, received: Sequence[int], radius: int) -> list[tuple[list[int], list[int], int]]:
    """Perform Sudan list decoding.

    Parameters
    ----------
    reed_solomon : ReedSolomonCode
        Evaluation code.
    received : Sequence[int]
        Received evaluation word in code order.
    radius : int
        Maximum number of symbol disagreements allowed.

    Returns
    -------
    list[tuple[list[int], list[int], int]]
        Candidate coefficients, codewords, and Hamming distances.
    """

def guruswami_sudan_list_decode(reed_solomon: ReedSolomonCode, received: Sequence[int], radius: int) -> list[tuple[list[int], list[int], int]]:
    """Perform Guruswami-Sudan list decoding.

    Parameters
    ----------
    reed_solomon : ReedSolomonCode
        Evaluation code.
    received : Sequence[int]
        Received evaluation word in code order.
    radius : int
        Maximum number of symbol disagreements allowed.

    Returns
    -------
    list[tuple[list[int], list[int], int]]
        Candidate coefficients, codewords, and Hamming distances.
    """

def johnson_radius(reed_solomon: ReedSolomonCode) -> int:
    """Compute the certified Johnson decoding radius.

    Parameters
    ----------
    reed_solomon : ReedSolomonCode
        Evaluation code.

    Returns
    -------
    int
        Largest integer radius strictly below the Johnson threshold.
    """

def fri_commit(domain: FriDomain, values: Sequence[int]) -> bytes:
    """Commit to a FRI evaluation word.

    Parameters
    ----------
    domain : FriDomain
        Evaluation coset.
    values : Sequence[int]
        Canonical evaluations in domain order.

    Returns
    -------
    bytes
        SHA-256 Merkle root of the initial evaluation word.
    """

def fri_prove(domain: FriDomain, degree: int, values: Sequence[int], query_count: int) -> FriProof:
    """Build a SHA-256 FRI proof.

    Parameters
    ----------
    domain : FriDomain
        Evaluation coset.
    degree : int
        Requested degree bound or truncation degree.
    values : Sequence[int]
        Evaluation word in domain order.
    query_count : int
        Number of transcript-derived queries.

    Returns
    -------
    FriProof
        Authenticated low-degree folding transcript.
    """

def fri_verify(domain: FriDomain, degree: int, commitment: bytes, query_count: int, proof: FriProof) -> bool:
    """Verify a SHA-256 FRI proof.

    Parameters
    ----------
    domain : FriDomain
        Evaluation coset.
    degree : int
        Requested degree bound or truncation degree.
    commitment : bytes
        Expected 32-byte Merkle root.
    query_count : int
        Original number of queries.
    proof : FriProof
        Prover transcript.

    Returns
    -------
    bool
        Whether the proof verifies under the public inputs.
    """

def air_composition_quotient(circuit: AirCircuit, public: Sequence[int], trace: Sequence[int], domain: FriDomain, alpha: int) -> list[int]:
    """Compose the AIR constraints and divide by their vanishing factors.

    Parameters
    ----------
    circuit : AirCircuit
        AIR constraint system.
    public : Sequence[int]
        Public trace-column values.
    trace : Sequence[int]
        Column-major advice trace.
    domain : FriDomain
        Trace interpolation domain.
    alpha : int
        Canonical field element combining the constraints.

    Returns
    -------
    list[int]
        Quotient polynomial coefficients in ascending degree order.
    """


def expected_fisher_information(log_density: _Scalar, observation: _SymbolLike, parameters: Sequence[_SymbolLike], sample_size: int, expectation: Callable[[Expr], _Scalar]) -> list[list[Expr]]:
    """Compute expected Fisher information under the supplied expectation operator.

    Parameters
    ----------
    log_density : _Scalar
        One-observation log density or mass.
    observation : _SymbolLike
        Observation symbol to integrate out.
    parameters : Sequence[_SymbolLike]
        Distinct symbols in differentiation order.
    sample_size : int
        Positive number of independent observations.
    expectation : Callable[[Expr], _Scalar]
        Exact expectation operator under the one-observation law.

    Returns
    -------
    list[list[Expr]]
        Sample-size-scaled expectation of the negative log-likelihood Hessian.
    """

def linear_regression_mle(design: Sequence[Sequence[_Scalar]], response: Sequence[_Scalar]) -> tuple[list[Expr], Expr]:
    """Fit Gaussian linear regression with common unknown variance.

    Parameters
    ----------
    design : Sequence[Sequence[_Scalar]]
        Full-column-rank design matrix, including an intercept column if desired.
    response : Sequence[_Scalar]
        Response observations aligned to the design rows.

    Returns
    -------
    tuple[list[Expr], Expr]
        Fitted coefficient vector and maximum-likelihood error variance.
    """
