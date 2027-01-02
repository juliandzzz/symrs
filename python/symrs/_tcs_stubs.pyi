"""Type contracts for the native theoretical computer science domains."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import ClassVar, Literal, NoReturn, Protocol

from ._domain_stubs import _Scalar
from ._math_ext_stubs import RealBall
from ._symrs import Expr, Matrix, Polynomial
from ._verify_ext_stubs import ProofCertificate

_Variable = Expr | str

class TcsLimits:
    """Budgets for exact enumeration, dense matrices, and search.

    Parameters
    ----------
    max_states : int or None, optional
        Maximum explicit states, search nodes, or basis elements (default 65536).
    max_matrix_entries : int or None, optional
        Maximum stored scalar entries in a matrix or tableau (default 262144).
    max_work : int or None, optional
        Maximum operation-specific work units (default 16777216).
    """

    def __init__(
        self,
        *,
        max_states: int | None = None,
        max_matrix_entries: int | None = None,
        max_work: int | None = None,
    ) -> None: ...
    @property
    def max_states(self, /) -> int:
        """Maximum explicit states, search nodes, or basis elements."""
    @property
    def max_matrix_entries(self, /) -> int:
        """Maximum stored scalar entries in a matrix or tableau."""
    @property
    def max_work(self, /) -> int:
        """Maximum operation-specific work units."""

class _TcsModule(Protocol):
    """The extension-owned theoretical computer science namespaces."""

    TcsLimits: type[TcsLimits]
    algebraic_complexity: type[_TcsAlgebraicComplexity]
    algorithms: type[_TcsAlgorithms]
    boolean: type[_TcsBoolean]
    proof_complexity: type[_TcsProofComplexity]
    spectral_geom: type[_TcsSpectralGeom]
    spectral_graph: type[_TcsSpectralGraph]
    graph: type[_TcsGraph]
    interactive: type[_TcsInteractive]
    matroid: type[_TcsMatroid]

class _TcsBoolean:
    """Exact Fourier analysis, query measures, and approximation on Boolean cubes."""

    class BooleanFunction:
        """A truth table in increasing point-mask order."""

        def __init__(self, values: Sequence[bool], *, limits: TcsLimits | None = None) -> None:
            """Construct a Boolean truth table.

            Parameters
            ----------
            values : sequence of bool
                Truth values in numeric mask order, with coordinate zero in the low bit.
                The length must be a positive power of two.
            limits : TcsLimits or None, optional
                Enumeration budget.
            """
        @staticmethod
        def conjunction(
            variables: int, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.BooleanFunction:
            """Construct the conjunction of all coordinates."""
        @staticmethod
        def disjunction(
            variables: int, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.BooleanFunction:
            """Construct the disjunction of all coordinates."""
        @staticmethod
        def parity(
            variables: int, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.BooleanFunction:
            """Construct odd parity."""
        @staticmethod
        def majority(
            variables: int, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.BooleanFunction:
            """Construct strict majority (ties are false)."""
        @staticmethod
        def threshold(
            variables: int, minimum_ones: int, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.BooleanFunction:
            """Construct a Hamming-weight threshold function."""
        @staticmethod
        def tribes(
            tribes: int, width: int, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.BooleanFunction:
            """Construct an OR of conjunctions on consecutive disjoint blocks."""
        @staticmethod
        def address(
            address_bits: int, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.BooleanFunction:
            """Use the low address bits to select one of the following data bits."""
        @property
        def variables(self, /) -> int:
            """Number of cube coordinates."""
        @property
        def values(self, /) -> list[bool]:
            """Truth values in numeric point-mask order."""
        def sign_values(
            self, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.RationalCubeFunction:
            """Return the exact sign table, with false mapped to +1 and true to -1."""
        def fourier(self, *, limits: TcsLimits | None = None) -> _TcsBoolean.WalshSpectrum:
            """Compute the normalized Walsh transform of the sign table."""
        def sensitivity(self, *, limits: TcsLimits | None = None) -> _TcsBoolean.Sensitivity:
            """Compute the maximum number of sensitive coordinates, overall and by output."""
        def block_sensitivity_at(self, input: int, *, limits: TcsLimits | None = None) -> int:
            """Find the maximum number of disjoint sensitive blocks at a point."""
        def block_sensitivity(self, *, limits: TcsLimits | None = None) -> int:
            """Find the maximum block sensitivity over the cube."""
        def certificate_at(
            self, input: int, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.Certificate:
            """Find a smallest certificate fixing the value at the given point."""
        def certificate_complexity(
            self, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.Certificate:
            """Find a minimum certificate at a point of maximum certificate complexity."""
        def verify_certificate(
            self, input: int, fixed_mask: int, *, limits: TcsLimits | None = None
        ) -> bool:
            """Check that fixing these coordinates determines the output."""
        def verify_dual_polynomial(
            self,
            degree: int,
            epsilon: _Scalar,
            witness: Iterable[_Scalar],
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Check a dual degree lower bound for the sign encoding, not the 0/1 encoding."""
        def _repr_html_(self, /) -> str: ...

    class RationalCubeFunction:
        """An exact rational table in increasing point-mask order."""

        def __init__(self, values: Iterable[_Scalar], *, limits: TcsLimits | None = None) -> None:
            """Construct a table of positive power-of-two length."""
        @property
        def variables(self, /) -> int:
            """Number of cube coordinates."""
        @property
        def values(self, /) -> list[Fraction]:
            """Rational values in numeric point-mask order."""
        def mean_square(self) -> Fraction:
            """Return the uniform mean of the squared values."""
        def variance(self) -> Fraction:
            """Return the uniform variance."""
        def fourier(self, *, limits: TcsLimits | None = None) -> _TcsBoolean.WalshSpectrum:
            """Compute the normalized Walsh transform without changing value encoding."""
        def verify_dual_polynomial(
            self,
            degree: int,
            epsilon: _Scalar,
            witness: Iterable[_Scalar],
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Check a unit-L1 dual degree lower bound with zero low-degree moments."""
        def _repr_html_(self, /) -> str: ...

    class WalshSpectrum:
        """Normalized Walsh coefficients and their exact invariants."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsBoolean.WalshSpectrum: ...
        @property
        def coefficients(self, /) -> list[Fraction]:
            """Coefficients in numeric subset order, including zeros."""
        def inverse(self, *, limits: TcsLimits | None = None) -> _TcsBoolean.RationalCubeFunction:
            """Invert the normalized Walsh transform."""
        def parseval_sum(self) -> Fraction:
            """Return the squared spectral mass."""
        def verify_parseval(self, function: _TcsBoolean.RationalCubeFunction) -> bool:
            """Compare the squared spectral mass with the table mean square."""
        def variance(self) -> Fraction:
            """Return the squared spectral mass outside the constant mode."""
        def degree(self) -> int:
            """Return the largest subset size with a nonzero coefficient."""
        def sparsity(self) -> int:
            """Count the nonzero Walsh coefficients."""
        def l1_norm(self) -> Fraction:
            """Return the sum of absolute Fourier coefficients."""
        def influence(self, variable: int) -> Fraction:
            """Return the squared mass of modes containing the requested coordinate."""
        def total_influence(self) -> Fraction:
            """Sum the coordinate influences."""
        def noise_operator(
            self, correlation: _Scalar, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.RationalCubeFunction:
            """Apply the noise operator at an exact correlation in [-1, 1]."""
        def noise_stability(self, correlation: _Scalar) -> Fraction:
            """Evaluate the noise stability at an exact correlation in [-1, 1]."""
        def noise_stability_expr(self, correlation: _Variable) -> Expr:
            """Return the noise-stability polynomial in the given symbol."""
        def stability_coefficients(self) -> list[Fraction]:
            """Return the stability polynomial coefficients in ascending degree order."""
        def _repr_html_(self, /) -> str: ...

    class Sensitivity:
        """Maximum coordinate sensitivity, split by truth value."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsBoolean.Sensitivity: ...
        @property
        def zero(self, /) -> int:
            """Maximum sensitivity at false inputs."""
        @property
        def one(self, /) -> int:
            """Maximum sensitivity at true inputs."""
        @property
        def overall(self, /) -> int:
            """Maximum sensitivity over the cube."""
        def _repr_html_(self, /) -> str: ...

    class Certificate:
        """A set of fixed coordinates certifying the value at one input."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsBoolean.Certificate: ...
        @property
        def input(self, /) -> int:
            """Certified point mask."""
        @property
        def fixed_mask(self, /) -> int:
            """Mask selecting the fixed coordinates of the input."""
        @property
        def size(self, /) -> int:
            """Number of fixed coordinates."""
        def _repr_html_(self, /) -> str: ...

    class SymmetricFunction:
        """A symmetric Boolean function specified by values on Hamming-weight layers."""

        def __init__(
            self, weight_values: Sequence[bool], *, limits: TcsLimits | None = None
        ) -> None:
            """Construct from Boolean values on consecutive weights starting at zero."""
        @staticmethod
        def from_truth_table(
            table: _TcsBoolean.BooleanFunction, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.SymmetricFunction:
            """Build the layer table after checking symmetry."""
        @property
        def variables(self, /) -> int:
            """Number of cube coordinates."""
        @property
        def weight_values(self, /) -> list[bool]:
            """Values in increasing Hamming-weight order."""
        def approximate_degree(
            self, epsilon: _Scalar, *, limits: TcsLimits | None = None
        ) -> _TcsBoolean.SymmetricApproximation:
            """Find the least uniform approximation degree of the 0/1 table.

            Parameters
            ----------
            epsilon : exact rational
                Maximum absolute error at each integer Hamming weight.
            limits : TcsLimits or None, optional
                State, matrix, and arithmetic work budgets.

            Returns
            -------
            SymmetricApproximation
                A polynomial upper bound and, for positive degree, a signed-layer lower bound.
            """
        def verify_approximant(
            self,
            polynomial: _TcsBoolean.WeightPolynomial,
            epsilon: _Scalar,
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Check the uniform error bound at all integer weights."""
        def verify_dual_polynomial(
            self,
            degree: int,
            epsilon: _Scalar,
            witness: Iterable[_Scalar],
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Check a signed mass on each Hamming layer as a dual lower bound."""
        def _repr_html_(self, /) -> str: ...

    class WeightPolynomial:
        """A univariate polynomial in the binomial basis C(weight, k)."""

        def __init__(
            self, binomial_coefficients: Iterable[_Scalar], *, limits: TcsLimits | None = None
        ) -> None:
            """Construct from coefficients in ascending binomial index order."""
        @property
        def binomial_coefficients(self, /) -> list[Fraction]:
            """Coefficients in ascending binomial index order."""
        @property
        def degree(self, /) -> int:
            """Degree of the weight polynomial."""
        def evaluate(self, weight: int) -> Fraction:
            """Evaluate at a nonnegative integer weight."""
        def _repr_html_(self, /) -> str: ...

    class SymmetricApproximation:
        """Matching upper and lower certificates for symmetric approximate degree."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsBoolean.SymmetricApproximation: ...
        @property
        def degree(self, /) -> int:
            """Certified least approximation degree."""
        @property
        def polynomial(self, /) -> _TcsBoolean.WeightPolynomial:
            """Polynomial meeting the requested uniform error."""
        @property
        def lower_degree_witness(self, /) -> list[Fraction] | None:
            """Signed layer masses excluding lower degrees, or None at degree zero."""
        def _repr_html_(self, /) -> str: ...

    class WalshApproximation:
        """Matching upper and lower certificates for full-cube minimax error."""

        def __init__(
            self, coefficients: Iterable[_Scalar], dual_mass: Iterable[_Scalar], error: _Scalar
        ) -> None:
            """Store a claimed matching pair of minimax witnesses for verification."""
        @property
        def coefficients(self, /) -> list[Fraction]:
            """Approximant coefficients in increasing subset-mask order within the degree bound."""
        @property
        def dual_mass(self, /) -> list[Fraction]:
            """Signed dual masses in numeric point-mask order."""
        @property
        def error(self, /) -> Fraction:
            """Exact optimal uniform approximation error."""
        def verify(
            self,
            function: _TcsBoolean.RationalCubeFunction,
            degree: int,
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Verify both certificates directly against the table, without solving an LP."""
        def _repr_html_(self, /) -> str: ...

    @staticmethod
    def symmetrize(
        function: _TcsBoolean.RationalCubeFunction, *, limits: TcsLimits | None = None
    ) -> _TcsBoolean.WeightPolynomial:
        """Average a rational table on each Hamming layer."""
    @staticmethod
    def symmetrize_polynomial(
        polynomial: Polynomial, variables: int, *, limits: TcsLimits | None = None
    ) -> _TcsBoolean.WeightPolynomial:
        """Average a polynomial on Boolean Hamming layers without enumerating the cube."""
    @staticmethod
    def minimax_walsh_approximation(
        function: _TcsBoolean.RationalCubeFunction, degree: int, *, limits: TcsLimits | None = None
    ) -> _TcsBoolean.WalshApproximation:
        """Find matching exact minimax upper and lower witnesses on a rational cube."""

_PolynomialInput = Polynomial | Expr | str

class _TcsAlgebraicComplexity:
    """Exact Jacobian, partial-derivative, Waring-rank, and bilinear-algorithm tools."""

    class JacobianRankCertificate:
        """A full-rank Jacobian minor of maximal size.

        Parameters
        ----------
        polynomial_indices : Sequence[int]
            Indices into the polynomial list, in minor row order.
        variables : Sequence[Expr | str]
            Symbols with respect to which the minor columns are differentiated.
        """

        def __init__(
            self,
            /,
            polynomial_indices: Sequence[int],
            variables: Sequence[Expr | str],
        ) -> None: ...
        @property
        def polynomial_indices(self) -> list[int]:
            """Indices into the polynomial list, in minor row order."""
        @property
        def variables(self) -> list[str]:
            """Names of the symbols differentiated in the minor columns."""
        @property
        def rank(self) -> int:
            """Claimed transcendence degree of the input polynomials over Q."""
        def verify(
            self,
            /,
            polynomials: Sequence[_PolynomialInput],
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Check the indicated minor and the full Jacobian rank bound.

            Parameters
            ----------
            polynomials : Sequence[Polynomial | Expr | str]
                Polynomials over Q whose Jacobian rank is being certified.
            limits : TcsLimits, optional
                Budget for exact matrix elimination and polynomial arithmetic.

            Returns
            -------
            bool
                ``True`` when the certificate has the claimed maximal rank.
            """
        def _repr_html_(self, /) -> str: ...

    class PartialDerivativeMatrix:
        """The Nisan-Wigderson matrix of ordinary or shifted partial derivatives.

        Rows are ``x^beta * (partial^alpha f)`` with ``|alpha|`` equal to the
        requested order and ``|beta|`` bounded by the shift degree. The coefficient
        matrix contains only rational constants.
        """

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _TcsAlgebraicComplexity.PartialDerivativeMatrix: ...
        @property
        def variables(self) -> list[str]:
            """Variable order shared by all exponent vectors."""
        @property
        def derivatives(self) -> list[list[int]]:
            """Derivative multi-indices, in lexicographic order."""
        @property
        def shifts(self) -> list[list[int]]:
            """Shift monomials, in lexicographic order."""
        @property
        def monomials(self) -> list[list[int]]:
            """Column monomials, in lexicographic order."""
        @property
        def coefficients(self) -> list[list[Fraction]]:
            """Exact rational coefficient matrix."""
        @property
        def shape(self) -> tuple[int, int]:
            """Shape of the coefficient matrix as ``(rows, columns)``."""
        def rank(self, /, *, limits: TcsLimits | None = None) -> int:
            """Return the dimension over Q of the shifted-partial span.

            Parameters
            ----------
            limits : TcsLimits, optional
                Budget for exact matrix elimination.

            Returns
            -------
            int
                Rank of the coefficient matrix over Q.
            """
        def _repr_html_(self, /) -> str: ...

    class BinaryWaringCertificate:
        """A squarefree apolar form witnessing the binary Waring rank.

        The witness is a form in the apolar ideal over the algebraic closure of Q,
        not a decomposition over Q.

        Parameters
        ----------
        apolar_form : Sequence[int | Fraction | Expr]
            Coefficients of ``U^(r-j) V^j`` in ascending ``j``, including trailing
            zeros; ``U`` and ``V`` act as ordinary derivatives.
        """

        def __init__(self, /, apolar_form: Sequence[_Scalar]) -> None: ...
        @property
        def apolar_form(self) -> list[Fraction]:
            """Coefficients of ``U^(r-j) V^j`` in ascending ``j``."""
        @property
        def rank(self) -> int:
            """Claimed minimal number of powers of linear forms over Q-bar."""
        def verify(
            self,
            /,
            coefficients: Sequence[_Scalar],
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Verify squarefreeness, annihilation, and minimality.

            Parameters
            ----------
            coefficients : Sequence[int | Fraction | Expr]
                Coefficients of the binary form in descending power order.
            limits : TcsLimits, optional
                Budget for exact polynomial arithmetic.

            Returns
            -------
            bool
                ``True`` when the apolar form certifies the exact Waring rank.
            """
        def _repr_html_(self, /) -> str: ...

    class MatrixMultiplicationShape:
        """Dimensions of an ``(rows x inner)`` by ``(inner x cols)`` product.

        Parameters
        ----------
        rows : int
            Rows of the left factor and output.
        inner : int
            Columns of the left factor and rows of the right factor.
        cols : int
            Columns of the right factor and output.
        """

        def __init__(self, /, rows: int, inner: int, cols: int) -> None: ...
        @property
        def rows(self) -> int:
            """Rows of the left factor and output."""
        @property
        def inner(self) -> int:
            """Columns of the left factor and rows of the right factor."""
        @property
        def cols(self) -> int:
            """Columns of the right factor and output."""
        def _repr_html_(self, /) -> str: ...

    class FactorTriple:
        """One term of a bilinear algorithm: ``left(A) * right(B) * output``.

        Parameters
        ----------
        left, right, output : Sequence[int | Fraction | Expr]
            Row-major coefficients of the three factors.
        """

        def __init__(
            self,
            /,
            left: Sequence[_Scalar],
            right: Sequence[_Scalar],
            output: Sequence[_Scalar],
        ) -> None: ...
        @property
        def left(self) -> list[Fraction]:
            """Row-major coefficients of the left factor."""
        @property
        def right(self) -> list[Fraction]:
            """Row-major coefficients of the right factor."""
        @property
        def output(self) -> list[Fraction]:
            """Row-major coefficients of the output factor."""
        def _repr_html_(self, /) -> str: ...

    class BrentResidual:
        """A nonzero coefficient mismatch in a candidate bilinear algorithm."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _TcsAlgebraicComplexity.BrentResidual: ...
        @property
        def left(self) -> tuple[int, int]:
            """Zero-based ``[row, column]`` of the left input entry."""
        @property
        def right(self) -> tuple[int, int]:
            """Zero-based ``[row, column]`` of the right input entry."""
        @property
        def output(self) -> tuple[int, int]:
            """Zero-based ``[row, column]`` of the output entry."""
        @property
        def difference(self) -> Fraction:
            """Submitted coefficient minus the Brent-equation target."""
        def _repr_html_(self, /) -> str: ...

    @staticmethod
    def symbolic_jacobian_rank(
        polynomials: Sequence[_PolynomialInput],
        *,
        limits: TcsLimits | None = None,
    ) -> _TcsAlgebraicComplexity.JacobianRankCertificate:
        """Compute the exact Jacobian rank over Q(x) without specializations.

        The polynomials are algebraically independent over Q exactly when the
        returned certificate has rank ``len(polynomials)`` (the characteristic-zero
        Jacobian criterion).

        Parameters
        ----------
        polynomials : Sequence[Polynomial | Expr | str]
            Polynomials over Q whose transcendence degree is requested.
        limits : TcsLimits, optional
            Budget for exact polynomial elimination.

        Returns
        -------
        JacobianRankCertificate
            A full-rank minor of maximal size.
        """

    @staticmethod
    def partial_derivative_matrix(
        polynomial: _PolynomialInput,
        order: int,
        *,
        limits: TcsLimits | None = None,
    ) -> _TcsAlgebraicComplexity.PartialDerivativeMatrix:
        """Build the Nisan-Wigderson matrix of all order-``order`` partials.

        Parameters
        ----------
        polynomial : Polynomial | Expr | str
            Polynomial over Q to differentiate.
        order : int
            Total derivative order.
        limits : TcsLimits, optional
            Budget for matrix dimensions and exact arithmetic.

        Returns
        -------
        PartialDerivativeMatrix
            The ordinary partial-derivative matrix and its rational coefficients.
        """

    @staticmethod
    def shifted_partial_derivative_matrix(
        polynomial: _PolynomialInput,
        order: int,
        shift_degree: int,
        *,
        limits: TcsLimits | None = None,
    ) -> _TcsAlgebraicComplexity.PartialDerivativeMatrix:
        """Build the monomial-shifted partial-derivative matrix.

        Rows are ``x^beta * (partial^alpha f)`` with ``|alpha| == order`` and
        ``|beta| <= shift_degree``. Columns contain all monomials whose degree lies
        in the corresponding shifted homogeneous component.

        Parameters
        ----------
        polynomial : Polynomial | Expr | str
            Polynomial over Q to differentiate.
        order : int
            Total derivative order.
        shift_degree : int
            Maximum total degree of the monomial shift.
        limits : TcsLimits, optional
            Budget for matrix dimensions and exact arithmetic.

        Returns
        -------
        PartialDerivativeMatrix
            The shifted partial-derivative matrix.
        """

    @staticmethod
    def binary_catalecticant(
        coefficients: Sequence[_Scalar],
        order: int,
        *,
        limits: TcsLimits | None = None,
    ) -> list[list[Fraction]]:
        """Return the order-``order`` binary catalecticant.

        For ``f = sum_i a_i x^(d-i) y^i`` the entry ``[i, j]`` is
        ``a_(i+j) / binom(d, i+j)`` and the shape is
        ``max(d + 1 - order, 0) x (order + 1)``.

        Parameters
        ----------
        coefficients : Sequence[int | Fraction | Expr]
            Coefficients ``a_0, ..., a_d`` in descending power order; the slice
            must be nonempty and may include zeros.
        order : int
            Catalecticant order.
        limits : TcsLimits, optional
            Budget for exact matrix construction.

        Returns
        -------
        list[list[Fraction]]
            The exact rational catalecticant matrix.
        """

    @staticmethod
    def binary_waring_rank(
        coefficients: Sequence[_Scalar],
        *,
        limits: TcsLimits | None = None,
    ) -> _TcsAlgebraicComplexity.BinaryWaringCertificate:
        """Compute the exact binary Waring rank over the algebraic closure of Q.

        The rank of the zero form is zero. The returned witness is a squarefree
        form in the apolar ideal, not a decomposition over Q.

        Parameters
        ----------
        coefficients : Sequence[int | Fraction | Expr]
            Coefficients of the binary form in descending power order.
        limits : TcsLimits, optional
            Budget for exact apolar-kernel computation.

        Returns
        -------
        BinaryWaringCertificate
            A squarefree apolar form witnessing the minimal rank.
        """

    @staticmethod
    def verify_brent(
        shape: _TcsAlgebraicComplexity.MatrixMultiplicationShape,
        terms: Sequence[_TcsAlgebraicComplexity.FactorTriple],
        *,
        limits: TcsLimits | None = None,
    ) -> list[_TcsAlgebraicComplexity.BrentResidual]:
        """Check every coefficient of a candidate matrix multiplication algorithm.

        For ``A[i, j] * B[k, l]`` contributing to ``C[p, q]`` the target is one
        exactly when ``i == p``, ``j == k``, and ``l == q``; no output transposition
        is applied. An empty residual list proves a rank upper bound of
        ``len(terms)``, not its optimality.

        Parameters
        ----------
        shape : MatrixMultiplicationShape
            Dimensions of the matrix product.
        terms : Sequence[FactorTriple]
            Candidate bilinear terms in row-major factor order.
        limits : TcsLimits, optional
            Budget for factor entries, tensor coefficients, and term probes.

        Returns
        -------
        list[BrentResidual]
            All nonzero residuals in lexicographic order.
        """

    @staticmethod
    def strassen_2x2() -> list[_TcsAlgebraicComplexity.FactorTriple]:
        """Return Strassen's seven terms for a 2 x 2 matrix product."""

    @staticmethod
    def strassen_4x4() -> list[_TcsAlgebraicComplexity.FactorTriple]:
        """Return the 49 terms for a 4 x 4 product from two Strassen levels."""

class _TcsAlgorithms:
    """Exact recurrences, factor-revealing LPs, and probabilistic bounds."""

    class LinearProgramLimits:
        """Resource budgets for the exact rational simplex behind certification.

        Parameters
        ----------
        max_variables : int or None, optional
            Maximum number of nonnegative decision variables (default 512).
        max_constraints : int or None, optional
            Maximum number of equality constraints (default 1024).
        max_pivots : int or None, optional
            Maximum number of Bland-simplex pivots (default 20,000).
        max_tableau_cells : int or None, optional
            Maximum tableau scalar count (default 2,097,152).
        max_coefficient_bits : int or None, optional
            Maximum numerator or denominator bit length (default 8,192).
        """

        def __init__(
            self,
            *,
            max_variables: int | None = None,
            max_constraints: int | None = None,
            max_pivots: int | None = None,
            max_tableau_cells: int | None = None,
            max_coefficient_bits: int | None = None,
        ) -> None: ...
        @property
        def max_variables(self) -> int:
            """Maximum number of nonnegative decision variables."""
        @property
        def max_constraints(self) -> int:
            """Maximum number of equality constraints."""
        @property
        def max_pivots(self) -> int:
            """Maximum number of Bland-simplex pivots."""
        @property
        def max_tableau_cells(self) -> int:
            """Maximum tableau scalar count."""
        @property
        def max_coefficient_bits(self) -> int:
            """Maximum numerator or denominator bit length of exact rationals."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class BoundednessCertificate:
        """Dual multipliers and the matching objective upper bound.

        Parameters
        ----------
        dual_multipliers : Sequence[int | Fraction]
            Exact unrestricted multipliers for the equality constraints.
        objective_upper_bound : int or Fraction
            Exact bound ``b^T y`` valid for every feasible objective value.
        """

        def __init__(
            self,
            dual_multipliers: Sequence[_Scalar],
            objective_upper_bound: _Scalar,
        ) -> None: ...
        @property
        def dual_multipliers(self) -> list[Fraction]:
            """Exact unrestricted multipliers for the equality constraints."""
        @property
        def objective_upper_bound(self) -> Fraction:
            """Exact upper bound on every feasible objective value."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class OptimalityCertificate:
        """A primal point and matching dual bound proving exact optimality.

        Parameters
        ----------
        primal : Sequence[int | Fraction]
            Exact nonnegative primal solution.
        objective_value : int or Fraction
            Exact objective value ``c^T x``.
        dual_multipliers : Sequence[int | Fraction]
            Exact unrestricted multipliers for the equality constraints.
        objective_upper_bound : int or Fraction
            Exact dual bound ``b^T y`` attained at the primal value.
        """

        def __init__(
            self,
            primal: Sequence[_Scalar],
            objective_value: _Scalar,
            dual_multipliers: Sequence[_Scalar],
            objective_upper_bound: _Scalar,
        ) -> None: ...
        @property
        def primal(self) -> list[Fraction]:
            """Exact nonnegative primal solution."""
        @property
        def objective_value(self) -> Fraction:
            """Exact objective value ``c^T x``."""
        @property
        def boundedness(self) -> _TcsAlgorithms.BoundednessCertificate:
            """The dual upper-bound certificate."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class InfeasibilityCertificate:
        """Unrestricted multipliers proving that no nonnegative solution exists.

        Parameters
        ----------
        multipliers : Sequence[int | Fraction]
            Exact Farkas multipliers with ``A^T y >= 0`` and ``b^T y < 0``.
        """

        def __init__(self, multipliers: Sequence[_Scalar]) -> None: ...
        @property
        def multipliers(self) -> list[Fraction]:
            """Exact Farkas multipliers."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class UnboundednessCertificate:
        """A feasible point and an improving nonnegative recession direction.

        Parameters
        ----------
        feasible_point : Sequence[int | Fraction]
            Exact feasible point satisfying ``A x = b`` and ``x >= 0``.
        improving_ray : Sequence[int | Fraction]
            Exact direction with ``A d = 0``, ``d >= 0``, and ``c^T d > 0``.
        initial_objective : int or Fraction
            Exact objective ``c^T x_0`` at the feasible point.
        objective_improvement : int or Fraction
            Exact objective increase ``c^T d`` per ray unit.
        """

        def __init__(
            self,
            feasible_point: Sequence[_Scalar],
            improving_ray: Sequence[_Scalar],
            initial_objective: _Scalar,
            objective_improvement: _Scalar,
        ) -> None: ...
        @property
        def feasible_point(self) -> list[Fraction]:
            """Exact feasible point satisfying ``A x = b`` and ``x >= 0``."""
        @property
        def improving_ray(self) -> list[Fraction]:
            """Exact improving direction with ``A d = 0`` and ``c^T d > 0``."""
        @property
        def initial_objective(self) -> Fraction:
            """Exact objective at the feasible point."""
        @property
        def objective_improvement(self) -> Fraction:
            """Exact objective increase per ray unit."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class LinearProgramOutcome:
        """Exact status of a standard-form linear program and its certificate."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsAlgorithms.LinearProgramOutcome: ...
        @staticmethod
        def optimal(
            certificate: _TcsAlgorithms.OptimalityCertificate,
        ) -> _TcsAlgorithms.LinearProgramOutcome:
            """Wrap an optimality certificate."""
        @staticmethod
        def infeasible(
            certificate: _TcsAlgorithms.InfeasibilityCertificate,
        ) -> _TcsAlgorithms.LinearProgramOutcome:
            """Wrap an infeasibility certificate."""
        @staticmethod
        def unbounded(
            certificate: _TcsAlgorithms.UnboundednessCertificate,
        ) -> _TcsAlgorithms.LinearProgramOutcome:
            """Wrap an unboundedness certificate."""
        @property
        def status(self) -> Literal["optimal", "infeasible", "unbounded"]:
            """Termination status of the exact simplex."""
        @property
        def optimal_certificate(self) -> _TcsAlgorithms.OptimalityCertificate | None:
            """The optimality certificate, or None for another status."""
        @property
        def infeasibility_certificate(
            self,
        ) -> _TcsAlgorithms.InfeasibilityCertificate | None:
            """The infeasibility certificate, or None for another status."""
        @property
        def unboundedness_certificate(
            self,
        ) -> _TcsAlgorithms.UnboundednessCertificate | None:
            """The unboundedness certificate, or None for another status."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class StandardFormLinearProgram:
        """A standard-form exact rational maximization problem.

        The model maximizes ``objective^T x`` subject to ``matrix x = rhs`` and
        ``x >= 0``. Inequalities, free variables, and minimization must be
        transformed by the caller into this form.

        Parameters
        ----------
        matrix : Sequence[Sequence[int | Fraction]]
            Exact equality-constraint coefficients.
        rhs : Sequence[int | Fraction]
            Exact right-hand side, one entry per constraint row.
        objective : Sequence[int | Fraction]
            Exact objective coefficients, one entry per decision variable.
        """

        def __init__(
            self,
            matrix: Sequence[Sequence[_Scalar]],
            rhs: Sequence[_Scalar],
            objective: Sequence[_Scalar],
        ) -> None: ...
        @property
        def variable_count(self) -> int:
            """Number of nonnegative decision variables."""
        @property
        def constraint_count(self) -> int:
            """Number of equality constraints."""
        def solve(
            self, *, limits: _TcsAlgorithms.LinearProgramLimits | None = None
        ) -> _TcsAlgorithms.LinearProgramOutcome:
            """Solve the model with exact Bland simplex.

            Parameters
            ----------
            limits : LinearProgramLimits, optional
                Simplex resource budgets.
            """
        def verify_outcome(
            self,
            outcome: _TcsAlgorithms.LinearProgramOutcome,
            *,
            limits: _TcsAlgorithms.LinearProgramLimits | None = None,
        ) -> bool:
            """Recheck every feasibility and objective invariant of an outcome."""
        def verify_optimality(
            self,
            certificate: _TcsAlgorithms.OptimalityCertificate,
            *,
            limits: _TcsAlgorithms.LinearProgramLimits | None = None,
        ) -> bool:
            """Recheck an optimality certificate without constructing an outcome."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class RecurrenceBranch:
        """One term ``weight * T(contraction * x)`` in a recurrence.

        Parameters
        ----------
        weight : int or Fraction
            Positive multiplicity of the branch.
        contraction : int or Fraction
            Positive rational contraction strictly between zero and one.
        """

        def __init__(self, weight: _Scalar, contraction: _Scalar) -> None: ...
        @property
        def weight(self) -> Fraction:
            """Positive multiplicity of the branch."""
        @property
        def contraction(self) -> Fraction:
            """Positive rational contraction strictly between zero and one."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class CriticalExponent:
        """Certificate for the unique real solution of ``sum(a_i b_i^p) = 1``."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsAlgorithms.CriticalExponent: ...
        @staticmethod
        def rational(exponent: _Scalar) -> _TcsAlgorithms.CriticalExponent:
            """An exact rational root."""
        @staticmethod
        def isolated(lower: _Scalar, upper: _Scalar) -> _TcsAlgorithms.CriticalExponent:
            """A strict rational bracket with ``lower < root < upper``."""
        @property
        def kind(self) -> Literal["rational", "isolated"]:
            """Certificate form."""
        @property
        def exponent(self) -> Fraction | None:
            """The exact root, or None for an isolated certificate."""
        @property
        def lower(self) -> Fraction | None:
            """The strict lower endpoint, or None for an exact root."""
        @property
        def upper(self) -> Fraction | None:
            """The strict upper endpoint, or None for an exact root."""
        def verify(
            self,
            branches: Sequence[_TcsAlgorithms.RecurrenceBranch],
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Recheck the root or bracket by exact arithmetic."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class GrowthPower:
        """Polynomial factor of a tight asymptotic bound."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsAlgorithms.GrowthPower: ...
        @staticmethod
        def rational(exponent: _Scalar) -> _TcsAlgorithms.GrowthPower:
            """An explicit rational power of the argument."""
        @staticmethod
        def critical() -> _TcsAlgorithms.GrowthPower:
            """Use the certified critical exponent as the power."""
        @property
        def kind(self) -> Literal["rational", "critical"]:
            """Power form."""
        @property
        def exponent(self) -> Fraction | None:
            """The explicit exponent, or None when the critical exponent is used."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class LogFactor:
        """Factor multiplying the polynomial part of a tight asymptotic bound."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsAlgorithms.LogFactor: ...
        @staticmethod
        def power(exponent: _Scalar) -> _TcsAlgorithms.LogFactor:
            """``log(x) ** exponent``; zero gives no logarithmic factor."""
        @staticmethod
        def log_log() -> _TcsAlgorithms.LogFactor:
            """``log(log(x))``."""
        @property
        def kind(self) -> Literal["power", "log_log"]:
            """Factor form."""
        @property
        def exponent(self) -> int | Fraction | None:
            """The logarithmic exponent, or None for ``log(log(x))``."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class ThetaBound:
        """``Theta(x**power * log_factor)`` as ``x`` tends to infinity.

        Parameters
        ----------
        power : GrowthPower
            Explicit power or the certified critical exponent.
        log_factor : LogFactor
            Logarithmic factor of the bound.
        """

        def __init__(
            self, power: _TcsAlgorithms.GrowthPower, log_factor: _TcsAlgorithms.LogFactor
        ) -> None: ...
        @property
        def power(self) -> _TcsAlgorithms.GrowthPower:
            """The polynomial power."""
        @property
        def log_factor(self) -> _TcsAlgorithms.LogFactor:
            """The logarithmic factor."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class RecurrenceSolution:
        """A certified critical exponent, tight growth bound, and toll decomposition."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsAlgorithms.RecurrenceSolution: ...
        @property
        def critical_exponent(self) -> _TcsAlgorithms.CriticalExponent:
            """The certified critical exponent."""
        @property
        def theta(self) -> _TcsAlgorithms.ThetaBound:
            """The tight asymptotic growth class."""
        def akra_bazzi_integral(
            self,
            variable: Expr | str,
            exponent_parameter: Expr | str,
            *,
            limits: TcsLimits | None = None,
        ) -> Expr:
            """Closed form of ``integral_b^x g(u) / u^(p+1) du`` on ``x >= b``.

            The lower endpoint is one for regular tolls and ``e`` when a negative
            log power makes the integral from one diverge. An isolated root is
            represented symbolically by `exponent_parameter`, which must differ
            from `variable`.
            """
        def akra_bazzi_expression(
            self,
            variable: Expr | str,
            exponent_parameter: Expr | str,
            *,
            limits: TcsLimits | None = None,
        ) -> Expr:
            """The Akra-Bazzi comparison function ``x^p * (1 + integral)``."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class Tail:
        """The inclusive event bounded by a Chernoff argument."""

        Upper: ClassVar[_TcsAlgorithms.Tail]
        Lower: ClassVar[_TcsAlgorithms.Tail]
        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsAlgorithms.Tail: ...
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...

    class ChernoffTilt:
        """The tilt minimizing the Chernoff objective, or its limiting infimum."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsAlgorithms.ChernoffTilt: ...
        @staticmethod
        def finite(value: _Scalar) -> _TcsAlgorithms.ChernoffTilt:
            """A finite optimal tilt."""
        @staticmethod
        def negative_infinity() -> _TcsAlgorithms.ChernoffTilt:
            """The infimum is approached as the tilt tends to negative infinity."""
        @staticmethod
        def positive_infinity() -> _TcsAlgorithms.ChernoffTilt:
            """The infimum is approached as the tilt tends to positive infinity."""
        @property
        def kind(self) -> Literal["finite", "negative_infinity", "positive_infinity"]:
            """Tilt form."""
        @property
        def value(self) -> Expr | None:
            """The finite tilt, or None at an infinite limit."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class ChernoffBound:
        """An optimized Chernoff moment-generating-function upper bound."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsAlgorithms.ChernoffBound: ...
        @property
        def tilt(self) -> _TcsAlgorithms.ChernoffTilt:
            """The minimizing tilt, or the limit giving the infimum."""
        @property
        def probability_upper_bound(self) -> Expr:
            """The optimized upper bound, not the exact tail probability."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    class ShearerCheck:
        """Strict Shearer positivity on all induced subgraphs, or an obstruction."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsAlgorithms.ShearerCheck: ...
        @property
        def kind(self) -> Literal["positive", "non_positive"]:
            """Check outcome."""
        @property
        def is_positive(self) -> bool:
            """Whether every induced Shearer polynomial is strictly positive."""
        @property
        def avoidance_lower_bound(self) -> Fraction | None:
            """Lower bound on avoiding all events, or None for an obstruction."""
        @property
        def vertices(self) -> list[int] | None:
            """Indices of a nonpositive induced subset, or None when positive."""
        @property
        def polynomial(self) -> Fraction | None:
            """The nonpositive induced polynomial, or None when positive."""
        def __eq__(self, other: object, /) -> bool: ...
        def __ne__(self, other: object, /) -> bool: ...
        def _repr_html_(self, /) -> str: ...

    @staticmethod
    def certify_competitive_ratio(
        model: _TcsAlgorithms.StandardFormLinearProgram,
        *,
        limits: _TcsAlgorithms.LinearProgramLimits | None = None,
    ) -> _TcsAlgorithms.OptimalityCertificate:
        """Solve a competitive-ratio model and independently verify its witness.

        Returns an optimality certificate whose primal and dual values agree
        exactly. Infeasible or unbounded models raise `ValueError` because they do
        not certify a finite competitive ratio.
        """
    @staticmethod
    def deterministic_ski_rental(
        buy_cost: int, *, limits: TcsLimits | None = None
    ) -> _TcsAlgorithms.StandardFormLinearProgram:
        """Factor-revealing LP for deterministic ski rental.

        Rent costs one per day and a purchase costs `buy_cost`. The optimal
        deterministic competitive ratio is ``(2 * buy_cost - 1) / buy_cost``.
        """
    @staticmethod
    def randomized_ski_rental(
        buy_cost: int, *, limits: TcsLimits | None = None
    ) -> _TcsAlgorithms.StandardFormLinearProgram:
        """Factor-revealing LP for randomized ski rental against an oblivious adversary.

        For ``buy_cost = 3`` the exact optimal ratio is ``27/19``. Dual multipliers
        after the normalization row give the optimal purchase-day distribution.
        """
    @staticmethod
    def greedy_set_cover(
        n: int, *, limits: TcsLimits | None = None
    ) -> _TcsAlgorithms.StandardFormLinearProgram:
        """Factor-revealing LP for the tight greedy weighted set-cover charge bound.

        For ``n = 4`` the optimum is ``25/12``, attained by the primal weights
        ``1, 1/2, 1/3, 1/4``.
        """
    @staticmethod
    def online_matching_harmonic(
        n: int, *, limits: TcsLimits | None = None
    ) -> _TcsAlgorithms.StandardFormLinearProgram:
        """Harmonic relaxation of divisible online matching on nested neighborhoods."""
    @staticmethod
    def online_matching_nested(
        n: int, *, limits: TcsLimits | None = None
    ) -> _TcsAlgorithms.StandardFormLinearProgram:
        """Exact integral online-matching optimum on the nested-neighborhood distribution."""
    @staticmethod
    def master_theorem(
        weight: _Scalar,
        divisor: _Scalar,
        toll: _Scalar,
        variable: Expr | str,
        *,
        limits: TcsLimits | None = None,
    ) -> _TcsAlgorithms.RecurrenceSolution:
        """Master analysis of ``T(x) = weight * T(x / divisor) + g(x)``.

        `weight` must be positive and `divisor` must exceed one; both may be
        rational. The toll is a finite sum of ``c * x^q * log(x)^k`` monomials
        with nonnegative rational coefficients and rational powers.
        """
    @staticmethod
    def akra_bazzi(
        branches: Sequence[_TcsAlgorithms.RecurrenceBranch],
        toll: _Scalar,
        variable: Expr | str,
        *,
        limits: TcsLimits | None = None,
    ) -> _TcsAlgorithms.RecurrenceSolution:
        """Akra-Bazzi analysis for weighted rational contractions.

        The toll is a finite sum of ``c * x^q * log(x)^k`` monomials with
        nonnegative rational coefficients; negative coefficients raise `ValueError`
        and unsupported toll shapes raise `ValueError`. The critical exponent is
        returned exactly when rational and otherwise as a strict rational bracket.
        """
    @staticmethod
    def bernoulli_chernoff(
        trials: int, p: _Scalar, threshold: _Scalar, tail: _TcsAlgorithms.Tail
    ) -> _TcsAlgorithms.ChernoffBound:
        """Optimize the exact Bernoulli Chernoff bound for a binomial sum.

        `p` must lie in ``[0, 1]``; the threshold is used as given with no lattice
        rounding. Upper tails use ``t >= 0`` and lower tails ``t <= 0``.
        """
    @staticmethod
    def rademacher_chernoff(
        terms: int, threshold: _Scalar, tail: _TcsAlgorithms.Tail
    ) -> _TcsAlgorithms.ChernoffBound:
        """Optimize the exact Chernoff bound for a sum of independent fair signs.

        The returned tilt refers to the ``-1/+1`` sign sum, not to a Bernoulli count.
        """
    @staticmethod
    def poisson_chernoff(
        rate: _Scalar, threshold: _Scalar, tail: _TcsAlgorithms.Tail
    ) -> _TcsAlgorithms.ChernoffBound:
        """Optimize the exact Chernoff bound for a Poisson variable of given intensity."""
    @staticmethod
    def sub_gaussian_chernoff(
        variance_proxy: _Scalar,
        threshold: _Scalar,
        tail: _TcsAlgorithms.Tail,
    ) -> _TcsAlgorithms.ChernoffBound:
        """Optimize the quadratic sub-Gaussian MGF envelope on one tail half-line.

        `variance_proxy` is the total ``v`` in ``E exp(t X) <= exp(v t^2 / 2)``.
        """
    @staticmethod
    def symmetric_local_lemma(
        p: _Scalar, max_degree: int, *, limits: TcsLimits | None = None
    ) -> bool:
        """Test the symmetric Lovász local lemma criterion ``e p (d + 1) <= 1``.

        The comparison with ``1/e`` uses certified rational brackets, not floats.
        """
    @staticmethod
    def asymmetric_local_lemma(
        probabilities: Sequence[_Scalar],
        edges: Sequence[tuple[int, int]],
        witness: Sequence[_Scalar],
        *,
        limits: TcsLimits | None = None,
    ) -> bool:
        """Verify an asymmetric Lovász local lemma witness exactly.

        Checks ``p_i <= x_i * product(1 - x_j, j adjacent to i)`` at every vertex.
        Edges are undirected; duplicates have no effect.
        """
    @staticmethod
    def shearer_check(
        probabilities: Sequence[_Scalar],
        edges: Sequence[tuple[int, int]],
        *,
        limits: TcsLimits | None = None,
    ) -> _TcsAlgorithms.ShearerCheck:
        """Test strict Shearer positivity on every induced subgraph.

        A nonpositive result is an obstruction to the criterion, not a claim that
        avoidance is impossible for a particular event family.
        """
    @staticmethod
    def paley_zygmund_bound(mean: _Scalar, second_moment: _Scalar, theta: _Scalar) -> Expr:
        """Paley-Zygmund lower bound on ``Pr(X > theta * E[X])``.

        `theta` must lie in ``[0, 1]``; unresolved moment conditions are attached to
        the returned expression. ``theta = 0`` gives the second-moment bound on
        ``Pr(X > 0)``.
        """

_PolynomialLike = Polynomial | _Scalar

class _TcsProofComplexity:
    """Exact algebraic and discrete proof certificates."""

    class PcMode:
        """Non-input axioms enabled in a Polynomial Calculus proof."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsProofComplexity.PcMode: ...
        @staticmethod
        def rational() -> _TcsProofComplexity.PcMode:
            """Only the supplied input equations are axioms."""
        @staticmethod
        def boolean() -> _TcsProofComplexity.PcMode:
            """Add `x**2 - x = 0` for every declared variable."""
        @staticmethod
        def resolution(
            pairs: Iterable[tuple[_Variable, _Variable]],
        ) -> _TcsProofComplexity.PcMode:
            """Add Boolean axioms and `x + x_bar - 1 = 0` for disjoint pairs."""
        @property
        def kind(self, /) -> Literal["rational", "boolean", "resolution"]:
            """Active mode name."""
        @property
        def pairs(self, /) -> list[tuple[str, str]]:
            """Declared complement pairs, empty for non-resolution modes."""
        def _repr_html_(self, /) -> str: ...

    class PcRule:
        """A local Polynomial Calculus derivation rule."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsProofComplexity.PcRule: ...
        @staticmethod
        def input(index: int) -> _TcsProofComplexity.PcRule:
            """Use the input equation at `index`."""
        @staticmethod
        def boolean(variable: _Variable) -> _TcsProofComplexity.PcRule:
            """Use `variable**2 - variable = 0`."""
        @staticmethod
        def complement(variable: _Variable) -> _TcsProofComplexity.PcRule:
            """Use `variable + complement - 1 = 0` for a declared PCR pair."""
        @staticmethod
        def multiply(line: int, variable: _Variable) -> _TcsProofComplexity.PcRule:
            """Multiply an earlier line by `variable`."""
        @staticmethod
        def linear_combination(
            left: int,
            left_scale: _Scalar,
            right: int,
            right_scale: _Scalar,
        ) -> _TcsProofComplexity.PcRule:
            """Add exact rational multiples of two earlier lines."""
        @property
        def kind(
            self, /
        ) -> Literal["input", "boolean", "complement", "multiply", "linear_combination"]:
            """Rule name."""
        def _repr_html_(self, /) -> str: ...

    class PcLine:
        """A claimed polynomial equation with its derivation rule."""

        def __init__(
            self, polynomial: _PolynomialLike, rule: _TcsProofComplexity.PcRule, /
        ) -> None: ...
        @property
        def polynomial(self, /) -> Polynomial:
            """The claimed equation polynomial."""
        @property
        def rule(self, /) -> _TcsProofComplexity.PcRule:
            """The local derivation rule."""
        def _repr_html_(self, /) -> str: ...

    class NullstellensatzCertificate:
        """Cofactors proving `sum_i cofactors[i] * axioms[i] = 1`.

        Search results also record their axioms for independent proof replay and export.
        """

        def __init__(self, cofactors: Iterable[_PolynomialLike]) -> None: ...
        @property
        def cofactors(self, /) -> list[Polynomial]:
            """Cofactors in the same order as the input axioms."""
        def verify(
            self,
            variables: Iterable[_Variable],
            axioms: Iterable[_PolynomialLike],
            max_degree: int,
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Check the exact identity and each summand's total-degree bound."""
        def to_proof_certificate(self) -> ProofCertificate | None:
            """Return the self-contained proof, or None for a cofactor-only candidate."""
        def export_lean4(self) -> str:
            """Replay and export a search result to Lean 4 (Mathlib)."""
        def export_coq(self) -> str:
            """Replay and export a search result to Coq."""
        def export_isabelle(self) -> str:
            """Replay and export a search result to Isabelle/HOL."""
        def _repr_html_(self) -> str: ...

    class SosConstraints:
        """Equations `h = 0` and weak inequalities `g >= 0`."""

        def __init__(
            self,
            *,
            equalities: Iterable[_PolynomialLike] = (),
            inequalities: Iterable[_PolynomialLike] = (),
        ) -> None: ...
        @property
        def equalities(self, /) -> list[Polynomial]:
            """Equality generators in verification order."""
        @property
        def inequalities(self, /) -> list[Polynomial]:
            """Inequality generators in verification order."""
        def _repr_html_(self, /) -> str: ...

    class WeightedSquare:
        """One term `weight * polynomial**2` with a rational weight."""

        def __init__(self, weight: _Scalar, polynomial: _PolynomialLike) -> None: ...
        @property
        def weight(self, /) -> Fraction:
            """Exact rational weight."""
        @property
        def polynomial(self, /) -> Polynomial:
            """Squared polynomial multiplier."""
        def _repr_html_(self, /) -> str: ...

    class SosPreorderTerm:
        """Weighted squares multiplied by distinct inequality generators."""

        def __init__(
            self,
            inequalities: Iterable[int],
            squares: Iterable[_TcsProofComplexity.WeightedSquare],
        ) -> None: ...
        @property
        def inequalities(self, /) -> list[int]:
            """Increasing zero-based inequality indices; empty denotes `1`."""
        @property
        def squares(self, /) -> list[_TcsProofComplexity.WeightedSquare]:
            """Weighted squares in this term."""
        def _repr_html_(self, /) -> str: ...

    class PositivstellensatzCertificate:
        """An ideal-plus-preorder identity with explicit squares and cofactors."""

        def __init__(
            self,
            equality_cofactors: Iterable[_PolynomialLike],
            terms: Iterable[_TcsProofComplexity.SosPreorderTerm],
        ) -> None: ...
        @property
        def equality_cofactors(self, /) -> list[Polynomial]:
            """One cofactor per equation, in equation order."""
        @property
        def terms(self, /) -> list[_TcsProofComplexity.SosPreorderTerm]:
            """Preorder terms in the certificate."""
        def verify(
            self,
            target: _PolynomialLike,
            constraints: _TcsProofComplexity.SosConstraints,
            max_degree: int,
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Check that `target` equals the equality combination plus the preorder terms."""
        def verify_boolean_refutation(
            self,
            constraints: _TcsProofComplexity.SosConstraints,
            max_degree: int,
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Check the Boolean quotient refutation with strictly positive weights."""
        def _repr_html_(self, /) -> str: ...

    class LdlCertificate:
        """An exact factorization `M = L D L^T` with `D >= 0`."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsProofComplexity.LdlCertificate: ...
        @staticmethod
        def from_factors(
            lower: Sequence[Sequence[_Scalar]],
            diagonal: Iterable[_Scalar],
        ) -> _TcsProofComplexity.LdlCertificate:
            """Assemble a candidate strict lower triangle and nonnegative diagonal."""
        def factors(self, /) -> tuple[list[list[Fraction]], list[Fraction]]:
            """Return the strict lower triangle of `L` and the diagonal of `D`."""
        def verify(
            self,
            matrix: Sequence[Sequence[_Scalar]],
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Verify the exact symmetric reconstruction and nonnegative diagonal."""
        def _repr_html_(self, /) -> str: ...

    class Pseudoexpectation:
        """A truncated candidate pseudoexpectation with rational moments."""

        def __init__(
            self,
            variables: Iterable[_Variable],
            degree_bound: int,
            moments: Mapping[tuple[int, ...], _Scalar],
            *,
            limits: TcsLimits | None = None,
        ) -> None: ...
        @staticmethod
        def boolean(
            variables: Iterable[_Variable],
            degree_bound: int,
            moments: Mapping[tuple[int, ...], _Scalar],
            *,
            limits: TcsLimits | None = None,
        ) -> _TcsProofComplexity.Pseudoexpectation:
            """Construct a Boolean quotient candidate with squarefree moment keys."""
        @property
        def variables(self, /) -> list[str]:
            """Declared variable names in construction order."""
        @property
        def degree_bound(self, /) -> int:
            """Truncation degree of the moment functional."""
        def expectation(
            self,
            polynomial: _PolynomialLike,
            *,
            limits: TcsLimits | None = None,
        ) -> Fraction:
            """Apply the candidate functional to a polynomial within its truncation."""
        def moment_matrix(
            self, *, limits: TcsLimits | None = None
        ) -> _TcsProofComplexity.MomentMatrix:
            """Construct the exact moment matrix without requiring positivity."""
        def certify(
            self,
            constraints: _TcsProofComplexity.SosConstraints,
            *,
            limits: TcsLimits | None = None,
        ) -> _TcsProofComplexity.PseudoexpectationCertificate | None:
            """Check normalization, equality moments, and localizing PSD conditions."""
        def _repr_html_(self, /) -> str: ...

    class PseudoexpectationCertificate:
        """Exact PSD witnesses for the moment and localizing matrices."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _TcsProofComplexity.PseudoexpectationCertificate: ...
        @staticmethod
        def from_factors(
            moment: _TcsProofComplexity.LdlCertificate,
            localizing: Iterable[_TcsProofComplexity.LdlCertificate | None],
        ) -> _TcsProofComplexity.PseudoexpectationCertificate:
            """Assemble the moment and inequality-localizing factors."""
        def factors(
            self, /
        ) -> tuple[
            _TcsProofComplexity.LdlCertificate,
            list[_TcsProofComplexity.LdlCertificate | None],
        ]:
            """Return the moment and inequality-localizing LDL certificates."""
        def verify(
            self,
            functional: _TcsProofComplexity.Pseudoexpectation,
            constraints: _TcsProofComplexity.SosConstraints,
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Recheck every constraint and reconstruct all indicated PSD factors."""
        def _repr_html_(self, /) -> str: ...

    class MomentMatrix:
        """A moment matrix with monomial labels shared by both axes."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsProofComplexity.MomentMatrix: ...
        @property
        def basis(self, /) -> list[list[int]]:
            """Monomials in lexicographic exponent-vector order."""
        @property
        def entries(self, /) -> list[list[Fraction]]:
            """Rows of `E[m_i * m_j]` in basis order."""
        def to_matrix(self, /) -> Matrix:
            """Return the entries as an ordinary exact `symrs.Matrix`."""
        def _repr_html_(self, /) -> str: ...

    class ResolutionStep:
        """One Resolution inference."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsProofComplexity.ResolutionStep: ...
        @staticmethod
        def axiom(index: int) -> _TcsProofComplexity.ResolutionStep:
            """Use the input clause at `index`."""
        @staticmethod
        def resolve(left: int, right: int, pivot: int) -> _TcsProofComplexity.ResolutionStep:
            """Resolve two earlier clauses on a signed DIMACS `pivot`."""
        def _repr_html_(self, /) -> str: ...

    class ResolutionStats:
        """Measures of the supplied Resolution refutation."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsProofComplexity.ResolutionStats: ...
        @property
        def size(self, /) -> int:
            """Number of proof lines, including axiom uses."""
        @property
        def width(self, /) -> int:
            """Maximum number of distinct literals on a proof line."""
        def _repr_html_(self, /) -> str: ...

    class CuttingPlanesInequality:
        """An integer inequality `coefficients * x >= rhs`."""

        def __init__(self, coefficients: Iterable[int], rhs: int) -> None: ...
        @property
        def coefficients(self, /) -> list[int]:
            """Coefficients in input variable order, including zeros."""
        @property
        def rhs(self, /) -> int:
            """Integer right-hand side."""
        def _repr_html_(self, /) -> str: ...

    class CuttingPlanesStep:
        """One Cutting Planes inference."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _TcsProofComplexity.CuttingPlanesStep: ...
        @staticmethod
        def axiom(index: int) -> _TcsProofComplexity.CuttingPlanesStep:
            """Use the input inequality at `index`."""
        @staticmethod
        def combine(
            terms: Iterable[tuple[int, int]],
        ) -> _TcsProofComplexity.CuttingPlanesStep:
            """Sum earlier lines with nonnegative integer multipliers."""
        @staticmethod
        def divide(line: int, divisor: int) -> _TcsProofComplexity.CuttingPlanesStep:
            """Divide a line by a positive common divisor and round the bound up."""
        def _repr_html_(self, /) -> str: ...

    class CuttingPlanesStats:
        """Measures of the supplied Cutting Planes refutation."""

        def __new__(
            cls, _unconstructible: NoReturn, /
        ) -> _TcsProofComplexity.CuttingPlanesStats: ...
        @property
        def size(self, /) -> int:
            """Number of proof lines, including axiom uses."""
        @property
        def rank(self, /) -> int:
            """Division depth of the final contradiction."""
        def _repr_html_(self, /) -> str: ...

    @staticmethod
    def boolean_multilinear_reduce(
        polynomial: _PolynomialLike,
        *,
        limits: TcsLimits | None = None,
    ) -> Polynomial:
        """Reduce modulo `x**2 - x` in the canonical multilinear representative."""
    @staticmethod
    def verify_polynomial_calculus(
        variables: Iterable[_Variable],
        inputs: Iterable[_PolynomialLike],
        mode: _TcsProofComplexity.PcMode,
        proof: Iterable[_TcsProofComplexity.PcLine],
        max_degree: int,
        *,
        limits: TcsLimits | None = None,
    ) -> bool:
        """Replay a rational PC/PCR refutation; a mismatched proof returns False."""
    @staticmethod
    def search_nullstellensatz(
        variables: Iterable[_Variable],
        axioms: Iterable[_PolynomialLike],
        max_degree: int,
        *,
        limits: TcsLimits | None = None,
    ) -> _TcsProofComplexity.NullstellensatzCertificate | None:
        """Search Macaulay elimination; None means no certificate within the bound."""
    @staticmethod
    def certify_psd(
        matrix: Sequence[Sequence[_Scalar]],
        *,
        limits: TcsLimits | None = None,
    ) -> _TcsProofComplexity.LdlCertificate | None:
        """Find an exact LDL certificate, including singular PSD matrices."""
    @staticmethod
    def verify_resolution_refutation(
        variable_count: int,
        axioms: Iterable[Sequence[int]],
        proof: Iterable[_TcsProofComplexity.ResolutionStep],
        *,
        limits: TcsLimits | None = None,
    ) -> _TcsProofComplexity.ResolutionStats:
        """Replay Resolution and require an empty clause on the final line."""
    @staticmethod
    def verify_cutting_planes_refutation(
        variable_count: int,
        axioms: Iterable[_TcsProofComplexity.CuttingPlanesInequality],
        proof: Iterable[_TcsProofComplexity.CuttingPlanesStep],
        *,
        limits: TcsLimits | None = None,
    ) -> _TcsProofComplexity.CuttingPlanesStats:
        """Replay Cutting Planes and require a positive constant bound on zero."""

class _TcsSpectralGraph:
    """Exact algebraic, electrical, and spectral invariants of undirected multigraphs."""

    class WeightedGraph:
        """An undirected multigraph on vertices ``0..order`` with exact rational weights.

        Parallel edges, loops, zero-weight edges, and signed weights retain their
        identities. Loops contribute twice to degrees and to the adjacency diagonal.

        Parameters
        ----------
        order : int
            Number of vertices, including isolated vertices.
        edges : sequence of tuple[int, int, Expr or str or int or Fraction]
            ``(source, target, weight)`` triples in input order. Weights must be
            exact rationals.

        Examples
        --------
        >>> import symrs as sr
        >>> graph = sr.tcs.spectral_graph.WeightedGraph(3, [(0, 1, 1), (1, 2, 1), (2, 0, 1)])
        >>> graph.spanning_tree_weight()
        Fraction(3, 1)
        """

        def _repr_html_(self, /) -> str | None:
            """Summarize graphs too large for SVG, or return None for smaller graphs."""

        def _repr_svg_(self, /) -> str | None:
            """Return SVG for notebook display, or None if the graph is too large."""

        def __init__(self, /, order: int, edges: Sequence[tuple[int, int, _Scalar]]) -> None: ...
        @staticmethod
        def from_edges(
            edges: Sequence[tuple[int, int, _Scalar]], *, order: int | None = None
        ) -> _TcsSpectralGraph.WeightedGraph:
            """Build a graph, inferring the vertex count from the largest endpoint.

            Parameters
            ----------
            edges : sequence of tuple[int, int, Expr or str or int or Fraction]
                ``(source, target, weight)`` triples. An empty list yields the empty
                graph.
            order : int or None, optional
                Explicit vertex count, retaining isolates beyond the largest endpoint.
                None infers the count as one plus the largest endpoint.

            Returns
            -------
            WeightedGraph
                Graph retaining the supplied edge order.
            """

        @property
        def order(self) -> int:
            """Number of vertices, including isolates."""

        @property
        def edges(self) -> list[tuple[int, int, Fraction]]:
            """Input edge triples in order, with normalized exact weights."""

        def adjacency(self, /, *, limits: TcsLimits | None = None) -> list[list[Fraction]]:
            """Return the weighted adjacency matrix in vertex order.

            A loop of weight ``w`` contributes ``2w`` on the diagonal.

            Parameters
            ----------
            limits : TcsLimits or None, optional
                Native work budget; None uses the default.

            Returns
            -------
            list of list of Fraction
                Symmetric exact adjacency matrix.
            """

        def degrees(self, /, *, limits: TcsLimits | None = None) -> list[Fraction]:
            """Return weighted degrees as adjacency row sums, counting loops twice."""

        def degree_matrix(self, /, *, limits: TcsLimits | None = None) -> list[list[Fraction]]:
            """Return the diagonal matrix of weighted degrees."""

        def laplacian(self, /, *, limits: TcsLimits | None = None) -> list[list[Fraction]]:
            """Return the combinatorial Laplacian ``D - A``.

            Loop contributions cancel, as they do in the degree and adjacency
            matrices.
            """

        def spanning_tree_weight(self, /, *, limits: TcsLimits | None = None) -> Fraction:
            """Return the sum of spanning-tree edge-weight products (Kirchhoff).

            The empty graph has zero spanning trees, the one-vertex graph has one,
            and loops never enter a spanning tree.
            """

        def effective_resistance(
            self,
            /,
            source: int,
            sink: int,
            *,
            limits: TcsLimits | None = None,
        ) -> Fraction:
            """Return the two-terminal effective resistance.

            Edge weights are nonnegative conductances. Zero-weight edges and loops
            carry no current; the resistance at one vertex is zero.

            Raises
            ------
            ValueError
                A terminal is out of range, a conductance is negative, or distinct
                terminals lie in disconnected positive-weight components.
            """

        def commute_time(
            self,
            /,
            source: int,
            sink: int,
            *,
            limits: TcsLimits | None = None,
        ) -> Fraction:
            """Return the expected round-trip time in the walk with matrix ``D**-1 A``.

            The hitting time from a vertex to itself is zero, including at isolated
            vertices.
            """

        def resistance_certificate(
            self,
            /,
            source: int,
            sink: int,
            *,
            limits: TcsLimits | None = None,
        ) -> _TcsSpectralGraph.ResistanceCertificate:
            """Return the exact resistance and grounded vertex potentials.

            Potentials are zero on components not containing ``source``.
            """

        def verify_resistance_certificate(
            self,
            /,
            source: int,
            sink: int,
            certificate: _TcsSpectralGraph.ResistanceCertificate,
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Check the voltage drop and Kirchhoff equations directly.

            Constant potential shifts on a component are immaterial. Invalid
            certificate data returns False rather than raising.
            """

        def hashimoto_matrix(self, /, *, limits: TcsLimits | None = None) -> list[list[int]]:
            """Return the nonbacktracking matrix on two arcs per edge.

            Arc ``2e`` follows edge ``e`` and arc ``2e + 1`` is its reverse. Only
            the reverse arc of the same edge is forbidden.

            Raises
            ------
            ValueError
                An edge weight is not one or a limit is exceeded.
            """

        def ihara_zeta_inverse(self, /, *, limits: TcsLimits | None = None) -> Polynomial:
            """Return the reciprocal Ihara zeta polynomial ``det(I - uB)``.

            The result is a polynomial in ``u``. Non-unit weights are rejected.
            """

        def is_ramanujan(self, /, *, limits: TcsLimits | None = None) -> bool:
            """Test the Ramanujan bound for a connected unit-weight regular graph.

            The eigenvalue ``d`` is trivial, as is ``-d`` when the graph is
            bipartite. Equality at the bound is allowed.

            Raises
            ------
            ValueError
                The graph is empty, disconnected, nonregular, has degree zero, or
                has non-unit weights.
            """

        def ramanujan_certificate(
            self, /, *, limits: TcsLimits | None = None
        ) -> _TcsSpectralGraph.RamanujanCertificate:
            """Return the nontrivial characteristic polynomial and the decision."""

        def verify_ramanujan_certificate(
            self,
            /,
            certificate: _TcsSpectralGraph.RamanujanCertificate,
            *,
            limits: TcsLimits | None = None,
        ) -> bool:
            """Verify a certificate by exact determinant evaluations.

            The polynomial degree, monicity, exact coefficients, and decision are
            checked without rerunning the characteristic-polynomial recurrence.
            Invalid data returns False.
            """

        def tutte_polynomial(self, /, *, limits: TcsLimits | None = None) -> Polynomial:
            """Return the Tutte polynomial in the ring ``Q[x, y]``.

            Edge weights are ignored and every edge occurrence participates
            independently.
            """

        def chromatic_polynomial(self, /, *, limits: TcsLimits | None = None) -> Polynomial:
            """Return the proper-coloring polynomial in ``q``.

            A loop makes the result zero.
            """

        def flow_polynomial(self, /, *, limits: TcsLimits | None = None) -> Polynomial:
            """Return the nowhere-zero flow polynomial in ``q``.

            A bridge makes the result zero; each loop multiplies counts by ``q - 1``.
            """

        def all_terminal_reliability_polynomial(
            self, /, *, limits: TcsLimits | None = None
        ) -> Polynomial:
            """Return the all-terminal reliability polynomial in ``p``.

            Loops do not affect connectivity; a disconnected graph has reliability
            zero.
            """

        def matching_polynomial(self, /, *, limits: TcsLimits | None = None) -> Polynomial:
            """Return the matching polynomial in ``x``.

            Loops are not eligible; parallel edges are distinct choices.
            """

    class ResistanceCertificate:
        """A claimed effective resistance and a potential at every vertex.

        Parameters
        ----------
        resistance : Expr or str or int or Fraction
            Claimed two-terminal resistance.
        potentials : sequence of Expr or str or int or Fraction
            Claimed potentials in vertex order.
        """

        def __init__(self, /, resistance: _Scalar, potentials: Sequence[_Scalar]) -> None: ...
        @property
        def resistance(self) -> Fraction:
            """Claimed effective resistance between the terminals."""
        @property
        def potentials(self) -> list[Fraction]:
            """Potentials in vertex order, for unit current injected at the source."""
        def _repr_html_(self, /) -> str: ...

    class RamanujanCertificate:
        """An exact characteristic-polynomial witness for the Ramanujan decision.

        The polynomial is the monic characteristic polynomial of
        ``A**2 - 4*(d - 1)*I`` with the factors from the trivial adjacency
        eigenvalues removed.

        Parameters
        ----------
        nontrivial_characteristic : Polynomial or Expr or str
            Univariate polynomial in ``x``.
        is_ramanujan : bool
            Claimed Ramanujan decision.
        """

        def __init__(
            self, /, nontrivial_characteristic: Polynomial | Expr | str, is_ramanujan: bool
        ) -> None: ...
        @staticmethod
        def from_coefficients(
            coefficients: Sequence[_Scalar], is_ramanujan: bool
        ) -> _TcsSpectralGraph.RamanujanCertificate:
            """Build a certificate from dense coefficients in increasing degree order."""
        @property
        def nontrivial_characteristic(self) -> Polynomial:
            """Monic nontrivial characteristic polynomial in ``x``."""
        @property
        def nontrivial_coefficients(self) -> list[Fraction]:
            """Nontrivial characteristic coefficients in increasing degree order."""
        @property
        def is_ramanujan(self) -> bool:
            """Claimed Ramanujan decision."""
        def _repr_html_(self, /) -> str: ...


class _TcsGraph:
    """Structural graph algorithms and verifiable certificates."""

    class UndirectedGraph:
        """Finite simple graph with zero-based vertices."""

        def __init__(self, order: int, edges: Sequence[tuple[int, int]]) -> None:
            """Validate and construct a simple graph.

            Parameters
            ----------
            order : int
                Number of vertices including isolates.
            edges : Sequence[tuple[int, int]]
                Undirected edge endpoints.
            """
        @property
        def order(self) -> int:
            """Return the number of vertices.

            Returns
            -------
            int
                Return the number of vertices.
            """
        @property
        def edges(self) -> list[tuple[int, int]]:
            """Return the canonical undirected edge list.

            Returns
            -------
            list[tuple[int, int]]
                Return the canonical undirected edge list.
            """
        def _repr_svg_(self) -> str | None:
            """Render the diagram for Jupyter.

            Returns
            -------
            str | None
                SVG markup or None when the diagram exceeds the display budget.
            """
    class TreeDecomposition:
        """Tree of bags that covers vertices and edges and satisfies running intersection."""

        @property
        def bags(self) -> list[list[int]]:
            """Return the vertices in each numbered bag.

            Returns
            -------
            list[list[int]]
                Return the vertices in each numbered bag.
            """
        @property
        def tree_edges(self) -> list[tuple[int, int]]:
            """Return tree edges joining bag indices.

            Returns
            -------
            list[tuple[int, int]]
                Return tree edges joining bag indices.
            """
        @property
        def width(self) -> int:
            """Return the maximum bag size minus one, or zero for an empty decomposition.

            Returns
            -------
            int
                Return the maximum bag size minus one, or zero for an empty decomposition.
            """
        def verify(self, graph: _TcsGraph.UndirectedGraph) -> None:
            """Raise an error if the decomposition does not certify the graph.

            Parameters
            ----------
            graph : _TcsGraph.UndirectedGraph
                Finite simple undirected graph.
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
    class ChordalDecomposition:
        """Perfect elimination order and maximal-clique tree of a chordal graph."""

        @property
        def perfect_elimination_order(self) -> list[int]:
            """Return vertices in perfect elimination order.

            Returns
            -------
            list[int]
                Return vertices in perfect elimination order.
            """
        @property
        def clique_tree(self) -> _TcsGraph.TreeDecomposition:
            """Return the clique tree with maximal clique bags.

            Returns
            -------
            _TcsGraph.TreeDecomposition
                Return the clique tree with maximal clique bags.
            """
        def verify(self, graph: _TcsGraph.UndirectedGraph) -> None:
            """Raise an error if the order or clique tree is not a valid certificate.

            Parameters
            ----------
            graph : _TcsGraph.UndirectedGraph
                Finite simple undirected graph.
            """
        def _repr_html_(self) -> str:
            """Render the report for Jupyter.

            Returns
            -------
            str
                Escaped HTML containing the report.
            """
    class PlanarityCertificate:
        """Spherical rotation system when planar or Kuratowski paths when nonplanar."""

        @property
        def is_planar(self) -> bool:
            """Return whether this certificate proves planarity.

            Returns
            -------
            bool
                Return whether this certificate proves planarity.
            """
        @property
        def rotation_system(self) -> list[list[int]] | None:
            """Return cyclic neighbor orders for a planar embedding, or None.

            Returns
            -------
            list[list[int]] | None
                Return cyclic neighbor orders for a planar embedding, or None.
            """
        @property
        def kuratowski_paths(self) -> list[list[int]] | None:
            """Return paths of a forbidden subdivision, including endpoints, or None.

            Returns
            -------
            list[list[int]] | None
                Return paths of a forbidden subdivision, including endpoints, or None.
            """
        def verify(self, graph: _TcsGraph.UndirectedGraph) -> bool:
            """Verify the embedding or subdivision certificate.

            Parameters
            ----------
            graph : _TcsGraph.UndirectedGraph
                Finite simple undirected graph.

            Returns
            -------
            bool
                Whether the certificate holds for this graph.
            """
        def _repr_html_(self) -> str:
            """Render the report for Jupyter.

            Returns
            -------
            str
                Escaped HTML containing the report.
            """
    class MatchingCertificate:
        """A maximum matching and a barrier attaining the Tutte-Berge bound."""

        @property
        def edges(self) -> list[tuple[int, int]]:
            """Return the vertex-disjoint edges in the matching.

            Returns
            -------
            list[tuple[int, int]]
                Return the vertex-disjoint edges in the matching.
            """
        @property
        def barrier(self) -> list[int]:
            """Return the vertices removed before counting odd components.

            Returns
            -------
            list[int]
                Return the vertices removed before counting odd components.
            """
        def verify(self, graph: _TcsGraph.UndirectedGraph) -> None:
            """Raise an error for a matching or barrier that does not prove optimality.

            Parameters
            ----------
            graph : _TcsGraph.UndirectedGraph
                Finite simple undirected graph.
            """
        def _repr_html_(self) -> str:
            """Render the report for Jupyter.

            Returns
            -------
            str
                Escaped HTML containing the report.
            """
    class CanonicalLabeling:
        """Canonical graph code and an order that realizes it."""

        @property
        def vertex_order(self) -> list[int]:
            """Return the original vertices in canonical order.

            Returns
            -------
            list[int]
                Return the original vertices in canonical order.
            """
        @property
        def canonical_edges(self) -> list[tuple[int, int]]:
            """Return the edges labeled by their positions in the canonical order.

            Returns
            -------
            list[tuple[int, int]]
                Return the edges labeled by their positions in the canonical order.
            """
        def _repr_html_(self) -> str:
            """Render the report for Jupyter.

            Returns
            -------
            str
                Escaped HTML containing the report.
            """
    class FlowCertificate:
        """Flow and minimum-cut certificate for an integer-capacitated directed network."""

        @property
        def value(self) -> int:
            """Return the maximum net flow out of the source.

            Returns
            -------
            int
                Return the maximum net flow out of the source.
            """
        @property
        def arc_flows(self) -> list[int]:
            """Return flow on each arc in input order.

            Returns
            -------
            list[int]
                Return flow on each arc in input order.
            """
        @property
        def source_side(self) -> list[bool]:
            """Return membership in the source side of the minimum cut.

            Returns
            -------
            list[bool]
                Return membership in the source side of the minimum cut.
            """
        def verify(self, order: int, arcs: Sequence[tuple[int, int, int]], source: int, sink: int) -> None:
            """Raise an error if the flow or cut does not certify optimality.

            Parameters
            ----------
            order : int
                Number of vertices.
            arcs : Sequence[tuple[int, int, int]]
                Directed arcs with nonnegative capacities in input order.
            source : int
                Source vertex index.
            sink : int
                Sink vertex index.
            """
        def _repr_html_(self) -> str:
            """Render the report for Jupyter.

            Returns
            -------
            str
                Escaped HTML containing the report.
            """
    @staticmethod
    def exact_treewidth(graph: _TcsGraph.UndirectedGraph) -> _TcsGraph.TreeDecomposition:
        """Compute exact treewidth and a realizing decomposition.

        Parameters
        ----------
        graph : _TcsGraph.UndirectedGraph
            Finite simple undirected graph.

        Returns
        -------
        _TcsGraph.TreeDecomposition
            Minimum-width tree decomposition.
        """
    @staticmethod
    def chordal_decomposition(graph: _TcsGraph.UndirectedGraph) -> _TcsGraph.ChordalDecomposition | None:
        """Recognize chordality by perfect elimination.

        Parameters
        ----------
        graph : _TcsGraph.UndirectedGraph
            Finite simple undirected graph.

        Returns
        -------
        _TcsGraph.ChordalDecomposition | None
            Chordal witness, or None if the graph is not chordal.
        """
    @staticmethod
    def certify_planarity(graph: _TcsGraph.UndirectedGraph) -> _TcsGraph.PlanarityCertificate:
        """Decide planarity and return a certificate.

        Parameters
        ----------
        graph : _TcsGraph.UndirectedGraph
            Finite simple undirected graph.

        Returns
        -------
        _TcsGraph.PlanarityCertificate
            Spherical rotation system or Kuratowski subdivision.
        """
    @staticmethod
    def maximum_matching(graph: _TcsGraph.UndirectedGraph) -> _TcsGraph.MatchingCertificate:
        """Find a maximum general matching by blossom contraction.

        Parameters
        ----------
        graph : _TcsGraph.UndirectedGraph
            Finite simple undirected graph.

        Returns
        -------
        _TcsGraph.MatchingCertificate
            Optimal matching and Tutte-Berge barrier.
        """
    @staticmethod
    def canonical_labeling(graph: _TcsGraph.UndirectedGraph) -> _TcsGraph.CanonicalLabeling:
        """Search for a canonical graph labeling.

        Parameters
        ----------
        graph : _TcsGraph.UndirectedGraph
            Finite simple undirected graph.

        Returns
        -------
        _TcsGraph.CanonicalLabeling
            Invariant canonical edge set and realizing order.
        """
    @staticmethod
    def graph_isomorphism(left: _TcsGraph.UndirectedGraph, right: _TcsGraph.UndirectedGraph) -> list[int] | None:
        """Search for a graph isomorphism.

        Parameters
        ----------
        left : _TcsGraph.UndirectedGraph
            Source graph.
        right : _TcsGraph.UndirectedGraph
            Candidate isomorphic target graph.

        Returns
        -------
        list[int] | None
            Map from each left vertex to a right vertex, or None.
        """
    @staticmethod
    def max_flow(order: int, arcs: Sequence[tuple[int, int, int]], source: int, sink: int) -> _TcsGraph.FlowCertificate:
        """Solve the max-flow min-cut problem.

        Parameters
        ----------
        order : int
            Number of vertices.
        arcs : Sequence[tuple[int, int, int]]
            Directed arcs and integer capacities.
        source : int
            Source vertex index.
        sink : int
            Sink vertex index.

        Returns
        -------
        _TcsGraph.FlowCertificate
            Maximum flow and attaining cut.
        """
    @staticmethod
    def tree_decomposition_from_order(graph: _TcsGraph.UndirectedGraph, order: Sequence[int]) -> _TcsGraph.TreeDecomposition:
        """Construct a decomposition from a given vertex order.

        Parameters
        ----------
        graph : _TcsGraph.UndirectedGraph
            Finite simple undirected graph.
        order : Sequence[int]
            Permutation of all vertices to eliminate.

        Returns
        -------
        _TcsGraph.TreeDecomposition
            Tree decomposition induced by the elimination order.
        """

class _TcsInteractive:
    """Exact identity tests and algebraic protocols."""

    class MultilinearExtension:
        """Tensor-product interpolation of Boolean-cube evaluations."""

        def __init__(self, characteristic: int, evaluations: Sequence[int]) -> None:
            """Construct the multilinear extension.

            Parameters
            ----------
            characteristic : int
                Prime characteristic of the coefficient field.
            evaluations : Sequence[int]
                Values on the Boolean cube, with first variable varying fastest.
            """
        @property
        def variables(self) -> int:
            """Return the number of Boolean variables.

            Returns
            -------
            int
                Return the number of Boolean variables.
            """
        def evaluate(self, point: Sequence[int]) -> int:
            """Evaluate the extension at an arbitrary field point.

            Parameters
            ----------
            point : Sequence[int]
                Coordinates of the evaluation point.

            Returns
            -------
            int
                Exact value in the prime field.
            """
        def prove(self, challenges: Sequence[int]) -> _TcsInteractive.SumCheckTranscript:
            """Generate round messages for a fixed challenge sequence.

            Parameters
            ----------
            challenges : Sequence[int]
                Canonical verifier challenges in variable order.

            Returns
            -------
            _TcsInteractive.SumCheckTranscript
                Algebraic transcript with one univariate message per challenge.
            """
        def _repr_html_(self) -> str:
            """Render the report for Jupyter.

            Returns
            -------
            str
                Escaped HTML containing the report.
            """
    class SumCheckProver:
        """Sparse prime-field polynomial prover for Boolean-cube sums."""

        def __init__(self, characteristic: int, value: Polynomial | Expr | str | int | Fraction) -> None:
            """Construct a prover for an exact polynomial.

            Parameters
            ----------
            characteristic : int
                Prime characteristic of the coefficient field.
            value : Polynomial | Expr | str | int | Fraction
                Exact sparse polynomial to reduce into the field.
            """
        @property
        def degree_bounds(self) -> list[int]:
            """Return the individual variable degree bounds.

            Returns
            -------
            list[int]
                Return the individual variable degree bounds.
            """
        def evaluate(self, point: Sequence[int]) -> int:
            """Evaluate the underlying polynomial.

            Parameters
            ----------
            point : Sequence[int]
                Coordinates of the evaluation point.

            Returns
            -------
            int
                Polynomial value at the field point.
            """
        def round_polynomial(self, prefix: Sequence[int]) -> list[int]:
            """Sum over remaining Boolean coordinates to obtain the next message.

            Parameters
            ----------
            prefix : Sequence[int]
                Challenges fixed in preceding rounds.

            Returns
            -------
            list[int]
                Univariate coefficients in ascending degree order.
            """
        def prove(self, challenges: Sequence[int]) -> _TcsInteractive.SumCheckTranscript:
            """Generate round messages for a fixed challenge sequence.

            Parameters
            ----------
            challenges : Sequence[int]
                Canonical verifier challenges in variable order.

            Returns
            -------
            _TcsInteractive.SumCheckTranscript
                Algebraic transcript with one univariate message per challenge.
            """
        def _repr_html_(self) -> str:
            """Render the report for Jupyter.

            Returns
            -------
            str
                Escaped HTML containing the report.
            """
    class SumCheckTranscript:
        """Claimed Boolean-cube total and univariate round messages."""

        def __init__(self, initial_sum: int, rounds: Sequence[Sequence[int]]) -> None:
            """Assemble a transcript for independent verification.

            Parameters
            ----------
            initial_sum : int
                Claimed field sum.
            rounds : Sequence[Sequence[int]]
                Univariate coefficients ordered by ascending degree in each round.
            """
        @property
        def initial_sum(self) -> int:
            """Return the claimed field sum.

            Returns
            -------
            int
                Return the claimed field sum.
            """
        @property
        def rounds(self) -> list[list[int]]:
            """Return the univariate messages in challenge order.

            Returns
            -------
            list[list[int]]
                Return the univariate messages in challenge order.
            """
        def _repr_html_(self) -> str:
            """Render the report for Jupyter.

            Returns
            -------
            str
                Escaped HTML containing the report.
            """
    class SumCheckVerifier:
        """Transcript verifier with a trusted final polynomial evaluation."""

        def __init__(self, characteristic: int, degree_bounds: Sequence[int]) -> None:
            """Construct the prime-field transcript verifier.

            Parameters
            ----------
            characteristic : int
                Prime characteristic of the coefficient field.
            degree_bounds : Sequence[int]
                Individual polynomial degrees in challenge order.
            """
        def soundness_error(self) -> Fraction:
            """Return the theoretical soundness bound; it does not apply to preannounced challenges.

            Returns
            -------
            Fraction
                Union-bound failure probability for fresh independent uniform challenges.
            """
        def verify(self, claim: int, challenges: Sequence[int], transcript: _TcsInteractive.SumCheckTranscript, oracle_value: int) -> bool:
            """Check an algebraic transcript against the trusted oracle value.

            Parameters
            ----------
            claim : int
                Claimed initial sum.
            challenges : Sequence[int]
                Challenges in variable order.
            transcript : _TcsInteractive.SumCheckTranscript
                Messages to verify.
            oracle_value : int
                Trusted evaluation of the underlying polynomial at all challenges.

            Returns
            -------
            bool
                Whether the recurrence, degrees, and oracle evaluation agree.
            """
        def _repr_html_(self) -> str:
            """Render the report for Jupyter.

            Returns
            -------
            str
                Escaped HTML containing the report.
            """
    @staticmethod
    def schwartz_zippel_bound(value: Polynomial | Expr | str | int | Fraction, sample_size: int) -> tuple[int, Fraction]:
        """Compute the Schwartz-Zippel bound.

        Parameters
        ----------
        value : Polynomial | Expr | str | int | Fraction
            Exact polynomial.
        sample_size : int
            Cardinality of each independent uniform sample set.

        Returns
        -------
        tuple[int, Fraction]
            Total degree and exact single-draw failure bound.
        """
    @staticmethod
    def deterministic_pit(value: Polynomial | Expr | str | int | Fraction, max_evaluations: int) -> bool:
        """Run the tensor-product hitting-set identity test.

        Parameters
        ----------
        value : Polynomial | Expr | str | int | Fraction
            Exact polynomial.
        max_evaluations : int
            Maximum number of hitting-set points to evaluate.

        Returns
        -------
        bool
            True precisely when the polynomial is identically zero within the completed exact test.
        """

class _TcsMatroid:
    """Exact matroid operations and certificates."""

    class Matroid:
        """Finite matroid with a labeled ground set and an exact rank function."""

        @staticmethod
        def from_bases(ground: Sequence[int], bases: Sequence[Sequence[int]]) -> _TcsMatroid.Matroid:
            """Construct a matroid from its bases.

            Parameters
            ----------
            ground : Sequence[int]
                Distinct ground-set labels in column order.
            bases : Sequence[Sequence[int]]
                Complete collection of bases by ground-set labels.

            Returns
            -------
            _TcsMatroid.Matroid
                Validated finite matroid.
            """
        @staticmethod
        def from_circuits(ground: Sequence[int], circuits: Sequence[Sequence[int]]) -> _TcsMatroid.Matroid:
            """Construct a matroid from its circuits.

            Parameters
            ----------
            ground : Sequence[int]
                Distinct ground-set labels in column order.
            circuits : Sequence[Sequence[int]]
                Complete collection of circuits by ground-set labels.

            Returns
            -------
            _TcsMatroid.Matroid
                Validated finite matroid.
            """
        @staticmethod
        def from_independent_sets(ground: Sequence[int], independent_sets: Sequence[Sequence[int]]) -> _TcsMatroid.Matroid:
            """Construct a matroid from its independent sets.

            Parameters
            ----------
            ground : Sequence[int]
                Distinct ground-set labels in column order.
            independent_sets : Sequence[Sequence[int]]
                Complete collection of independent sets by ground-set labels.

            Returns
            -------
            _TcsMatroid.Matroid
                Validated finite matroid.
            """
        @staticmethod
        def from_graph(graph: _TcsGraph.UndirectedGraph) -> _TcsMatroid.Matroid:
            """Construct the cycle matroid of the graph.

            Parameters
            ----------
            graph : _TcsGraph.UndirectedGraph
                Finite simple undirected graph.

            Returns
            -------
            _TcsMatroid.Matroid
                Graphic matroid labeled by edge index.
            """
        @staticmethod
        def from_rational_matrix(ground: Sequence[int], rows: Sequence[Sequence[_Scalar]]) -> _TcsMatroid.Matroid:
            """Construct a linear matroid from a rational matrix.

            Parameters
            ----------
            ground : Sequence[int]
                Distinct ground-set labels in column order.
            rows : Sequence[Sequence[_Scalar]]
                Rational matrix representing ground labels by columns.

            Returns
            -------
            _TcsMatroid.Matroid
                Linear matroid over the rationals.
            """
        @property
        def ground_set(self) -> list[int]:
            """Return the labels of the finite ground set.

            Returns
            -------
            list[int]
                Return the labels of the finite ground set.
            """
        @property
        def full_rank(self) -> int:
            """Return the rank of the full ground set.

            Returns
            -------
            int
                Return the rank of the full ground set.
            """
        def rank(self, subset: Sequence[int]) -> int:
            """Evaluate the rank function.

            Parameters
            ----------
            subset : Sequence[int]
                Ground-set labels in the subset.

            Returns
            -------
            int
                Rank of the supplied subset.
            """
        def is_independent(self, subset: Sequence[int]) -> bool:
            """Check independence.

            Parameters
            ----------
            subset : Sequence[int]
                Ground-set labels in the subset.

            Returns
            -------
            bool
                Whether the subset has full cardinality rank.
            """
        def closure(self, subset: Sequence[int]) -> list[int]:
            """Compute closure.

            Parameters
            ----------
            subset : Sequence[int]
                Ground-set labels in the subset.

            Returns
            -------
            list[int]
                The flat spanned by the subset.
            """
        def connectivity(self, subset: Sequence[int]) -> int:
            """Compute the connectivity function.

            Parameters
            ----------
            subset : Sequence[int]
                Ground-set labels in the subset.

            Returns
            -------
            int
                Rank submodularity across this ground-set partition.
            """
        def bases(self) -> list[list[int]]:
            """Enumerate the matroid bases.

            Returns
            -------
            list[list[int]]
                The bases as lists of ground-set labels.
            """
        def circuits(self) -> list[list[int]]:
            """Enumerate the matroid circuits.

            Returns
            -------
            list[list[int]]
                The circuits as lists of ground-set labels.
            """
        def flats(self) -> list[list[int]]:
            """Enumerate the matroid flats.

            Returns
            -------
            list[list[int]]
                The flats as lists of ground-set labels.
            """
        def components(self) -> list[list[int]]:
            """Enumerate the matroid components.

            Returns
            -------
            list[list[int]]
                The components as lists of ground-set labels.
            """
        def delete(self, subset: Sequence[int]) -> _TcsMatroid.Matroid:
            """Delete the selected elements.

            Parameters
            ----------
            subset : Sequence[int]
                Ground-set labels in the subset.

            Returns
            -------
            _TcsMatroid.Matroid
                Matroid on the remaining ground labels.
            """
        def contract(self, subset: Sequence[int]) -> _TcsMatroid.Matroid:
            """Contract the selected subset.

            Parameters
            ----------
            subset : Sequence[int]
                Ground-set labels in the subset.

            Returns
            -------
            _TcsMatroid.Matroid
                Contraction minor on the remaining labels.
            """
        def dual(self) -> _TcsMatroid.Matroid:
            """Dualize the matroid.

            Returns
            -------
            _TcsMatroid.Matroid
                Dual matroid on the same labels.
            """
        def tutte_polynomial(self) -> Polynomial:
            """Compute the Tutte polynomial.

            Returns
            -------
            Polynomial
                Exact bivariate Tutte polynomial in x and y.
            """
        def characteristic_polynomial(self) -> Polynomial:
            """Compute the matroid characteristic polynomial.

            Returns
            -------
            Polynomial
                Exact characteristic polynomial in t.
            """
        def _repr_html_(self) -> str:
            """Render the report for Jupyter.

            Returns
            -------
            str
                Escaped HTML containing the report.
            """
    class MatroidIntersectionCertificate:
        """A common independent set and a rank partition certifying maximum size."""

        @property
        def common_independent_set(self) -> list[int]:
            """Return a maximum-cardinality common independent set.

            Returns
            -------
            list[int]
                Return a maximum-cardinality common independent set.
            """
        @property
        def rank_partition(self) -> list[int]:
            """Return the side whose first rank plus the other side's second rank gives the optimum.

            Returns
            -------
            list[int]
                Return the side whose first rank plus the other side's second rank gives the optimum.
            """
        def verify(self, first: _TcsMatroid.Matroid, second: _TcsMatroid.Matroid) -> bool:
            """Verify the intersection certificate.

            Parameters
            ----------
            first : _TcsMatroid.Matroid
                First rank function.
            second : _TcsMatroid.Matroid
                Second rank function on the identical ground set.

            Returns
            -------
            bool
                Whether independence and matching dual ranks hold.
            """
        def _repr_html_(self) -> str:
            """Render the report for Jupyter.

            Returns
            -------
            str
                Escaped HTML containing the report.
            """
    @staticmethod
    def matroid_intersection(first: _TcsMatroid.Matroid, second: _TcsMatroid.Matroid) -> _TcsMatroid.MatroidIntersectionCertificate:
        """Compute exact matroid intersection.

        Parameters
        ----------
        first : _TcsMatroid.Matroid
            First matroid.
        second : _TcsMatroid.Matroid
            Second matroid on the identical ground set.

        Returns
        -------
        _TcsMatroid.MatroidIntersectionCertificate
            Optimal common independent set and certifying partition.
        """

class _TcsSpectralGeom:
    """Certified primal placements and dual proofs for weighted hypergraph tensors."""

    class SpectralGeomLimits:
        """Budgets for exact arithmetic, solvers, and placement search."""

        def __init__(
            self,
            *,
            max_sites: int | None = None,
            max_lp_pivots: int | None = None,
            max_smt_theory_checks: int | None = None,
            ball_precision_bits: int | None = None,
            max_search_restarts: int | None = None,
            max_search_iterations: int | None = None,
            max_rounding_denominator: int | None = None,
        ) -> None:
            """Override any of the default computational budgets.

            Parameters
            ----------
            max_sites : int or None, optional
                Subset enumeration cap (default 8, hard maximum 12).
            max_lp_pivots, max_smt_theory_checks : int or None, optional
                Exact simplex and SMT theory budgets (defaults 20000 and 256).
            ball_precision_bits : int or None, optional
                Fractional bits for certified enclosures (default 128).
            max_search_restarts, max_search_iterations : int or None, optional
                Deterministic search budgets (defaults 24 and 600).
            max_rounding_denominator : int or None, optional
                Maximum candidate-coordinate denominator (default 1000).
            """
        @property
        def max_sites(self) -> int:
            """Subset enumeration cap."""
        @property
        def max_lp_pivots(self) -> int:
            """Maximum exact simplex pivots."""
        @property
        def max_smt_theory_checks(self) -> int:
            """Maximum SMT theory checks."""
        @property
        def ball_precision_bits(self) -> int:
            """Binary precision for certified enclosures."""
        @property
        def max_search_restarts(self) -> int:
            """Maximum deterministic placement restarts."""
        @property
        def max_search_iterations(self) -> int:
            """Maximum iterations per placement restart."""
        @property
        def max_rounding_denominator(self) -> int:
            """Maximum rational coordinate denominator."""
        def _repr_html_(self) -> str: ...

    class AxiomProfile:
        """An immutable collection of explicit mathematical premises."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsSpectralGeom.AxiomProfile: ...
        @staticmethod
        def custom(name: str, axioms: Sequence[str]) -> _TcsSpectralGeom.AxiomProfile:
            """Build a profile from exact tags, e.g. ``"cat0_quad"``."""
        @staticmethod
        def base_spectral() -> _TcsSpectralGeom.AxiomProfile:
            """Use nonnegativity, normalization, monotonicity, triangles, and subadditivity."""
        @staticmethod
        def euclidean_triangle() -> _TcsSpectralGeom.AxiomProfile:
            """Add the exact Euclidean three-point half-perimeter identity."""
        @staticmethod
        def cat0_metric() -> _TcsSpectralGeom.AxiomProfile:
            """Add CAT(0) Ptolemy and squared quadrilateral axioms."""
        @staticmethod
        def calibrated_tripod() -> _TcsSpectralGeom.AxiomProfile:
            """Add the calibrated non-Euclidean unit-arm tripod premise."""
        @staticmethod
        def euclidean_chart(dimension: int) -> _TcsSpectralGeom.AxiomProfile:
            """Add the Gram PSD/rank axiom and, in dimension at least two, the half-perimeter identity."""
        def with_name(self, name: str) -> _TcsSpectralGeom.AxiomProfile:
            """Return a renamed copy."""
        def with_axiom(self, tag: str) -> _TcsSpectralGeom.AxiomProfile:
            """Return a copy including the given exact tag, e.g. ``"euclidean_gram_psd_2d"``."""
        def without_axiom(self, tag: str) -> _TcsSpectralGeom.AxiomProfile:
            """Return a copy omitting the given exact tag."""
        def contains(self, tag: str) -> bool:
            """Test membership using an exact axiom tag."""
        @property
        def name(self) -> str:
            """Human-readable name of this premise set."""
        @property
        def tags(self) -> list[str]:
            """Stable machine-readable axiom tags."""
        @property
        def has_nonlinear_axioms(self) -> bool:
            """Whether the profile includes a nonlinear constraint."""
        def _repr_html_(self) -> str: ...

    class WeightedHypergraphTensor:
        """Tensor product of weighted wires and higher-order diagonal tensors."""

        def __init__(self, site_count: int, weighted_subsets: Sequence[tuple[Sequence[int], _Scalar]]) -> None:
            """Construct an exact weighted tensor.

            Parameters
            ----------
            site_count : int
                Number of zero-based sites, from 2 through 12.
            weighted_subsets : sequence of (sequence of int, exact scalar)
                Subsets with at least two sites, each with a nonnegative rational weight.
            """
        @staticmethod
        def from_graph_edges(site_count: int, edges: Sequence[tuple[int, int, _Scalar]]) -> _TcsSpectralGeom.WeightedHypergraphTensor:
            """Build a wire tensor from ``(i, j, weight)`` triples."""
        @staticmethod
        def matrix_multiplication(a: _Scalar, b: _Scalar, c: _Scalar) -> _TcsSpectralGeom.WeightedHypergraphTensor:
            """Build the matrix-multiplication tensor with side lengths ``2**a``, ``2**b``, ``2**c``."""
        @staticmethod
        def triangle() -> _TcsSpectralGeom.WeightedHypergraphTensor:
            """Construct the unit-weight triangle tensor for square matrix multiplication."""
        @staticmethod
        def cycle(k: int) -> _TcsSpectralGeom.WeightedHypergraphTensor:
            """Construct the unit-weight cycle on ``k`` sites."""
        @staticmethod
        def complete_graph(k: int) -> _TcsSpectralGeom.WeightedHypergraphTensor:
            """Construct the complete graph of unit wires."""
        @staticmethod
        def complete_uniform_hypergraph(k: int, r: int) -> _TcsSpectralGeom.WeightedHypergraphTensor:
            """Construct the ``r``-uniform complete hypergraph on ``k`` sites."""
        def tensor_product(self, other: _TcsSpectralGeom.WeightedHypergraphTensor) -> _TcsSpectralGeom.WeightedHypergraphTensor:
            """Add the weights of tensors on the same set of sites."""
        def to_linear_expr(self) -> _TcsSpectralGeom.LinearSpectralExpr:
            """Return the linear log-spectral objective."""
        def additive_sum_upper_bound(self, max_branch_cost: _Scalar, shared_sites: Sequence[int], branch_count: int) -> Expr:
            """Return the symbolic upper bound with the shared-subset overhead."""
        @property
        def site_count(self) -> int:
            """Number of sites."""
        @property
        def weights(self) -> dict[tuple[int, ...], Fraction]:
            """Nonzero exact weights by sorted site tuple."""
        def _repr_html_(self) -> str: ...
        def _repr_latex_(self) -> str: ...
        def _repr_svg_(self) -> str: ...

    class LinearSpectralExpr:
        """Exact affine form in pair and higher-order subset variables."""

        def __init__(
            self,
            site_count: int,
            terms: Sequence[tuple[Sequence[int], _Scalar]],
            constant: _Scalar | None = None,
        ) -> None:
            """Construct a form from ``(site_indices, coefficient)`` pairs.

            Parameters
            ----------
            constant : exact scalar or None, optional
                Constant term; ``None`` means zero.
            """
        def to_expr(self) -> Expr:
            """Return the symbolic expression in ``d_i_j`` and higher-order subset variables."""
        @property
        def site_count(self) -> int:
            """Number of sites."""
        @property
        def constant(self) -> Fraction:
            """Exact constant term."""
        @property
        def coefficients(self) -> dict[tuple[int, ...], Fraction]:
            """Nonzero coefficients by sorted site tuple."""
        def _repr_html_(self) -> str: ...
        def _repr_latex_(self) -> str: ...

    class PrimalLowerBoundCertificate:
        """A replayable Euclidean or calibrated placement with a certified ratio."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsSpectralGeom.PrimalLowerBoundCertificate: ...
        @property
        def tensor(self) -> _TcsSpectralGeom.WeightedHypergraphTensor:
            """Tensor evaluated at this placement."""
        @property
        def axiom_profile(self) -> _TcsSpectralGeom.AxiomProfile:
            """Premises under which the placement gives a lower bound."""
        @property
        def placement_kind(self) -> Literal["euclidean", "calibrated_metric"]:
            """Type of the placement."""
        @property
        def dimension(self) -> int | None:
            """Ambient dimension of a Euclidean placement, otherwise None."""
        @property
        def coordinates(self) -> list[list[Fraction]] | None:
            """Exact Euclidean coordinates by site, otherwise None."""
        @property
        def placement_label(self) -> str | None:
            """Name of a calibrated placement, otherwise None."""
        @property
        def distances(self) -> dict[tuple[int, int], Fraction] | None:
            """Exact calibrated distances by site pair."""
        @property
        def subset_costs(self) -> dict[tuple[int, ...], Fraction] | None:
            """Explicit higher-order calibration costs by site tuple."""
        @property
        def subset_values(self) -> dict[tuple[int, ...], RealBall]:
            """Certified intrinsic volume or calibrated cost of each evaluated subset."""
        @property
        def exact_subset_exprs(self) -> dict[tuple[int, ...], Expr] | None:
            """Exact symbolic subset costs when available."""
        @property
        def numerator_ball(self) -> RealBall:
            """Certified weighted sum of subset costs."""
        @property
        def denominator_ball(self) -> RealBall:
            """Certified full-set cost."""
        @property
        def ratio_ball(self) -> RealBall:
            """Certified quotient interval."""
        @property
        def exact_ratio(self) -> Fraction | None:
            """Exact quotient when rational cancellation is available."""
        def certified_lower_bound(self) -> Fraction:
            """Return the exact lower endpoint of the ratio interval."""
        def certified_upper_bound(self) -> Fraction:
            """Return the exact upper endpoint of the ratio interval."""
        def verify(self, *, limits: _TcsSpectralGeom.SpectralGeomLimits | None = None) -> bool:
            """Replay the placement at its recorded precision; raise ValueError on failure."""
        def to_json(self) -> str:
            """Serialize the placement and exact interval endpoints."""
        def export_lean4(self, theorem_name: str = "spectral_lower_bound") -> str:
            """Export arithmetic replay in Lean 4; 3D returns the certified hull metadata only."""
        def _repr_html_(self) -> str: ...
        def _repr_svg_(self) -> str: ...

    class DualLpCertificate:
        """An exact Farkas proof on the recorded premises."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsSpectralGeom.DualLpCertificate: ...
        @property
        def site_count(self) -> int:
            """Number of sites."""
        @property
        def axiom_profile(self) -> _TcsSpectralGeom.AxiomProfile:
            """Premises used to build the LP."""
        @property
        def target(self) -> _TcsSpectralGeom.LinearSpectralExpr:
            """Spectral expression bounded above."""
        @property
        def claimed_upper_bound(self) -> Fraction:
            """Exact requested upper bound."""
        @property
        def tight_lp_bound(self) -> Fraction:
            """Exact optimum of the linear relaxation."""
        @property
        def multipliers(self) -> list[tuple[_SpectralLinearRow, Fraction]]:
            """Nonzero Farkas multipliers by premise."""
        @property
        def slack_weights(self) -> dict[tuple[int, ...], Fraction]:
            """Nonnegative weights on the subset variables."""
        @property
        def extra_constraints(self) -> list[_SpectralLinearRow]:
            """Additional caller-supplied premises."""
        def verify(self) -> bool:
            """Replay the exact Farkas identity; raise ValueError on failure."""
        def to_json(self) -> str:
            """Serialize the Farkas identity and its premises."""
        def export_lean4(self, theorem_name: str = "spectral_upper_bound") -> str:
            """Export the certified identity as a Lean 4 theorem with explicit premises."""
        def _repr_html_(self) -> str: ...

    class LpExtremalWitness:
        """An exact optimal point of the linear relaxation, not necessarily a metric."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsSpectralGeom.LpExtremalWitness: ...
        @property
        def objective_value(self) -> Fraction:
            """Objective at the extremum."""
        @property
        def values(self) -> dict[tuple[int, ...], Fraction]:
            """Exact values by sorted site tuple."""
        @property
        def violated_nonlinear_axioms(self) -> list[tuple[str, str, Fraction]]:
            """Exact violations as ``(axiom_tag, label, positive_deficit)`` triples."""
        def _repr_html_(self) -> str: ...

    class NonlinearMetricCertificate:
        """A proved metric inequality with auditable premises and proof method."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsSpectralGeom.NonlinearMetricCertificate: ...
        @property
        def site_count(self) -> int:
            """Number of sites."""
        @property
        def axiom_profile(self) -> _TcsSpectralGeom.AxiomProfile:
            """Available metric premises."""
        @property
        def target_nonnegative(self) -> Polynomial:
            """Polynomial claimed to be nonnegative."""
        @property
        def used_axioms(self) -> list[tuple[str, str]]:
            """Used premises as ``(axiom_tag, label)`` pairs."""
        @property
        def method(self) -> Literal["smt_nra", "quadratic_lp_sos", "positivstellensatz_sos"]:
            """Proof strategy for this certificate."""
        @property
        def backend(self) -> Literal["nlsat", "cad"] | None:
            """Backend for SMT-only certificates."""
        @property
        def normalize_edge(self) -> tuple[int, int] | None:
            """Edge explicitly normalized to unit distance, if supplied."""
        @property
        def extra_constraints(self) -> list[tuple[str, Polynomial, _SpectralMetricRelation]]:
            """Additional premises as ``(label, polynomial, relation_to_zero)`` triples."""
        def to_proof_certificate(self) -> ProofCertificate | None:
            """Return the independent Positivstellensatz proof, when available."""
        def verify(self) -> bool:
            """Check the proof or replay the recorded SMT query; raise ValueError on failure."""
        def to_json(self) -> str:
            """Serialize the certificate and the premises it uses."""
        def export_lean4(self, theorem_name: str = "metric_inequality") -> str:
            """Export an SOS theorem or an SMT replay attempt using Lean ``nlinarith``.

            A general SMT result need not be reconstructible by ``nlinarith``.
            """
        def _repr_html_(self) -> str: ...

    class MetricCounterexample:
        """An exact counterexample to a metric inequality."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsSpectralGeom.MetricCounterexample: ...
        @property
        def distances(self) -> dict[tuple[int, int], str]:
            """Exact rationals or algebraic RootOf descriptors by site pair."""
        @property
        def target_value(self) -> str:
            """Negative target value, possibly expressed in algebraic distances."""
        def _repr_html_(self) -> str: ...

    class LinearProofOutcome:
        """A Farkas proof or an extremal witness for the relaxation."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsSpectralGeom.LinearProofOutcome: ...
        @property
        def kind(self) -> Literal["proved", "not_implied_by_linear_relaxation"]:
            """Tag of the returned outcome."""
        @property
        def certificate(self) -> _TcsSpectralGeom.DualLpCertificate | None:
            """Farkas certificate for a proved bound."""
        @property
        def witness(self) -> _TcsSpectralGeom.LpExtremalWitness | None:
            """Exact witness when the relaxation does not imply the bound."""
        def _repr_html_(self) -> str: ...

    class MetricProofOutcome:
        """A certified inequality, counterexample, or inconclusive result."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsSpectralGeom.MetricProofOutcome: ...
        @property
        def kind(self) -> Literal["proved", "counterexample", "unknown"]:
            """Tag of the returned outcome."""
        @property
        def certificate(self) -> _TcsSpectralGeom.NonlinearMetricCertificate | None:
            """Certificate of a proved inequality."""
        @property
        def counterexample(self) -> _TcsSpectralGeom.MetricCounterexample | None:
            """Exact counterexample to the inequality."""
        @property
        def reason(self) -> str | None:
            """Solver reason for an inconclusive outcome."""
        def _repr_html_(self) -> str: ...

    class CegarOutcome:
        """The outcome of linear proof search and nonlinear separation."""

        def __new__(cls, _unconstructible: NoReturn, /) -> _TcsSpectralGeom.CegarOutcome: ...
        @property
        def kind(self) -> Literal["proved", "separated"]:
            """Tag of the returned outcome."""
        @property
        def certificate(self) -> _TcsSpectralGeom.DualLpCertificate | None:
            """Farkas certificate for a proved bound."""
        @property
        def witness(self) -> _TcsSpectralGeom.LpExtremalWitness | None:
            """Extremal witness and any exact nonlinear violations found."""
        @property
        def metric_outcome(self) -> _TcsSpectralGeom.MetricProofOutcome | None:
            """Optional SMT result for the distance-only projection."""
        def _repr_html_(self) -> str: ...

    @staticmethod
    def intrinsic_volume_1d(points: Sequence[_Scalar]) -> Fraction:
        """Return the exact convex-hull length (zero for fewer than two points)."""
    @staticmethod
    def intrinsic_volume_2d(
        points: Sequence[Sequence[_Scalar]],
        *,
        precision: int = 128,
    ) -> tuple[RealBall, Expr, list[int]]:
        """Return half the planar convex-hull perimeter.

        Returns
        -------
        RealBall, Expr, list of int
            Certified enclosure, exact expression, and input indices in hull order.
        """
    @staticmethod
    def intrinsic_volume_3d(
        points: Sequence[Sequence[_Scalar]],
        *,
        precision: int = 128,
    ) -> tuple[RealBall, int, int]:
        """Return the first intrinsic volume in three dimensions.

        Returns
        -------
        RealBall, int, int
            Certified enclosure, facet count, and edge count (zero counts for flat hulls).
        """
    @staticmethod
    def optimize_1d_exact(
        tensor: _TcsSpectralGeom.WeightedHypergraphTensor,
        *,
        limits: _TcsSpectralGeom.SpectralGeomLimits | None = None,
    ) -> _TcsSpectralGeom.PrimalLowerBoundCertificate:
        """Optimize the one-dimensional placement using exact cuts."""
    @staticmethod
    def certify_euclidean_placement(
        tensor: _TcsSpectralGeom.WeightedHypergraphTensor,
        dimension: int,
        coordinates: Sequence[Sequence[_Scalar]],
        *,
        limits: _TcsSpectralGeom.SpectralGeomLimits | None = None,
    ) -> _TcsSpectralGeom.PrimalLowerBoundCertificate:
        """Replay exact rational coordinates in a Euclidean chart of dimension 1, 2, or 3."""
    @staticmethod
    def search_euclidean_lower_bound(
        tensor: _TcsSpectralGeom.WeightedHypergraphTensor,
        dimension: int,
        *,
        limits: _TcsSpectralGeom.SpectralGeomLimits | None = None,
    ) -> _TcsSpectralGeom.PrimalLowerBoundCertificate:
        """Search a Euclidean chart and certify the rational placement returned."""
    @staticmethod
    def evaluate_calibrated_tripod(
        tensor: _TcsSpectralGeom.WeightedHypergraphTensor,
        *,
        limits: _TcsSpectralGeom.SpectralGeomLimits | None = None,
    ) -> _TcsSpectralGeom.PrimalLowerBoundCertificate:
        """Evaluate the unit-arm tripod under its explicit three-site calibration."""
    @staticmethod
    def evaluate_calibrated_star_tree(
        tensor: _TcsSpectralGeom.WeightedHypergraphTensor,
        arm_lengths: Sequence[_Scalar],
        shared_cost: _Scalar,
        *,
        limits: _TcsSpectralGeom.SpectralGeomLimits | None = None,
    ) -> _TcsSpectralGeom.PrimalLowerBoundCertificate:
        """Evaluate a calibrated star using an externally supplied full-set cost."""
    @staticmethod
    def evaluate_calibrated_star_tree_with_subset_costs(
        tensor: _TcsSpectralGeom.WeightedHypergraphTensor,
        arm_lengths: Sequence[_Scalar],
        subset_costs: Mapping[tuple[int, ...], _Scalar],
        *,
        limits: _TcsSpectralGeom.SpectralGeomLimits | None = None,
    ) -> _TcsSpectralGeom.PrimalLowerBoundCertificate:
        """Evaluate a calibrated star using explicit higher-order costs by site tuple."""
    @staticmethod
    def prove_linear_bound_lp(
        target: _TcsSpectralGeom.LinearSpectralExpr,
        upper_bound: _Scalar,
        profile: _TcsSpectralGeom.AxiomProfile,
        *,
        extra_constraints: Sequence[_SpectralLinearPremise] | None = None,
        limits: _TcsSpectralGeom.SpectralGeomLimits | None = None,
    ) -> _TcsSpectralGeom.LinearProofOutcome:
        """Prove a linear upper bound or return an extremal witness.

        Parameters
        ----------
        extra_constraints : sequence of tuple or None, optional
            Additional ``(axiom_tag, label, lhs, rhs, is_equality)`` premises.
            Each row asserts ``lhs <= rhs`` or, when marked as an equality, ``lhs == rhs``.
        """
    @staticmethod
    def prove_quadratic_cat0_inequality_sos(
        site_count: int,
        target_nonnegative: Polynomial | Expr | str,
        profile: _TcsSpectralGeom.AxiomProfile,
        *,
        limits: _TcsSpectralGeom.SpectralGeomLimits | None = None,
    ) -> _TcsSpectralGeom.NonlinearMetricCertificate | None:
        """Search for a sum-of-squares proof in the CAT(0) quadratic cone.

        Returns
        -------
        NonlinearMetricCertificate or None
            Exact proof, or None if the target is outside the tested cone.
        """
    @staticmethod
    def prove_metric_inequality_smt(
        site_count: int,
        target_nonnegative: Polynomial | Expr | str,
        profile: _TcsSpectralGeom.AxiomProfile,
        *,
        normalize_edge: tuple[int, int] | None = None,
        extra_constraints: Sequence[tuple[str, Polynomial | Expr | str, _SpectralMetricRelation]] | None = None,
        backend: Literal["nlsat", "cad"] = "nlsat",
        limits: _TcsSpectralGeom.SpectralGeomLimits | None = None,
    ) -> _TcsSpectralGeom.MetricProofOutcome:
        """Try an exact SOS proof, then solve the negated metric inequality.

        Parameters
        ----------
        target_nonnegative : Polynomial, Expr, or str
            Target in the metric variables ``d_i_j`` with ``0 <= i < j < site_count``.
        normalize_edge : tuple of int or None, optional
            Fix the indicated edge distance to one.
        extra_constraints : sequence of tuple or None, optional
            Additional ``(label, polynomial, relation_to_zero)`` premises.
        backend : {"nlsat", "cad"}, optional
            Exact backend to use if the SOS prepass does not establish the claim.
        """
    @staticmethod
    def prove_linear_or_separate_cegar(
        target: _TcsSpectralGeom.LinearSpectralExpr,
        upper_bound: _Scalar,
        profile: _TcsSpectralGeom.AxiomProfile,
        *,
        limits: _TcsSpectralGeom.SpectralGeomLimits | None = None,
    ) -> _TcsSpectralGeom.CegarOutcome:
        """Prove a linear bound or check an LP extremum for nonlinear violations."""
    @staticmethod
    def rectangular_mm_exponent(a: _Scalar, b: _Scalar, c: _Scalar) -> Fraction:
        """Evaluate the calibrated formula for three positive rational weights."""

_SpectralLinearPremise = tuple[str, str, _TcsSpectralGeom.LinearSpectralExpr, _Scalar, bool]
_SpectralLinearRow = tuple[str, str, _TcsSpectralGeom.LinearSpectralExpr, Fraction, bool]
_SpectralMetricRelation = Literal["==", "!=", "<", "<=", ">", ">="]
