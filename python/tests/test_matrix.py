"""SymPy differential and boundary tests for the exact Matrix binding."""

from __future__ import annotations

from fractions import Fraction
from itertools import repeat
from random import Random

import pytest
from symrs import Expr, Matrix, Symbol


@pytest.fixture(scope="module")
def sympy():
    return pytest.importorskip("sympy")


t = Symbol("t")
x = Symbol("x")


def assert_matrix_equal(actual, expected, sympy):
    converted = actual.to_sympy()
    assert converted.shape == expected.shape
    for value, reference in zip(converted, expected):
        assert sympy.expand(value - reference) == 0


def test_matrix_rows_shape_and_indexing(sympy):
    matrix = Matrix(iter([(x, Fraction(1, 2), 0), (3, 4, x + 1)]))
    sx = sympy.Symbol("x")
    expected = sympy.Matrix([[sx, sympy.Rational(1, 2), 0], [3, 4, sx + 1]])

    assert matrix.shape == (2, 3)
    assert (matrix.rows, matrix.cols) == expected.shape
    assert isinstance(matrix[0, 0], Expr)
    assert matrix[0, -2] == Fraction(1, 2)
    assert matrix[-1, -1] == x + 1
    assert matrix[3] == int(expected[3])
    assert matrix[-1] == x + 1
    assert matrix.to_list() == [[x, Fraction(1, 2), 0], [3, 4, x + 1]]
    assert_matrix_equal(matrix.row(-1), expected.row(-1), sympy)
    assert_matrix_equal(matrix.col(2), expected.col(2), sympy)


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (2, 0), (2, 3)])
def test_zeros_preserve_shape_on_sympy_roundtrip(shape, sympy):
    matrix = Matrix.zeros(*shape)

    assert matrix.shape == shape
    assert_matrix_equal(matrix, sympy.zeros(*shape), sympy)
    assert Matrix.from_sympy(matrix.to_sympy()).shape == shape
    assert_matrix_equal(matrix.T, sympy.zeros(*shape).T, sympy)
    assert_matrix_equal(-matrix, sympy.zeros(*shape), sympy)


def test_empty_nested_rows_and_projections():
    matrix = Matrix([[], []])

    assert Matrix([]).shape == (0, 0)
    assert matrix.to_list() == [[], []]
    assert matrix.row(1).shape == (1, 0)
    assert matrix.T.col(0).shape == (0, 1)


def test_diagonal_and_identity_factories(sympy):
    sx = sympy.Symbol("x")
    expected = sympy.diag(sx, 0, sympy.Rational(2, 3))
    assert_matrix_equal(Matrix.diag(x, 0, Fraction(2, 3)), expected, sympy)
    assert Matrix.diag().shape == (0, 0)
    assert_matrix_equal(Matrix.identity(4), sympy.eye(4), sympy)
    assert_matrix_equal(Matrix.zeros(3), sympy.zeros(3), sympy)


@pytest.mark.parametrize(
    "constructor", ["Matrix", "ImmutableMatrix", "SparseMatrix", "ImmutableSparseMatrix"]
)
def test_sympy_conversion_reuses_exact_scalar_bridge(constructor, sympy):
    sx, sy = sympy.symbols("x y")
    expected = getattr(sympy, constructor)(
        [[0, sympy.sin(sx), sympy.Rational(8, 7)], [sx * (sy + 1), sympy.sqrt(2), 10**80]]
    )

    matrix = Matrix.from_sympy(expected)

    assert isinstance(matrix.to_sympy(), sympy.Matrix)
    assert_matrix_equal(matrix, expected, sympy)


def test_from_sympy_imports_sparse_matrix_without_dense_input_limit(sympy):
    expected = sympy.SparseMatrix(400, 400, {(399, 0): sympy.Rational(-7, 9)})

    matrix = Matrix.from_sympy(expected)

    assert matrix.shape == expected.shape
    assert matrix[399, 0] == Fraction(-7, 9)
    assert matrix[399, 1] == 0


def test_sympy_conversion_rejects_nonconcrete_matrices_and_unsupported_scalars(sympy):
    with pytest.raises(TypeError, match="concrete SymPy matrix"):
        Matrix.from_sympy(sympy.MatrixSymbol("X", 2, 2))
    with pytest.raises(TypeError, match="unsupported SymPy object"):
        Matrix.from_sympy(sympy.Matrix([[sympy.Float(0)]]))
    assert Matrix.from_sympy(sympy.SparseMatrix(4097, 1, {})).shape == (4097, 1)
    assert Matrix.from_sympy(sympy.SparseMatrix(1_000_001, 1, {})).shape == (1_000_001, 1)


def test_add_subtract_negate_and_transpose(sympy):
    sx = sympy.Symbol("x")
    left = Matrix([[x + 1, -3, 0], [0, x**2, Fraction(1, 2)]])
    right = Matrix([[x - 1, 0, 2], [4, -x**2, Fraction(-1, 2)]])
    expected_left = sympy.Matrix([[sx + 1, -3, 0], [0, sx**2, sympy.Rational(1, 2)]])
    expected_right = sympy.Matrix([[sx - 1, 0, 2], [4, -sx**2, sympy.Rational(-1, 2)]])

    assert_matrix_equal(left + right, expected_left + expected_right, sympy)
    assert_matrix_equal(left - right, expected_left - expected_right, sympy)
    assert_matrix_equal(-left, -expected_left, sympy)
    assert_matrix_equal(left.transpose(), expected_left.transpose(), sympy)
    assert_matrix_equal(left.T, expected_left.T, sympy)


def test_rectangular_matrix_multiplication(sympy):
    sx = sympy.Symbol("x")
    left = Matrix([[x + 1, 0, 3], [4, -x, 0]])
    right = Matrix([[1, 2], [0, x], [x, 3]])
    expected = sympy.Matrix([[sx + 1, 0, 3], [4, -sx, 0]]) * sympy.Matrix(
        [[1, 2], [0, sx], [sx, 3]]
    )

    assert_matrix_equal(left * right, expected, sympy)
    assert_matrix_equal(left @ right, expected, sympy)
    assert_matrix_equal(Matrix.zeros(3, 0) @ Matrix.zeros(0, 2), sympy.zeros(3, 2), sympy)


@pytest.mark.parametrize("scalar", [3, 0, Fraction(-3, 5), x])
def test_scalar_multiplication_in_both_directions(scalar, sympy):
    sx = sympy.Symbol("x")
    matrix = Matrix([[x + 1, 0], [0, -1]])
    factor = sympy.Symbol("x") if isinstance(scalar, Expr) else sympy.sympify(scalar)
    expected = factor * sympy.diag(sx + 1, -1)

    assert_matrix_equal(matrix * scalar, expected, sympy)
    assert_matrix_equal(scalar * matrix, expected, sympy)


@pytest.mark.parametrize("exponent", [0, 1, 2, 5])
def test_integer_matrix_power(exponent, sympy):
    sx = sympy.Symbol("x")
    matrix = Matrix([[x, 1], [Fraction(1, 2), 1]])
    expected = sympy.Matrix([[sx, 1], [sympy.Rational(1, 2), 1]]) ** exponent

    assert_matrix_equal(matrix**exponent, expected, sympy)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [[x**2 - 1]],
        [[x + 1, x**2], [Fraction(-1, 2), x - 1]],
        [[x + 1, 2, 0], [1, x, 3], [x**2, 0, Fraction(1, 2)]],
        [
            [x, 2, 0, 0, 0, 1],
            [0, 3, 0, 0, 1, 0],
            [0, 0, x, 1, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, -1, 0],
            [0, 0, 0, 0, 0, 1],
        ],
    ],
)
def test_exact_determinant_trace_and_characteristic_polynomial(rows, sympy):
    from symrs.sympy_bridge import to_sympy

    matrix = Matrix(rows)
    reference = sympy.Matrix(
        [
            [to_sympy(value) if isinstance(value, Expr) else sympy.sympify(value) for value in row]
            for row in rows
        ]
    )
    st = sympy.Symbol("t")

    assert sympy.expand(to_sympy(matrix.determinant()) - reference.det()) == 0
    assert sympy.expand(to_sympy(matrix.trace()) - reference.trace()) == 0
    expected_charpoly = reference.charpoly(st).as_expr()
    for variable in (t, "t"):
        assert sympy.expand(to_sympy(matrix.charpoly(variable)) - expected_charpoly) == 0


def test_result_preserves_matrix_domain_after_guarded_zero_elision():
    guarded_zero = x / x - 1
    matrix = Matrix([[guarded_zero]])
    guarded_empty = (1 / x) * Matrix([])

    results = (matrix, matrix.row(0), matrix.col(0), -matrix, 0 * matrix, matrix - matrix)
    for value in (*results, guarded_empty):
        trace = value.trace()
        assert trace.eval_f64({"x": 1}) == 0
        with pytest.raises(ValueError):
            trace.eval_f64({"x": 0})


def test_index_and_operand_validation():
    matrix = Matrix([[1, 2]])

    for key in ((1, 0), (0, -3), (-2, 1), 2, -3):
        with pytest.raises(IndexError, match="out of range"):
            matrix[key]
    with pytest.raises(IndexError):
        Matrix.zeros(3, 0)[0]
    with pytest.raises(IndexError):
        matrix.row(1)
    with pytest.raises(IndexError):
        matrix.col(-3)
    with pytest.raises(TypeError):
        matrix[0.5]  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        matrix + 1
    with pytest.raises(TypeError):
        matrix @ 1  # ty: ignore[unsupported-operator]
    with pytest.raises(TypeError):
        matrix * 0.5  # ty: ignore[unsupported-operator]
    with pytest.raises(TypeError):
        matrix**1.5  # ty: ignore[unsupported-operator]
    with pytest.raises(TypeError, match="modular matrix exponentiation"):
        pow(Matrix.identity(1), 2, 5)  # ty: ignore[no-matching-overload]


def test_invalid_shapes_and_unsupported_algebra():
    with pytest.raises(ValueError, match="row 1 has 1 columns, expected 2"):
        Matrix([[1, 2], [3]])
    with pytest.raises(ValueError, match="nonnegative"):
        Matrix.zeros(-1, 2)
    with pytest.raises(ValueError, match="equal shapes"):
        Matrix.identity(2) + Matrix.identity(3)
    with pytest.raises(ValueError, match="equal shapes"):
        Matrix.identity(2) - Matrix.identity(3)
    with pytest.raises(ValueError, match="incompatible"):
        Matrix.identity(2) @ Matrix.identity(3)
    rectangular = Matrix.zeros(2, 3)
    operations = (
        rectangular.trace,
        rectangular.determinant,
        lambda: rectangular.charpoly(t),
        lambda: rectangular**0,
        lambda: rectangular**-1,
    )
    for operation in operations:
        with pytest.raises(ValueError, match="requires a square matrix"):
            operation()
    with pytest.raises(ValueError, match="singular"):
        Matrix([[1, 2], [2, 4]]) ** -1
    with pytest.raises(ValueError, match="must not occur"):
        Matrix([[x]]).charpoly(x)
    with pytest.raises(TypeError, match="expected a symbol expression"):
        Matrix.identity(1).charpoly(x + 1)
    rational_det = Matrix([[1 / x]]).determinant()
    assert rational_det == 1 / x
    assert rational_det.conditions == ["nonzero(x)"]


@pytest.mark.parametrize(
    ("n", "residues"),
    [
        (200, (1786, 48182, 1376837066)),
        (377, (2765, 42149, 1653632622)),
        (437, (8447, 64696, 1101788310)),
    ],
)
def test_dense_integer_determinant_control_matrices(n, residues):
    # Independent row reductions over three prime fields, not CRT intermediates.
    rng = Random(87)
    a = Matrix([[rng.randrange(10007) for _ in range(n)] for _ in range(n)])
    determinant = a.determinant()
    assert determinant.denominator == 1
    assert tuple(determinant.numerator % p for p in (10007, 65537, 2147483647)) == residues


def test_dense_integer_full_rank_certificate():
    rng = Random(1)
    a = Matrix([[rng.randint(1, 10**9) for _ in range(71)] for _ in range(71)])
    assert a.rref() == (Matrix.identity(71), tuple(range(71)))


def test_dense_rational_column_relations_and_row_scales():
    # Distinct row denominators, a dependent middle column and a redundant row.
    rows = [[1, 2, 1, 3], [3, 6, 2, 8], [2, 4, 3, 7], [4, 8, 3, 11]]
    a = Matrix([[Fraction(x, d) for x in row] for row, d in zip(rows, (2, 3, 5, 7))])
    reduced, pivots = a.rref()
    assert pivots == (0, 2)
    assert reduced == Matrix([[1, 2, 0, 2], [0, 0, 1, 1], [0] * 4, [0] * 4])
    assert a.determinant() == 0


def test_negative_integer_matrix_powers():
    a = Matrix([[2, 3], [1, 2]])
    assert a**-3 @ a**3 == Matrix.identity(2)
    assert Matrix([[x]]) ** -1 == Matrix([[x]]).inverse()
    assert Matrix.identity(1) ** (-(2**63)) == Matrix.identity(1)
    assert Matrix([[-1]]) ** (-(2**80 + 1)) == Matrix([[-1]])


def test_resource_limits_apply_before_unbounded_input_materialization():
    with pytest.raises((OverflowError, ValueError), match=r"one GiB|input-entry count"):
        Matrix.ones(9000, 9000)
    assert Matrix.zeros(1, 1_000_001).shape == (1, 1_000_001)
    assert Matrix.diag(*repeat(1, 4097)).shape == (4097, 4097)
    assert Matrix.identity(257).determinant() == 1
    with pytest.raises(ValueError, match="determinant dimension"):
        Matrix.identity(65).determinant(max_dimension=64)


def test_matrix_propagates_python_input_failures():
    def broken_row():
        yield 1
        raise RuntimeError("could not read next scalar")

    class BrokenScalar:
        @property
        def numerator(self):
            raise RuntimeError("could not read numerator")

    with pytest.raises(RuntimeError, match="could not read next scalar"):
        Matrix([broken_row()])
    with pytest.raises(RuntimeError, match="could not read numerator"):
        Matrix.identity(1) * BrokenScalar()  # ty: ignore[unsupported-operator]
    with pytest.raises(TypeError, match="not text or bytes"):
        Matrix([b""])
