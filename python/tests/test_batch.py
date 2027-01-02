"""Exercise both sides of the bulk transformation workload threshold."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import symrs as sr


@pytest.mark.parametrize("size", [0, 7, 96])
def test_batch_transformations_equal_scalar_operations_in_input_order(size):
    x = sr.S("x")
    values = [(x + index)**2 for index in range(size)]
    assert sr.batch_diff(iter(values), x) == [value.diff(x) for value in values]
    assert sr.batch_expand(values) == [value.expand() for value in values]
    polynomial_values = [(x**2 - index**2).expand() for index in range(size)]
    assert sr.batch_factor(polynomial_values, x) == [value.factor(x) for value in polynomial_values]
    ratios = [(x**2 - index**2) / (x - index) for index in range(size)]
    assert sr.batch_simplify(ratios) == [value.simplify() for value in ratios]


def test_batch_simplification_accepts_scoped_assumptions_across_threads():
    x = sr.S("x")
    sympy = pytest.importorskip("sympy")
    a = sr.Assumptions()
    a.nonnegative(x)
    values = [sr.sqrt(x**2) + index for index in range(96)]
    expected = [sympy.Symbol("x") + index for index in range(96)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(sr.batch_simplify, values, assumptions=a) for _ in range(2)]
        for future in futures:
            assert [sr.to_sympy(value) for value in future.result()] == expected


def test_batch_propagates_input_and_transformation_errors():
    x, y = sr.S("x", "y")
    with pytest.raises(TypeError):
        sr.batch_expand([x, object()])  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="expects a polynomial in x"):
        sr.batch_factor([x**2 + 1] * 80 + [x + y], x)
