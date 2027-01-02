"""Exact Gaussian elimination, structured kernel lifting, and the ANT search contract."""

from __future__ import annotations

from math import comb

import pytest
import symrs as sr
from symrs import I, Matrix, api


def test_gaussian_elimination_and_singular_rank() -> None:
    h = Matrix([[2, I], [-I, 2]])
    expected = Matrix([[2, -I], [I, 2]]) / 3
    assert h.determinant() == 3
    assert h.inverse() == h.solve(Matrix.identity(2)) == expected
    assert h @ h.inverse() == Matrix.identity(2)
    singular = Matrix([[I, 1], [-1, I]])
    assert singular.rank() == 1
    assert singular.rref() == (Matrix([[1, -I], [0, 0]]), (0,))
    assert singular.nullspace() == [Matrix([[I], [1]])]
    with pytest.raises(ValueError, match="singular"):
        singular.inverse()


def test_gaussian_rational_functions_and_rhs_only() -> None:
    u = sr.S("u")
    row = Matrix([[u, I]])
    assert row.nullspace() == [Matrix([[1], [I * u]])]
    a = Matrix([[u + I, 0], [1, I]])
    assert a.rank() == 2
    assert a.rref() == (Matrix.identity(2), (0, 1))
    assert Matrix([[u + I]]).inverse()[0, 0] == 1 / (u + I)
    assert (a @ a.inverse() - Matrix.identity(2)).rank() == 0
    y = sr.S("y")
    hermitian = Matrix([[u, I * y], [-I * y, u]])
    assert (hermitian @ hermitian.inverse() - Matrix.identity(2)).rank() == 0
    assert Matrix.identity(2).solve(row.T) == row.T


@pytest.mark.parametrize("mass_square", [2, 11])
def test_paired_k3_exact_annihilator(mass_square: int) -> None:
    # Convolution of two central-binomial blocks in the Euler-jet ansatz.
    coefficients = [
        sum(
            comb(n, k) ** 2 * comb(2 * k, k) * comb(2 * (n - k), n - k) * mass_square**k
            for k in range(n + 1)
        )
        for n in range(50)
    ]
    system = Matrix(
        [
            [
                coefficients[i - j] * (i - j) ** k if j <= i else 0
                for j in range(9)
                for k in range(5)
            ]
            for i in range(50)
        ]
    )
    (v,) = system.nullspace()
    assert v.shape == (45, 1)
    assert v[44, 0] == 1
    assert v[4, 0] == (sr.Q(-3, 229376) if mass_square == 2 else sr.Q(3, 100925440000))
    assert (system @ v).is_zero()


def test_hyperelliptic_search_includes_both_degree_parities() -> None:
    hit = api.search("HyperellipticCurve", module="ant")[0]
    assert hit.qualname == "symrs.ant.HyperellipticCurve"
    assert "odd or even degree" in hit.summary
    assert sr.ant.HyperellipticCurve(11, [1, 1, 0, 0, 0, 0, 1]).genus == 2
