"""Exact simplex-to-symbolic basis interoperability for redundant constraints."""

import pytest
import symrs as sr
from symrs.real_geometry import RealFormula


def test_simplex_basis_certifies_with_dependent_rows() -> None:
    d = sr.Symbol("D")
    matrix = [[1, 1], [2, 2]]
    rhs = [1, 2]
    basis = sr.solve_linear_program(matrix, rhs, [2, 1]).basis
    assert basis == [0]
    cert = sr.certify_parametric_basis(matrix, rhs, [d, 1], basis, domain=RealFormula.ge(d, 1))
    assert cert.certified is True
    assert cert.basis == basis
    assert cert.rows == [0]
    assert cert.primal == [1, 0]
    assert cert.dual == [d, 0]
    assert cert.objective == d
    assert cert.reduced_costs == [0, 1 - d]
    chambers = sr.solve_parametric_lp(matrix, rhs, [d, 1], d).chambers
    assert len(chambers) == 3
    assert chambers[0].basis == [1]
    assert chambers[-1].basis == basis
    assert chambers[-1].dual == cert.dual


def test_inconsistent_dependent_rhs_refutes_certification_and_returns_farkas() -> None:
    d = sr.Symbol("D")
    matrix = [[1, 1], [2, 2]]
    rhs = [1, 3]
    for domain in (None, RealFormula.ge(d, 1)):
        cert = sr.certify_parametric_basis(matrix, rhs, [d, 1], [0], domain=domain)
        assert cert.certified is False
    (chamber,) = sr.solve_parametric_lp(matrix, rhs, [d, 1], d).chambers
    assert chamber.status == "infeasible"
    assert len(chamber.multipliers) == 2


def test_rank_twelve_simplex_basis_lifts_to_thirteen_equations() -> None:
    d = sr.Symbol("D")
    matrix = [[int(i == j) for j in range(12)] + [1] for i in range(12)]
    matrix.insert(2, [1, 1] + [0] * 10 + [2])
    rhs = [1] * 12
    rhs.insert(2, 2)
    basis = sr.solve_linear_program(matrix, rhs, [2] * 12 + [1]).basis
    assert len(basis) == 12
    cert = sr.certify_parametric_basis(
        matrix, rhs, [d] * 12 + [1], basis, domain=RealFormula.ge(d, 1)
    )
    assert cert.certified is True
    assert cert.rows == [0, 1, *range(3, 13)]
    assert cert.primal == [1] * 12 + [0]
    assert len(cert.dual) == 13
    assert cert.dual[2] == 0
    assert cert.objective == 12 * d
    with pytest.raises(ValueError, match="independent row"):
        sr.certify_parametric_basis(matrix, rhs, [d] * 12 + [1], basis[:-1])
