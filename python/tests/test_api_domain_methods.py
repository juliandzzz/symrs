from fractions import Fraction

import pytest
from symrs import E
from symrs import sparse_ad as m
from symrs.crypto import LatticeBasis, babai_nearest_plane, bkz_reduce
from symrs.pde import (
    LiePointSymmetry,
    SimilarityAnsatz,
    SolvedJetEquation,
    polynomial_point_symmetries,
    similarity_reduction,
    verify_conservation_law,
)


def test_sparsity_pattern_column_coloring() -> None:
    pattern = m.jacobian_pattern(["x*y", "y*z"], ["x", "y", "z"])

    colors = pattern.color_columns()

    assert colors == m.color_columns(pattern)
    assert colors[0] == colors[2] != colors[1]


def test_sparsity_pattern_star_coloring() -> None:
    pattern = m.sparse_hessian("x*y + y*z", ["x", "y", "z"]).pattern

    colors = pattern.star_color()

    assert colors == m.star_color_hessian(pattern)
    assert colors[0] == colors[2] != colors[1]


def test_sparse_jacobian_emits_c99_by_default() -> None:
    variables = ["x", "y"]
    jacobian = m.sparse_jacobian(["x*y"], variables)

    source = jacobian.emit_kernel(variables=variables, name="jac")

    assert source == m.generate_sparse_kernel(jacobian, variables, "jac")
    assert "int symrs_sparse_jac_values(" in source
    assert "symrs_sparse_jac_row_offsets" in source


def test_sparse_hessian_emits_rust_with_csr_metadata() -> None:
    variables = ["x", "y"]
    hessian = m.sparse_hessian("x*y", variables)

    source = hessian.emit_kernel(variables, "hess", language="rust")
    legacy_coo = m.generate_sparse_kernel(hessian, variables, "hess", language="rust", storage="coo")

    assert source == m.generate_sparse_kernel(hessian, variables, "hess", language="rust")
    assert "pub mod symrs_sparse_hess" in source
    assert "ROW_OFFSETS" in source and "ROW_INDICES" in legacy_coo


def test_solved_jet_point_symmetry_default_matches_degree_two() -> None:
    equation = SolvedJetEquation("alpha*u_xx")

    generators = equation.point_symmetries()
    legacy = polynomial_point_symmetries(equation, degree=2)

    assert [g.infinitesimals for g in generators] == [g.infinitesimals for g in legacy]
    assert (E(1), E(0), E(0)) in [g.infinitesimals for g in generators]
    assert all(g.invariance_residual(equation).as_rational() == (0, 1) for g in generators)


def test_solved_jet_conservation_law_requires_diffusion_flux() -> None:
    equation = SolvedJetEquation("nu*u_xx - u*u_x")
    flux = "u^2/2 - nu*u_x"

    verified = equation.verify_conservation_law("u", flux)

    assert verified
    assert verified == verify_conservation_law(equation, "u", flux)
    assert not equation.verify_conservation_law("u", "u^2/2")


def test_solved_jet_similarity_reduction_certifies_profile() -> None:
    equation = SolvedJetEquation("4*u_xx", principal="tt")
    symmetry = LiePointSymmetry("x", "t", 0)
    ansatz = SimilarityAnsatz("x/t")

    result = equation.similarity_reduction(symmetry, ansatz, section=("z", 1), factor="t^-2")
    legacy = similarity_reduction(equation, symmetry, ansatz, section=("z", 1), factor="t^-2")

    assert result.ode_residual == legacy.ode_residual
    expected = E("2*z*Fp + (z^2 - 4)*Fpp")
    assert (result.ode_residual - expected).expand().as_rational() == (0, 1)
    assert (None, [E("t")]) in result.domain_conditions


def test_solved_jet_similarity_reduction_defaults_to_unit_factor() -> None:
    equation = SolvedJetEquation("4*u_xx")
    symmetry = LiePointSymmetry(0, 1, 0)
    ansatz = SimilarityAnsatz("x")

    result = equation.similarity_reduction(symmetry, ansatz, section=("z", 0))

    assert result.ode_residual == E("-4*Fpp")


def test_lattice_basis_bkz_returns_exact_transform() -> None:
    rows = [[3, 0], [1, 2]]
    basis = LatticeBasis(rows)

    reduced, transform = basis.bkz(block_size=2, delta=Fraction(3, 4))

    assert (reduced, transform) == bkz_reduce(rows, block_size=2)
    assert reduced == [[row[0] * x + row[1] * y for x, y in zip(*rows)] for row in transform]
    assert sum(coordinate**2 for coordinate in reduced[0]) == 5
    with pytest.raises(ValueError, match="positive"):
        basis.bkz(2, max_nodes=0)


def test_lattice_basis_nearest_plane_accepts_exact_rational_iterable() -> None:
    rows = [[2, 0], [0, 3]]
    target = [Fraction(7, 3), Fraction(-5, 3)]

    result = LatticeBasis(rows).nearest_plane(iter(target))

    assert result == babai_nearest_plane(rows, target) == ([2, -3], [1, -1])