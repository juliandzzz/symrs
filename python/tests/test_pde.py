"""Exact PDE analysis, stencil certificates, and compiled element kernels."""

from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Literal

import pytest
from symrs import E, Symbol, polynomial
from symrs.pde import (
    FemAffineMap,
    LiePointSymmetry,
    SimilarityAnsatz,
    SolvedJetEquation,
    fd_stencil,
    fem_element,
    polynomial_point_symmetries,
    separate_pde,
    similarity_reduction,
    solve_characteristics,
    verify_conservation_law,
)


def test_characteristics_transport_graph_satisfies_pde_and_initial_data() -> None:
    x, t = Symbol("x"), Symbol("t")
    profile = x**2 + 1

    solution = solve_characteristics((2, 1, 0), profile)

    assert not solution.is_implicit
    assert (
        solution.expression.diff(t) + 2 * solution.expression.diff(x)
    ).simplify().as_rational() == 0
    assert solution.expression.subs({t: 0}) == profile
    assert solution.expression.subs({x: 4, t: 1}).as_rational() == 5


def test_characteristics_burgers_returns_implicit_relation() -> None:
    solution = solve_characteristics(("u", 1, 0), "x^2 + 1")

    assert solution.is_implicit
    initial_residual = solution.expression.subs({"t": 0}) - E("u - x^2 - 1")
    assert initial_residual.simplify().as_rational() == 0
    point = {"x": Fraction(3, 2), "t": Fraction(1, 4), "u": 2}
    assert solution.expression.subs(point).as_rational() == 0
    assert any(
        name is None and arguments[0].subs(point).as_rational() == Fraction(3, 2)
        for name, arguments in solution.domain_conditions
    )


@pytest.mark.parametrize(
    ("kind", "coefficient", "operator", "second"),
    [
        ("heat", Fraction(3, 2), (1, 6), "exp(-6*s)"),
        ("wave", Fraction(3, 2), (2, 9), "cos(3*s)"),
        ("laplace", None, (2, -4), "exp(2*s)"),
    ],
)
def test_separation_certifies_two_factors(
    kind: Literal["heat", "wave", "laplace"],
    coefficient: Fraction | None,
    operator: tuple[int, int],
    second: str,
) -> None:
    separated = separate_pde(kind, 4, coordinates=(Symbol("x"), "s"), coefficient=coefficient)

    assert separated.eigenvalue == E(4)
    assert separated.second_factor_operator == (operator[0], E(operator[1]))
    residuals = separated.factor_residuals("cos(2*x)", second)
    assert [residual.as_rational() for residual in residuals] == [0, 0]
    assert separated.factor_residuals(1, second)[0].as_rational() == 4


def test_polynomial_heat_symmetries_are_nontrivial_and_certified() -> None:
    equation = SolvedJetEquation("alpha*u_xx")

    basis = polynomial_point_symmetries(equation, degree=2)

    assert len(basis) == 8
    assert (E(1), E(0), E(0)) in [symmetry.infinitesimals for symmetry in basis]
    assert all(symmetry.invariance_residual(equation).as_rational() == 0 for symmetry in basis)


def test_burgers_conservation_requires_diffusive_flux() -> None:
    equation = SolvedJetEquation("nu*u_xx - u*u_x")

    assert verify_conservation_law(equation, "u", "u^2/2 - nu*u_x")
    assert not verify_conservation_law(equation, "u", "u^2/2")
    assert equation.conservation_residual("u", "u^2/2") == E("nu*u_xx")


def test_wave_scaling_reduction_returns_exact_ode_and_domain() -> None:
    equation = SolvedJetEquation("4*u_xx", principal="tt")
    symmetry = LiePointSymmetry("x", "t", 0)
    ansatz = SimilarityAnsatz("x/t")

    reduced = similarity_reduction(equation, symmetry, ansatz, section=("z", 1), factor="t^-2")

    assert reduced.ansatz.variable == E("x/t")
    assert reduced.ansatz.graph == E("F")
    expected = E("2*z*Fp + (z^2 - 4)*Fpp")
    assert (reduced.ode_residual - expected).expand().as_rational() == 0
    assert (None, [E("t")]) in reduced.domain_conditions
    with pytest.raises(ValueError, match="failed exact verification"):
        similarity_reduction(equation, symmetry, ansatz, section=("z", 2), factor="t^-2")


def test_fornberg_preserves_nonuniform_order_and_taylor_error() -> None:
    stencil = fd_stencil((2, Fraction(1, 2), 0), 1, at="1/2")

    assert stencil.offsets == [Fraction(3, 2), Fraction(0), Fraction(-1, 2)]
    assert stencil.weights == [Fraction(1, 6), Fraction(4, 3), Fraction(-3, 2)]
    assert all(isinstance(weight, Fraction) for weight in stencil.weights)
    assert [stencil.taylor_coefficient(degree) for degree in range(3)] == [0, 1, 0]
    assert stencil.truncation_order == 2
    assert stencil.leading_error == (3, Fraction(1, 8))


def test_order_zero_stencil_at_existing_node_has_no_error() -> None:
    stencil = fd_stencil((2, 1, 0), 0, at=1)

    assert stencil.weights == [0, 1, 0]
    assert stencil.truncation_order is None
    assert stencil.leading_error is None


def test_fornberg_rejects_repeated_nodes_and_nonexact_input() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        fd_stencil((0, 1, Fraction(1)), 1)
    with pytest.raises(TypeError):
        fd_stencil((0, 0.5), 1)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="unconditional exact rational"):
        fd_stencil((0, E("x/x")), 1)


def test_stencil_rejects_binary64_underflow_without_losing_exact_weights() -> None:
    spacing = 1 << 248
    stencil = fd_stencil([index * spacing for index in range(6)], 5)

    assert stencil.weights[0] == Fraction(-1, spacing**5)
    with pytest.raises(ValueError, match="binary64"):
        stencil.emit_kernel("c99")


@pytest.mark.parametrize(
    ("kind", "count", "mass00", "stiffness00", "measure"),
    [
        ("interval_p1", 2, Fraction(2, 3), Fraction(1, 2), Fraction(2)),
        ("interval_p2", 3, Fraction(4, 15), Fraction(7, 6), Fraction(2)),
        ("triangle_p1", 3, Fraction(1, 12), Fraction(1), Fraction(1, 2)),
        ("triangle_p2", 6, Fraction(1, 60), Fraction(1), Fraction(1, 2)),
        ("quadrilateral_q1", 4, Fraction(4, 9), Fraction(2, 3), Fraction(4)),
    ],
)
def test_fem_reference_matrices_are_exact(
    kind: Literal["interval_p1", "interval_p2", "triangle_p1", "triangle_p2", "quadrilateral_q1"],
    count: int,
    mass00: Fraction,
    stiffness00: Fraction,
    measure: Fraction,
) -> None:
    element = fem_element(kind)
    mass, stiffness = element.mass, element.stiffness

    assert len(element.nodes) == len(mass) == len(stiffness) == count
    assert all(len(row) == count for row in mass + stiffness)
    assert mass[0][0].as_rational() == mass00
    assert stiffness[0][0].as_rational() == stiffness00
    assert sum((entry for row in mass for entry in row), E(0)).as_rational() == measure
    assert all(sum(row, E(0)).as_rational() == 0 for row in stiffness)


def test_affine_interval_assembles_exact_physical_polynomial_weights() -> None:
    element = fem_element(
        "interval_p1",
        affine=FemAffineMap.interval(0, 2),
        density=polynomial("rho + x"),
        conductivity=Fraction(3, 2),
    )

    assert element.parameters() == ["rho"]
    assert element.parameters("stiffness") == []
    assert [[v.subs({"rho": 2}).as_rational() for v in row] for row in element.mass] == [
        [Fraction(5, 3), 1],
        [1, Fraction(7, 3)],
    ]
    assert [[v.as_rational() for v in row] for row in element.stiffness] == [
        [Fraction(3, 4), Fraction(-3, 4)],
        [Fraction(-3, 4), Fraction(3, 4)],
    ]


def test_affine_triangle_uses_planar_jacobian() -> None:
    element = fem_element("triangle_p1", affine=FemAffineMap.plane((1, 2), ((2, 0), (0, 3))))

    assert element.mass[0][0].as_rational() == Fraction(1, 2)
    assert element.mass[0][1].as_rational() == Fraction(1, 4)
    assert element.stiffness[0][0].as_rational() == Fraction(13, 12)
    with pytest.raises(ValueError, match="zero determinant"):
        FemAffineMap.plane((0, 0), ((1, 2), (2, 4)))


@pytest.mark.parametrize(("target", "compiler"), [("c99", "cc"), ("rust", "rustc")])
def test_generated_stencil_and_fem_kernels_compile_and_run(
    target: Literal["c99", "rust"], compiler: str, tmp_path: Path
) -> None:
    executable = shutil.which(compiler)
    if executable is None:
        pytest.skip(f"{compiler} is unavailable")
    stencil = fd_stencil((2, Fraction(1, 2), 0), 1, at=Fraction(1, 2))
    element = fem_element("interval_p1", density=polynomial("rho"))
    source = "\n".join(
        [
            stencil.emit_kernel(target),
            element.emit_kernel(target),
            element.emit_kernel(target, form="stiffness"),
        ]
    )
    launch = tmp_path / "kernels"
    if target == "c99":
        source_file = tmp_path / "kernels.c"
        driver = """
int main(void) {
    double mass[4], stiffness[4];
    symrs_fem_mass(3.0, mass);
    symrs_fem_stiffness(stiffness);
    return !(fabs(symrs_apply_stencil(4.0, 0.25, 0.0) - 1.0) < 1e-14
        && fabs(mass[0] - 2.0) < 1e-14 && fabs(mass[1] - 1.0) < 1e-14
        && fabs(stiffness[0] - 0.5) < 1e-14 && fabs(stiffness[1] + 0.5) < 1e-14);
}
"""
        command = [executable, "-std=c99", str(source_file), "-lm", "-o", str(launch)]
    else:
        source_file = tmp_path / "kernels.rs"
        driver = """
fn main() {
    assert!((symrs_apply_stencil(4.0, 0.25, 0.0) - 1.0).abs() < 1e-14);
    let mass = symrs_fem_mass(3.0);
    let stiffness = symrs_fem_stiffness();
    assert!((mass[0] - 2.0).abs() < 1e-14 && (mass[1] - 1.0).abs() < 1e-14);
    assert!((stiffness[0] - 0.5).abs() < 1e-14 && (stiffness[1] + 0.5).abs() < 1e-14);
}
"""
        command = [executable, "--edition=2021", str(source_file), "-o", str(launch)]
    source_file.write_text(source + driver, encoding="utf-8")
    subprocess.run(command, check=True, capture_output=True, text=True)
    subprocess.run([str(launch)], check=True)
