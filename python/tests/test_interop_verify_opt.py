"""Solver interoperability through the public Python facades."""

from fractions import Fraction
from typing import Literal

import numpy as np
import pytest
from symrs import sparse_ad as ad
from symrs import verify


@pytest.mark.parametrize("backend", ["cad", "nlsat"])
def test_smtlib2_round_trip_and_solving(backend):
    script = """; an exact nonlinear real-arithmetic query
      (set-logic QF_NRA)
      (set-option :produce-models true)
      (declare-fun x () Real)
      (declare-const enabled Bool)
      (assert (let ((x (+ x 1)) (saved x))
        (and (> x 2) (> (^ saved 2) 2) (<= (* saved saved) 3))))
      (assert (=> enabled (xor false (not false))))
      (assert enabled)
      (check-sat)
      (get-model)
    """
    parsed = verify.parse_smtlib2(script)
    assert parsed.logic == "QF_NRA"
    assert parsed.declarations == {"x": "Real", "enabled": "Bool"}
    assert parsed.check_sat and parsed.include_get_model
    exported = verify.export_smtlib2(parsed.assertions, include_get_model=True)
    assert "(declare-const x Real)" in exported
    assert "(declare-const enabled Bool)" in exported
    assert exported.rstrip().endswith("(get-model)")

    solver = verify.SmtSolver(backend=backend)
    for text in (script, exported):
        result = solver.solve_smtlib2(text)
        assert result.is_sat and result.model is not None
        assert all(result.model.satisfies(formula) for formula in parsed.assertions)
        assert result.model.proposition("enabled") is True


@pytest.mark.parametrize("backend", ["cad", "nlsat"])
def test_smtlib2_exact_linear_rationals_and_distinct(backend):
    expressions = (
        formula for formula in (verify.Le("x", Fraction(-1, 3)), verify.Ge("x", Fraction(-1, 3)))
    )
    exported = verify.export_smtlib2(expressions, logic="QF_LRA")
    assert "(get-model)" not in exported
    solver = verify.SmtSolver(backend=backend)
    assert solver.solve_smtlib2(exported).is_sat

    contradictory = exported.replace(
        "(check-sat)", "(assert (distinct x (/ (- 1) 3)))\n(check-sat)"
    )
    assert solver.solve_smtlib2(contradictory).is_unsat


def test_smtlib2_rejects_an_undeclared_name():
    with pytest.raises(ValueError):
        verify.parse_smtlib2("(set-logic QF_NRA) (assert (> missing 0)) (check-sat)")


def test_mps_round_trip_retains_bounds_objective_offset_and_sparse_rows():
    variables = [
        ("X", 2.0, None, 4.0),
        ("Y", -3.0, 0.0, None),
        ("Z", 0.0, None, None),
        ("W", 0.0, -2.0, -2.0),
        ("UNUSED", 0.0, 0.0, None),
    ]
    constraints: list[tuple[str, Literal["L", "E", "G"], float, list[tuple[int, float]]]] = [
        ("CAP", "L", 4.25, [(0, 1.0), (1, 2.5)]),
        ("FLOW", "E", 0.0, [(1, 1.0), (2, 1.0)]),
        ("NEED", "G", -1.5, [(2, 0.25), (3, -1.0)]),
    ]
    model = ad.MpsLinearProgram("SCIP_EXAMPLE", variables, constraints, "COST", -4.5)
    text = ad.export_mps(model)
    for section in ("NAME", "ROWS", "COLUMNS", "RHS", "BOUNDS", "ENDATA"):
        assert any(line.startswith(section) for line in text.splitlines())
    imported = ad.parse_mps(text)
    assert imported.name == "SCIP_EXAMPLE"
    assert imported.objective_name == "COST"
    assert imported.objective_offset == -4.5
    assert imported.variables == variables
    assert imported.constraints == constraints
    assert ad.export_mps(imported) == text


def test_mps_rejects_unknown_row_sense():
    with pytest.raises(ValueError, match="row sense"):
        ad.MpsLinearProgram("LP", [("X", 1.0, 0.0, None)], [("ROW", "N", 0.0, [])])  # ty: ignore[invalid-argument-type]


@pytest.fixture
def hs71():
    return ad.NlpProblem(
        ["a", "b", "c", "d"],
        "a*d*(a+b+c)+c",
        equalities=["a^2+b^2+c^2+d^2-40"],
        inequalities=["25-a*b*c*d"],
    )


def _hs71_objective(x):
    a, b, c, d = x
    return a * d * (a + b + c) + c


def _hs71_constraints(x):
    return np.array([x @ x - 40, 25 - np.prod(x)])


def _central_jacobian(function, x, step=1e-5):
    shifts = np.eye(len(x)) * step
    return np.stack([(function(x + h) - function(x - h)) / (2 * step) for h in shifts], axis=-1)


def _central_hessian(function, x, step=2e-4):
    shifts = np.eye(len(x)) * step
    return np.array(
        [
            [
                (
                    function(x + h + k)
                    - function(x + h - k)
                    - function(x - h + k)
                    + function(x - h - k)
                )
                / (4 * step**2)
                for k in shifts
            ]
            for h in shifts
        ]
    )


def test_hs71_numeric_derivatives_in_csr_and_coo(hs71):
    evaluator = hs71.compile_numeric()
    x = np.array([1.2, 4.4, 3.3, 1.7])
    expected_j = _central_jacobian(_hs71_constraints, x)
    assert evaluator.objective(x) == pytest.approx(_hs71_objective(x))
    assert evaluator.gradient(x) == pytest.approx(_central_jacobian(_hs71_objective, x))
    assert evaluator.constraints(x) == pytest.approx(_hs71_constraints(x))

    values, rows, cols, shape = evaluator.jacobian_coo(x)
    assert shape == evaluator.shape == (2, 4)
    assert (rows, cols) == ([0] * 4 + [1] * 4, list(range(4)) * 2)
    assert values == pytest.approx(expected_j[rows, cols])
    assert evaluator.jacobian_csr(x) == (values, cols, [0, 4, 8], shape)

    lagrange, obj_factor = np.array([0.6, -1.7]), 0.75

    def lagrangian(x):
        return obj_factor * _hs71_objective(x) + lagrange @ _hs71_constraints(x)

    expected_h = _central_hessian(lagrangian, x)
    values, rows, cols, shape = evaluator.hessian_coo(x, lagrange, obj_factor)
    assert shape == (4, 4)
    assert list(zip(rows, cols)) == [(i, j) for i in range(4) for j in range(i + 1)]
    assert values == pytest.approx(expected_h[rows, cols], abs=4e-6)


def test_sparse_matrix_compiler_retains_empty_rows_and_structural_zeros():
    matrix = ad.sparse_jacobian(["x*z", 0, "p*y"], ["x", "y", "z"])
    compiled = matrix.compile_numeric(["x", "y", "z"], parameters={"p": 5})
    assert compiled.values([0, 7, 2]) == [2.0, 0.0, 5.0]
    assert compiled.evaluate_coo([0, 7, 2]) == ([2.0, 0.0, 5.0], [0, 0, 2], [0, 2, 1], (3, 3))
    assert compiled.evaluate_csr([0, 7, 2]) == ([2.0, 0.0, 5.0], [0, 2, 1], [0, 2, 2, 3], (3, 3))
    with pytest.raises(ValueError, match="length 2; expected 3"):
        compiled.evaluate_csr([0, 7])


def test_ipopt_adapter_callback_contract(hs71):
    adapter = ad.IpoptProblemAdapter(hs71)
    evaluator = hs71.compile_numeric()
    x = np.array([1.5, 4.0, 3.1, 2.7])
    lagrange = np.array([0.6, -1.3])
    assert adapter.objective(x) == evaluator.objective(x)
    assert adapter.gradient(x) == evaluator.gradient(x)
    assert adapter.constraints(x) == evaluator.constraints(x)
    values, rows, cols, _ = evaluator.jacobian_coo(x)
    assert adapter.jacobianstructure() == (rows, cols)
    assert adapter.jacobian(x) == values
    values, rows, cols, _ = evaluator.hessian_coo(x, lagrange, 0.3)
    assert adapter.hessianstructure() == (rows, cols)
    assert adapter.hessian(x, lagrange, 0.3) == values
    assert adapter.hessian(x, [0.0, 0.0], 0.0) == [0.0] * len(values)
    with pytest.raises(ValueError, match="constraint multipliers has length"):
        adapter.hessian(x, [0.6], 1.0)


def test_ipopt_scipy_csr_helper(hs71):
    scipy_sparse = pytest.importorskip("scipy.sparse")
    x = np.array([1.5, 4.0, 3.1, 2.7])
    csr = ad.IpoptProblemAdapter(hs71).scipy_jacobian_csr(x)
    assert isinstance(csr, scipy_sparse.csr_matrix)
    assert csr.toarray() == pytest.approx(_central_jacobian(_hs71_constraints, x))
