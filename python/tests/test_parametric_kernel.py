"""Generic kernels over Q(a) and Q(a,b), with exact specialization checks."""

from __future__ import annotations

from symrs import Expr, Matrix, Q, S


def test_symbolic_kernel_preserves_pivot_guard_on_specialization() -> None:
    a = S("a")
    system = Matrix([[a, 1, 0], [0, a, 1]])
    (column,) = system.nullspace()
    assert column.shape == (3, 1)
    (first,), (second,), (last,) = column.to_list()
    ratio = first / last
    assert ratio.conditions
    for mass in (2, 11):
        assert ratio.subs(a, mass).without_conditions() == Q(1, mass**2)
        assert (second / last).subs(a, mass).without_conditions() == Q(-1, mass)


def test_two_free_coordinates_over_bivariate_field() -> None:
    a, b = S("a", "b")
    rank = 20
    rows = []
    for i in range(rank):
        row: list[int | Expr] = [0] * rank
        row[i] = a + b + i
        row[(i + 1) % rank] = b
        # Each of the two RHS columns is a multiple of the row sum.
        rows.append([*row, (a + 2 * b + i) * a / (1 + b), (a + 2 * b + i) * b**2])
    u, v = Matrix(rows + rows[:3]).nullspace()
    assert (u[rank, 0], u[rank + 1, 0]) == (1, 0)
    assert (v[rank, 0], v[rank + 1, 0]) == (0, 1)
    for i in range(rank):
        assert ((1 + b) * u[i, 0] + a).cancel(conditions=False) == 0
        assert (v[i, 0] + b**2).cancel(conditions=False) == 0
