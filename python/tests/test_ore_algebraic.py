"""Exact algebraic constants in multivariate Ore operators and their quotients."""

import pytest
import symrs as sr
from symrs.holonomic import OreAlgebra


def test_algebraic_constants_reduce_before_operator_comparison() -> None:
    ring = OreAlgebra(["x"], [("differential", "x")])
    root = ring.scalar(sr.sqrt(3))
    imaginary = ring.scalar(sr.I)
    assert root.terms == [([0], sr.sqrt(3))]
    assert (root * root).terms == [([0], sr.E(3))]
    assert (imaginary * imaginary + ring.scalar(1)).is_zero
    assert ((root + imaginary) * (root - imaginary) - ring.scalar(4)).is_zero
    assert (ring.scalar(sr.sqrt(12)) - root - root).is_zero
    cube_root = ring.scalar(sr.E(5) ** sr.Q(1, 3))
    assert (cube_root * cube_root * cube_root - ring.scalar(5)).is_zero
    nested = ring.scalar(sr.sqrt(2 + sr.sqrt(3)))
    assert (nested * nested - root - ring.scalar(2)).is_zero


def test_differential_action_and_localized_annihilator() -> None:
    x = sr.S("x")
    ring = OreAlgebra([x], [("differential", x)])
    d = ring.generator(0)
    a = sr.sqrt(3)
    root = ring.scalar(a)
    assert (d * root - root * d).is_zero
    assert (d * ring.scalar(a * x) - ring.scalar(a * x) * d - root).is_zero
    assert d.apply(a * x**2) == 2 * a * x
    assert (root * d).apply(a * x) == 3
    annihilator = ring.polynomial([([1], x + a), ([0], 1)])
    inverse = 1 / (x + a)
    assert annihilator.apply(inverse).is_zero()
    basis = ring.groebner_basis([annihilator])
    assert basis.rank() == 1
    assert basis.normal_form(d + ring.scalar(inverse)).is_zero
    assert ring.groebner_basis([d - root]).normal_form(d * d - ring.scalar(3)).is_zero


def test_root_binder_and_imaginary_unit_do_not_shadow_user_symbols() -> None:
    t, named_i = sr.symbols("t I")
    ring = OreAlgebra([t, named_i], [("shift", t), ("shift", named_i)])
    alpha = sr.AlgebraicRoot([-1, 1, 0, 1], 0).to_expr()
    root = ring.scalar(alpha)
    assert (root * root * root + root - ring.scalar(1)).is_zero
    assert ring.generator(0).apply(t + alpha) == t + alpha + 1
    difference = ring.generator(1) - ring.scalar(1)
    assert difference.apply(named_i) == 1
    assert difference.apply(sr.I).is_zero()


def test_mixed_ore_actions_fix_algebraic_constants() -> None:
    x, y, q = sr.symbols("x y q")
    ring = OreAlgebra([x, y, q], [("euler", x), ("q_shift", y, q)])
    euler, shift = ring.generator(0), ring.generator(1)
    coefficient = sr.sqrt(2) * x * y
    assert (euler * shift).apply(coefficient) == q * coefficient
    assert (shift * ring.scalar(coefficient) - ring.scalar(q * coefficient) * shift).is_zero
    assert (euler * ring.scalar(coefficient) - ring.scalar(coefficient) * euler).apply(
        1
    ) == coefficient


def test_ore_rejects_nonconstant_radicals_and_undeclared_symbols() -> None:
    x = sr.S("x")
    ring = OreAlgebra([x], [("differential", x)])
    with pytest.raises(ValueError):
        ring.scalar(sr.sqrt(x))
    with pytest.raises(ValueError):
        ring.polynomial([([1], sr.sqrt(2) * sr.S("u"))])
    with pytest.raises(ValueError):
        ring.scalar(sr.sin(x))
    with pytest.raises(ValueError):
        ring.scalar(1 / (sr.sqrt(12) - 2 * sr.sqrt(3)))
