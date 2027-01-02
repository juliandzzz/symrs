"""Exercise symbol-level structure, metadata, and programmable behavior."""

import pytest
from symrs import E, Float, S, Symbol, Transformer, set_namespace


def test_symmetry_attributes_canonicalize_at_application():
    fa = Symbol("m6_antisymmetric", is_antisymmetric=True)
    fs = Symbol("m6_symmetric", is_symmetric=True)
    fc = Symbol("m6_cyclesymmetric", is_cyclesymmetric=True)

    assert fa(2, 1) == -fa(1, 2)
    assert fa(1, 1) == 0
    assert fs(3, 2, 1) == fs(1, 2, 3)
    assert fc(2, 1, 3) == fc(1, 3, 2)
    assert fc(2, 1, 3) != fc(1, 2, 3)


def test_flat_and_linear_applications_use_kernel_attributes():
    a = Symbol("m6_scalar", is_scalar=True)
    x, y, z = S("m6_vec_x", "m6_vec_y", "m6_vec_z")
    dot = Symbol("m6_dot", is_linear=True)
    flat = Symbol("m6_flat", is_flat=True)

    assert dot(a * x + y, z) == a * dot(x, z) + dot(y, z)
    assert flat(x, flat(y, z)) == flat(x, y, z)


def test_assumption_aliases_reuse_three_valued_decisions():
    p = Symbol("m6_pos", is_positive=True)
    i = Symbol("m6_int", is_integer=True)
    r = Symbol("m6_r", is_real=True)

    assert p.is_real() is True
    assert p.is_positive() is True
    assert p.is_nonnegative() is True
    assert i.is_integer() is True
    assert (2 * i + 1).is_integer() is True
    assert r.is_real() is True
    assert Symbol("m6_undecided").is_real() is None
    assert E(-2).is_nonnegative() is False
    assert E("1/2").is_integer() is False


def test_namespace_aliases_and_data_share_qualified_identity():
    previous = set_namespace("m6::scope")
    try:
        original = S("item", aliases=["alt"], tags=["blue", "red"], data={"color": "blue", 7: [42]})
        assert isinstance(original, Symbol)
        alias = Symbol("alt")
        assert original.name == "m6::scope::item"
        assert original == alias == E("alt") == E("m6::scope::item")
        assert alias.get_tags() == ["blue", "red"]
        assert alias(2).get_tags() == ["blue", "red"]
        assert alias(2).get_symbol_data(7) == [42]
        assert original.get_symbol_data("missing") is None
    finally:
        set_namespace(previous)
    assert Symbol("item").name == "item"
    assert E(42).get_tags() == []


def test_transformer_normalizes_symbol_calls_and_parsed_calls():
    zero_call = E("m6_normalize(0)")
    normalization = Transformer().replace(zero_call, E(5))
    f = S("m6_normalize", normalization=normalization)
    assert isinstance(f, Symbol)

    assert f(0) == 5
    assert E("1 + m6_normalize(0)") == 6
    assert f(1) == E("m6_normalize(1)")


def test_new_function_calls_do_not_replay_normalization_on_arguments():
    one, two, three = (E(f"m6_no_replay({index})") for index in (1, 2, 3))
    step = Transformer().replace_multiple([(one, two), (two, three)])
    f = S("m6_no_replay", normalization=step)
    assert isinstance(f, Symbol)
    outer = Symbol("m6_outer")

    assert f(1) == two
    assert outer(f(1)).function_args() == [two]


def test_derivative_callback_obeys_chain_rule_and_argument_index():
    x, y = S("m6_diff_x", "m6_diff_y")
    calls = []

    def partial(expr, index):
        calls.append(index)
        a, b = expr.function_args()
        return (b, a)[index]

    f = S("m6_diff", derivative=partial)
    assert isinstance(f, Symbol)

    assert f(x**2, y).diff(x) == 2 * x * y
    assert f(x**2, y).diff(y) == x**2
    assert f(x, y).diff(x, 2) == 0
    assert calls == [0, 1, 0]
    application = f(x, y)
    assert (application**2).diff(x) == 2 * y * application


def test_series_callback_contributes_its_available_taylor_terms():
    x = Symbol("m6_series_x")
    f = S("m6_series", series=lambda args: (3, 1 + args[0] + args[0]**2))
    assert isinstance(f, Symbol)

    assert f(x).series(x, 1) == 1 + x
    assert (2 * f(x)).series(x, 3) == 2 + 2 * x + 2 * x**2


def test_constant_callback_receives_numeric_arguments_and_precision():
    seen = []

    def constant(args, prec):
        seen.append((args, prec))
        return Float("1.234567890123456789")

    f = S("m6_constant", eval={"constant": constant})
    assert isinstance(f, Symbol)

    assert float(Float(f, 30)) == pytest.approx(1.234567890123456789)
    assert float(Float(f(2) + 1, 30)) == pytest.approx(2.234567890123456789)
    assert seen == [((), 30), ((Float("2"),), 30)]


def test_symbol_callback_exception_reaches_the_caller_unchanged():
    def bad_print(expr, *, mode):
        raise RuntimeError("printing failed")

    f = S("m6_bad_print", print=bad_print)
    assert isinstance(f, Symbol)
    with pytest.raises(RuntimeError, match="printing failed"):
        f(1).to_latex()


def test_constant_registration_requires_a_callable():
    with pytest.raises(TypeError, match="constant must be callable"):
        S("m6_bad_constant", eval={"constant": None})  # ty: ignore[invalid-argument-type]
