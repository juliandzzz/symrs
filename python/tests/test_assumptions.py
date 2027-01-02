"""Differential and transactional checks for local symbol declarations."""

import pytest
import symrs as sr


@pytest.mark.parametrize("flags", [
    {"positive": True},
    {"negative": True},
    {"nonnegative": True},
    {"nonpositive": True},
    {"real": True},
    {"integer": True},
    {"nonzero": True, "real": True},
    {"real": False},
    {"positive": False},
])
def test_declared_facts_match_sympy(flags):
    sympy = pytest.importorskip("sympy")
    x = sr.Symbol("x", **flags)
    sx = sympy.Symbol("x", **flags)
    environment = sr.Assumptions()
    assert x.assumptions == flags
    assert sr.to_sympy(x + 2) == sx + 2
    assert sr.to_sympy(sr.from_sympy(sx + 2)) == sx + 2
    for name in ("positive", "negative", "nonnegative", "nonpositive", "real", "nonzero", "integer"):
        assert environment.ask(name, x) is getattr(sx, f"is_{name}")


@pytest.mark.parametrize("flags", [{"positive": True}, {"negative": True}, {"real": True}])
def test_square_root_simplifies_at_nested_positions(flags):
    sympy = pytest.importorskip("sympy")
    x = sr.S("x", **flags)
    expr = 3 + sr.sqrt(x**2)
    result = sr.simplify(expr)
    sx = sympy.Symbol("x", **flags)
    assert sr.to_sympy(result) == 3 + sympy.sqrt(sx**2)
    if "real" in flags:
        assert any(term.function_name() == "Abs" for term in result.operands())
    else:
        assert all(term.kind() != "rational_pow" for term in result.operands())


def test_nonzero_alone_does_not_exclude_complex_values():
    facts = sr.Assumptions()
    x = sr.S("x", nonzero=True)
    assert facts.ask("nonzero", x) is True
    assert facts.ask("real", x) is None


def test_assumptions_are_scoped_and_contradictions_are_transactional():
    x, y = sr.S("x", "y")
    a = sr.Assumptions()
    assert a.decide("positive", x) is None
    a.equal(x, y)
    a.positive(y)
    assert a.ask("equal", x, y) is True
    assert a.ask("not_equal", x, 0) is True
    assert a.ask("positive", x) is True
    assert a.ask("nonpositive", x) is False
    with pytest.raises(ValueError):
        a.negative(x)
    assert a.ask("positive", x) is True
    assert sr.sqrt(x**2).simplify(assumptions=a).name == "x"
    assert sr.sqrt(x**2).simplify().kind() == "rational_pow"
    assert sr.Assumptions().ask("positive", x) is None


def test_nonpositive_and_inequality_facts_select_negative_branch():
    sympy = pytest.importorskip("sympy")
    x = sr.S("x")
    a = sr.Assumptions()
    a.nonpositive(x)
    a.not_equal(x, 0)
    assert a.ask("negative", x) is True
    assert sr.to_sympy(sr.simplify(sr.sqrt(x**2), assumptions=a)) == -sympy.Symbol("x")


def test_symbol_assumptions_reject_invalid_keywords_and_conflicts():
    with pytest.raises(TypeError):
        sr.S("x", even=True)
    with pytest.raises(TypeError):
        sr.S("x", positive="yes")
    with pytest.raises(ValueError):
        sr.S("x", positive=True, nonpositive=True)
    with pytest.raises(ValueError):
        sr.S("x", real=False, integer=True)
    with pytest.raises(ValueError):
        sr.Assumptions().negative(sr.S("x", positive=True))


def test_symbol_tuple_shares_declarations_without_global_state():
    x, y = sr.S("x", "y", integer=True, nonzero=True)
    assert x.assumptions == y.assumptions == {"integer": True, "nonzero": True}
    assert sr.S("x").assumptions == {}
    assert sr.Assumptions().decide("integer", 3) is True
    assert sr.Assumptions().decide("integer", sr.rational(1, 2)) is False

def test_nonreal_declaration_never_selects_a_real_square_root_branch():
    z = sr.S("z", real=False)
    a = sr.Assumptions()
    assert a.ask("real", z) is False
    assert a.ask("nonnegative", z**2) is None
    assert sr.sqrt((z**2 + 1)**2).simplify().kind() == "rational_pow"
    assert a.ask("real", sr.I) is False
    with pytest.raises(ValueError):
        a.positive(z)

def test_false_declaration_conflicts_with_external_sign_fact():
    x = sr.S("x")
    a = sr.Assumptions()
    a.positive(x)
    with pytest.raises(ValueError):
        a.ask("positive", sr.S("x", positive=False))
