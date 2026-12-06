"""M4 core attributes, AST inspection, and composable transformer bindings."""

from __future__ import annotations

import pytest
import symrs

x = symrs.S("x")
y = symrs.S("y")
z = symrs.S("z")


def function(name: str, *args):
    return symrs.func(name, *args)


# ---------------------------------------------------------------------------
# AST inspection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("1/2", symrs.AtomType.Num),
        ("x", symrs.AtomType.Var),
        ("x + y", symrs.AtomType.Add),
        ("x*y", symrs.AtomType.Mul),
        ("x^3", symrs.AtomType.Pow),
        ("f(x)", symrs.AtomType.Fn),
    ],
)
def test_atom_type_classifies_each_node_kind(source, expected) -> None:
    expression = symrs.E(source)
    assert expression.get_type() == expected
    assert expression.atom_type == expected


def test_expr_len_index_and_iteration_follow_ast_children() -> None:
    total = x + y
    assert len(total) == 2
    assert list(total) == [x, y]
    assert total[0] == x
    assert total[1] == y
    assert total[-1] == y

    power = x**3
    assert len(power) == 2
    assert power[0] == x
    assert power[1] == symrs.integer(3)
    assert list(power) == [x, symrs.integer(3)]

    application = function("f", x, y)
    assert len(application) == 2
    assert list(application) == [x, y]
    assert application[-1] == y

    for leaf in (x, symrs.integer(5), symrs.rational(2, 3)):
        assert len(leaf) == 0
        assert list(leaf) == []

    with pytest.raises(IndexError):
        total[2]


# ---------------------------------------------------------------------------
# Symbol attributes and registries
# ---------------------------------------------------------------------------


def test_registry_symmetric_and_antisymmetric_canonicalization() -> None:
    registry = symrs.SymbolRegistry()
    registry.register("fs", symmetric=True)
    assert registry.canonicalize(function("fs", y, x)) == function("fs", x, y)

    registry.register("fa", antisymmetric=True)
    flipped = registry.canonicalize(function("fa", y, x))
    assert flipped == -function("fa", x, y)
    assert registry.canonicalize(function("fa", x, x)) == symrs.integer(0)


def test_registry_flat_linear_scalar_and_cyclesymmetric_flags() -> None:
    registry = symrs.SymbolRegistry()
    registry.register("ff", flat=True)
    nested = function("ff", function("ff", x, y), z)
    assert registry.canonicalize(nested) == function("ff", x, y, z)

    registry.register("fl", linear=True)
    assert registry.canonicalize(function("fl", x + y)) == (
        function("fl", x) + function("fl", y)
    )
    assert registry.canonicalize(function("fl", symrs.integer(2) * x)) == (
        symrs.integer(2) * function("fl", x)
    )

    registry.register("fc", cyclesymmetric=True)
    assert registry.canonicalize(function("fc", z, x, y)) == function("fc", x, y, z)

    registry.register("s", scalar=True)
    scalar = symrs.S("s")
    assert registry.canonicalize(function("fl", scalar * x)) == scalar * function("fl", x)


def test_registry_tags_aliases_and_namespaces() -> None:
    registry = symrs.SymbolRegistry()
    registry.register(
        "parameter", real=True, tags=["kinematic"], aliases=["p"],
    )
    assert registry.has_tag("parameter", "kinematic")
    assert registry.has_tag("p", "kinematic")
    assert registry.canonical_name("p") == "parameter"
    assert registry.attributes("p").contains("real")
    assert len(registry.attributes("p")) == 1
    assert len(registry) == 1

    registry.alias("q", "parameter")
    assert registry.canonical_name("q") == "parameter"

    namespaced = symrs.SymbolRegistry(["physics"])
    namespaced.register("mass", positive=True)
    assert namespaced.default_namespace == "physics"
    assert namespaced.canonical_name("mass") == "physics::mass"
    assert namespaced.canonicalize(symrs.E("mass")) == symrs.S("physics::mass")

    namespaced.add_default_namespace("math")
    assert namespaced.default_namespaces == ["physics", "math"]
    namespaced.clear_default_namespace()
    assert namespaced.default_namespace is None


def test_registry_attributes_from_iterables_and_repr() -> None:
    registry = symrs.SymbolRegistry()
    registry.register("tensor", ["symmetric", "linear"])
    assert registry.attributes("tensor").contains("symmetric")
    assert registry.attributes("tensor").contains("linear")
    assert "SymbolRegistry" in repr(registry)
    assert "SymbolAttributes" in repr(registry.attributes("tensor"))


# ---------------------------------------------------------------------------
# Composable transformers
# ---------------------------------------------------------------------------


def test_transformer_expand_apply_and_call() -> None:
    pipeline = symrs.Transformer().expand()
    source = (x + y) * (x - y)
    assert pipeline.apply(source) == symrs.E("x^2 - y^2")
    assert pipeline(source) == pipeline.apply(source)
    assert pipeline.apply(x + y) == x + y


def test_transformer_fluent_chain_preserves_step_order() -> None:
    pipeline = symrs.Transformer().expand().replace(x, z)
    source = (x + y) * (x - y)
    assert pipeline.apply(source) == symrs.E("z^2 - y^2")
    # A discarded expand step would leave the unexpanded product behind.
    assert pipeline.apply(source) != symrs.Transformer().replace(x, z).apply(source)


def test_transformer_replace_supports_wildcards() -> None:
    wildcard = symrs.S("u_")
    pipeline = symrs.Transformer().replace(
        function("f", wildcard), function("g", wildcard)
    )
    assert pipeline.apply(function("f", x) + y) == function("g", x) + y


def test_transformer_replace_multiple_is_simultaneous() -> None:
    pipeline = symrs.Transformer().replace_multiple({x: y, y: z})
    assert pipeline.apply(x + y) == y + z
    assert pipeline.apply(y + z) == z + z

    assert (x + y).replace_multiple({x: y, y: z}) == y + z
    assert (x * y).replace_multiple({x: y, y: z}) == y * z


def test_transformer_canonicalize_uses_registry_snapshot() -> None:
    registry = symrs.SymbolRegistry()
    registry.register("fs", symmetric=True)
    pipeline = symrs.Transformer().canonicalize(registry)
    assert pipeline.apply(function("fs", y, x)) == function("fs", x, y)

    alias = symrs.Transformer().canonicalize_attributes(registry)
    assert alias.apply(function("fs", z, x)) == function("fs", x, z)


def test_transformer_repeat_is_iteration_bounded() -> None:
    grow = symrs.Transformer().replace(x, x + y)
    assert grow.repeat(1).apply(x) == x + y
    assert grow.repeat(3).apply(x) == x + 3 * y


def test_transformer_map_terms_is_deterministic_over_parallel_threshold() -> None:
    terms = [symrs.integer(index) * x for index in range(1, 129)]
    source = sum(terms, symrs.integer(0))
    pipeline = symrs.Transformer().map_terms(symrs.Transformer().replace(x, y))
    result = pipeline.apply(source)
    expected = sum(
        (symrs.integer(index) * y for index in range(1, 129)),
        symrs.integer(0),
    )
    assert result == expected
    assert pipeline.apply(x) == y


def test_transformer_if_then_accepts_values_patterns_and_callables() -> None:
    replace_x = symrs.Transformer().replace(x, y)
    contains = symrs.Transformer().if_then(x, replace_x)
    assert contains.apply(x + 1) == y + 1
    assert contains.apply(z) == z

    pattern = function("f", symrs.S("u_"))
    assert symrs.Transformer().if_then(pattern, replace_x).apply(function("f", x)) == function(
        "f", y
    )

    predicate = symrs.Transformer().if_then(
        lambda expression: expression.get_type() == symrs.AtomType.Add,
        replace_x,
    )
    assert predicate.apply(x + 1) == y + 1
    assert predicate.apply(x) == x


def test_transformer_if_changed_only_runs_followup_on_change() -> None:
    pipeline = symrs.Transformer().replace(x, y).if_changed(
        symrs.Transformer().replace(y, z)
    )
    assert pipeline.apply(x) == z
    assert pipeline.apply(z) == z


def test_transformer_seq_then_and_pipe_composition() -> None:
    first = symrs.Transformer().replace(x, y)
    second = symrs.Transformer().replace(y, z)
    assert symrs.Transformer.seq([first, second]).apply(x) == z
    assert first.then(second).apply(x) == z
    assert (first | second).apply(x) == z


def test_transformer_alias_and_repr() -> None:
    assert symrs.T is symrs.Transformer
    assert repr(symrs.Transformer()) == "Transformer()"


# ---------------------------------------------------------------------------
# Expression-level pattern matching
# ---------------------------------------------------------------------------


def test_expr_match_all_reports_occurrences_and_bindings() -> None:
    pattern = function("f", symrs.S("u_"))
    subject = function("f", x) + function("f", y)
    matches = subject.match_all(pattern)
    assert len(matches) == 2
    assert {str(match["bindings"]["u_"]) for match in matches} == {"x", "y"}
    assert {str(match["u_"]) for match in matches} == {"x", "y"}
    assert all(match["expression"].get_type() == symrs.AtomType.Fn for match in matches)
    assert all(isinstance(match["path"], tuple) for match in matches)


def test_expr_match_all_visits_nested_wildcards_in_order() -> None:
    wildcard = symrs.S("w_")
    matches = (x + y).match_all(wildcard)
    assert [match["path"] for match in matches] == [(), (0,), (1,)]
    assert [str(match["expression"]) for match in matches] == ["x + y", "x", "y"]
    assert [str(match["w_"]) for match in matches] == ["x + y", "x", "y"]
