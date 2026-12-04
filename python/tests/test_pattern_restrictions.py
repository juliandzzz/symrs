"""Pattern restrictions, match/replace iterators, and optional wildcards."""

from __future__ import annotations

import pytest
import symrs

x = symrs.S("x")
y = symrs.S("y")
z = symrs.S("z")


def function(name: str, *args):
    return symrs.func(name, *args)


def strings(matches, wildcard):
    return [str(match[wildcard]) for match in matches]


# ---------------------------------------------------------------------------
# Wildcard restrictions
# ---------------------------------------------------------------------------


def test_req_len_restricts_by_wildcard_length() -> None:
    wildcard = symrs.S("length_")
    matches = list((x + y).match(wildcard, cond=wildcard.req_len(2)))
    assert strings(matches, wildcard) == [str(x + y)]

    matches = list((x + y).match(wildcard, cond=wildcard.req_len(1)))
    assert strings(matches, wildcard) == [str(x + y), "x", "y"]

    matches = list((x + y).match(wildcard, cond=wildcard.req_len(1, 1)))
    assert strings(matches, wildcard) == ["x", "y"]


def test_req_len_rejects_inverted_bounds() -> None:
    wildcard = symrs.S("bounds_")
    with pytest.raises(ValueError):
        wildcard.req_len(3, 1)


def test_req_type_filters_by_atom_type() -> None:
    wildcard = symrs.S("typed_")
    matches = list((x + y).match(wildcard, cond=wildcard.req_type(symrs.AtomType.Var)))
    assert strings(matches, wildcard) == ["x", "y"]

    sums = list((x + y).match(wildcard, cond=wildcard.req_type(symrs.AtomType.Add)))
    assert strings(sums, wildcard) == [str(x + y)]


def test_req_tag_uses_registered_symbol_tags() -> None:
    tagged = symrs.S("tagged", tags=["parameter"])
    wildcard = symrs.S("tagged_")
    subject = function("f", tagged, x)
    matches = list(subject.match(wildcard, cond=wildcard.req_tag("parameter")))
    assert strings(matches, wildcard) == ["tagged"]


def test_ordered_restrictions() -> None:
    wildcard = symrs.S("ordered_")
    subject = function("f", 2, 3)
    assert subject.replace(wildcard, 0, wildcard.req_lt(3)) == function("f", 0, 3)
    assert subject.replace(wildcard, 0, wildcard.req_le(2)) == function("f", 0, 3)
    assert subject.replace(wildcard, 0, wildcard.req_gt(2)) == function("f", 2, 0)
    assert subject.replace(wildcard, 0, wildcard.req_ge(3)) == function("f", 2, 0)


def test_ordered_restrictions_require_rational_values() -> None:
    wildcard = symrs.S("rational_")
    subject = function("f", 1)
    assert subject.replace(wildcard, 0, wildcard.req_lt(3)) == function("f", 0)


def test_req_callback_and_cmp_operator() -> None:
    wildcard = symrs.S("callback_")
    subject = function("f", 2, 3)
    assert subject.replace(wildcard, 0, wildcard.req(lambda value: value == 3)) == function(
        "f", 2, 0
    )

    left = symrs.S("left_")
    right = symrs.S("right_")
    pair = function("pair", 1, 3)
    pattern = function("pair", left, right)
    assert pair.replace(pattern, 0, left.req_cmp(right, "<")) == 0
    assert pair.replace(pattern, 0, left.req_cmp(right, ">")) == pair


def test_req_cmp_callback() -> None:
    left = symrs.S("comparison_left_")
    right = symrs.S("comparison_right_")
    pair = function("pair", 1, 2)
    pattern = function("pair", left, right)
    assert pair.replace(pattern, 0, left.req_cmp(right, lambda a, b: a != b)) == 0


def test_contains_restriction() -> None:
    wildcard = symrs.S("contains_")
    assert function("f", x).replace(wildcard, 0, wildcard.contains(x)) == 0
    assert function("f", x).replace(wildcard, 0, wildcard.contains(y)) == function("f", x)


def test_eq_and_ne_restrictions() -> None:
    left = symrs.S("equal_left_")
    right = symrs.S("equal_right_")
    pattern = function("pair", left, right)
    assert function("pair", 1, 1).replace(pattern, 0, left.eq(right)) == 0
    assert function("pair", 1, 2).replace(pattern, 0, left.eq(right)) == function(
        "pair", 1, 2
    )
    assert function("pair", 1, 2).replace(pattern, 0, left.ne(right)) == 0


def test_pattern_restriction_req_matches_and_composition() -> None:
    wildcard = symrs.S("restricted_")
    only_two = symrs.PatternRestriction.req_matches(
        lambda match: wildcard in match and match[wildcard] == 2
    )
    assert function("f", 1, 2).replace(wildcard, 0, only_two) == function("f", 1, 0)

    either = wildcard.req_lt(2) | wildcard.req_type(symrs.AtomType.Var)
    matches = list((x + 3).match(wildcard, cond=either))
    assert strings(matches, wildcard) == ["x"]

    both = wildcard.req_type(symrs.AtomType.Var) & wildcard.ne(x)
    matches = list((x + y).match(wildcard, cond=both))
    assert strings(matches, wildcard) == ["y"]

    inverted = ~wildcard.req_type(symrs.AtomType.Var)
    matches = list((x + 2).match(wildcard, cond=inverted))
    assert strings(matches, wildcard) == [str(x + 2), "2"]


def test_req_matches_none_defers_and_rejects() -> None:
    wildcard = symrs.S("deferred_")
    restriction = symrs.PatternRestriction.req_matches(lambda match: None)
    assert (x + y).replace(wildcard, 0, restriction) == x + y


# ---------------------------------------------------------------------------
# Optional wildcards
# ---------------------------------------------------------------------------


def test_opt_matches_missing_additive_and_multiplicative_wildcards() -> None:
    base = symrs.S("base_")
    extra = symrs.S("extra_")
    assert (x + y).replace(base + extra.opt(), 0) == 0
    assert x.replace(base + extra.opt(), 0) == 0
    assert (x * y).replace(base * extra.opt(), 0) == 0
    assert x.replace(base * extra.opt(), 0) == 0


def test_opt_requires_a_wildcard() -> None:
    with pytest.raises(TypeError):
        x.opt()


# ---------------------------------------------------------------------------
# Replacement objects and iteration
# ---------------------------------------------------------------------------


def test_replace_multiple_accepts_replacement_objects() -> None:
    subject = function("g", x, y)
    result = subject.replace_multiple(
        [symrs.Replacement(x, y), symrs.Replacement(y, x)]
    )
    assert result == function("g", y, x)


def test_replace_multiple_repeat_reaches_a_fixed_point() -> None:
    fn = symrs.func
    wildcard = symrs.S("repeat_replace_")
    subject = fn("f", fn("f", x))
    assert subject.replace_multiple([symrs.Replacement(fn("f", wildcard), wildcard)]) == fn(
        "f", x
    )
    assert (
        subject.replace_multiple(
            [symrs.Replacement(fn("f", wildcard), wildcard)], repeat=True
        )
        == x
    )


def test_replace_repeat_reaches_a_fixed_point() -> None:
    fn = symrs.func
    wildcard = symrs.S("repeat_once_")
    subject = fn("f", 3)
    assert subject.replace(
        fn("f", wildcard), fn("f", wildcard - 1), wildcard.req_gt(0)
    ) == fn("f", 2)
    assert (
        subject.replace(
            fn("f", wildcard),
            fn("f", wildcard - 1),
            wildcard.req_gt(0),
            repeat=True,
        )
        == fn("f", 0)
    )


def test_replace_iter_yields_single_site_replacements() -> None:
    first = function("f", 1)
    second = function("f", 2)
    third = function("f", 3)
    subject = first + second + third
    wildcard = symrs.S("replace_iter_")
    results = list(subject.replace_iter(function("f", wildcard), wildcard + 1))
    assert set(results) == {
        symrs.E("2") + second + third,
        first + symrs.E("3") + third,
        first + second + symrs.E("4"),
    }


def test_replace_min_level_and_max_level() -> None:
    fn = symrs.func
    wildcard = symrs.S("level_")
    subject = x + fn("f", 1)
    assert subject.replace(fn("f", wildcard), 0, min_level=1) == x
    assert subject.replace(fn("f", wildcard), 0, max_level=0) == subject


# ---------------------------------------------------------------------------
# Match iteration
# ---------------------------------------------------------------------------


def test_match_is_an_iterator_over_wildcard_bindings() -> None:
    wildcard = symrs.S("match_")
    matches = (x + y).match(wildcard)
    assert iter(matches) is matches
    assert [match[wildcard] for match in matches] == [x + y, x, y]


def test_match_honours_level_bounds() -> None:
    wildcard = symrs.S("bounded_")
    assert [match[wildcard] for match in (x + y).match(wildcard, min_level=1)] == [x, y]
    assert [match[wildcard] for match in (x + y).match(wildcard, max_level=0)] == [x + y]


def test_match_all_remains_compatible() -> None:
    wildcard = symrs.S("compat_")
    matches = (x + y).match_all(wildcard)
    assert [match["path"] for match in matches] == [(), (0,), (1,)]
    assert [str(match["compat_"]) for match in matches] == ["x + y", "x", "y"]


def test_non_greedy_sequence_wildcards() -> None:
    start = symrs.S("start___")
    middle = symrs.S("middle_")
    rest = symrs.S("rest___")
    subject = function("f", 1, 2, 3)
    pattern = function("f", start, middle, rest)
    greedy = next(iter(subject.match(pattern)))
    assert len(greedy[start]) == 2
    assert greedy[middle] == 3
    non_greedy = next(
        iter(subject.match(pattern, non_greedy_wildcards=[start]))
    )
    assert len(non_greedy[start]) == 0
    assert non_greedy[middle] == 1
