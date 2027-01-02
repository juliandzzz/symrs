"""Python contracts for the exact IBP cache and symbolic recurrences."""

from fractions import Fraction
from pathlib import Path

import pytest
from symrs import S, Symbol, hep, integer, rational


@pytest.fixture
def tadpole() -> hep.IntegralFamily:
    return hep.IntegralFamily.massive_tadpole(Symbol("m2"))


def test_cache_shares_symmetry_images_but_not_specializations(tmp_path: Path) -> None:
    family = hep.IntegralFamily.equal_mass_bubble(Fraction(2, 3), Fraction(7, 5))
    cache = hep.IbpReductionCache()
    dotted, swapped = (2, 1), (1, 2)
    specialization = {"d": 7}

    assert cache.is_empty()
    assert cache.lookup(family, dotted, specialization=specialization) is None
    cold = cache.reduce_with_cache(
        family,
        [dotted],
        bounds=(2, 0),
        modular=True,
        primes=2,
        specialization=specialization,
    )
    assert cold["stats"] == {
        "hits": 0,
        "recurrence_hits": 0,
        "misses": 1,
        "laporta_targets": 1,
    }
    assert len(cache) == 1

    path = tmp_path / "bubble.ibp"
    cache.save(path)
    loaded = hep.IbpReductionCache.load(path)
    recreated = hep.IntegralFamily.equal_mass_bubble(Fraction(2, 3), Fraction(7, 5))
    warm = loaded.reduce_with_cache(recreated, [swapped], specialization=specialization)
    assert warm["stats"] == {
        "hits": 1,
        "recurrence_hits": 0,
        "misses": 0,
        "laporta_targets": 0,
    }
    assert warm["masters"] == cold["masters"]
    assert warm["solutions"] == {swapped: cold["solutions"][dotted]}
    assert (
        loaded.lookup(family, swapped, specialization=specialization)
        == cold["solutions"][dotted]
    )
    assert loaded.lookup(family, swapped, specialization={"d": 9}) is None
    different = hep.IntegralFamily.equal_mass_bubble(Fraction(5, 3), Fraction(7, 5))
    assert loaded.lookup(different, swapped, specialization=specialization) is None


def test_symbolic_template_owns_family_and_specializes_exactly() -> None:
    (template,) = hep.IntegralFamily.massive_tadpole(Symbol("m2")).symbolic_templates()
    (index,) = template.index_symbols
    d, m2 = S("d", "m2")
    assert isinstance(template, hep.SymbolicIbpTemplate)
    assert index == S("a_1")

    terms = template.terms
    relation = template.specialize((3,))
    assert set(terms) == {(0,), (1,)}
    assert set(relation) == {(3,), (4,)}
    assert (
        terms[(0,)].subs({index: 3, d: 10})
        == relation[(3,)].subs({d: 10})
        == integer(4)
    )
    assert (
        terms[(1,)].subs({index: 3, m2: 2})
        == relation[(4,)].subs({m2: 2})
        == integer(-12)
    )


def test_saved_rule_applies_after_reload_to_unseen_targets(
    tadpole: hep.IntegralFamily, tmp_path: Path
) -> None:
    rule = tadpole.recurrence([(2, 4)], [(-1,)])
    assert isinstance(rule, hep.SymbolicIbpRule)
    assert rule.pattern == [(2, 4)]
    assert rule.apply(tadpole, (5,)) is None
    d, m2 = S("d", "m2")
    relation = rule.apply(tadpole, (3,))
    assert relation is not None and set(relation) == {(2,)}
    assert relation[(2,)].subs({d: 10, m2: 3}).eval_f64({}) == 0.5

    cache = hep.IbpReductionCache()
    cache.insert_rule(tadpole, rule)
    assert cache.is_empty()  # Rules are not counted as stored expansions.
    path = tmp_path / "rules.ibp"
    cache.save(path)
    loaded = hep.IbpReductionCache.load(path)
    assert loaded.lookup(tadpole, (3,), specialization={"m2": 3, "d": 10}) is None

    result = loaded.reduce_with_cache(
        tadpole, [(3,), (4,)], bounds=(1, 0), specialization={"m2": 3, "d": 10}
    )
    assert result["stats"] == {
        "hits": 0,
        "recurrence_hits": 2,
        "misses": 0,
        "laporta_targets": 1,
    }
    assert result["masters"] == [(1,)]
    assert result["solutions"] == {
        (3,): {(1,): rational(2, 3)},
        (4,): {(1,): rational(4, 27)},
    }


def test_cache_imports_certified_result_under_its_original_key(
    tadpole: hep.IntegralFamily,
) -> None:
    specialization = {"m2": Fraction(2, 3), "d": 7}
    result = tadpole.reduce_result(
        [(2,)], bounds=(1, 0), modular=False, specialization=specialization
    )
    assert isinstance(result, hep.IbpReductionResult)
    assert result.masters == [(1,)]
    assert result.solutions == {(2,): {(1,): rational(15, 4)}}

    cache = hep.IbpReductionCache()
    cache.insert_reduction_result(result)
    assert (
        cache.lookup(tadpole, (2,), specialization=specialization)
        == result.solutions[(2,)]
    )
    assert cache.lookup(tadpole, (2,)) is None


def test_cache_insert_validates_descent_and_arity(tadpole: hep.IntegralFamily) -> None:
    cache = hep.IbpReductionCache()
    cache.insert(
        tadpole,
        (2,),
        {(1,): Fraction(15, 4)},
        specialization={"m2": Fraction(2, 3), "d": 7},
    )
    assert cache.lookup(
        tadpole, (2,), specialization={"m2": Fraction(2, 3), "d": 7}
    ) == {
        (1,): rational(15, 4),
    }
    with pytest.raises(ValueError, match="strictly descending"):
        cache.insert(tadpole, (2,), {(3,): 1})
    with pytest.raises(ValueError):
        cache.lookup(tadpole, (1, 1))
    assert len(cache) == 1


def test_cache_distinguishes_known_zero_from_missing_entries() -> None:
    family = hep.IntegralFamily.massless_tadpole()
    cache = hep.IbpReductionCache()
    assert cache.lookup(family, (2,)) == {}
    assert len(cache) == 0


def test_cache_load_rejects_malformed_files(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.ibp"
    path.write_bytes(b"not an IBP cache")
    with pytest.raises(ValueError):
        hep.IbpReductionCache.load(path)
