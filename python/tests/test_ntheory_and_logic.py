"""Python boundary coverage for number theory and symbolic logic."""

from fractions import Fraction

import pytest
import symrs
from symrs import Expr, Symbol, logic, ntheory


def test_primality_and_strict_prime_neighbors():
    mersenne = (1 << 127) - 1
    assert ntheory.is_prime(mersenne)
    assert not ntheory.is_prime(mersenne * mersenne)
    assert not ntheory.is_prime(1)
    assert ntheory.next_prime(0) == 2
    assert ntheory.next_prime(13) == 17
    assert ntheory.prev_prime(13) == 11
    assert ntheory.prev_prime(2) is None
    with pytest.raises(TypeError):
        ntheory.is_prime(13.0)  # ty: ignore[invalid-argument-type]


def test_sieve_and_prime_count_are_inclusive():
    assert ntheory.sieve_primes(1) == []
    assert ntheory.sieve_primes(19) == [2, 3, 5, 7, 11, 13, 17, 19]
    assert ntheory.prime_pi(19) == 8
    assert ntheory.prime_pi(100_000) == 9_592
    with pytest.raises(OverflowError):
        ntheory.sieve_primes(1 << 64)


def test_factorization_and_multiplicative_functions():
    large = (1 << 80) * 3**41
    factors = ntheory.factor_int(large)
    assert list(factors.items()) == [(2, 80), (3, 41)]
    assert ntheory.factor_int(0) == {0: 1}
    assert ntheory.factor_int(1) == {}
    assert ntheory.divisors(0) == []
    assert ntheory.divisors(12) == [1, 2, 3, 4, 6, 12]
    assert ntheory.totient(large) == (1 << 80) * 3**40
    assert ntheory.mobius(30) == -1
    assert ntheory.mobius(12) == 0
    assert ntheory.mobius(1) == 1


@pytest.mark.parametrize("multiplicity", [0, 1, 12])
def test_batch_factorization_preserves_input_order(multiplicity):
    values = (21, 256, 1, 0) * multiplicity
    expected = [{3: 1, 7: 1}, {2: 8}, {}, {0: 1}] * multiplicity
    assert ntheory.factor_int_batch(values) == expected


@pytest.mark.parametrize("operation", [ntheory.totient, ntheory.mobius])
def test_positive_only_multiplicative_functions_reject_zero(operation):
    with pytest.raises(ValueError, match="positive"):
        operation(0)


def test_crt_and_mod_inverse_preserve_signed_and_wide_integers():
    assert ntheory.crt([(-1, 6), (3, 8)]) == (11, 24)
    assert ntheory.crt([(1, 6), (2, 8)]) is None
    assert ntheory.crt([(1, -3)]) is None
    assert ntheory.crt([]) == (0, 1)
    modulus = 1 << 130
    assert ntheory.crt([(-1, modulus), (-1, 3)]) == (3 * modulus - 1, 3 * modulus)
    assert ntheory.mod_inverse(-1, modulus) == modulus - 1
    assert ntheory.mod_inverse(0, 1) == 0
    assert ntheory.mod_inverse(2, 4) is None


def test_modular_roots_and_discrete_log():
    root = ntheory.sqrt_mod(16, 105)
    assert root is not None
    assert 0 <= root < 105 and root**2 % 105 == 16
    assert ntheory.sqrt_mod(2, 9) is None
    assert ntheory.primitive_root(17) == 3
    assert ntheory.primitive_root(8) is None
    assert ntheory.discrete_log(pow(3, 13, 17), 3, 17) == 13
    assert ntheory.discrete_log(3, 4, 17) is None


def test_continued_fraction_accepts_only_exact_rationals():
    assert ntheory.continued_fraction(Fraction(415, 93)) == [4, 2, 6, 7]
    assert ntheory.continued_fraction(Fraction(-5, 3)) == [-2, 3]
    assert ntheory.continued_fraction(1 << 120) == [1 << 120]
    assert ntheory.continued_fraction(symrs.sqrt(2)) == [1, [2]]
    with pytest.raises(TypeError, match=r"exact symbolic operand"):
        ntheory.continued_fraction(1.5)  # ty: ignore[no-matching-overload]


def test_diophantine_linear_returns_an_affine_integer_lattice():
    result = ntheory.diophantine_linear(-14, 21, 35)
    assert result is not None
    (x, y), [(dx, dy)] = result
    assert -14 * x + 21 * y == 35
    assert (dx, dy) == (3, 2)
    assert ntheory.diophantine_linear(0, 0, 0) == ((0, 0), [(1, 0), (0, 1)])
    assert ntheory.diophantine_linear(2, 4, 1) is None


def test_diophantine_pell_returns_the_fundamental_positive_pair():
    assert ntheory.diophantine_pell(61) == (1_766_319_049, 226_153_980)
    assert ntheory.diophantine_pell(49) is None


def test_resultant_and_discriminant_preserve_polynomial_parameters():
    x, a, b = map(Symbol, ("x", "a", "b"))
    result = ntheory.resultant(x**2 - a, x - b, x)
    assert isinstance(result, Expr)
    assert result == b**2 - a
    assert ntheory.discriminant(2 * x**2 + 3 * x + a, "x") == 9 - 8 * a
    assert ntheory.resultant(x**2 - a, Fraction(1, 2), x) == Expr(Fraction(1, 4))


def test_elimination_reports_invalid_polynomials_and_resource_limits():
    x = Symbol("x")
    with pytest.raises(TypeError, match="symbol"):
        ntheory.discriminant(x**2 - 1, x + 1)
    with pytest.raises(ValueError, match="polynomial"):
        ntheory.discriminant(x**-1, x)
    assert ntheory.resultant(x**10 + Symbol("y"), x**10 + Symbol("y") + 1, x) == Expr(1)
    assert ntheory.resultant(x**65 + Symbol("y"), x**65 + Symbol("y") + 1, x) == Expr(1)


def test_partition_count_and_enumeration():
    assert ntheory.partition_number(0) == 1
    assert ntheory.partition_number(500) == 2_300_165_032_574_323_995_027
    assert ntheory.integer_partitions(0) == [[]]
    assert ntheory.integer_partitions(4) == [
        [4],
        [3, 1],
        [2, 2],
        [2, 1, 1],
        [1, 1, 1, 1],
    ]
    assert ntheory.partition_number(10_001) > 0
    assert ntheory.partition_number(4, max_n=4) == 5
    assert len(ntheory.integer_partitions(4, max_n=4, max_partitions=5)) == 5
    for function in (ntheory.partition_number, ntheory.integer_partitions):
        with pytest.raises(ValueError, match="partition degree 4 exceeds limit 3"):
            function(4, max_n=3)
    with pytest.raises(ValueError, match="exceeding limit 4"):
        ntheory.integer_partitions(4, max_partitions=4)


def test_boolean_operators_and_partial_evaluation():
    a, b = logic.BoolExpr.var("a"), logic.BoolExpr.var("b")
    true, false = logic.BoolExpr.true_(), logic.BoolExpr.false_()

    assert bool(true) and not bool(false)
    assert (a & false).eval({}) is False
    assert (a | true).eval({}) is True
    assert (~a).eval({"a": False}) is True
    assert (a ^ b).eval({"a": True, "b": True}) is False
    assert (a ^ b).eval({"a": True}) is None
    assert a.implies(b).eval({"b": True}) is True
    assert a.equivalent(b).eval({"a": False, "b": False}) is True
    assert a == logic.BoolExpr.var("a")
    assert len({a, logic.BoolExpr.var("a"), b}) == 2
    with pytest.raises(TypeError, match="no Python truth value"):
        bool(a)


@pytest.mark.parametrize("form", ["to_nnf", "to_cnf", "to_dnf"])
def test_boolean_normal_forms_preserve_truth_values(form):
    a, b = logic.BoolExpr.var("a"), logic.BoolExpr.var("b")
    formula = ~(a.implies(b)) ^ a.equivalent(b)
    normalized = getattr(formula, form)()

    for a_value in (False, True):
        for b_value in (False, True):
            assignment = {"a": a_value, "b": b_value}
            expected = (a_value and not b_value) ^ (a_value == b_value)
            assert normalized.eval(assignment) is expected


def test_sat_exposes_total_models_and_distinguishes_empty_model():
    a, b = logic.BoolExpr.var("a"), logic.BoolExpr.var("b")
    formula = a ^ b
    models = logic.all_models(formula)

    assert len(models) == 2
    assert {tuple(sorted(model.items())) for model in models} == {
        (("a", False), ("b", True)),
        (("a", True), ("b", False)),
    }
    assert logic.all_models(formula, limit=1) == models[:1]
    assert logic.all_models(formula, limit=0) == []
    assert logic.satisfiable(formula) in models
    assert logic.satisfiable(a & ~a) is None
    assert logic.satisfiable(logic.BoolExpr.true_()) == {}


def test_boolean_relations_and_minimization():
    a, b = logic.BoolExpr.var("a"), logic.BoolExpr.var("b")
    assert logic.is_tautology(a | ~a)
    assert logic.is_equivalent(a.implies(b), ~a | b)
    assert not logic.is_equivalent(a, b)
    assert logic.entails(a & b, a)
    assert not logic.entails(a, a & b)
    assert logic.simplify_logic((a & b) | (a & ~b)) == a


@pytest.mark.parametrize("form", [logic.sop_form, logic.pos_form])
def test_truth_table_forms_respect_msb_order_and_dont_cares(form):
    assert form(["a", "b", "c"], [3, 7], dont_cares=[1, 5]) == logic.BoolExpr.var("c")
    assert form(["a", "b"], [2, 3]) == logic.BoolExpr.var("a")


@pytest.mark.parametrize("form", [logic.sop_form, logic.pos_form])
def test_truth_table_forms_reject_invalid_rows(form):
    with pytest.raises(ValueError, match="invalid truth table"):
        form(["a"], [2])
    with pytest.raises(ValueError, match="invalid truth table"):
        form(["a"], [1], dont_cares=[1])
