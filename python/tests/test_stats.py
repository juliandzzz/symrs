from fractions import Fraction
from math import e, log

import pytest
from symrs import E, Expr, stats


@pytest.mark.parametrize(
    ("factory", "args", "mean"),
    [
        (stats.Distribution.normal, (2, 3), 2),
        (stats.Distribution.log_normal, (0, 2), e),
        (stats.Distribution.exponential, (2,), 0.5),
        (stats.Distribution.gamma, (3, 2), 1.5),
        (stats.Distribution.beta, (2, 3), 0.4),
        (stats.Distribution.uniform, (1, 3), 2),
        (stats.Distribution.chi_squared, (4,), 4),
        (stats.Distribution.poisson, (3,), 3),
        (stats.Distribution.geometric, ("1/2",), 2),
        (stats.Distribution.binomial, (4, "1/2"), 2),
        (stats.Distribution.bernoulli, ("1/4",), 0.25),
    ],
)
def test_distribution_family_means(factory, args, mean):
    assert factory(*args).mean().eval_f64({}) == pytest.approx(mean)


def test_probability_support_transforms_and_moments():
    normal = stats.Distribution.normal(E(0), "1")
    assert isinstance(normal.pdf(0), Expr)
    assert stats.Distribution.uniform(0, 2).pdf(1) == E("1/2")
    assert stats.Distribution.uniform(0, 2).pdf(3) == E(0)
    cdf0 = normal.cdf(0)
    assert isinstance(cdf0, Expr) and cdf0.as_rational() == Fraction(1, 2)
    assert normal.mgf(0).eval_f64({}) == pytest.approx(1)
    assert normal.cf(0).eval_f64({}) == pytest.approx(1)
    assert normal.variance() == E(1)
    assert normal.skewness() == E(0)
    assert normal.kurtosis() == E(3)
    assert normal.independent_sum(stats.Distribution.normal(2, 3)).variance() == E(4)

    transformed = stats.Distribution.uniform(0, 1).transformed_pdf("y", "y/2", lower=0, upper=2)
    assert isinstance(transformed, stats.PiecewiseValue)
    assert transformed.default is not None and transformed.default.as_rational() == Fraction(1, 2)
    assert [branch[1] for branch in transformed.branches] == ["nonpositive", "nonnegative"]
    mass = stats.Distribution.binomial(4, "1/2")
    assert mass.pmf(2) == E("3/8")
    assert mass.pmf("3/2") == E(0)
    unresolved = mass.pmf("k")
    assert isinstance(unresolved, stats.PiecewiseValue)
    assert [branch[0].as_rational() for branch in unresolved.branches[:2]] == [Fraction(1, 16), Fraction(1, 16)]
    assert unresolved.branches[-1][1] == "not_equal"
    assert isinstance(unresolved.default, Expr)

    with pytest.raises(ValueError):
        stats.Distribution.cauchy(0, 1).mean()


def test_conjugate_bayes_and_information():
    assert stats.beta_binomial(1, 1, 3, 4).mean() == E("2/3")
    assert stats.gamma_poisson(2, 1, 6, 3).mean() == E(2)
    assert stats.normal_normal(0, 1, 1, [2, 4]).mean() == E(2)
    assert stats.normal_inverse_gamma(0, 1, 2, 1, [2]).mean() == E(1)

    bernoulli = stats.Distribution.bernoulli("1/2")
    assert stats.entropy(bernoulli).eval_f64({}) == pytest.approx(log(2))
    assert stats.shannon_entropy(["1/2", "1/2"]).eval_f64({}) == pytest.approx(log(2))
    assert stats.kl_divergence(bernoulli, bernoulli) == E(0)
    assert stats.fisher_information(stats.Distribution.normal(0, 1)) == [[E(1), E(0)], [E(0), E("1/2")]]
