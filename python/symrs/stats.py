"""Exact symbolic probability and statistical inference.

Construct univariate and multivariate probability laws, perform conjugate
Bayesian updates, compute information measures, or infer posterior distributions
in discrete factor graphs.

Analyze finite Markov chains, fit likelihood models, or compute exact
large-deviation rates from cumulant-generating functions. For algebraic models,
compute polynomial constraints, generic parameter fibers, and likelihood degrees.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Union

from . import _symrs
from .core import Expr

if TYPE_CHECKING:
    from ._domain_stubs import (
        Ctmc as Ctmc,
    )
    from ._domain_stubs import (
        CumulantGeneratingFunction as CumulantGeneratingFunction,
    )
    from ._domain_stubs import (
        Dirichlet,
        Distribution,
        Factor,
        FactorGraph,
        MultivariateNormal,
        NormalInverseGamma,
        NormalInverseWishart,
        PiecewiseValue,
        Wishart,
        _SystemsModule,
    )
    from ._domain_stubs import (
        GlmFamily as GlmFamily,
    )
    from ._domain_stubs import (
        MarkovChain as MarkovChain,
    )
    from ._domain_stubs import (
        SufficientFactorization as SufficientFactorization,
    )
    from ._domain_stubs import (
        bernoulli_mle as bernoulli_mle,
    )
    from ._domain_stubs import (
        cramer_rao_bound as cramer_rao_bound,
    )
    from ._domain_stubs import (
        ctmc_occupation_cgf as ctmc_occupation_cgf,
    )
    from ._domain_stubs import (
        dtmc_occupation_cgf as dtmc_occupation_cgf,
    )
    from ._domain_stubs import (
        expected_fisher_information as expected_fisher_information,
    )
    from ._domain_stubs import (
        exponential_mle as exponential_mle,
    )
    from ._domain_stubs import (
        gamma_rate_mle as gamma_rate_mle,
    )
    from ._domain_stubs import (
        gartner_ellis_rate as gartner_ellis_rate,
    )
    from ._domain_stubs import (
        likelihood_ratio_statistic as likelihood_ratio_statistic,
    )
    from ._domain_stubs import (
        linear_regression_mle as linear_regression_mle,
    )
    from ._domain_stubs import (
        log_likelihood as log_likelihood,
    )
    from ._domain_stubs import (
        normal_mle as normal_mle,
    )
    from ._domain_stubs import (
        observed_fisher_information as observed_fisher_information,
    )
    from ._domain_stubs import (
        order_statistic_cdf as order_statistic_cdf,
    )
    from ._domain_stubs import (
        order_statistic_pdf as order_statistic_pdf,
    )
    from ._domain_stubs import (
        order_statistic_pmf as order_statistic_pmf,
    )
    from ._domain_stubs import (
        poisson_mle as poisson_mle,
    )
    from ._domain_stubs import (
        sanov_rate as sanov_rate,
    )
    from ._domain_stubs import (
        score as score,
    )
    from ._domain_stubs import (
        score_statistic as score_statistic,
    )
    from ._domain_stubs import (
        sufficient_factorization as sufficient_factorization,
    )
    from ._domain_stubs import (
        wald_statistic as wald_statistic,
    )
    from ._stats_sde_ext_stubs import (
        IdentifiabilityResult,
        conditional_independence_ideal,
        latent_identifiability,
        markov_basis,
        maximum_likelihood_degree,
        toric_ideal,
    )

    _native: _SystemsModule = _symrs._stats
else:
    _native = _symrs._stats
    Dirichlet = _native.Dirichlet
    Distribution = _native.Distribution
    Factor = _native.Factor
    FactorGraph = _native.FactorGraph
    MultivariateNormal = _native.MultivariateNormal
    NormalInverseGamma = _native.NormalInverseGamma
    NormalInverseWishart = _native.NormalInverseWishart
    PiecewiseValue = _native.PiecewiseValue
    Wishart = _native.Wishart

    Ctmc = _native.Ctmc
    CumulantGeneratingFunction = _native.CumulantGeneratingFunction
    GlmFamily = _native.GlmFamily
    IdentifiabilityResult = _native.IdentifiabilityResult
    MarkovChain = _native.MarkovChain
    SufficientFactorization = _native.SufficientFactorization
    bernoulli_mle = _native.bernoulli_mle
    conditional_independence_ideal = _native.conditional_independence_ideal
    cramer_rao_bound = _native.cramer_rao_bound
    ctmc_occupation_cgf = _native.ctmc_occupation_cgf
    dtmc_occupation_cgf = _native.dtmc_occupation_cgf
    expected_fisher_information = _native.expected_fisher_information
    exponential_mle = _native.exponential_mle
    gamma_rate_mle = _native.gamma_rate_mle
    gartner_ellis_rate = _native.gartner_ellis_rate
    latent_identifiability = _native.latent_identifiability
    likelihood_ratio_statistic = _native.likelihood_ratio_statistic
    linear_regression_mle = _native.linear_regression_mle
    log_likelihood = _native.log_likelihood
    markov_basis = _native.markov_basis
    maximum_likelihood_degree = _native.maximum_likelihood_degree
    normal_mle = _native.normal_mle
    observed_fisher_information = _native.observed_fisher_information
    order_statistic_cdf = _native.order_statistic_cdf
    order_statistic_pdf = _native.order_statistic_pdf
    order_statistic_pmf = _native.order_statistic_pmf
    poisson_mle = _native.poisson_mle
    sanov_rate = _native.sanov_rate
    score = _native.score
    score_statistic = _native.score_statistic
    sufficient_factorization = _native.sufficient_factorization
    toric_ideal = _native.toric_ideal
    wald_statistic = _native.wald_statistic


__all__ = [
    "Ctmc",
    "CumulantGeneratingFunction",
    "Dirichlet",
    "Distribution",
    "Factor",
    "FactorGraph",
    "GlmFamily",
    "IdentifiabilityResult",
    "MarkovChain",
    "MultivariateNormal",
    "NormalInverseGamma",
    "NormalInverseWishart",
    "PiecewiseValue",
    "SufficientFactorization",
    "Wishart",
    "bernoulli_mle",
    "beta_binomial",
    "conditional_independence_ideal",
    "cramer_rao_bound",
    "ctmc_occupation_cgf",
    "dtmc_occupation_cgf",
    "entropy",
    "expected_fisher_information",
    "exponential_mle",
    "fisher_information",
    "gamma_poisson",
    "gamma_rate_mle",
    "gartner_ellis_rate",
    "kl_divergence",
    "latent_identifiability",
    "likelihood_ratio_statistic",
    "linear_regression_mle",
    "log_likelihood",
    "markov_basis",
    "maximum_likelihood_degree",
    "normal_inverse_gamma",
    "normal_mle",
    "normal_normal",
    "observed_fisher_information",
    "order_statistic_cdf",
    "order_statistic_pdf",
    "order_statistic_pmf",
    "poisson_mle",
    "sanov_rate",
    "score",
    "score_statistic",
    "shannon_entropy",
    "sufficient_factorization",
    "toric_ideal",
    "wald_statistic",
]

_Scalar = Union[Expr, str, int, Fraction]


def beta_binomial(alpha: _Scalar, beta: _Scalar, successes: int, trials: int) -> Distribution:
    """Update a beta prior with a binomial observation.

    Add the success count to the first shape parameter and the failure count to the second.

    Parameters
    ----------
    alpha : Expr, str, int, or Fraction
        Positive first shape of the beta prior.
    beta : Expr, str, int, or Fraction
        Positive second shape of the beta prior.
    successes : int
        Number of successes, between zero and ``trials``.
    trials : int
        Nonnegative number of Bernoulli trials.

    Returns
    -------
    Distribution
        Beta posterior for the success probability.

    Examples
    --------
    >>> from symrs import systems as s
    >>> s.beta_binomial(1, 1, 3, 4).mean().as_rational()
    Fraction(2, 3)
    """
    return _native.beta_binomial(alpha, beta, successes, trials)


def gamma_poisson(shape: _Scalar, rate: _Scalar, total: int, observations: int) -> Distribution:
    """Update a gamma prior using independent unit-exposure Poisson counts.

    The total count adds to the prior shape and the number of observations adds to the prior
    rate.

    Parameters
    ----------
    shape : Expr, str, int, or Fraction
        Positive shape of the gamma prior.
    rate : Expr, str, int, or Fraction
        Positive rate of the gamma prior (not its scale).
    total : int
        Sum of the observed counts.
    observations : int
        Number of unit-exposure observations.

    Returns
    -------
    Distribution
        Gamma posterior for the Poisson rate. Use its ``predictive_pmf`` method for
        the count in one future unit-exposure observation.

    Examples
    --------
    >>> from symrs import systems as s
    >>> s.gamma_poisson(2, 1, 6, 3).mean().as_rational()
    Fraction(2, 1)
    """
    return _native.gamma_poisson(shape, rate, total, observations)


def normal_normal(
    mean: _Scalar, variance: _Scalar, observation_variance: _Scalar, samples: Sequence[_Scalar]
) -> Distribution:
    """Update a normal prior for a mean with known observation variance.

    For independent observations, the prior precision and the observation precisions add.

    Parameters
    ----------
    mean : Expr, str, int, or Fraction
        Mean of the normal prior.
    variance : Expr, str, int, or Fraction
        Positive variance of the prior for the unknown mean.
    observation_variance : Expr, str, int, or Fraction
        Known positive variance shared by all observations.
    samples : sequence of Expr, str, int, or Fraction
        Observed values.

    Returns
    -------
    Distribution
        Normal posterior for the unknown mean.

    Examples
    --------
    >>> from symrs import systems as s
    >>> posterior = s.normal_normal(0, 1, 1, [2, 4])
    >>> posterior.mean().as_rational(), posterior.variance().as_rational()
    (Fraction(2, 1), Fraction(1, 3))
    """
    return _native.normal_normal(mean, variance, observation_variance, samples)


def normal_inverse_gamma(
    location: _Scalar, kappa: _Scalar, shape: _Scalar, scale: _Scalar, samples: Sequence[_Scalar]
) -> NormalInverseGamma:
    """Update a joint conjugate prior for an unknown normal mean and variance.

    The prior variance has an inverse-gamma law. Conditional on the variance, the prior mean
    has a normal law centered at ``location`` with variance equal to the unknown variance
    divided by ``kappa``.

    Parameters
    ----------
    location : Expr, str, int, or Fraction
        Center of the conditional normal prior.
    kappa : Expr, str, int, or Fraction
        Positive precision multiplier of the conditional normal prior.
    shape : Expr, str, int, or Fraction
        Positive shape of the inverse-gamma prior.
    scale : Expr, str, int, or Fraction
        Positive scale of the inverse-gamma prior.
    samples : sequence of Expr, str, int, or Fraction
        Independent observations with the same unknown mean and variance.

    Returns
    -------
    NormalInverseGamma
        Joint posterior with marginal moments and a Student's t predictive density.

    Examples
    --------
    >>> from symrs import systems as s
    >>> posterior = s.normal_inverse_gamma(0, 1, 2, 1, [2])
    >>> posterior.mean().as_rational()
    Fraction(1, 1)
    """
    return _native.normal_inverse_gamma(location, kappa, shape, scale, samples)


def entropy(distribution: Distribution) -> Expr:
    """Compute the Shannon or differential entropy of a probability law.

    Parameters
    ----------
    distribution : Distribution
        Discrete or continuous law.

    Returns
    -------
    Expr
        Shannon entropy for a discrete law or differential entropy for a continuous law,
        using natural logarithms.

    Examples
    --------
    >>> from symrs import systems as s
    >>> s.entropy(s.Distribution.bernoulli(0)).as_rational()
    Fraction(0, 1)
    """
    return _native.entropy(distribution)


def kl_divergence(distribution: Distribution, reference: Distribution) -> Expr:
    """Compute the Kullback-Leibler divergence from one law to another.

    This divergence is directed: the expectation is taken under the first law. Only
    supported pairs of distributions can be compared.

    Parameters
    ----------
    distribution : Distribution
        First law in ``KL(distribution || reference)``.
    reference : Distribution
        Reference law.

    Returns
    -------
    Expr
        Kullback-Leibler divergence in natural logarithm units.

    Examples
    --------
    >>> from symrs import systems as s
    >>> law = s.Distribution.bernoulli("1/2")
    >>> s.kl_divergence(law, law).as_rational()
    Fraction(0, 1)
    """
    return _native.kl_divergence(distribution, reference)


def fisher_information(distribution: Distribution) -> list[list[Expr]]:
    """Compute the per-observation Fisher information matrix.

    Parameters
    ----------
    distribution : Distribution
        Law from a family with implemented Fisher information.

    Returns
    -------
    list[list[Expr]]
        Matrix with rows and columns in the distribution's parameter order.

    Examples
    --------
    >>> from symrs import systems as s
    >>> from symrs import E
    >>> matrix = s.fisher_information(s.Distribution.normal(0, 1))
    >>> matrix == [[E(1), E(0)], [E(0), E("1/2")]]
    True
    """
    return _native.fisher_information(distribution)


def shannon_entropy(probabilities: Sequence[_Scalar]) -> Expr:
    """Compute the Shannon entropy of a finite probability vector.

    Uses natural logarithms and treats a zero-probability term as zero. Symbolic inputs
    retain the condition that the entries sum to one.

    Parameters
    ----------
    probabilities : sequence of Expr, str, int, or Fraction
        Probabilities in the interval ``[0, 1]`` that sum to one.

    Returns
    -------
    Expr
        Entropy ``-sum(p * log(p))`` of the probability vector.

    Examples
    --------
    >>> from symrs import systems as s
    >>> round(s.shannon_entropy(["1/2", "1/2"]).eval_f64({}), 6)
    0.693147
    """
    return _native.shannon_entropy(probabilities)
