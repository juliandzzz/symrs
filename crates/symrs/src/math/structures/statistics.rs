//! Bounded exact statistics for selected rational discrete distributions.

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use thiserror::Error;

use crate::math::bounded_finite_sums::{
    CertifiedFiniteSum, FiniteSumCertificateError, certified_hypergeometric_sum,
};
use crate::math::combinatorics::{CombinatoricsError, OrdinaryGeneratingFunction};
use crate::math::rational_function::RationalFunction;
use crate::{Expr, ExprError, Polynomial, PolynomialError, Symbol};

/// Maximum number of trials in an exact binomial probability-generating function.
pub const MAX_STATISTICS_BINOMIAL_TRIALS: usize = 64;
/// Maximum order for an exact raw moment.
pub const MAX_STATISTICS_MOMENT_ORDER: u32 = 8;
/// Maximum bit length of a rational distribution parameter's numerator or denominator.
pub const MAX_STATISTICS_PARAMETER_BITS: u64 = 256;
/// Maximum support size for a rational arithmetic-progression uniform distribution.
pub const MAX_STATISTICS_SUPPORT_SIZE: usize = 1_024;
/// Maximum sample size accepted by exact combination counting.
pub const MAX_STATISTICS_SAMPLE_SIZE: usize = 1_024;

const MOMENT_INDEX_NAME: &str = "k";

/// Errors from exact discrete-statistics construction and evaluation.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum StatisticsError {
    /// A Bernoulli or binomial success probability was outside [0, 1].
    #[error("success probability must be in [0, 1]")]
    ProbabilityOutOfRange,
    /// An exact rational parameter exceeds the hard numerator/denominator bit cap.
    #[error("rational parameter has {actual} bits; limit is {maximum}")]
    ParameterBitsLimit { actual: u64, maximum: u64 },
    /// A binomial trial count exceeds the probability-generating-function limit.
    #[error("binomial trial count {actual} exceeds limit {maximum}")]
    BinomialTrialLimit { actual: usize, maximum: usize },
    /// A uniform support must contain between one point and the hard support cap.
    #[error("uniform support size {actual} is outside 1..={maximum}")]
    SupportSizeLimit { actual: usize, maximum: usize },
    /// A requested moment exceeds the hard moment-order limit.
    #[error("moment order {actual} exceeds limit {maximum}")]
    MomentOrderLimit { actual: u32, maximum: u32 },
    /// A combination-count request exceeds the hard sample-size limit.
    #[error("sample size {actual} exceeds limit {maximum}")]
    SampleSizeLimit { actual: usize, maximum: usize },
    /// A rebuilt exact result did not match its finite-sum or generating-function evidence.
    #[error("exact statistics certificate verification failed")]
    CertificateVerification,
    /// The exact moment variance disagreed with the family closed form.
    #[error("exact variance disagrees with the distribution closed form")]
    ClosedFormMismatch,
    /// Existing certified finite-sum machinery rejected the exact sum or its limits.
    #[error(transparent)]
    FiniteSum(#[from] FiniteSumCertificateError),
    /// Existing exact ordinary-generating-function operations rejected the request.
    #[error(transparent)]
    Combinatorics(#[from] CombinatoricsError),
    /// Existing exact expression construction rejected a rational polynomial term.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Existing polynomial conversion rejected a moment summand.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum DistributionKind {
    Bernoulli {
        probability: BigRational,
    },
    Binomial {
        trials: usize,
        probability: BigRational,
    },
    UniformProgression {
        start: BigRational,
        step: BigRational,
        support_size: usize,
    },
}

/// A supported exact distribution over a finite rational support.
///
/// Constructors admit Bernoulli, binomial, and uniform arithmetic-progression
/// distributions only. Parameters and support are private so every instance
/// satisfies the documented hard limits.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscreteDistribution {
    kind: DistributionKind,
}

impl DiscreteDistribution {
    /// Constructs a Bernoulli variable with P(X=1)=probability and P(X=0)=1-probability.
    pub fn bernoulli(probability: BigRational) -> Result<Self, StatisticsError> {
        validate_probability(&probability)?;
        Ok(Self {
            kind: DistributionKind::Bernoulli { probability },
        })
    }

    /// Constructs Binomial(trials, probability) with exact rational parameters.
    pub fn binomial(trials: usize, probability: BigRational) -> Result<Self, StatisticsError> {
        if trials > MAX_STATISTICS_BINOMIAL_TRIALS {
            return Err(StatisticsError::BinomialTrialLimit {
                actual: trials,
                maximum: MAX_STATISTICS_BINOMIAL_TRIALS,
            });
        }
        validate_probability(&probability)?;
        Ok(Self {
            kind: DistributionKind::Binomial {
                trials,
                probability,
            },
        })
    }

    /// Constructs an equally weighted progression x_i = start + i * step.
    ///
    /// The support contains support_size indexed points, including the valid
    /// singleton case. A zero step is allowed; repeated points aggregate their
    /// probability mass at the common value.
    pub fn uniform_rational_progression(
        start: BigRational,
        step: BigRational,
        support_size: usize,
    ) -> Result<Self, StatisticsError> {
        if !(1..=MAX_STATISTICS_SUPPORT_SIZE).contains(&support_size) {
            return Err(StatisticsError::SupportSizeLimit {
                actual: support_size,
                maximum: MAX_STATISTICS_SUPPORT_SIZE,
            });
        }
        validate_rational_parameter(&start)?;
        validate_rational_parameter(&step)?;
        Ok(Self {
            kind: DistributionKind::UniformProgression {
                start,
                step,
                support_size,
            },
        })
    }

    /// Returns the exact probability mass at a rational value.
    pub fn probability_mass_at(&self, value: &BigRational) -> Result<BigRational, StatisticsError> {
        validate_rational_parameter(value)?;
        match &self.kind {
            DistributionKind::Bernoulli { probability } => {
                if value.is_zero() {
                    Ok(BigRational::one() - probability)
                } else if value.is_one() {
                    Ok(probability.clone())
                } else {
                    Ok(BigRational::zero())
                }
            }
            DistributionKind::Binomial {
                trials,
                probability,
            } => {
                if !value.denom().is_one() {
                    return Ok(BigRational::zero());
                }
                let Some(index) = value.numer().to_usize() else {
                    return Ok(BigRational::zero());
                };
                if index > *trials {
                    return Ok(BigRational::zero());
                }
                let pgf = binomial_probability_generating_function(*trials, probability)?;
                Ok(pgf
                    .coefficient(index)
                    .cloned()
                    .unwrap_or_else(BigRational::zero))
            }
            DistributionKind::UniformProgression {
                start,
                step,
                support_size,
            } => {
                if step.is_zero() {
                    return Ok(if value == start {
                        BigRational::one()
                    } else {
                        BigRational::zero()
                    });
                }
                let index = (value - start) / step;
                if !index.denom().is_one()
                    || index.numer() < &BigInt::zero()
                    || index.numer() >= &BigInt::from(*support_size)
                {
                    return Ok(BigRational::zero());
                }
                Ok(BigRational::new(BigInt::one(), BigInt::from(*support_size)))
            }
        }
    }

    /// Returns the exact raw moment E[X^order] with finite-sum evidence.
    pub fn raw_moment(&self, order: u32) -> Result<ExactMoment, StatisticsError> {
        if order > MAX_STATISTICS_MOMENT_ORDER {
            return Err(StatisticsError::MomentOrderLimit {
                actual: order,
                maximum: MAX_STATISTICS_MOMENT_ORDER,
            });
        }
        let (value, evidence) = self.compute_raw_moment(order)?;
        let moment = ExactMoment {
            distribution: self.clone(),
            order,
            value,
            evidence,
        };
        if !moment.verify() {
            return Err(StatisticsError::CertificateVerification);
        }
        Ok(moment)
    }

    /// Returns the exact mean, after checking it against the family closed form.
    pub fn mean(&self) -> Result<ExactMoment, StatisticsError> {
        let mean = self.raw_moment(1)?;
        if mean.value != self.closed_form_mean() {
            return Err(StatisticsError::ClosedFormMismatch);
        }
        Ok(mean)
    }

    /// Returns E[X²] - E[X]² and verifies the family variance closed form.
    pub fn variance(&self) -> Result<ExactVariance, StatisticsError> {
        let mean = self.mean()?;
        let second_raw_moment = self.raw_moment(2)?;
        let value = &second_raw_moment.value - &mean.value * &mean.value;
        if value != self.closed_form_variance() {
            return Err(StatisticsError::ClosedFormMismatch);
        }
        let variance = ExactVariance {
            distribution: self.clone(),
            mean,
            second_raw_moment,
            value,
        };
        if !variance.verify() {
            return Err(StatisticsError::CertificateVerification);
        }
        Ok(variance)
    }

    fn compute_raw_moment(
        &self,
        order: u32,
    ) -> Result<(BigRational, MomentEvidence), StatisticsError> {
        match &self.kind {
            DistributionKind::Bernoulli { probability } => {
                let finite_sum = bernoulli_raw_moment_sum(probability, order)?;
                Ok((
                    finite_sum.value().clone(),
                    MomentEvidence::FiniteSum(Box::new(finite_sum)),
                ))
            }
            DistributionKind::Binomial {
                trials,
                probability,
            } => {
                let pgf = binomial_probability_generating_function(*trials, probability)?;
                let value = raw_moment_from_pgf(&pgf, order);
                Ok((value, MomentEvidence::ProbabilityGeneratingFunction(pgf)))
            }
            DistributionKind::UniformProgression {
                start,
                step,
                support_size,
            } => {
                let finite_sum = uniform_raw_moment_sum(start, step, *support_size, order)?;
                Ok((
                    finite_sum.value().clone(),
                    MomentEvidence::FiniteSum(Box::new(finite_sum)),
                ))
            }
        }
    }

    fn closed_form_mean(&self) -> BigRational {
        match &self.kind {
            DistributionKind::Bernoulli { probability } => probability.clone(),
            DistributionKind::Binomial {
                trials,
                probability,
            } => BigRational::from_integer(BigInt::from(*trials)) * probability,
            DistributionKind::UniformProgression {
                start,
                step,
                support_size,
            } => start + step * BigRational::new(BigInt::from(*support_size - 1), BigInt::from(2)),
        }
    }

    fn closed_form_variance(&self) -> BigRational {
        match &self.kind {
            DistributionKind::Bernoulli { probability } => {
                probability * (BigRational::one() - probability)
            }
            DistributionKind::Binomial {
                trials,
                probability,
            } => {
                BigRational::from_integer(BigInt::from(*trials))
                    * probability
                    * (BigRational::one() - probability)
            }
            DistributionKind::UniformProgression {
                step, support_size, ..
            } => {
                let count = BigInt::from(*support_size);
                let numerator = &count * &count - BigInt::one();
                step * step * BigRational::new(numerator, BigInt::from(12))
            }
        }
    }
}

/// Exact raw moment with a verifiable finite-sum or probability-generating-function witness.
#[derive(Clone, Debug)]
pub struct ExactMoment {
    distribution: DiscreteDistribution,
    order: u32,
    value: BigRational,
    evidence: MomentEvidence,
}

impl ExactMoment {
    /// Power used to define this moment.
    pub const fn order(&self) -> u32 {
        self.order
    }

    /// Exact rational value of E[X^order].
    pub const fn value(&self) -> &BigRational {
        &self.value
    }

    /// Certified rational-geometric/power sum evidence, when applicable.
    pub fn finite_sum_certificate(&self) -> Option<&CertifiedFiniteSum> {
        match &self.evidence {
            MomentEvidence::FiniteSum(certificate) => Some(certificate),
            MomentEvidence::ProbabilityGeneratingFunction(_) => None,
        }
    }

    /// Exact probability generating function evidence for a binomial moment.
    pub fn probability_generating_function(&self) -> Option<&OrdinaryGeneratingFunction> {
        match &self.evidence {
            MomentEvidence::FiniteSum(_) => None,
            MomentEvidence::ProbabilityGeneratingFunction(pgf) => Some(pgf),
        }
    }

    /// Rebuilds and checks the exact evidence and closed-form mean invariant.
    pub fn verify(&self) -> bool {
        let Ok((expected_value, expected_evidence)) =
            self.distribution.compute_raw_moment(self.order)
        else {
            return false;
        };
        if expected_value != self.value {
            return false;
        }
        if self.order == 0 && !self.value.is_one() {
            return false;
        }
        if self.order == 1 && self.value != self.distribution.closed_form_mean() {
            return false;
        }
        match (&self.evidence, expected_evidence) {
            (MomentEvidence::FiniteSum(actual), MomentEvidence::FiniteSum(expected)) => {
                finite_sum_evidence_matches(actual, &expected)
            }
            (
                MomentEvidence::ProbabilityGeneratingFunction(actual),
                MomentEvidence::ProbabilityGeneratingFunction(expected),
            ) => actual == &expected,
            _ => false,
        }
    }
}

/// Exact variance from two certified raw moments and the family closed form.
#[derive(Clone, Debug)]
pub struct ExactVariance {
    distribution: DiscreteDistribution,
    mean: ExactMoment,
    second_raw_moment: ExactMoment,
    value: BigRational,
}

impl ExactVariance {
    /// Exact rational variance.
    pub const fn value(&self) -> &BigRational {
        &self.value
    }

    /// Certified first raw moment used in the variance identity.
    pub const fn mean(&self) -> &ExactMoment {
        &self.mean
    }

    /// Certified second raw moment used in the variance identity.
    pub const fn second_raw_moment(&self) -> &ExactMoment {
        &self.second_raw_moment
    }

    /// Checks both moment witnesses, E[X²] - E[X]², and the closed form.
    pub fn verify(&self) -> bool {
        self.mean.distribution == self.distribution
            && self.second_raw_moment.distribution == self.distribution
            && self.mean.order == 1
            && self.second_raw_moment.order == 2
            && self.mean.verify()
            && self.second_raw_moment.verify()
            && self.value == &self.second_raw_moment.value - &self.mean.value * &self.mean.value
            && self.value == self.distribution.closed_form_variance()
    }
}

#[derive(Clone, Debug)]
enum MomentEvidence {
    FiniteSum(Box<CertifiedFiniteSum>),
    ProbabilityGeneratingFunction(OrdinaryGeneratingFunction),
}

/// Returns the exact binomial coefficient n-choose-k for bounded sample sizes.
///
/// If k > n the mathematical value zero is returned. The sample-size limit is
/// checked first, so even a trivial coefficient request is refused above it.
pub fn combination_count(n: usize, k: usize) -> Result<BigUint, StatisticsError> {
    if n > MAX_STATISTICS_SAMPLE_SIZE {
        return Err(StatisticsError::SampleSizeLimit {
            actual: n,
            maximum: MAX_STATISTICS_SAMPLE_SIZE,
        });
    }
    if k > n {
        return Ok(BigUint::zero());
    }
    let selected = k.min(n - k);
    let mut result = BigUint::one();
    for index in 1..=selected {
        result *= BigUint::from(n - selected + index);
        result /= BigUint::from(index);
    }
    Ok(result)
}

fn validate_probability(probability: &BigRational) -> Result<(), StatisticsError> {
    if probability < &BigRational::zero() || probability > &BigRational::one() {
        return Err(StatisticsError::ProbabilityOutOfRange);
    }
    validate_rational_parameter(probability)
}

fn validate_rational_parameter(value: &BigRational) -> Result<(), StatisticsError> {
    let actual = value.numer().bits().max(value.denom().bits());
    if actual > MAX_STATISTICS_PARAMETER_BITS {
        return Err(StatisticsError::ParameterBitsLimit {
            actual,
            maximum: MAX_STATISTICS_PARAMETER_BITS,
        });
    }
    Ok(())
}

fn bernoulli_raw_moment_sum(
    probability: &BigRational,
    order: u32,
) -> Result<CertifiedFiniteSum, StatisticsError> {
    let variable = Symbol::new(MOMENT_INDEX_NAME);
    let one = BigRational::one();
    let (rational_part, ratio, lower, upper) = if probability.is_zero() {
        let value = if order == 0 {
            one.clone()
        } else {
            BigRational::zero()
        };
        (
            RationalFunction::from_rational(value),
            one,
            BigInt::zero(),
            BigInt::zero(),
        )
    } else if probability.is_one() {
        (
            RationalFunction::from_rational(one.clone()),
            one,
            BigInt::one(),
            BigInt::one(),
        )
    } else {
        let index = Expr::symbol(variable.name());
        let power = Expr::pow(index, BigInt::from(order))?;
        let failure_probability = one - probability;
        let expression = Expr::mul([Expr::from_rational(failure_probability.clone())?, power]);
        let polynomial = Polynomial::from_expr(&expression)?;
        (
            RationalFunction::from_polynomial(polynomial),
            probability / &failure_probability,
            BigInt::zero(),
            BigInt::one(),
        )
    };
    Ok(certified_hypergeometric_sum(
        &rational_part,
        &variable,
        &ratio,
        &lower,
        &upper,
    )?)
}

fn uniform_raw_moment_sum(
    start: &BigRational,
    step: &BigRational,
    support_size: usize,
    order: u32,
) -> Result<CertifiedFiniteSum, StatisticsError> {
    let variable = Symbol::new(MOMENT_INDEX_NAME);
    let index = Expr::symbol(variable.name());
    let coordinate = Expr::add([
        Expr::from_rational(start.clone())?,
        Expr::mul([Expr::from_rational(step.clone())?, index]),
    ]);
    let power = Expr::pow(coordinate, BigInt::from(order))?;
    let probability = BigRational::new(BigInt::one(), BigInt::from(support_size));
    let expression = Expr::mul([Expr::from_rational(probability)?, power]);
    let polynomial = Polynomial::from_expr(&expression)?;
    let rational_part = RationalFunction::from_polynomial(polynomial);
    Ok(certified_hypergeometric_sum(
        &rational_part,
        &variable,
        &BigRational::one(),
        &BigInt::zero(),
        &BigInt::from(support_size - 1),
    )?)
}

fn binomial_probability_generating_function(
    trials: usize,
    probability: &BigRational,
) -> Result<OrdinaryGeneratingFunction, StatisticsError> {
    let mut coefficients = vec![BigRational::zero(); trials + 1];
    if trials == 0 {
        coefficients[0] = BigRational::one();
    } else {
        coefficients[0] = BigRational::one() - probability;
        coefficients[1] = probability.clone();
    }
    let mut factor = OrdinaryGeneratingFunction::from_coefficients(coefficients)?;
    let mut result = OrdinaryGeneratingFunction::one(trials)?;
    let mut exponent = trials;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = result.multiply(&factor)?;
        }
        exponent >>= 1;
        if exponent > 0 {
            factor = factor.multiply(&factor)?;
        }
    }
    Ok(result)
}

fn raw_moment_from_pgf(pgf: &OrdinaryGeneratingFunction, order: u32) -> BigRational {
    pgf.coefficients().iter().enumerate().fold(
        BigRational::zero(),
        |total, (index, probability)| {
            let index_power = BigRational::from_integer(BigInt::from(index).pow(order));
            total + probability * index_power
        },
    )
}

fn finite_sum_evidence_matches(actual: &CertifiedFiniteSum, expected: &CertifiedFiniteSum) -> bool {
    actual.verify()
        && expected.verify()
        && actual.value() == expected.value()
        && actual.method() == expected.method()
        && actual.variable() == expected.variable()
        && actual.index_range() == expected.index_range()
        && actual.rational_part() == expected.rational_part()
        && actual.geometric_ratio() == expected.geometric_ratio()
}

#[cfg(test)]
mod tests {
    use num_bigint::{BigInt, BigUint};
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::{
        DiscreteDistribution, MAX_STATISTICS_BINOMIAL_TRIALS, MAX_STATISTICS_MOMENT_ORDER,
        MAX_STATISTICS_PARAMETER_BITS, MAX_STATISTICS_SAMPLE_SIZE, MAX_STATISTICS_SUPPORT_SIZE,
        StatisticsError, combination_count,
    };

    fn q(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn rational_power(value: &BigRational, exponent: usize) -> BigRational {
        (0..exponent).fold(BigRational::one(), |total, _| total * value)
    }

    #[test]
    fn bernoulli_moments_and_probability_masses_are_exactly_certified() {
        let distribution = DiscreteDistribution::bernoulli(q(3, 7)).unwrap();
        let mean = distribution.mean().unwrap();
        let variance = distribution.variance().unwrap();
        assert_eq!(mean.value(), &q(3, 7));
        assert_eq!(variance.value(), &q(12, 49));
        assert!(mean.verify());
        assert!(variance.verify());
        for order in 1..=MAX_STATISTICS_MOMENT_ORDER {
            let moment = distribution.raw_moment(order).unwrap();
            assert_eq!(moment.value(), &q(3, 7));
            assert!(moment.finite_sum_certificate().is_some());
            assert!(moment.verify());
        }
        assert_eq!(distribution.probability_mass_at(&q(0, 1)).unwrap(), q(4, 7));
        assert_eq!(distribution.probability_mass_at(&q(1, 1)).unwrap(), q(3, 7));
        assert_eq!(distribution.probability_mass_at(&q(2, 1)).unwrap(), q(0, 1));
    }

    #[test]
    fn binomial_pgf_moments_match_exact_finite_support_definition() {
        let probability = q(2, 5);
        let distribution = DiscreteDistribution::binomial(5, probability.clone()).unwrap();
        let mean = distribution.mean().unwrap();
        let variance = distribution.variance().unwrap();
        let third = distribution.raw_moment(3).unwrap();
        assert_eq!(mean.value(), &q(2, 1));
        assert_eq!(variance.value(), &q(6, 5));
        assert_eq!(third.value(), &q(386, 25));
        let pgf = third.probability_generating_function().unwrap();
        for k in 0..=5 {
            let combinations =
                BigRational::from_integer(BigInt::from(combination_count(5, k).unwrap()));
            let expected = combinations
                * rational_power(&probability, k)
                * rational_power(&(BigRational::one() - &probability), 5 - k);
            assert_eq!(pgf.coefficient(k), Some(&expected));
        }
        assert!(third.verify());
        assert_eq!(
            distribution.probability_mass_at(&q(2, 1)).unwrap(),
            q(216, 625)
        );
        assert_eq!(
            distribution.probability_mass_at(&q(-1, 1)).unwrap(),
            q(0, 1)
        );
    }

    #[test]
    fn uniform_rational_progression_moments_have_finite_sum_certificates() {
        let distribution =
            DiscreteDistribution::uniform_rational_progression(q(-1, 2), q(3, 2), 4).unwrap();
        let mean = distribution.mean().unwrap();
        let variance = distribution.variance().unwrap();
        let third = distribution.raw_moment(3).unwrap();
        assert_eq!(mean.value(), &q(7, 4));
        assert_eq!(variance.value(), &q(45, 16));
        assert_eq!(third.value(), &q(161, 8));
        assert!(third.finite_sum_certificate().is_some());
        assert!(third.verify());
        for value in [q(-1, 2), q(1, 1), q(5, 2), q(4, 1)] {
            assert_eq!(distribution.probability_mass_at(&value).unwrap(), q(1, 4));
        }
        assert_eq!(distribution.probability_mass_at(&q(0, 1)).unwrap(), q(0, 1));
    }

    #[test]
    fn degenerate_parameters_and_support_boundaries_are_exact() {
        let zero = DiscreteDistribution::bernoulli(q(0, 1)).unwrap();
        let one = DiscreteDistribution::bernoulli(q(1, 1)).unwrap();
        assert_eq!(zero.mean().unwrap().value(), &q(0, 1));
        assert_eq!(zero.variance().unwrap().value(), &q(0, 1));
        assert_eq!(one.mean().unwrap().value(), &q(1, 1));
        assert_eq!(one.variance().unwrap().value(), &q(0, 1));

        let no_trials = DiscreteDistribution::binomial(0, q(2, 3)).unwrap();
        assert_eq!(no_trials.raw_moment(0).unwrap().value(), &q(1, 1));
        assert_eq!(no_trials.mean().unwrap().value(), &q(0, 1));
        let certain_success = DiscreteDistribution::binomial(5, q(1, 1)).unwrap();
        assert_eq!(certain_success.mean().unwrap().value(), &q(5, 1));
        assert_eq!(certain_success.variance().unwrap().value(), &q(0, 1));
        assert_eq!(
            certain_success.probability_mass_at(&q(5, 1)).unwrap(),
            q(1, 1)
        );
        let maximum_trials =
            DiscreteDistribution::binomial(MAX_STATISTICS_BINOMIAL_TRIALS, q(1, 2)).unwrap();
        assert_eq!(maximum_trials.mean().unwrap().value(), &q(32, 1));
        assert_eq!(maximum_trials.variance().unwrap().value(), &q(16, 1));

        let singleton =
            DiscreteDistribution::uniform_rational_progression(q(5, 3), q(-8, 7), 1).unwrap();
        assert_eq!(singleton.mean().unwrap().value(), &q(5, 3));
        assert_eq!(singleton.variance().unwrap().value(), &q(0, 1));
        let repeated =
            DiscreteDistribution::uniform_rational_progression(q(2, 3), q(0, 1), 4).unwrap();
        assert_eq!(repeated.probability_mass_at(&q(2, 3)).unwrap(), q(1, 1));
        assert_eq!(repeated.variance().unwrap().value(), &q(0, 1));
        let maximum_support = DiscreteDistribution::uniform_rational_progression(
            q(0, 1),
            q(1, 1),
            MAX_STATISTICS_SUPPORT_SIZE,
        )
        .unwrap();
        assert_eq!(
            maximum_support.mean().unwrap().value(),
            &q((MAX_STATISTICS_SUPPORT_SIZE - 1) as i64, 2)
        );
    }

    #[test]
    fn exact_combination_counts_cover_edges_and_sample_limit() {
        assert_eq!(combination_count(0, 0).unwrap(), BigUint::one());
        assert_eq!(combination_count(8, 0).unwrap(), BigUint::one());
        assert_eq!(combination_count(8, 4).unwrap(), BigUint::from(70_u32));
        assert_eq!(combination_count(8, 8).unwrap(), BigUint::one());
        assert_eq!(combination_count(8, 9).unwrap(), BigUint::zero());
        assert!(
            combination_count(MAX_STATISTICS_SAMPLE_SIZE, MAX_STATISTICS_SAMPLE_SIZE / 2).is_ok()
        );
        assert!(matches!(
            combination_count(MAX_STATISTICS_SAMPLE_SIZE + 1, 0),
            Err(StatisticsError::SampleSizeLimit { .. })
        ));
    }

    #[test]
    fn hard_limits_refuse_out_of_class_parameters_and_moments() {
        assert!(matches!(
            DiscreteDistribution::bernoulli(q(-1, 2)),
            Err(StatisticsError::ProbabilityOutOfRange)
        ));
        assert!(matches!(
            DiscreteDistribution::bernoulli(q(3, 2)),
            Err(StatisticsError::ProbabilityOutOfRange)
        ));
        assert!(matches!(
            DiscreteDistribution::binomial(MAX_STATISTICS_BINOMIAL_TRIALS + 1, q(1, 2)),
            Err(StatisticsError::BinomialTrialLimit { .. })
        ));
        assert!(matches!(
            DiscreteDistribution::uniform_rational_progression(q(0, 1), q(1, 1), 0),
            Err(StatisticsError::SupportSizeLimit { .. })
        ));
        assert!(matches!(
            DiscreteDistribution::uniform_rational_progression(
                q(0, 1),
                q(1, 1),
                MAX_STATISTICS_SUPPORT_SIZE + 1
            ),
            Err(StatisticsError::SupportSizeLimit { .. })
        ));
        assert!(matches!(
            DiscreteDistribution::bernoulli(BigRational::new(
                BigInt::one(),
                BigInt::one() << (MAX_STATISTICS_PARAMETER_BITS + 1)
            )),
            Err(StatisticsError::ParameterBitsLimit { .. })
        ));
        let largest_parameter = BigRational::new(
            BigInt::one(),
            BigInt::one() << (MAX_STATISTICS_PARAMETER_BITS - 1),
        );
        let distribution = DiscreteDistribution::bernoulli(largest_parameter).unwrap();
        let oversized_query =
            BigRational::from_integer(BigInt::one() << MAX_STATISTICS_PARAMETER_BITS);
        assert!(matches!(
            distribution.probability_mass_at(&oversized_query),
            Err(StatisticsError::ParameterBitsLimit { .. })
        ));
        let distribution = DiscreteDistribution::bernoulli(q(1, 2)).unwrap();
        assert!(matches!(
            distribution.raw_moment(MAX_STATISTICS_MOMENT_ORDER + 1),
            Err(StatisticsError::MomentOrderLimit { .. })
        ));
    }

    #[test]
    fn sympy_1_14_exact_reference_values_match_all_supported_families() {
        let bernoulli = DiscreteDistribution::bernoulli(q(3, 7)).unwrap();
        assert_eq!(bernoulli.mean().unwrap().value(), &q(3, 7));
        assert_eq!(bernoulli.variance().unwrap().value(), &q(12, 49));

        let binomial = DiscreteDistribution::binomial(5, q(2, 5)).unwrap();
        assert_eq!(binomial.mean().unwrap().value(), &q(2, 1));
        assert_eq!(binomial.variance().unwrap().value(), &q(6, 5));
        assert_eq!(binomial.raw_moment(3).unwrap().value(), &q(386, 25));

        let uniform =
            DiscreteDistribution::uniform_rational_progression(q(-1, 2), q(3, 2), 4).unwrap();
        assert_eq!(uniform.mean().unwrap().value(), &q(7, 4));
        assert_eq!(uniform.variance().unwrap().value(), &q(45, 16));
        assert_eq!(uniform.raw_moment(3).unwrap().value(), &q(161, 8));
    }
}
