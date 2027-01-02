//! Exact scalar construction and probability parameter domain checks.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::{
    GammaError, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    is_exact_nonreal_gaussian, real_power,
};
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprError};

use crate::{MAX_EXACT_COUNT, ProbabilityError};

pub(crate) fn real(value: Expr) -> Result<Expr, ProbabilityError> {
    if is_exact_nonreal_gaussian(&value) {
        return Err(ProbabilityError::InvalidParameter(
            "expected a real expression",
        ));
    }
    if value.as_rational().is_some()
        || value == pi()
        || value == Expr::exact_constant(ExactConstant::EulerNumber)
    {
        return Ok(value);
    }
    // The existing real-erf predicate means only “defined and real.”
    Ok(guard(value, symrs::math::REAL_ERF_DOMAIN_PREDICATE))
}

pub(crate) fn positive(value: Expr, name: &'static str) -> Result<Expr, ProbabilityError> {
    domain(
        value,
        name,
        REAL_POSITIVE_DOMAIN_PREDICATE,
        Signed::is_positive,
    )
}

pub(crate) fn beta_shapes(alpha: Expr, beta: Expr) -> Result<(Expr, Expr), ProbabilityError> {
    let alpha = positive(alpha, "alpha")?;
    let beta = positive(beta, "beta")?;
    // Separate symbolic guards can contradict each other after cancellation.
    for value in [
        add([alpha.clone(), beta.clone()]),
        mul([alpha.clone(), beta.clone()]),
    ] {
        if value.as_rational().is_some_and(|x| !x.is_positive()) {
            return Err(ProbabilityError::InvalidParameter(
                "incompatible beta shapes",
            ));
        }
    }
    Ok((alpha, beta))
}

pub(crate) fn nonnegative(value: Expr, name: &'static str) -> Result<Expr, ProbabilityError> {
    domain(
        value,
        name,
        RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
        |x| !x.is_negative(),
    )
}

pub(crate) fn probability(value: Expr) -> Result<Expr, ProbabilityError> {
    domain(
        value,
        "probability must be in [0, 1]",
        "symrs::systems::unit_probability",
        |x| !x.is_negative() && x <= &BigRational::one(),
    )
}

pub(crate) fn bounded_count(requested: u64) -> Result<(), ProbabilityError> {
    if requested <= MAX_EXACT_COUNT {
        Ok(())
    } else {
        Err(ProbabilityError::CountLimit { requested })
    }
}

pub(crate) fn int(value: impl Into<BigInt>) -> Expr {
    Expr::integer(value)
}
pub(crate) fn zero() -> Expr {
    int(0)
}
pub(crate) fn one() -> Expr {
    int(1)
}
pub(crate) fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}
pub(crate) fn i() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}

pub(crate) fn rat(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("fixed rational denominator is nonzero")
}

pub(crate) fn is_zero(value: &Expr) -> bool {
    value.as_rational().is_some_and(Zero::is_zero)
}
pub(crate) fn is_one(value: &Expr) -> bool {
    value.as_rational().is_some_and(One::is_one)
}

pub(crate) fn add(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::add(terms)
}
pub(crate) fn mul(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::mul(terms)
}
pub(crate) fn neg(value: Expr) -> Expr {
    mul([int(-1), value])
}
pub(crate) fn sub(left: Expr, right: Expr) -> Expr {
    add([left, neg(right)])
}
pub(crate) fn complement(value: Expr) -> Expr {
    sub(one(), value)
}

pub(crate) fn pow(base: Expr, exponent: u64) -> Expr {
    if exponent == 0 {
        // Empty products in count models are 1, including at a zero parameter.
        return one().with_conditions(base.domain_conditions().iter().cloned());
    }
    Expr::pow(base, exponent).expect("positive integer powers are defined")
}

pub(crate) fn power(base: Expr, exponent: Expr) -> Result<Expr, ExprError> {
    if let Some(value) = exponent.as_rational()
        && value.numer().abs() <= BigInt::from(MAX_EXACT_COUNT)
        && value.denom() <= &BigInt::from(MAX_EXACT_COUNT)
    {
        return Ok(Expr::pow_rational(base, value.clone())?
            .with_conditions(exponent.domain_conditions().iter().cloned()));
    }
    Ok(real_power(base, exponent))
}

pub(crate) fn checked_sqrt(base: Expr) -> Result<Expr, ExprError> {
    Expr::pow_rational(base, BigRational::new(1.into(), 2.into()))
}

pub(crate) fn sqrt(base: Expr) -> Expr {
    checked_sqrt(base).expect("square root argument is nonnegative on the validated domain")
}

pub(crate) fn div(numerator: Expr, denominator: Expr) -> Expr {
    numerator
        .div(&denominator)
        .expect("validated denominator is nonzero")
}

pub(crate) fn exp(value: Expr) -> Expr {
    if is_zero(&value) {
        one().with_conditions(value.domain_conditions().iter().cloned())
    } else {
        Expr::apply("exp", [value])
    }
}

pub(crate) fn log(value: Expr) -> Expr {
    if is_one(&value) {
        return zero().with_conditions(value.domain_conditions().iter().cloned());
    }
    let result = Expr::apply("log", [value.clone()]);
    if value.as_rational().is_some_and(Signed::is_positive) {
        result
    } else {
        result.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [value],
        ))
    }
}

pub(crate) fn abs(value: Expr) -> Expr {
    if let Some(real) = value.as_rational() {
        Expr::from_normalized_rational(real.abs())
            .with_conditions(value.domain_conditions().iter().cloned())
    } else {
        Expr::apply("abs", [value])
    }
}

pub(crate) fn floor(value: Expr) -> Expr {
    if let Some(real) = value.as_rational() {
        int(real.floor().to_integer()).with_conditions(value.domain_conditions().iter().cloned())
    } else {
        Expr::apply("Floor", [value])
    }
}

pub(crate) fn gamma(value: &Expr) -> Result<Expr, GammaError> {
    symrs::math::gamma(value)
}

pub(crate) fn beta(a: &Expr, b: &Expr) -> Result<Expr, GammaError> {
    let denominator = gamma(&add([a.clone(), b.clone()]))?;
    Ok(mul([gamma(a)?, gamma(b)?]).div(&denominator)?)
}

pub(crate) fn factorial(n: u64) -> BigInt {
    (2..=n).map(BigInt::from).product()
}

pub(crate) fn binomial(n: u64, k: u64) -> BigInt {
    let k = k.min(n - k);
    (1..=k).fold(BigInt::one(), |value, j| (value * (n - k + j)) / j)
}

pub(crate) fn binomial_mass(n: u64, p: &Expr, k: u64) -> Expr {
    mul([
        int(binomial(n, k)),
        pow(p.clone(), k),
        pow(complement(p.clone()), n - k),
    ])
}

/// Probability of at least k successes in n iid Bernoulli(p) trials, with 1 <= k <= n.
pub(crate) fn binomial_tail(n: u64, k: u64, p: &Expr) -> Expr {
    if n == 1 || is_zero(p) || is_one(p) {
        return p.clone();
    }
    let mut coefficient = binomial(n, k);
    let q = complement(p.clone());
    add((k..=n).map(|j| {
        let term = mul([
            int(coefficient.clone()),
            pow(p.clone(), j),
            pow(q.clone(), n - j),
        ]);
        coefficient = (&coefficient * (n - j)) / (j + 1);
        term
    }))
}

fn domain(
    value: Expr,
    name: &'static str,
    predicate: &str,
    valid: impl FnOnce(&BigRational) -> bool,
) -> Result<Expr, ProbabilityError> {
    if let Some(exact) = value.as_rational() {
        return if valid(exact) {
            Ok(value)
        } else {
            Err(ProbabilityError::InvalidParameter(name))
        };
    }
    if is_exact_nonreal_gaussian(&value) {
        return Err(ProbabilityError::InvalidParameter(name));
    }
    Ok(guard(value, predicate))
}

fn guard(value: Expr, predicate: &str) -> Expr {
    value.with_domain_condition(DomainCondition::predicate(predicate, [value.clone()]))
}
