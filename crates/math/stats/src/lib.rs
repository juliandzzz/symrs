//! Exact symbolic distributions, Bayesian updates, and factor-graph inference.

pub mod bayes;
mod expressions;
pub mod graphical;
pub mod info;
mod moments;
pub mod multivariate;
mod pmf;
mod transforms;

pub use multivariate::{Dirichlet, MultivariateNormal, NormalInverseWishart, Wishart};

use std::borrow::Cow;

use num_traits::{Signed, Zero};
use symrs::math::upper_incomplete_gamma;
use symrs::{Piecewise, Predicate, erf};
use symrs_core::{Expr, ExprError};
use thiserror::Error;

use expressions::{
    add, beta, complement, div, exp, floor, gamma, int, is_one, is_zero, log, mul, neg,
    nonnegative, one, pi, positive, pow, power, probability, rat, real, sqrt, sub, zero,
};

/// Maximum count in an explicitly expanded factorial, binomial mass, or finite sum.
pub const MAX_EXACT_COUNT: u64 = 4096;

/// Exact distribution parameters and arguments may be symbolic; unresolved real domains are preserved.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Distribution(Law);

/// Errors in the construction or use of an exact probability law.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ProbabilityError {
    #[error("invalid probability parameter: {0}")]
    InvalidParameter(&'static str),
    #[error("{0} is not defined for this distribution")]
    Undefined(&'static str),
    #[error("{0} is not supported for these distributions")]
    Unsupported(&'static str),
    #[error("exact computation requires {requested} terms or factors; limit is {MAX_EXACT_COUNT}")]
    CountLimit { requested: u64 },
    #[error("the supplied inverse is constant in the transformed variable")]
    ConstantInverse,
    #[error("could not differentiate the supplied inverse: {0}")]
    Differentiation(#[from] symrs::math::DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Gamma(#[from] symrs::GammaError),
    #[error(transparent)]
    PolyGamma(#[from] symrs::PolyGammaError),
    #[error(transparent)]
    Matrix(#[from] symrs::SymbolicMatrixError),
    #[error(transparent)]
    ComplexPower(#[from] symrs::math::ComplexBranchError),
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Law {
    Normal(Expr, Expr),
    LogNormal(Expr, Expr),
    Exponential(Expr),
    Gamma(Expr, Expr),
    Beta(Expr, Expr),
    Uniform(Expr, Expr, Expr),
    ChiSquared(Expr),
    Cauchy(Expr, Expr),
    Poisson(Expr),
    Geometric(Expr),
    Binomial(u64, Expr),
    Bernoulli(Expr),
}

impl Distribution {
    /// Normal law parameterized by mean and strictly positive variance.
    pub fn normal(mean: Expr, variance: Expr) -> Result<Self, ProbabilityError> {
        Ok(Self(Law::Normal(
            real(mean)?,
            positive(variance, "variance")?,
        )))
    }

    /// Log-normal law parameterized by the mean and variance of the natural logarithm.
    pub fn log_normal(log_mean: Expr, log_variance: Expr) -> Result<Self, ProbabilityError> {
        Ok(Self(Law::LogNormal(
            real(log_mean)?,
            positive(log_variance, "log variance")?,
        )))
    }

    pub fn exponential(rate: Expr) -> Result<Self, ProbabilityError> {
        Ok(Self(Law::Exponential(positive(rate, "rate")?)))
    }

    /// Gamma law in shape–rate, not shape–scale, convention.
    pub fn gamma(shape: Expr, rate: Expr) -> Result<Self, ProbabilityError> {
        Ok(Self(Law::Gamma(
            positive(shape, "shape")?,
            positive(rate, "rate")?,
        )))
    }

    pub fn beta(alpha: Expr, beta: Expr) -> Result<Self, ProbabilityError> {
        Ok(Self(Law::Beta(
            positive(alpha, "alpha")?,
            positive(beta, "beta")?,
        )))
    }

    pub fn uniform(lower: Expr, upper: Expr) -> Result<Self, ProbabilityError> {
        let width = positive(
            sub(real(upper.clone())?, real(lower.clone())?),
            "upper minus lower",
        )?;
        Ok(Self(Law::Uniform(lower, upper, width)))
    }

    pub fn chi_squared(degrees_of_freedom: Expr) -> Result<Self, ProbabilityError> {
        Ok(Self(Law::ChiSquared(positive(
            degrees_of_freedom,
            "degrees of freedom",
        )?)))
    }

    pub fn cauchy(location: Expr, scale: Expr) -> Result<Self, ProbabilityError> {
        Ok(Self(Law::Cauchy(
            real(location)?,
            positive(scale, "scale")?,
        )))
    }

    pub fn poisson(rate: Expr) -> Result<Self, ProbabilityError> {
        Ok(Self(Law::Poisson(nonnegative(rate, "rate")?)))
    }

    /// Counts trials up to and including the first success, so the support starts at 1.
    pub fn geometric(p: Expr) -> Result<Self, ProbabilityError> {
        Ok(Self(Law::Geometric(positive(
            probability(p)?,
            "success probability",
        )?)))
    }

    pub fn binomial(trials: u64, p: Expr) -> Result<Self, ProbabilityError> {
        Ok(Self(Law::Binomial(trials, probability(p)?)))
    }

    pub fn bernoulli(p: Expr) -> Result<Self, ProbabilityError> {
        Ok(Self(Law::Bernoulli(probability(p)?)))
    }

    /// Family name and defining parameters in constructor order. Derived values
    /// such as the width of a uniform interval are not parameters.
    pub fn family_and_parameters(&self) -> (&'static str, Vec<(&'static str, Cow<'_, Expr>)>) {
        use Cow::{Borrowed, Owned};
        match &self.0 {
            Law::Normal(a, b) => (
                "Normal",
                vec![("Mean", Borrowed(a)), ("Variance", Borrowed(b))],
            ),
            Law::LogNormal(a, b) => (
                "Log-normal",
                vec![("Log mean", Borrowed(a)), ("Log variance", Borrowed(b))],
            ),
            Law::Exponential(a) => ("Exponential", vec![("Rate", Borrowed(a))]),
            Law::Gamma(a, b) => ("Gamma", vec![("Shape", Borrowed(a)), ("Rate", Borrowed(b))]),
            Law::Beta(a, b) => ("Beta", vec![("Alpha", Borrowed(a)), ("Beta", Borrowed(b))]),
            Law::Uniform(a, b, _) => (
                "Uniform",
                vec![("Lower", Borrowed(a)), ("Upper", Borrowed(b))],
            ),
            Law::ChiSquared(a) => ("Chi-squared", vec![("Degrees of freedom", Borrowed(a))]),
            Law::Cauchy(a, b) => (
                "Cauchy",
                vec![("Location", Borrowed(a)), ("Scale", Borrowed(b))],
            ),
            Law::Poisson(a) => ("Poisson", vec![("Rate", Borrowed(a))]),
            Law::Geometric(a) => ("Geometric", vec![("Success probability", Borrowed(a))]),
            Law::Binomial(n, a) => (
                "Binomial",
                vec![
                    ("Trials", Owned(int(*n))),
                    ("Success probability", Borrowed(a)),
                ],
            ),
            Law::Bernoulli(a) => ("Bernoulli", vec![("Success probability", Borrowed(a))]),
        }
    }

    /// PDF on the real line. Gamma and beta densities use zero at finite endpoints
    /// (an almost-everywhere representative, not the one-sided limits).
    pub fn pdf(&self, x: &Expr) -> Result<Piecewise, ProbabilityError> {
        let (lo, hi) = match &self.0 {
            Law::Normal(..) | Law::Cauchy(..) => (None, None),
            Law::LogNormal(..) | Law::Gamma(..) | Law::ChiSquared(..) => {
                (Some((zero(), false)), None)
            }
            Law::Exponential(..) => (Some((zero(), true)), None),
            Law::Beta(..) => (Some((zero(), false)), Some((one(), false))),
            Law::Uniform(a, b, _) => (Some((a.clone(), true)), Some((b.clone(), true))),
            _ => {
                return Err(ProbabilityError::Undefined(
                    "PDF of a discrete law; use PMF",
                ));
            }
        };
        let zero = self.0.guard(zero());
        supported(x, lo, hi, zero.clone(), zero, |value| self.density(value))
    }

    /// Right-continuous CDF on the real line. Discrete laws use floor internally.
    pub fn cdf(&self, x: &Expr) -> Result<Piecewise, ProbabilityError> {
        let zero = self.0.guard(zero());
        let one = self.0.guard(one());
        if let Some(point) = self.0.point_mass() {
            return supported(x, Some((int(point), true)), None, zero, one.clone(), |_| {
                Ok(one)
            });
        }
        let (lo, hi) = match &self.0 {
            Law::Normal(..) | Law::Cauchy(..) => (None, None),
            Law::Uniform(a, b, _) => (Some((a.clone(), false)), Some((b.clone(), false))),
            Law::Beta(..) => (Some((int(0), false)), Some((int(1), false))),
            Law::Bernoulli(_) => (Some((int(0), true)), Some((int(1), false))),
            Law::Binomial(n, _) => (Some((int(0), true)), Some((int(*n), false))),
            Law::Poisson(_) => (Some((int(0), true)), None),
            Law::Geometric(_) => (Some((int(1), true)), None),
            _ => (Some((int(0), false)), None),
        };
        supported(x, lo, hi, zero, one, |value| self.cumulative(value))
    }

    /// Exact closed-family convolution. Gamma and exponential operands must share a rate.
    pub fn independent_sum(&self, other: &Self) -> Result<Self, ProbabilityError> {
        use Law::*;
        let law = match (&self.0, &other.0) {
            (Normal(a, v), Normal(b, w)) => {
                Normal(add([a.clone(), b.clone()]), add([v.clone(), w.clone()]))
            }
            (Poisson(a), Poisson(b)) => Poisson(add([a.clone(), b.clone()])),
            (Gamma(a, r), Gamma(b, s)) if is_zero(&sub(r.clone(), s.clone())) => Gamma(
                add([a.clone(), b.clone()]),
                r.with_conditions(s.domain_conditions().iter().cloned()),
            ),
            (Exponential(r), Gamma(a, s)) | (Gamma(a, s), Exponential(r))
                if is_zero(&sub(r.clone(), s.clone())) =>
            {
                Gamma(
                    add([a.clone(), one()]),
                    r.with_conditions(s.domain_conditions().iter().cloned()),
                )
            }
            (Exponential(r), Exponential(s)) if is_zero(&sub(r.clone(), s.clone())) => Gamma(
                int(2),
                r.with_conditions(s.domain_conditions().iter().cloned()),
            ),
            _ => return Err(ProbabilityError::Unsupported("independent sum")),
        };
        Ok(Self(law))
    }

    fn density(&self, x: Expr) -> Result<Expr, ProbabilityError> {
        Ok(self.0.guard(match &self.0 {
            Law::Normal(m, v) => normal_density(x, m, v),
            Law::LogNormal(m, v) => div(normal_density(log(x.clone()), m, v), x),
            Law::Exponential(r) => mul([r.clone(), exp(neg(mul([r.clone(), x])))]),
            Law::Gamma(a, r) => gamma_density(x, a.clone(), r.clone())?,
            Law::ChiSquared(nu) => gamma_density(x, mul([nu.clone(), rat(1, 2)]), rat(1, 2))?,
            Law::Beta(a, b) => div(
                mul([
                    power(x.clone(), sub(a.clone(), one()))?,
                    power(complement(x), sub(b.clone(), one()))?,
                ]),
                beta(a, b)?,
            ),
            Law::Uniform(_, _, width) => div(one(), width.clone()),
            Law::Cauchy(m, s) => div(
                s.clone(),
                mul([pi(), add([pow(s.clone(), 2), pow(sub(x, m.clone()), 2)])]),
            ),
            _ => {
                return Err(ProbabilityError::Undefined(
                    "PDF of a discrete law; use PMF",
                ));
            }
        }))
    }

    fn cumulative(&self, x: Expr) -> Result<Expr, ProbabilityError> {
        Ok(self.0.guard(match &self.0 {
            Law::Normal(m, v) => normal_cdf(x, m, v),
            Law::LogNormal(m, v) => normal_cdf(log(x), m, v),
            Law::Exponential(r) => complement(exp(neg(mul([r.clone(), x])))),
            Law::Gamma(a, r) => gamma_cdf(a, mul([r.clone(), x]))?,
            Law::ChiSquared(nu) => gamma_cdf(&mul([nu.clone(), rat(1, 2)]), mul([rat(1, 2), x]))?,
            Law::Beta(a, b) => Expr::apply("BetaRegularized", [x, a.clone(), b.clone()]),
            Law::Uniform(a, _, width) => div(sub(x, a.clone()), width.clone()),
            Law::Cauchy(m, s) => add([
                rat(1, 2),
                div(Expr::arctan(div(sub(x, m.clone()), s.clone())), pi()),
            ]),
            Law::Bernoulli(p) => complement(p.clone()),
            Law::Binomial(n, p) => {
                let k = floor(x);
                Expr::apply(
                    "BetaRegularized",
                    [
                        complement(p.clone()),
                        sub(int(*n), k.clone()),
                        add([k, one()]),
                    ],
                )
            }
            Law::Poisson(r) => {
                let k = floor(x);
                if is_zero(&k) {
                    exp(neg(r.clone()))
                } else {
                    Expr::apply("GammaRegularized", [add([k, one()]), r.clone()])
                }
            }
            Law::Geometric(p) => {
                let k = floor(x);
                let base = complement(p.clone());
                if let Some(k) = k.as_rational().and_then(num_traits::ToPrimitive::to_u64)
                    && k <= MAX_EXACT_COUNT
                {
                    complement(pow(base, k))
                } else {
                    Expr::add([one(), neg(Expr::apply("Power", [base, k]))])
                }
            }
        }))
    }
}

impl Law {
    fn is_discrete(&self) -> bool {
        matches!(
            self,
            Self::Poisson(_) | Self::Geometric(_) | Self::Binomial(..) | Self::Bernoulli(_)
        )
    }

    fn point_mass(&self) -> Option<u64> {
        match self {
            Self::Poisson(p) | Self::Binomial(_, p) | Self::Bernoulli(p) if is_zero(p) => Some(0),
            Self::Binomial(0, _) => Some(0),
            Self::Binomial(n, p) if is_one(p) => Some(*n),
            Self::Bernoulli(p) | Self::Geometric(p) if is_one(p) => Some(1),
            _ => None,
        }
    }

    fn guard(&self, value: Expr) -> Expr {
        let params: &[&Expr] = match self {
            Self::Exponential(a)
            | Self::ChiSquared(a)
            | Self::Poisson(a)
            | Self::Geometric(a)
            | Self::Binomial(_, a)
            | Self::Bernoulli(a) => &[a],
            Self::Normal(a, b)
            | Self::LogNormal(a, b)
            | Self::Gamma(a, b)
            | Self::Beta(a, b)
            | Self::Cauchy(a, b) => &[a, b],
            Self::Uniform(_, _, width) => &[width],
        };
        value.with_conditions(
            params
                .iter()
                .flat_map(|p| p.domain_conditions().iter().cloned()),
        )
    }
}

fn supported(
    x: &Expr,
    lower: Option<(Expr, bool)>,
    upper: Option<(Expr, bool)>,
    below: Expr,
    above: Expr,
    inside: impl FnOnce(Expr) -> Result<Expr, ProbabilityError>,
) -> Result<Piecewise, ProbabilityError> {
    let argument = real(x.clone())?;
    let conditions = || argument.domain_conditions().iter().cloned();
    let below = below.with_conditions(conditions());
    let above = above.with_conditions(conditions());
    let mut branches = Vec::new();
    if let Some((lower, include)) = lower {
        let delta = sub(x.clone(), lower);
        if let Some(d) = delta.as_rational() {
            if d.is_negative() || (!include && d.is_zero()) {
                return Ok(piecewise([], below));
            }
        } else {
            let test = if include {
                Predicate::negative(delta)
            } else {
                Predicate::nonpositive(delta)
            };
            branches.push((below, test));
        }
    }
    if let Some((upper, include)) = upper {
        let delta = sub(x.clone(), upper);
        if let Some(d) = delta.as_rational() {
            if d.is_positive() || (!include && d.is_zero()) {
                return Ok(piecewise([], above));
            }
        } else {
            let test = if include {
                Predicate::positive(delta)
            } else {
                Predicate::nonnegative(delta)
            };
            branches.push((above, test));
        }
    }
    Ok(piecewise(
        branches,
        inside(argument.clone())?.with_conditions(conditions()),
    ))
}

fn piecewise(branches: impl IntoIterator<Item = (Expr, Predicate)>, default: Expr) -> Piecewise {
    Piecewise::new(branches, Some(default))
        .expect("probability constructors emit at most five branches")
}

fn normal_density(x: Expr, mean: &Expr, variance: &Expr) -> Expr {
    let z2 = pow(sub(x, mean.clone()), 2);
    let denom = mul([int(2), variance.clone()]);
    div(exp(neg(div(z2, denom.clone()))), sqrt(mul([pi(), denom])))
}

fn normal_cdf(x: Expr, mean: &Expr, variance: &Expr) -> Expr {
    let standardized = div(sub(x, mean.clone()), sqrt(mul([int(2), variance.clone()])));
    mul([rat(1, 2), add([one(), erf(standardized)])])
}

fn gamma_density(x: Expr, shape: Expr, rate: Expr) -> Result<Expr, ProbabilityError> {
    let kernel = mul([
        power(x.clone(), sub(shape.clone(), one()))?,
        exp(neg(mul([rate.clone(), x]))),
    ]);
    Ok(div(
        mul([power(rate, shape.clone())?, kernel]),
        gamma(&shape)?,
    ))
}

fn gamma_cdf(shape: &Expr, argument: Expr) -> Result<Expr, ProbabilityError> {
    Ok(complement(div(
        upper_incomplete_gamma(shape.clone(), argument),
        gamma(shape)?,
    )))
}

#[cfg(test)]
mod tests;
