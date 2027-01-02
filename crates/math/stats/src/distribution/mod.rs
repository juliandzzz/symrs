//! Exact symbolic scalar distributions, moments, PMFs, and transforms.

pub(crate) mod expressions;

use std::borrow::Cow;

use num_traits::{Signed, ToPrimitive, Zero};
use symrs::math::{erf, principal_power, upper_incomplete_gamma};
use symrs::{Piecewise, Predicate, differentiate, simplify_full};
use symrs_core::{Expr, ExprError, Symbol, free_symbols};
use thiserror::Error;

use expressions::{
    abs, add, beta, beta_shapes, binomial_mass, binomial_tail, bounded_count, checked_sqrt,
    complement, div, exp, factorial, floor, gamma, i, int, is_one, is_zero, log, mul, neg,
    nonnegative, one, pi, positive, pow, power, probability, rat, real, sqrt, sub, zero,
};

/// Maximum count in an explicitly expanded factorial, binomial mass, or finite sum.
pub const MAX_EXACT_COUNT: u64 = 4096;

/// Exact distribution parameters and arguments may be symbolic; unresolved real domains are preserved.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Distribution(pub(crate) Law);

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
    Gamma(#[from] symrs::math::GammaError),
    #[error(transparent)]
    PolyGamma(#[from] symrs::math::PolyGammaError),
    #[error(transparent)]
    Matrix(#[from] symrs::math::SymbolicMatrixError),
    #[error(transparent)]
    ComplexPower(#[from] symrs::math::ComplexBranchError),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum Law {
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
        let (alpha, beta) = beta_shapes(alpha, beta)?;
        Ok(Self(Law::Beta(alpha, beta)))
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

    /// Exact closed-family convolution. Gamma and exponential operands must share a rate;
    /// binomial operands must share a success probability.
    pub fn independent_sum(&self, other: &Self) -> Result<Self, ProbabilityError> {
        use Law::*;
        let law = match (&self.0, &other.0) {
            (Normal(a, v), Normal(b, w)) => {
                return Self::normal(add([a.clone(), b.clone()]), add([v.clone(), w.clone()]));
            }
            (Poisson(a), Poisson(b)) => return Self::poisson(add([a.clone(), b.clone()])),
            (Binomial(m, p), Binomial(n, q)) if is_zero(&sub(p.clone(), q.clone())) => Binomial(
                m.checked_add(*n).ok_or(ProbabilityError::InvalidParameter(
                    "total number of binomial trials exceeds u64",
                ))?,
                p.with_conditions(q.domain_conditions().iter().cloned()),
            ),
            (Gamma(a, r), Gamma(b, s)) if is_zero(&sub(r.clone(), s.clone())) => Gamma(
                positive(add([a.clone(), b.clone()]), "shape")?,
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

    /// Law of the ratio of independent draws. Centered normal operands produce a
    /// centered Cauchy law with scale equal to the ratio of standard deviations.
    pub fn independent_ratio(&self, denominator: &Self) -> Result<Self, ProbabilityError> {
        match (&self.0, &denominator.0) {
            (Law::Normal(m, v), Law::Normal(n, w)) if is_zero(m) && is_zero(n) => {
                let scale = checked_sqrt(v.div(w)?)?;
                Self::cauchy(zero(), self.0.guard(denominator.0.guard(scale)))
            }
            _ => Err(ProbabilityError::Unsupported("independent ratio")),
        }
    }

    fn density(&self, x: Expr) -> Result<Expr, ProbabilityError> {
        Ok(self.0.guard(match &self.0 {
            Law::Normal(m, v) => normal_density(x, m, v)?,
            Law::LogNormal(m, v) => normal_density(log(x.clone()), m, v)?.div(&x)?,
            Law::Exponential(r) => mul([r.clone(), exp(neg(mul([r.clone(), x])))]),
            Law::Gamma(a, r) => gamma_density(x, a.clone(), r.clone())?,
            Law::ChiSquared(nu) => gamma_density(x, mul([nu.clone(), rat(1, 2)]), rat(1, 2))?,
            Law::Beta(a, b) => mul([
                power(x.clone(), sub(a.clone(), one()))?,
                power(complement(x), sub(b.clone(), one()))?,
            ])
            .div(&beta(a, b)?)?,
            Law::Uniform(_, _, width) => one().div(width)?,
            Law::Cauchy(m, s) => {
                let radius = add([pow(s.clone(), 2), pow(sub(x, m.clone()), 2)]);
                s.div(&mul([pi(), radius]))?
            }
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
            Law::Beta(a, b) => beta_cdf(x, a.clone(), b.clone()),
            Law::Uniform(a, _, width) => div(sub(x, a.clone()), width.clone()),
            Law::Cauchy(m, s) => cauchy_cdf(x, m, s),
            Law::Bernoulli(p) => complement(p.clone()),
            Law::Binomial(n, p) => {
                let k = floor(x);
                beta_cdf(
                    complement(p.clone()),
                    sub(int(*n), k.clone()),
                    add([k, one()]),
                )
            }
            Law::Poisson(r) => poisson_cdf(add([floor(x), one()]), r.clone()),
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

    pub fn mean(&self) -> Result<Expr, ProbabilityError> {
        Ok(self.0.guard(match &self.0 {
            Law::Normal(m, _) => m.clone(),
            Law::LogNormal(m, v) => exp(add([m.clone(), mul([rat(1, 2), v.clone()])])),
            Law::Exponential(r) | Law::Geometric(r) => one().div(r)?,
            Law::Gamma(a, r) => a.div(r)?,
            Law::Beta(a, b) => a.div(&add([a.clone(), b.clone()]))?,
            Law::Uniform(a, b, _) => mul([rat(1, 2), add([a.clone(), b.clone()])]),
            Law::ChiSquared(nu) | Law::Poisson(nu) | Law::Bernoulli(nu) => nu.clone(),
            Law::Binomial(n, p) => mul([int(*n), p.clone()]),
            Law::Cauchy(..) => return Err(ProbabilityError::Undefined("mean")),
        }))
    }

    pub fn variance(&self) -> Result<Expr, ProbabilityError> {
        Ok(self.0.guard(match &self.0 {
            Law::Normal(_, v) => v.clone(),
            Law::LogNormal(m, v) => mul([
                sub(exp(v.clone()), one()),
                exp(add([mul([int(2), m.clone()]), v.clone()])),
            ]),
            Law::Exponential(r) => one().div(&pow(r.clone(), 2))?,
            Law::Gamma(a, r) => a.div(&pow(r.clone(), 2))?,
            Law::Beta(a, b) => {
                let s = add([a.clone(), b.clone()]);
                mul([a.clone(), b.clone()]).div(&mul([pow(s.clone(), 2), add([s, one()])]))?
            }
            Law::Uniform(_, _, width) => mul([rat(1, 12), pow(width.clone(), 2)]),
            Law::ChiSquared(nu) => mul([int(2), nu.clone()]),
            Law::Poisson(r) => r.clone(),
            Law::Geometric(p) => complement(p.clone()).div(&pow(p.clone(), 2))?,
            Law::Binomial(n, p) => mul([int(*n), bernoulli_variance(p)]),
            Law::Bernoulli(p) => bernoulli_variance(p),
            Law::Cauchy(..) => return Err(ProbabilityError::Undefined("variance")),
        }))
    }

    pub fn skewness(&self) -> Result<Expr, ProbabilityError> {
        if self.0.point_mass().is_some() {
            return Err(ProbabilityError::Undefined("skewness of a point mass"));
        }
        Ok(self.0.guard(match &self.0 {
            Law::Normal(..) | Law::Uniform(..) => zero(),
            Law::LogNormal(_, v) => {
                let e = exp(v.clone());
                mul([add([e.clone(), int(2)]), checked_sqrt(sub(e, one()))?])
            }
            Law::Exponential(_) => int(2),
            Law::Gamma(a, _) => int(2).div(&checked_sqrt(a.clone())?)?,
            Law::Beta(a, b) => {
                let s = add([a.clone(), b.clone()]);
                let numerator = mul([
                    int(2),
                    sub(b.clone(), a.clone()),
                    checked_sqrt(add([s.clone(), one()]))?,
                ]);
                numerator.div(&mul([
                    add([s, int(2)]),
                    checked_sqrt(mul([a.clone(), b.clone()]))?,
                ]))?
            }
            Law::ChiSquared(nu) => checked_sqrt(int(8).div(nu)?)?,
            Law::Poisson(r) => one().div(&checked_sqrt(r.clone())?)?,
            Law::Geometric(p) => {
                sub(int(2), p.clone()).div(&checked_sqrt(complement(p.clone()))?)?
            }
            Law::Binomial(n, p) => binomial_skewness(int(*n), p)?,
            Law::Bernoulli(p) => binomial_skewness(one(), p)?,
            Law::Cauchy(..) => return Err(ProbabilityError::Undefined("skewness")),
        }))
    }

    /// Standardized fourth central moment (normal kurtosis is 3).
    pub fn kurtosis(&self) -> Result<Expr, ProbabilityError> {
        Ok(add([int(3), self.excess_kurtosis()?]))
    }

    /// Standardized fourth central moment minus 3.
    pub fn excess_kurtosis(&self) -> Result<Expr, ProbabilityError> {
        if self.0.point_mass().is_some() {
            return Err(ProbabilityError::Undefined("kurtosis of a point mass"));
        }
        Ok(self.0.guard(match &self.0 {
            Law::Normal(..) => zero(),
            Law::LogNormal(_, v) => add([
                exp(mul([int(4), v.clone()])),
                mul([int(2), exp(mul([int(3), v.clone()]))]),
                mul([int(3), exp(mul([int(2), v.clone()]))]),
                int(-6),
            ]),
            Law::Exponential(_) => int(6),
            Law::Gamma(a, _) => int(6).div(a)?,
            Law::Beta(a, b) => beta_excess_kurtosis(a, b)?,
            Law::Uniform(..) => rat(-6, 5),
            Law::ChiSquared(nu) => int(12).div(nu)?,
            Law::Poisson(r) => one().div(r)?,
            Law::Geometric(p) => add([int(6), pow(p.clone(), 2).div(&complement(p.clone()))?]),
            Law::Binomial(n, p) => binomial_excess_kurtosis(int(*n), p)?,
            Law::Bernoulli(p) => binomial_excess_kurtosis(one(), p)?,
            Law::Cauchy(..) => return Err(ProbabilityError::Undefined("kurtosis")),
        }))
    }

    /// PMF at an integer, returning zero outside the support.
    pub fn pmf(&self, k: i64) -> Result<Expr, ProbabilityError> {
        self.mass_at_count(u64::try_from(k).ok())
    }

    /// PMF at a real or symbolic argument, returning zero at noninteger points.
    /// The symbolic branch uses exact powers and combinatorial function heads;
    /// branches at support endpoints implement the empty-product convention.
    pub fn pmf_at(&self, k: &Expr) -> Result<Piecewise, ProbabilityError> {
        if !self.0.is_discrete() {
            return Err(ProbabilityError::Undefined(
                "PMF of a continuous law; use PDF",
            ));
        }
        let argument = real(k.clone())?;
        let restrict = |value: Expr| {
            self.0
                .guard(value.with_conditions(argument.domain_conditions().iter().cloned()))
        };
        if let Some(value) = k.as_rational() {
            if value.is_negative() || !value.is_integer() {
                return Ok(piecewise([], restrict(zero())));
            }
            if let Some(count) = value.to_u64() {
                return Ok(piecewise([], restrict(self.mass_at_count(Some(count))?)));
            }
        }
        if let Some(point) = self.0.point_mass() {
            return Ok(piecewise(
                [(restrict(one()), Predicate::equal(k.clone(), int(point)))],
                restrict(zero()),
            ));
        }
        let (branches, default) = self.symbolic_mass(k);
        Ok(piecewise(
            branches
                .into_iter()
                .map(|(value, condition)| (restrict(value), condition)),
            restrict(default),
        ))
    }

    fn mass_at_count(&self, count: Option<u64>) -> Result<Expr, ProbabilityError> {
        if let Some(point) = self.0.point_mass() {
            return Ok(self.0.guard(int(u8::from(count == Some(point)))));
        }
        Ok(self.0.guard(match (&self.0, count) {
            (Law::Bernoulli(p), Some(0)) => complement(p.clone()),
            (Law::Bernoulli(p), Some(1)) => p.clone(),
            (Law::Binomial(n, p), Some(k)) if k <= *n => {
                bounded_count(*n)?;
                binomial_mass(*n, p, k)
            }
            (Law::Poisson(rate), Some(k)) => {
                bounded_count(k)?;
                mul([
                    exp(neg(rate.clone())),
                    div(pow(rate.clone(), k), int(factorial(k))),
                ])
            }
            (Law::Geometric(p), Some(k)) if k > 0 => {
                bounded_count(k - 1)?;
                mul([p.clone(), pow(complement(p.clone()), k - 1)])
            }
            (Law::Bernoulli(_) | Law::Binomial(..) | Law::Poisson(_) | Law::Geometric(_), _) => {
                zero()
            }
            _ => {
                return Err(ProbabilityError::Undefined(
                    "PMF of a continuous law; use PDF",
                ));
            }
        }))
    }

    fn symbolic_mass(&self, k: &Expr) -> (Vec<(Expr, Predicate)>, Expr) {
        let eq = |point| Predicate::equal(k.clone(), int(point));
        let lt = |point| Predicate::negative(sub(k.clone(), int(point)));
        let noninteger = || Predicate::not_equal(k.clone(), floor(k.clone()));
        match &self.0 {
            Law::Bernoulli(p) => (
                vec![(complement(p.clone()), eq(0)), (p.clone(), eq(1))],
                zero(),
            ),
            Law::Binomial(n, p) => {
                let q = complement(p.clone());
                let branches = vec![
                    (count_power(q.clone(), *n), eq(0)),
                    (count_power(p.clone(), *n), eq(*n)),
                    (zero(), lt(0)),
                    (zero(), Predicate::positive(sub(k.clone(), int(*n)))),
                    (zero(), noninteger()),
                ];
                let value = mul([
                    Expr::apply("Binomial", [int(*n), k.clone()]),
                    formal_power(p.clone(), k.clone()),
                    formal_power(q, sub(int(*n), k.clone())),
                ]);
                (branches, value)
            }
            Law::Poisson(r) => {
                let p_zero = exp(neg(r.clone()));
                let branches = vec![
                    (p_zero.clone(), eq(0)),
                    (zero(), lt(0)),
                    (zero(), noninteger()),
                ];
                let value = mul([
                    p_zero,
                    div(
                        formal_power(r.clone(), k.clone()),
                        Expr::apply("Factorial", [k.clone()]),
                    ),
                ]);
                (branches, value)
            }
            Law::Geometric(p) => {
                let branches = vec![(p.clone(), eq(1)), (zero(), lt(1)), (zero(), noninteger())];
                let value = mul([
                    p.clone(),
                    formal_power(complement(p.clone()), sub(k.clone(), one())),
                ]);
                (branches, value)
            }
            _ => unreachable!("symbolic mass is constructed only for discrete laws"),
        }
    }

    /// Moment generating function on its real convergence domain containing zero.
    /// Log-normal and Cauchy laws have no such domain.
    pub fn mgf(&self, t: &Expr) -> Result<Expr, ProbabilityError> {
        if matches!(&self.0, Law::LogNormal(..) | Law::Cauchy(..)) {
            return Err(ProbabilityError::Undefined("moment generating function"));
        }
        let t = real(t.clone())?;
        self.generating_value(t, false)
    }

    /// Characteristic function `E[exp(i t X)]` for real `t`.
    /// For a log-normal law, the result is an exact convergent Gaussian integral.
    pub fn cf(&self, t: &Expr) -> Result<Expr, ProbabilityError> {
        let t = real(t.clone())?;
        self.generating_value(t, true)
    }

    /// Cumulant generating function, defined wherever the real MGF exists.
    pub fn cgf(&self, t: &Expr) -> Result<Expr, ProbabilityError> {
        Ok(log(self.mgf(t)?))
    }

    /// Density after a monotone change of variable with the specified inverse.
    ///
    /// `inverse` must be a differentiable inverse on the open image interval
    /// `(lower, upper)` (use `None` for an unbounded end). The caller certifies
    /// the inverse and that this interval is the image of the source support,
    /// up to endpoints of measure zero. Returns zero outside that interval.
    pub fn transformed_pdf(
        &self,
        variable: &Symbol,
        inverse: &Expr,
        lower: Option<Expr>,
        upper: Option<Expr>,
    ) -> Result<Piecewise, ProbabilityError> {
        if self.0.is_discrete() {
            return Err(ProbabilityError::Undefined(
                "transformed PDF of a discrete law",
            ));
        }
        if lower
            .iter()
            .chain(upper.iter())
            .any(|bound| bound.contains_symbol(variable))
        {
            return Err(ProbabilityError::InvalidParameter(
                "image endpoints cannot depend on the transformed variable",
            ));
        }
        let real_lower = lower.clone().map(real).transpose()?;
        let real_upper = upper.clone().map(real).transpose()?;
        let width = match (&real_lower, &real_upper) {
            (Some(lower), Some(upper)) => {
                Some(positive(sub(upper.clone(), lower.clone()), "image width")?)
            }
            _ => None,
        };
        let bounds = real_lower
            .iter()
            .chain(real_upper.iter())
            .chain(width.iter());
        let domain: Vec<_> = bounds
            .flat_map(|b| b.domain_conditions().iter().cloned())
            .collect();
        let inverse = real(inverse.clone())?;
        let derivative = simplify_full(&differentiate(&inverse, variable)?, None);
        if is_zero(&derivative) {
            return Err(ProbabilityError::ConstantInverse);
        }
        let outside = self.0.guard(zero()).with_conditions(domain.iter().cloned());
        supported(
            &Expr::symbol(variable.name()),
            lower.map(|value| (value, false)),
            upper.map(|value| (value, false)),
            outside.clone(),
            outside,
            |_| Ok(mul([self.density(inverse)?, abs(derivative)]).with_conditions(domain)),
        )
    }

    fn generating_value(&self, t: Expr, characteristic: bool) -> Result<Expr, ProbabilityError> {
        if is_zero(&t) {
            return Ok(self
                .0
                .guard(one().with_conditions(t.domain_conditions().iter().cloned())));
        }
        let z = if characteristic {
            mul([i(), t.clone()])
        } else {
            t.clone()
        };
        if let Some(point) = self.0.point_mass() {
            return Ok(self.0.guard(exp(mul([int(point), z]))));
        }
        Ok(self.0.guard(match &self.0 {
            Law::Normal(m, v) => exp(add([
                mul([m.clone(), z.clone()]),
                mul([rat(1, 2), v.clone(), pow(z, 2)]),
            ])),
            Law::LogNormal(m, v) => log_normal_cf(z, m, v)?,
            Law::Exponential(r) => gamma_transform(z, one(), r, characteristic)?,
            Law::Gamma(a, r) => gamma_transform(z, a.clone(), r, characteristic)?,
            Law::ChiSquared(nu) => {
                gamma_transform(z, mul([nu.clone(), rat(1, 2)]), &rat(1, 2), characteristic)?
            }
            Law::Beta(a, b) => Expr::apply(
                "Hypergeometric1F1",
                [a.clone(), add([a.clone(), b.clone()]), z],
            ),
            Law::Uniform(a, _, width) => mul([
                exp(mul([a.clone(), z.clone()])),
                Expr::apply(
                    "Hypergeometric1F1",
                    [one(), int(2), mul([width.clone(), z])],
                ),
            ]),
            Law::Cauchy(m, scale) => exp(sub(mul([m.clone(), z]), mul([scale.clone(), abs(t)]))),
            Law::Poisson(r) => exp(mul([r.clone(), sub(exp(z), one())])),
            Law::Geometric(p) => {
                let ez = exp(z);
                let denominator = complement(mul([complement(p.clone()), ez.clone()]));
                let denominator = convergence(denominator, characteristic)?;
                mul([p.clone(), ez]).div(&denominator)?
            }
            Law::Binomial(n, p) => pow(bernoulli_transform(p, z), *n),
            Law::Bernoulli(p) => bernoulli_transform(p, z),
        }))
    }
}

impl Law {
    pub(crate) fn is_discrete(&self) -> bool {
        matches!(
            self,
            Self::Poisson(_) | Self::Geometric(_) | Self::Binomial(..) | Self::Bernoulli(_)
        )
    }

    pub(crate) fn point_mass(&self) -> Option<u64> {
        match self {
            Self::Poisson(p) | Self::Binomial(_, p) | Self::Bernoulli(p) if is_zero(p) => Some(0),
            Self::Binomial(0, _) => Some(0),
            Self::Binomial(n, p) if is_one(p) => Some(*n),
            Self::Bernoulli(p) | Self::Geometric(p) if is_one(p) => Some(1),
            _ => None,
        }
    }

    pub(crate) fn guard(&self, value: Expr) -> Expr {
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

pub(crate) fn supported(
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

pub(crate) fn piecewise(
    branches: impl IntoIterator<Item = (Expr, Predicate)>,
    default: Expr,
) -> Piecewise {
    Piecewise::new(branches, Some(default))
        .expect("probability constructors emit at most five branches")
}

fn normal_density(x: Expr, mean: &Expr, variance: &Expr) -> Result<Expr, ExprError> {
    let z2 = pow(sub(x, mean.clone()), 2);
    let denom = mul([int(2), variance.clone()]);
    exp(neg(z2.div(&denom)?)).div(&checked_sqrt(mul([pi(), denom]))?)
}

fn normal_cdf(x: Expr, mean: &Expr, variance: &Expr) -> Expr {
    let standardized = div(sub(x, mean.clone()), sqrt(mul([int(2), variance.clone()])));
    mul([rat(1, 2), add([one(), erf(standardized)])])
}

fn cauchy_cdf(x: Expr, location: &Expr, scale: &Expr) -> Expr {
    let z = div(sub(x, location.clone()), scale.clone());
    let probability = match z
        .as_rational()
        .filter(|q| q.is_integer())
        .and_then(|q| q.numer().to_i8())
    {
        Some(0) => rat(1, 2),
        Some(1) => rat(3, 4),
        Some(-1) => rat(1, 4),
        _ => return add([rat(1, 2), div(Expr::arctan(z), pi())]),
    };
    probability.with_conditions(z.domain_conditions().iter().cloned())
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

fn beta_cdf(x: Expr, a: Expr, b: Expr) -> Expr {
    // The rank-a order statistic of a+b-1 uniforms has the Beta(a,b) law.
    if x.as_rational().is_some()
        && let (Some(a), Some(b)) = (positive_integer(&a), positive_integer(&b))
        && let Some(n) = a.checked_add(b - 1).filter(|&n| n <= MAX_EXACT_COUNT)
    {
        return binomial_tail(n, a, &x);
    }
    Expr::apply("BetaRegularized", [x, a, b])
}

fn gamma_cdf(shape: &Expr, argument: Expr) -> Result<Expr, ProbabilityError> {
    if let Some(value) = erlang_survival(shape, &argument) {
        return Ok(complement(value));
    }
    Ok(complement(div(
        upper_incomplete_gamma(shape.clone(), argument),
        gamma(shape)?,
    )))
}

fn poisson_cdf(shape: Expr, rate: Expr) -> Expr {
    // The (k+1)-st arrival is after time 1 exactly when the count is at most k.
    if is_one(&shape) {
        return exp(neg(rate));
    }
    erlang_survival(&shape, &rate).unwrap_or_else(|| Expr::apply("GammaRegularized", [shape, rate]))
}

fn erlang_survival(shape: &Expr, argument: &Expr) -> Option<Expr> {
    argument.as_rational()?;
    let n = positive_integer(shape).filter(|&n| n <= MAX_EXACT_COUNT)?;
    let sum = (1..n).rev().fold(one(), |tail, k| {
        add([one(), div(mul([argument.clone(), tail]), int(k))])
    });
    Some(mul([exp(neg(argument.clone())), sum]))
}

fn positive_integer(value: &Expr) -> Option<u64> {
    let value = value.as_rational()?;
    if !value.is_integer() {
        return None;
    }
    value.numer().to_u64().filter(|&n| n > 0)
}

fn beta_excess_kurtosis(a: &Expr, b: &Expr) -> Result<Expr, ExprError> {
    let s = add([a.clone(), b.clone()]);
    let ab = mul([a.clone(), b.clone()]);
    let s2 = add([s.clone(), int(2)]);
    let numerator = sub(
        mul([pow(sub(a.clone(), b.clone()), 2), add([s.clone(), one()])]),
        mul([ab.clone(), s2.clone()]),
    );
    mul([int(6), numerator]).div(&mul([ab, s2, add([s, int(3)])]))
}

fn bernoulli_variance(p: &Expr) -> Expr {
    mul([p.clone(), complement(p.clone())])
}

fn binomial_skewness(n: Expr, p: &Expr) -> Result<Expr, ExprError> {
    let deviation = checked_sqrt(mul([n, bernoulli_variance(p)]))?;
    complement(mul([int(2), p.clone()])).div(&deviation)
}

fn binomial_excess_kurtosis(n: Expr, p: &Expr) -> Result<Expr, ExprError> {
    let pq = bernoulli_variance(p);
    complement(mul([int(6), pq.clone()])).div(&mul([n, pq]))
}

fn count_power(base: Expr, exponent: u64) -> Expr {
    if exponent <= MAX_EXACT_COUNT {
        pow(base, exponent)
    } else {
        formal_power(base, int(exponent))
    }
}

fn formal_power(base: Expr, exponent: Expr) -> Expr {
    Expr::apply("Power", [base, exponent])
}

fn gamma_transform(
    z: Expr,
    a: Expr,
    r: &Expr,
    characteristic: bool,
) -> Result<Expr, ProbabilityError> {
    let denominator = complement(div(z, r.clone()));
    let exponent = neg(a);
    if characteristic {
        return Ok(principal_power(denominator, exponent)?);
    }
    Ok(power(convergence(denominator, false)?, exponent)?)
}

fn convergence(denominator: Expr, characteristic: bool) -> Result<Expr, ProbabilityError> {
    if characteristic {
        Ok(denominator)
    } else {
        positive(denominator, "outside the real MGF convergence domain")
    }
}

fn bernoulli_transform(p: &Expr, z: Expr) -> Expr {
    add([complement(p.clone()), mul([p.clone(), exp(z)])])
}

fn log_normal_cf(z: Expr, mean: &Expr, variance: &Expr) -> Result<Expr, ExprError> {
    let used = free_symbols(&add([z.clone(), mean.clone(), variance.clone()]));
    let variable = (0usize..)
        .map(|k| Symbol::new(format!("__probability_z{k}")))
        .find(|name| !used.contains(name))
        .expect("the expression uses finitely many symbols");
    let x = Expr::symbol(variable.name());
    let log_x = add([mean.clone(), mul([sqrt(variance.clone()), x.clone()])]);
    let integrand = mul([
        exp(mul([z, exp(log_x)])),
        normal_density(x.clone(), &zero(), &one())?,
    ]);
    let infinity = Expr::symbol("Infinity");
    Ok(Expr::apply(
        "Integrate",
        [
            integrand,
            Expr::apply("List", [x, neg(infinity.clone()), infinity]),
        ],
    ))
}

#[cfg(test)]
mod tests;
