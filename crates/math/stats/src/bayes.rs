//! Exact conjugate posterior updates and one-step predictive laws.

use symrs::Piecewise;
use symrs_core::Expr;

use super::expressions::{
    add, beta_shapes, binomial, bounded_count, checked_sqrt, div, factorial, gamma, int, mul, neg,
    one, positive, pow, power, rat, real, sub, zero,
};
use super::{Distribution, Law, ProbabilityError, piecewise};

/// Beta conjugate state for Bernoulli and binomial sampling.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BetaPrior {
    alpha: Expr,
    beta: Expr,
}

/// Gamma conjugate state for independent unit-exposure Poisson observations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GammaPrior {
    shape: Expr,
    rate: Expr,
}

/// Normal prior for a normal location with known, common observation variance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NormalKnownVariance {
    mean: Expr,
    variance: Expr,
    observation_variance: Expr,
    predictive_variance: Expr,
}

/// Joint conjugate state `σ² ~ InvGamma(shape, scale)`, `μ | σ² ~ N(location, σ²/kappa)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NormalInverseGamma {
    location: Expr,
    kappa: Expr,
    shape: Expr,
    scale: Expr,
}

impl BetaPrior {
    pub fn new(alpha: Expr, beta: Expr) -> Result<Self, ProbabilityError> {
        let (alpha, beta) = beta_shapes(alpha, beta)?;
        Ok(Self { alpha, beta })
    }

    pub fn observe_binomial(&self, successes: u64, trials: u64) -> Result<Self, ProbabilityError> {
        let failures = trials
            .checked_sub(successes)
            .ok_or(ProbabilityError::InvalidParameter(
                "successes cannot exceed trials",
            ))?;
        Ok(Self {
            alpha: add([self.alpha.clone(), int(successes)]),
            beta: add([self.beta.clone(), int(failures)]),
        })
    }

    pub fn observe_bernoulli(&self, success: bool) -> Self {
        Self {
            alpha: add([self.alpha.clone(), int(u8::from(success))]),
            beta: add([self.beta.clone(), int(u8::from(!success))]),
        }
    }

    pub fn distribution(&self) -> Distribution {
        Distribution(Law::Beta(self.alpha.clone(), self.beta.clone()))
    }

    pub fn predictive_bernoulli(&self) -> Distribution {
        Distribution(Law::Bernoulli(
            self.distribution().mean().expect("a beta law has a mean"),
        ))
    }

    /// Beta-binomial mass for `successes` among `trials` future observations.
    pub fn predictive_binomial(
        &self,
        successes: u64,
        trials: u64,
    ) -> Result<Expr, ProbabilityError> {
        let Some(failures) = trials.checked_sub(successes) else {
            return Ok(self.distribution().0.guard(zero()));
        };
        bounded_count(trials)?;
        let numerator = mul([
            int(binomial(trials, successes)),
            rising(&self.alpha, successes),
            rising(&self.beta, failures),
        ]);
        let denominator = rising(&add([self.alpha.clone(), self.beta.clone()]), trials);
        Ok(self.distribution().0.guard(numerator.div(&denominator)?))
    }
}

impl GammaPrior {
    /// Shape–rate convention.
    pub fn new(shape: Expr, rate: Expr) -> Result<Self, ProbabilityError> {
        Ok(Self {
            shape: positive(shape, "shape")?,
            rate: positive(rate, "rate")?,
        })
    }

    pub fn observe_poisson(&self, total: u64, observations: u64) -> Result<Self, ProbabilityError> {
        if observations == 0 && total > 0 {
            return Err(ProbabilityError::InvalidParameter(
                "a nonzero total requires observations",
            ));
        }
        Ok(Self {
            shape: add([self.shape.clone(), int(total)]),
            rate: add([self.rate.clone(), int(observations)]),
        })
    }

    pub fn distribution(&self) -> Distribution {
        Distribution(Law::Gamma(self.shape.clone(), self.rate.clone()))
    }

    /// Negative-binomial predictive mass of a single future Poisson count.
    pub fn predictive_pmf(&self, count: u64) -> Result<Expr, ProbabilityError> {
        poisson_predictive_pmf(&self.shape, &self.rate, count)
    }
}

impl Distribution {
    /// Predictive mass for a single future unit-exposure Poisson count,
    /// using this Gamma law as the mixing distribution for the rate.
    pub fn predictive_pmf(&self, count: u64) -> Result<Expr, ProbabilityError> {
        let Law::Gamma(shape, rate) = &self.0 else {
            return Err(ProbabilityError::Unsupported("Poisson predictive mass"));
        };
        Ok(self.0.guard(poisson_predictive_pmf(shape, rate, count)?))
    }
}

impl NormalKnownVariance {
    pub fn new(
        mean: Expr,
        variance: Expr,
        observation_variance: Expr,
    ) -> Result<Self, ProbabilityError> {
        let variance = positive(variance, "prior variance")?;
        let observation_variance = positive(observation_variance, "observation variance")?;
        let predictive_variance = positive(
            add([variance.clone(), observation_variance.clone()]),
            "predictive variance",
        )?;
        Ok(Self {
            mean: real(mean)?,
            variance,
            observation_variance,
            predictive_variance,
        })
    }

    pub fn observe(&self, samples: &[Expr]) -> Result<Self, ProbabilityError> {
        if samples.is_empty() {
            return Ok(self.clone());
        }
        let sum = sum_samples(samples)?;
        let precision = add([
            div(one(), self.variance.clone()),
            div(int(samples.len()), self.observation_variance.clone()),
        ]);
        let variance = one().div(&precision)?;
        let target = add([
            div(self.mean.clone(), self.variance.clone()),
            div(sum, self.observation_variance.clone()),
        ]);
        Self::new(
            mul([variance.clone(), target]),
            variance,
            self.observation_variance.clone(),
        )
    }

    pub fn distribution(&self) -> Distribution {
        Distribution(Law::Normal(self.mean.clone(), self.variance.clone()))
    }

    pub fn predictive(&self) -> Distribution {
        Distribution(Law::Normal(
            self.mean.clone(),
            self.predictive_variance.clone(),
        ))
    }
}

impl NormalInverseGamma {
    /// Location, kappa, shape and scale, in constructor order.
    pub fn parameters(&self) -> [&Expr; 4] {
        [&self.location, &self.kappa, &self.shape, &self.scale]
    }

    pub fn new(
        location: Expr,
        kappa: Expr,
        shape: Expr,
        scale: Expr,
    ) -> Result<Self, ProbabilityError> {
        Ok(Self {
            location: real(location)?,
            kappa: positive(kappa, "kappa")?,
            shape: positive(shape, "shape")?,
            scale: positive(scale, "scale")?,
        })
    }

    pub fn observe(&self, samples: &[Expr]) -> Result<Self, ProbabilityError> {
        if samples.is_empty() {
            return Ok(self.clone());
        }
        let (sum, squares) =
            samples
                .iter()
                .try_fold((zero(), zero()), |(sum, squares), sample| {
                    let sample = real(sample.clone())?;
                    Ok::<_, ProbabilityError>((
                        add([sum, sample.clone()]),
                        add([squares, pow(sample, 2)]),
                    ))
                })?;
        let n = int(samples.len());
        let kappa = add([self.kappa.clone(), n.clone()]);
        let location = div(
            add([mul([self.kappa.clone(), self.location.clone()]), sum]),
            kappa.clone(),
        );
        let increment = sub(
            add([
                squares,
                mul([self.kappa.clone(), pow(self.location.clone(), 2)]),
            ]),
            mul([kappa.clone(), pow(location.clone(), 2)]),
        );
        let shape = add([self.shape.clone(), mul([rat(1, 2), n])]);
        let scale = add([self.scale.clone(), mul([rat(1, 2), increment])]);
        Ok(Self {
            location,
            kappa,
            shape,
            scale,
        })
    }

    /// Marginal posterior mean of `μ`; requires shape > 1/2.
    pub fn mean(&self) -> Result<Expr, ProbabilityError> {
        Ok(self.guard(
            self.location.clone().with_conditions(
                self.shape_above(rat(1, 2), "location mean")?
                    .domain_conditions()
                    .iter()
                    .cloned(),
            ),
        ))
    }

    /// Marginal posterior variance of `μ`; requires shape > 1.
    pub fn variance(&self) -> Result<Expr, ProbabilityError> {
        Ok(self.guard(div(self.variance_mean()?, self.kappa.clone())))
    }

    /// Posterior mean of `σ²`; requires shape > 1.
    pub fn variance_mean(&self) -> Result<Expr, ProbabilityError> {
        Ok(self.guard(div(
            self.scale.clone(),
            self.shape_above(one(), "variance mean")?,
        )))
    }

    /// Posterior variance of `σ²`; requires shape > 2.
    pub fn variance_variance(&self) -> Result<Expr, ProbabilityError> {
        let denominator = mul([
            pow(sub(self.shape.clone(), one()), 2),
            self.shape_above(int(2), "variance of variance")?,
        ]);
        Ok(self.guard(div(pow(self.scale.clone(), 2), denominator)))
    }

    /// Student-t predictive density, with `2*shape` degrees of freedom.
    pub fn predictive_pdf(&self, x: &Expr) -> Result<Piecewise, ProbabilityError> {
        let a_half = add([self.shape.clone(), rat(1, 2)]);
        let width = positive(
            mul([
                int(2),
                self.scale.clone(),
                add([self.kappa.clone(), one()]).div(&self.kappa)?,
            ]),
            "predictive width",
        )?;
        let distance = pow(sub(real(x.clone())?, self.location.clone()), 2);
        let kernel = add([one(), distance.div(&width)?]);
        let denominator = mul([
            gamma(&self.shape)?,
            checked_sqrt(mul([super::expressions::pi(), width]))?,
        ]);
        let value = mul([gamma(&a_half)?, power(kernel, neg(a_half))?]).div(&denominator)?;
        Ok(piecewise([], self.guard(value)))
    }

    pub fn predictive_mean(&self) -> Result<Expr, ProbabilityError> {
        self.mean()
    }

    pub fn predictive_variance(&self) -> Result<Expr, ProbabilityError> {
        Ok(self.guard(mul([
            self.variance_mean()?,
            div(add([self.kappa.clone(), one()]), self.kappa.clone()),
        ])))
    }

    fn shape_above(&self, threshold: Expr, moment: &'static str) -> Result<Expr, ProbabilityError> {
        positive(sub(self.shape.clone(), threshold), moment)
            .map_err(|_| ProbabilityError::Undefined(moment))
    }

    fn guard(&self, value: Expr) -> Expr {
        value.with_conditions(
            [&self.location, &self.kappa, &self.shape, &self.scale]
                .into_iter()
                .flat_map(|x| x.domain_conditions().iter().cloned()),
        )
    }
}

fn poisson_predictive_pmf(shape: &Expr, rate: &Expr, count: u64) -> Result<Expr, ProbabilityError> {
    bounded_count(count)?;
    let total_rate = add([rate.clone(), one()]);
    let factor = power(div(rate.clone(), total_rate.clone()), shape.clone())?;
    Ok(div(
        mul([rising(shape, count), factor]),
        mul([int(factorial(count)), pow(total_rate, count)]),
    ))
}

fn rising(base: &Expr, count: u64) -> Expr {
    mul((0..count).map(|k| add([base.clone(), int(k)])))
}

fn sum_samples(samples: &[Expr]) -> Result<Expr, ProbabilityError> {
    samples
        .iter()
        .try_fold(zero(), |sum, sample| Ok(add([sum, real(sample.clone())?])))
}
