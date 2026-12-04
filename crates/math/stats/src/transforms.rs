//! Generating functions and the monotone change-of-variables formula.

use symrs::math::principal_power;
use symrs::{Piecewise, differentiate, simplify_full};
use symrs_core::{Expr, Symbol, free_symbols};

use super::expressions::{
    abs, add, complement, div, exp, i, int, is_zero, log, mul, neg, one, positive, pow, power, rat,
    real, sqrt, sub, zero,
};
use super::{Distribution, Law, ProbabilityError, normal_density, supported};

impl Distribution {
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
            Law::LogNormal(m, v) => log_normal_cf(z, m, v),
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
                div(mul([p.clone(), ez]), denominator)
            }
            Law::Binomial(n, p) => pow(bernoulli_transform(p, z), *n),
            Law::Bernoulli(p) => bernoulli_transform(p, z),
        }))
    }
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

fn log_normal_cf(z: Expr, mean: &Expr, variance: &Expr) -> Expr {
    let used = free_symbols(&add([z.clone(), mean.clone(), variance.clone()]));
    let variable = (0usize..)
        .map(|k| Symbol::new(format!("__probability_z{k}")))
        .find(|name| !used.contains(name))
        .expect("the expression uses finitely many symbols");
    let x = Expr::symbol(variable.name());
    let log_x = add([mean.clone(), mul([sqrt(variance.clone()), x.clone()])]);
    let integrand = mul([
        exp(mul([z, exp(log_x)])),
        normal_density(x.clone(), &zero(), &one()),
    ]);
    let infinity = Expr::symbol("Infinity");
    Expr::apply(
        "Integrate",
        [
            integrand,
            Expr::apply("List", [x, neg(infinity.clone()), infinity]),
        ],
    )
}
