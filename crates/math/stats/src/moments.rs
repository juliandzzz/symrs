//! Exact means, variances, and standardized central moments.

use symrs_core::Expr;

use super::expressions::{add, complement, div, exp, int, mul, one, pow, rat, sqrt, sub, zero};
use super::{Distribution, Law, ProbabilityError};

impl Distribution {
    pub fn mean(&self) -> Result<Expr, ProbabilityError> {
        Ok(self.0.guard(match &self.0 {
            Law::Normal(m, _) => m.clone(),
            Law::LogNormal(m, v) => exp(add([m.clone(), mul([rat(1, 2), v.clone()])])),
            Law::Exponential(r) => div(one(), r.clone()),
            Law::Gamma(a, r) => div(a.clone(), r.clone()),
            Law::Beta(a, b) => div(a.clone(), add([a.clone(), b.clone()])),
            Law::Uniform(a, b, _) => mul([rat(1, 2), add([a.clone(), b.clone()])]),
            Law::ChiSquared(nu) | Law::Poisson(nu) | Law::Bernoulli(nu) => nu.clone(),
            Law::Geometric(p) => div(one(), p.clone()),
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
            Law::Exponential(r) => div(one(), pow(r.clone(), 2)),
            Law::Gamma(a, r) => div(a.clone(), pow(r.clone(), 2)),
            Law::Beta(a, b) => {
                let s = add([a.clone(), b.clone()]);
                div(
                    mul([a.clone(), b.clone()]),
                    mul([pow(s.clone(), 2), add([s, one()])]),
                )
            }
            Law::Uniform(_, _, width) => mul([rat(1, 12), pow(width.clone(), 2)]),
            Law::ChiSquared(nu) => mul([int(2), nu.clone()]),
            Law::Poisson(r) => r.clone(),
            Law::Geometric(p) => div(complement(p.clone()), pow(p.clone(), 2)),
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
                mul([add([e.clone(), int(2)]), sqrt(sub(e, one()))])
            }
            Law::Exponential(_) => int(2),
            Law::Gamma(a, _) => div(int(2), sqrt(a.clone())),
            Law::Beta(a, b) => {
                let s = add([a.clone(), b.clone()]);
                let numerator = mul([
                    int(2),
                    sub(b.clone(), a.clone()),
                    sqrt(add([s.clone(), one()])),
                ]);
                div(
                    numerator,
                    mul([add([s, int(2)]), sqrt(mul([a.clone(), b.clone()]))]),
                )
            }
            Law::ChiSquared(nu) => sqrt(div(int(8), nu.clone())),
            Law::Poisson(r) => div(one(), sqrt(r.clone())),
            Law::Geometric(p) => div(sub(int(2), p.clone()), sqrt(complement(p.clone()))),
            Law::Binomial(n, p) => binomial_skewness(int(*n), p),
            Law::Bernoulli(p) => binomial_skewness(one(), p),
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
            Law::Gamma(a, _) => div(int(6), a.clone()),
            Law::Beta(a, b) => beta_excess_kurtosis(a, b),
            Law::Uniform(..) => rat(-6, 5),
            Law::ChiSquared(nu) => div(int(12), nu.clone()),
            Law::Poisson(r) => div(one(), r.clone()),
            Law::Geometric(p) => add([int(6), div(pow(p.clone(), 2), complement(p.clone()))]),
            Law::Binomial(n, p) => binomial_excess_kurtosis(int(*n), p),
            Law::Bernoulli(p) => binomial_excess_kurtosis(one(), p),
            Law::Cauchy(..) => return Err(ProbabilityError::Undefined("kurtosis")),
        }))
    }
}

fn beta_excess_kurtosis(a: &Expr, b: &Expr) -> Expr {
    let s = add([a.clone(), b.clone()]);
    let ab = mul([a.clone(), b.clone()]);
    let s2 = add([s.clone(), int(2)]);
    let numerator = sub(
        mul([pow(sub(a.clone(), b.clone()), 2), add([s.clone(), one()])]),
        mul([ab.clone(), s2.clone()]),
    );
    div(mul([int(6), numerator]), mul([ab, s2, add([s, int(3)])]))
}

fn bernoulli_variance(p: &Expr) -> Expr {
    mul([p.clone(), complement(p.clone())])
}

fn binomial_skewness(n: Expr, p: &Expr) -> Expr {
    div(
        complement(mul([int(2), p.clone()])),
        sqrt(mul([n, bernoulli_variance(p)])),
    )
}

fn binomial_excess_kurtosis(n: Expr, p: &Expr) -> Expr {
    let pq = bernoulli_variance(p);
    div(complement(mul([int(6), pq.clone()])), mul([n, pq]))
}
