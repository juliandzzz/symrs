//! Hyperexponential reduction: remove exact derivatives before adjoining
//! the independent Ei, Gaussian, or incomplete-gamma moments.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use symrs_core::check_cancelled;

use crate::math::differentiate;
use crate::math::special::{
    gamma::upper_incomplete_gamma,
    integrals::{erfi, exp_integral_ei},
};
use crate::math::{PredicateDecision, erf, is_exact_negative, is_exact_positive};
use crate::{Expr, ExprView, Symbol, exp, pi};

use super::exact::{moments, normal, proportional, ratio};
use super::{Result, RischLimits, check_degree};

pub(super) fn integrate(
    source: &Expr,
    phase: &Expr,
    x: &Symbol,
    limits: RischLimits,
) -> Result<Option<Expr>> {
    if let Some(value) = proportional(source, exp_integral_ei(phase.clone()), x)? {
        return Ok(Some(value));
    }
    if let Some(value) = fixed_shape(source, phase, x)? {
        return Ok(Some(value));
    }
    if let Some(profile) = Profile::power(phase, x)?
        && let Some(value) = profile.reduce(source, phase, x, limits)?
    {
        return Ok(Some(value));
    }
    // A finite pole can determine the missing translation in the Ei argument.
    for node in source.subexprs() {
        check_cancelled()?;
        if let ExprView::Pow { base, exponent } = node.view()
            && exponent.is_negative()
            && base.contains_symbol(x)
            && let Some(profile) = Profile::linear(phase, base, x)?
            && let Some(value) = profile.reduce(source, phase, x, limits)?
        {
            return Ok(Some(value));
        }
    }
    Ok(None)
}

fn fixed_shape(source: &Expr, phase: &Expr, x: &Symbol) -> Result<Option<Expr>> {
    let v = -phase;
    if is_exact_positive(&v) == PredicateDecision::False {
        return Ok(None);
    }
    let (rate, power) = split_constant(&v, x, false);
    for node in source.subexprs() {
        check_cancelled()?;
        let (base, exponent) = match node.view() {
            ExprView::RationalPow { base, exponent } => (base, Expr::from(exponent.clone())),
            ExprView::Function {
                function,
                args: [base],
            } if function.name() == "sqrt" => (base, Expr::rational(1, 2)?),
            ExprView::Function {
                function,
                args: [base, exponent],
            } if function.name() == "real_power" && !exponent.contains_symbol(x) => {
                (base, exponent.clone())
            }
            _ => continue,
        };
        if !base.contains_symbol(x) {
            continue;
        }
        let direct = *base == v;
        let n = if direct {
            Expr::from(1)
        } else if rate.as_rational().is_some_and(Signed::is_negative) {
            continue;
        } else if *base == power {
            Expr::from(1)
        } else if let ExprView::Pow {
            base: inner,
            exponent,
        } = power.view()
            && base == inner
        {
            Expr::from(exponent.clone())
        } else {
            continue;
        };
        let Ok(du) = differentiate(base, x) else {
            continue;
        };
        let Some(weight) = ratio(source, &(node * du * exp(phase)))? else {
            continue;
        };
        if weight.contains_symbol(x) {
            continue;
        }
        let shape = (exponent + 1).div(&n)?;
        let gamma = upper_incomplete_gamma(shape, v.clone());
        if direct {
            return Ok(Some(-weight * gamma));
        }
        // For v = a u^n the scale f/DΓ is locally constant. Keeping the
        // ratio avoids assuming (a u^n)^s = a^s u^(ns) across real branches.
        let Ok(dgamma) = differentiate(&gamma, x) else {
            continue;
        };
        if let Some(scale) = ratio(source, &dgamma)? {
            return Ok(Some(scale * gamma));
        }
    }
    Ok(None)
}

/// P = offset + rate * u^n, with both coefficients independent of x.
struct Profile {
    u: Expr,
    n: i64,
    rate: Expr,
    offset: Expr,
}

impl Profile {
    fn power(phase: &Expr, x: &Symbol) -> Result<Option<Self>> {
        let (offset, varying) = split_constant(phase, x, true);
        let (rate, power) = split_constant(&varying, x, false);
        if let ExprView::Pow { base, exponent } = power.view()
            && let Some(n) = exponent.to_i64().filter(|n| *n > 1)
        {
            return Ok(Some(Self {
                u: base.clone(),
                n,
                rate,
                offset,
            }));
        }
        // For a polynomial written in expanded form the next-to-leading
        // coefficient uniquely fixes the translation. Verify all lower terms.
        let coordinate = Expr::from(x);
        let Some(coeffs) = moments(phase, &Expr::from(1), &coordinate, x)? else {
            return Ok(None);
        };
        let Some((&n, rate)) = coeffs.last_key_value() else {
            return Ok(None);
        };
        if n < 2 {
            return Ok(None);
        }
        let shift = coeffs
            .get(&(n - 1))
            .cloned()
            .unwrap_or_else(|| Expr::from(0))
            .div(&(rate * n))?;
        // A nonzero translation fills every positive power. Reject sparse
        // near misses before expanding a potentially huge binomial.
        if !shift.is_zero() && coeffs.len() < n as usize {
            return Ok(None);
        }
        let u = coordinate + shift;
        let offset = normal(&(phase - rate * u.pow_i64(n)?))?;
        Ok((!offset.contains_symbol(x)).then(|| Self {
            u,
            n,
            rate: rate.clone(),
            offset,
        }))
    }

    fn linear(phase: &Expr, u: &Expr, x: &Symbol) -> Result<Option<Self>> {
        let (Ok(dp), Ok(du)) = (differentiate(phase, x), differentiate(u, x)) else {
            return Ok(None);
        };
        let Some(rate) = ratio(&dp, &du)? else {
            return Ok(None);
        };
        if rate.is_zero() || rate.contains_symbol(x) {
            return Ok(None);
        }
        let offset = normal(&(phase - &rate * u))?;
        Ok((!offset.contains_symbol(x)).then(|| Self {
            u: u.clone(),
            n: 1,
            rate,
            offset,
        }))
    }

    fn reduce(
        &self,
        source: &Expr,
        phase: &Expr,
        x: &Symbol,
        limits: RischLimits,
    ) -> Result<Option<Expr>> {
        let kernel = exp(phase);
        let Some(mut modes) = moments(source, &kernel, &self.u, x)? else {
            return Ok(None);
        };
        let mut polynomial = Vec::new();
        // D(u^j exp(P)) / (D(u) exp(P)) = j u^(j−1) + n rate u^(j+n−1).
        // At either end remove the extreme power, strictly narrowing support
        // toward the n residual degrees −1, …, n−2.
        let leading = &self.rate * self.n;
        while let Some((&k, _)) = modes.last_key_value().filter(|(k, _)| **k >= self.n - 1) {
            check_cancelled()?;
            let j = k - self.n + 1;
            check_degree(j, limits)?;
            let value = modes.remove(&k).expect("highest mode").div(&leading)?;
            polynomial.push(&value * self.u.pow_i64(j)?);
            if j != 0 {
                accumulate(&mut modes, j - 1, -value * j);
            }
        }
        while let Some((&k, _)) = modes.first_key_value().filter(|(k, _)| **k < -1) {
            check_cancelled()?;
            let j = k + 1;
            check_degree(j, limits)?;
            let value = modes.remove(&k).expect("lowest mode").div(&Expr::from(j))?;
            polynomial.push(&value * self.u.pow_i64(j)?);
            accumulate(&mut modes, k + self.n, -value * &leading);
        }
        if modes.is_empty() {
            return Ok(None);
        }
        let mut residual = Vec::new();
        for (k, coefficient) in modes {
            check_cancelled()?;
            let Some(primitive) = self.residual(k)? else {
                return Ok(None);
            };
            residual.push(coefficient * primitive);
        }
        let mut special = Expr::add(residual);
        if !self.offset.is_zero() {
            special *= exp(&self.offset);
        }
        Ok(Some(Expr::add(polynomial) * kernel + special))
    }

    fn residual(&self, k: i64) -> Result<Option<Expr>> {
        let phase = &self.rate * self.u.pow_i64(self.n)?;
        if k == -1 {
            return Ok(Some(exp_integral_ei(phase).div(&Expr::from(self.n))?));
        }
        if self.n == 2 {
            let half = BigRational::new(1.into(), 2.into());
            let growing = is_exact_negative(&self.rate) == PredicateDecision::False;
            let scale = Expr::pow_rational(
                if growing {
                    self.rate.clone()
                } else {
                    -&self.rate
                },
                half.clone(),
            )?;
            let z = &scale * &self.u;
            let integral = if growing { erfi(z) } else { erf(z) };
            return Ok(Some(
                (Expr::pow_rational(pi(), half)? * integral).div(&(2 * scale))?,
            ));
        }
        let argument = -phase;
        if is_exact_positive(&argument) == PredicateDecision::False {
            return Ok(None);
        }
        let shape = BigRational::new((k + 1).into(), self.n.into());
        let gamma = upper_incomplete_gamma(Expr::from(shape.clone()), argument.clone());
        // u^(k+1) / argument^s is locally constant. Keeping it as a ratio
        // preserves the sign on u<0 for even n, unlike flattening a real root.
        let scale = self.u.pow_i64(k + 1)? * Expr::pow_rational(argument, -shape)?;
        Ok(Some((-scale * gamma).div(&Expr::from(self.n))?))
    }
}

fn accumulate(modes: &mut BTreeMap<i64, Expr>, k: i64, value: Expr) {
    let entry = modes.entry(k).or_insert_with(|| Expr::from(0));
    *entry += value;
    if entry.is_zero() {
        modes.remove(&k);
    }
}

fn split_constant(value: &Expr, x: &Symbol, additive: bool) -> (Expr, Expr) {
    let terms = match (additive, value.view()) {
        (true, ExprView::Add(terms)) | (false, ExprView::Mul(terms)) => terms,
        _ => std::slice::from_ref(value),
    };
    let (constant, dependent): (Vec<_>, Vec<_>) =
        terms.iter().cloned().partition(|t| !t.contains_symbol(x));
    if additive {
        (Expr::add(constant), Expr::add(dependent))
    } else {
        (Expr::mul(constant), Expr::mul(dependent))
    }
}
