//! Discrete-time Z-transform, inverse Z-transform, and symbolic digital filter analysis.

pub mod filter;
mod inverse;

pub use inverse::{CausalRational, InverseZTransform, Pole, RationalZError, inverse_z_transform};

use std::collections::HashMap;

use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_core::{ExactConstant, Expr, ExprError, ExprView, Symbol, substitute};
use thiserror::Error;

const MAX_POWER: usize = 64;
const MAX_SHIFT: usize = 4096;

/// An elementary sequence supported by the unilateral Z transform.
/// All samples are indexed from `n = 0`; zeroth powers are 1.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CausalSequence {
    /// `δ[n - delay]`.
    Delta(usize),
    Step,
    Ramp,
    /// `ratio^n`.
    Geometric(Expr),
    /// `n^power * ratio^n`.
    PowerGeometric {
        ratio: Expr,
        power: usize,
    },
    /// `ratio^n * cos(n * omega)`, where `omega` is real.
    DampedCosine {
        ratio: Expr,
        omega: Expr,
    },
    /// `ratio^n * sin(n * omega)`, where `omega` is real.
    DampedSine {
        ratio: Expr,
        omega: Expr,
    },
}

/// A region where a unilateral transform converges absolutely.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RegionOfConvergence {
    EntirePlane,
    /// The open exterior `|z| > radius`; zero radius excludes only the origin.
    Exterior(Expr),
}

/// A unilateral transform `sum(n >= 0, x[n] * z^(-n))`.
///
/// The reported ROC is sufficient. Combinations and shifts may remove poles,
/// widening the true ROC. [`inverse_z_transform`] computes the maximal ROC
/// of a reduced rational transform.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ZTransform {
    variable: Symbol,
    value: Expr,
    roc: RegionOfConvergence,
}

#[derive(Debug, Error)]
pub enum ZTransformError {
    #[error("a transform parameter depends on the Z-transform variable")]
    VariableDependentParameter,
    #[error("cannot combine transforms in distinct variables")]
    VariableMismatch,
    #[error("polynomial power {0} exceeds {MAX_POWER}")]
    PowerLimit(usize),
    #[error("sample shift {0} exceeds {MAX_SHIFT}")]
    ShiftLimit(usize),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl CausalSequence {
    /// Constructs the symbolic unilateral transform of an elementary causal sequence.
    pub fn z_transform(&self, variable: Symbol) -> Result<ZTransform, ZTransformError> {
        match self {
            Self::Delta(delay) => ZTransform::delta(variable, *delay),
            Self::Step => ZTransform::power_geometric(variable, 0, &Expr::integer(1)),
            Self::Ramp => ZTransform::power_geometric(variable, 1, &Expr::integer(1)),
            Self::Geometric(ratio) => ZTransform::power_geometric(variable, 0, ratio),
            Self::PowerGeometric { ratio, power } => {
                ZTransform::power_geometric(variable, *power, ratio)
            }
            Self::DampedCosine { ratio, omega } => {
                ZTransform::damped(variable, ratio, omega, false)
            }
            Self::DampedSine { ratio, omega } => ZTransform::damped(variable, ratio, omega, true),
        }
    }
}

/// Constructs the symbolic unilateral transform of an elementary causal sequence.
pub fn z_transform(
    variable: Symbol,
    sequence: CausalSequence,
) -> Result<ZTransform, ZTransformError> {
    sequence.z_transform(variable)
}

impl ZTransform {
    pub fn expression(&self) -> &Expr {
        &self.value
    }

    pub fn roc(&self) -> &RegionOfConvergence {
        &self.roc
    }

    /// Adds two transforms in the same variable; intersects their guaranteed ROCs.
    pub fn add(&self, other: &Self) -> Result<Self, ZTransformError> {
        if self.variable != other.variable {
            return Err(ZTransformError::VariableMismatch);
        }
        let value = Expr::add([self.value.clone(), other.value.clone()]);
        let roc = match (&self.roc, &other.roc) {
            (RegionOfConvergence::EntirePlane, r) | (r, RegionOfConvergence::EntirePlane) => {
                r.clone()
            }
            (RegionOfConvergence::Exterior(a), RegionOfConvergence::Exterior(b)) => {
                let radius = match (a.as_rational(), b.as_rational()) {
                    (Some(x), Some(y)) => Expr::from_normalized_rational(x.max(y).clone()),
                    _ if a == b || is_zero(b) => a.clone(),
                    _ if is_zero(a) => b.clone(),
                    _ => Expr::apply("max", [a.clone(), b.clone()]),
                };
                RegionOfConvergence::Exterior(radius)
            }
        };
        Ok(Self {
            variable: self.variable.clone(),
            value,
            roc,
        })
    }

    /// Multiplies every sample by a parameter independent of the transform variable.
    pub fn scale(&self, factor: Expr) -> Result<Self, ZTransformError> {
        check_parameter(&self.variable, &factor)?;
        let value = Expr::mul([self.value.clone(), factor]);
        Ok(Self {
            value,
            ..self.clone()
        })
    }

    /// Zero-padded right shift by `samples`.
    pub fn delay(&self, samples: usize) -> Result<Self, ZTransformError> {
        check_shift(samples)?;
        if samples == 0 || is_zero(&self.value) {
            return Ok(self.clone());
        }
        let z = Expr::symbol(self.variable.name());
        let value = Expr::mul([Expr::pow(z, -BigInt::from(samples))?, self.value.clone()]);
        let roc = match &self.roc {
            RegionOfConvergence::EntirePlane => RegionOfConvergence::Exterior(Expr::integer(0)),
            other => other.clone(),
        };
        Ok(Self {
            variable: self.variable.clone(),
            value,
            roc,
        })
    }

    /// Left shift by `prefix.len()`, where `prefix` contains the exact samples
    /// removed from the original sequence in order, starting at sample zero.
    pub fn advance(&self, prefix: &[Expr]) -> Result<Self, ZTransformError> {
        check_shift(prefix.len())?;
        if prefix.is_empty() {
            return Ok(self.clone());
        }
        let z = Expr::symbol(self.variable.name());
        let correction = prefix
            .iter()
            .enumerate()
            .map(|(k, x)| {
                check_parameter(&self.variable, x)?;
                Ok(Expr::mul([
                    negate(x.clone()),
                    Expr::pow(z.clone(), prefix.len() - k)?,
                ]))
            })
            .collect::<Result<Vec<_>, ZTransformError>>()?;
        let shifted = Expr::mul([Expr::pow(z, prefix.len())?, self.value.clone()]);
        let value = symrs::simplify_full(&Expr::add([shifted, Expr::add(correction)]), None);
        Ok(Self {
            value,
            ..self.clone()
        })
    }

    /// Multiplies sample `n` by `a^n`. The supplied initial sample is used when
    /// `a` is exactly zero; for a symbolic `a` this operation assumes `a != 0`.
    pub fn exponential_scale(
        &self,
        a: Expr,
        initial_sample: Expr,
    ) -> Result<Self, ZTransformError> {
        check_parameter(&self.variable, &a)?;
        if is_zero(&a) {
            check_parameter(&self.variable, &initial_sample)?;
            return Ok(Self::constant(
                self.variable.clone(),
                initial_sample.with_conditions(a.domain_conditions().iter().cloned()),
            ));
        }
        let z = Expr::symbol(self.variable.name());
        let replacement = Expr::mul([z.clone(), Expr::pow(a.clone(), -1)?]);
        let value = substitute(&self.value, &HashMap::from([(z, replacement)]))?;
        let roc = match &self.roc {
            RegionOfConvergence::EntirePlane => RegionOfConvergence::EntirePlane,
            RegionOfConvergence::Exterior(radius) => {
                RegionOfConvergence::Exterior(Expr::mul([magnitude(a), radius.clone()]))
            }
        };
        Ok(Self {
            variable: self.variable.clone(),
            value,
            roc,
        })
    }

    fn delta(variable: Symbol, delay: usize) -> Result<Self, ZTransformError> {
        check_shift(delay)?;
        if delay == 0 {
            return Ok(Self::constant(variable, Expr::integer(1)));
        }
        let value = Expr::pow(Expr::symbol(variable.name()), -BigInt::from(delay))?;
        Ok(Self {
            variable,
            value,
            roc: RegionOfConvergence::Exterior(Expr::integer(0)),
        })
    }

    /// Transform of `n^power * a^n`, with the zeroth power interpreted as 1.
    fn power_geometric(variable: Symbol, power: usize, a: &Expr) -> Result<Self, ZTransformError> {
        check_parameter(&variable, a)?;
        if power > MAX_POWER {
            return Err(ZTransformError::PowerLimit(power));
        }
        if is_zero(a) {
            return Ok(Self::constant(
                variable,
                Expr::integer(i64::from(power == 0))
                    .with_conditions(a.domain_conditions().iter().cloned()),
            ));
        }
        let z = Expr::symbol(variable.name());
        let denominator = Expr::add([z.clone(), negate(a.clone())]);
        let numerator = if power == 0 {
            z
        } else {
            let coefficients = eulerian_row(power);
            let terms = coefficients
                .into_iter()
                .enumerate()
                .map(|(k, coefficient)| {
                    Ok(Expr::mul([
                        Expr::integer(coefficient),
                        Expr::pow(a.clone(), k + 1)?,
                        Expr::pow(z.clone(), power - k)?,
                    ]))
                })
                .collect::<Result<Vec<_>, ExprError>>()?;
            Expr::add(terms)
        };
        let value = Expr::mul([numerator, Expr::pow(denominator, -BigInt::from(power + 1))?]);
        Ok(Self {
            variable,
            value,
            roc: RegionOfConvergence::Exterior(magnitude(a.clone())),
        })
    }

    fn constant(variable: Symbol, value: Expr) -> Self {
        Self {
            variable,
            value,
            roc: RegionOfConvergence::EntirePlane,
        }
    }

    fn damped(
        variable: Symbol,
        a: &Expr,
        omega: &Expr,
        sine: bool,
    ) -> Result<Self, ZTransformError> {
        check_parameter(&variable, a)?;
        check_parameter(&variable, omega)?;
        if is_zero(a) {
            let value = Expr::integer(i64::from(!sine)).with_conditions(
                a.domain_conditions()
                    .iter()
                    .chain(omega.domain_conditions())
                    .cloned(),
            );
            return Ok(Self::constant(variable, value));
        }
        let (sin, cos) = sine_cosine(omega);
        let a_cos = Expr::mul([a.clone(), cos]);
        let z = Expr::symbol(variable.name());
        let numerator = if sine {
            if is_zero(&sin) {
                let value = sin.with_conditions(a.domain_conditions().iter().cloned());
                return Ok(Self::constant(variable, value));
            }
            Expr::mul([z.clone(), a.clone(), sin])
        } else {
            Expr::mul([z.clone(), Expr::add([z.clone(), negate(a_cos.clone())])])
        };
        let denominator = Expr::add([
            Expr::pow(z.clone(), 2)?,
            Expr::mul([Expr::integer(-2), a_cos, z]),
            Expr::pow(a.clone(), 2)?,
        ]);
        let value = Expr::mul([numerator, Expr::pow(denominator, -1)?]);
        Ok(Self {
            variable,
            value,
            roc: RegionOfConvergence::Exterior(magnitude(a.clone())),
        })
    }
}

fn check_parameter(variable: &Symbol, parameter: &Expr) -> Result<(), ZTransformError> {
    if parameter.contains_symbol(variable) {
        return Err(ZTransformError::VariableDependentParameter);
    }
    Ok(())
}

fn check_shift(samples: usize) -> Result<(), ZTransformError> {
    if samples > MAX_SHIFT {
        return Err(ZTransformError::ShiftLimit(samples));
    }
    Ok(())
}

fn eulerian_row(power: usize) -> Vec<BigInt> {
    let mut row = vec![BigInt::one()];
    for n in 2..=power {
        let mut next = vec![BigInt::zero(); n];
        for (k, coefficient) in row.iter().enumerate() {
            next[k] += coefficient * (k + 1);
            next[k + 1] += coefficient * (n - k - 1);
        }
        row = next;
    }
    row
}

fn magnitude(value: Expr) -> Expr {
    if let Some(q) = value.as_rational() {
        Expr::from_normalized_rational(q.abs())
    } else {
        Expr::apply("abs", [value])
    }
}

fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

fn is_zero(value: &Expr) -> bool {
    value.as_rational().is_some_and(Zero::is_zero)
}

fn sine_cosine(omega: &Expr) -> (Expr, Expr) {
    if let Some((sin, cos)) = quarter_turn(omega) {
        return (
            Expr::integer(sin).with_conditions(omega.domain_conditions().iter().cloned()),
            Expr::integer(cos).with_conditions(omega.domain_conditions().iter().cloned()),
        );
    }
    let trig = |head| symrs::simplify_full(&Expr::apply(head, [omega.clone()]), None);
    (trig("sin"), trig("cos"))
}

fn quarter_turn(omega: &Expr) -> Option<(i64, i64)> {
    if is_zero(omega) {
        return Some((0, 1));
    }
    let is_pi = |expr: &Expr| matches!(expr.view(), ExprView::Function { function, args: [] } if function.name() == ExactConstant::Pi.name());
    if is_pi(omega) {
        return Some((0, -1));
    }
    let ExprView::Mul([first, second]) = omega.view() else {
        return None;
    };
    let coefficient = if is_pi(first) {
        second.as_rational()?
    } else if is_pi(second) {
        first.as_rational()?
    } else {
        return None;
    };
    let twice = coefficient + coefficient;
    if !twice.is_integer() {
        return None;
    }
    let turns = (twice.to_integer() % 4_i32 + 4_i32) % 4_i32;
    Some(
        [(0, 1), (1, 0), (0, -1), (-1, 0)][turns
            .to_usize()
            .expect("modulo four is a valid quarter-turn index")],
    )
}

#[cfg(test)]
mod tests;
