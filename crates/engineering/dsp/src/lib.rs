//! Discrete-time Z-transform, inverse Z-transform, and symbolic digital filter analysis.

pub mod filter;
mod inverse;

pub use inverse::{
    CausalRational, InverseZTransform, Pole, RationalZError, inverse_z_transform,
    inverse_z_transform_expression, inverse_z_transform_with_conditions,
};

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
    /// `n * ratio^n * cos(n * omega)`, where `omega` is real.
    IndexWeightedDampedCosine {
        ratio: Expr,
        omega: Expr,
    },
    /// `n * ratio^n * sin(n * omega)`, where `omega` is real.
    IndexWeightedDampedSine {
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
            Self::IndexWeightedDampedCosine { ratio, omega } => {
                ZTransform::index_weighted_damped(variable, ratio, omega, false)
            }
            Self::IndexWeightedDampedSine { ratio, omega } => {
                ZTransform::index_weighted_damped(variable, ratio, omega, true)
            }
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

    /// Transform of `n * a^n * cos(n omega)` or `n * a^n * sin(n omega)`.
    fn index_weighted_damped(
        variable: Symbol,
        a: &Expr,
        omega: &Expr,
        sine: bool,
    ) -> Result<Self, ZTransformError> {
        check_parameter(&variable, a)?;
        check_parameter(&variable, omega)?;
        let zero = || {
            Expr::integer(0).with_conditions(
                a.domain_conditions()
                    .iter()
                    .chain(omega.domain_conditions())
                    .cloned(),
            )
        };
        if is_zero(a) {
            return Ok(Self::constant(variable, zero()));
        }
        let (sin, cos) = sine_cosine(omega);
        if sine && is_zero(&sin) {
            return Ok(Self::constant(variable, zero()));
        }
        let z = Expr::symbol(variable.name());
        let z_squared = Expr::pow(z.clone(), 2)?;
        let a_squared = Expr::pow(a.clone(), 2)?;
        let denominator = Expr::add([
            z_squared.clone(),
            Expr::mul([Expr::integer(-2), a.clone(), cos.clone(), z.clone()]),
            a_squared.clone(),
        ]);
        let numerator = if sine {
            Expr::mul([a.clone(), sin, z, Expr::add([z_squared, negate(a_squared)])])
        } else {
            Expr::mul([
                a.clone(),
                z.clone(),
                Expr::add([
                    Expr::mul([cos.clone(), z_squared]),
                    Expr::mul([Expr::integer(-2), a.clone(), z]),
                    Expr::mul([a_squared, cos]),
                ]),
            ])
        };
        let value = Expr::mul([numerator, Expr::pow(denominator, -BigInt::from(2))?]);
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
mod tests {
    use std::collections::HashMap;

    use num_rational::BigRational;
    use symrs::math::REAL_POSITIVE_DOMAIN_PREDICATE;
    use symrs_algebra::RationalFunction;
    use symrs_core::{DomainCondition, ExactConstant, Expr, FunctionSymbol, Symbol, substitute};

    use super::filter::{DigitalFilter, DigitalFilterError};
    use super::{
        CausalRational, CausalSequence, RationalZError, RegionOfConvergence, ZTransformError,
        inverse_z_transform, inverse_z_transform_expression, z_transform,
    };

    fn int(value: i64) -> Expr {
        Expr::integer(value)
    }

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn rational(n: i64, d: i64) -> Expr {
        Expr::from_normalized_rational(q(n, d))
    }

    fn pow(base: Expr, exponent: i32) -> Expr {
        Expr::pow(base, exponent).unwrap()
    }

    fn pi() -> Expr {
        Expr::exact_constant(ExactConstant::Pi)
    }

    fn exact(expr: &Expr) -> RationalFunction {
        RationalFunction::from_expr_algebraic(expr).unwrap()
    }

    #[test]
    fn z_transform_impulse_guard_reports_the_first_oversized_sample() {
        let z = Symbol::new("z");
        let ze = Expr::symbol(z.name());
        let gain = Expr::integer(num_bigint::BigInt::from(1) << 8192_usize);
        let denominator = Expr::add([ze.clone(), gain]);
        let transfer = exact(&Expr::mul([ze, pow(denominator, -1)]));
        let causal = CausalRational::new(&transfer, &z).unwrap();
        assert!(causal.impulse_series(0).unwrap().is_empty());
        assert_eq!(causal.impulse_series(8).unwrap().len(), 8);
        assert!(matches!(
            causal.impulse_series(4096),
            Err(RationalZError::SampleCoefficientLimit(8))
        ));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        assert!(matches!(
            symrs_core::with_cancellation(&token, || causal.impulse_series(8)),
            Err(RationalZError::Cancelled(_))
        ));
    }

    #[test]
    fn z_transform_causal_primitives_and_polynomial_geometric() {
        let z = Symbol::new("z");
        let ze = Expr::symbol(z.name());
        let delta0 = CausalSequence::Delta(0).z_transform(z.clone()).unwrap();
        assert_eq!(delta0.expression(), &int(1));
        assert_eq!(delta0.roc(), &RegionOfConvergence::EntirePlane);
        let delta3 = z_transform(z.clone(), CausalSequence::Delta(3)).unwrap();
        assert_eq!(delta3.expression(), &pow(ze.clone(), -3));
        assert_eq!(delta3.roc(), &RegionOfConvergence::Exterior(int(0)));
        let step = z_transform(z.clone(), CausalSequence::Step).unwrap();
        let ramp = z_transform(z.clone(), CausalSequence::Ramp).unwrap();
        let difference = Expr::add([ze.clone(), int(-1)]);
        assert_eq!(
            exact(step.expression()),
            exact(&Expr::mul([ze.clone(), pow(difference.clone(), -1)]))
        );
        assert_eq!(
            exact(ramp.expression()),
            exact(&Expr::mul([ze.clone(), pow(difference, -2)]))
        );
        let sequence = CausalSequence::PowerGeometric {
            power: 3,
            ratio: rational(-1, 2),
        };
        let power = sequence.z_transform(z.clone()).unwrap();
        assert_eq!(power, z_transform(z.clone(), sequence).unwrap());
        let causal = CausalRational::new(&exact(power.expression()), &z).unwrap();
        let expected: Vec<_> = (0_i64..7)
            .map(|k| q(k.pow(3) * (-1_i64).pow(k as u32), 2_i64.pow(k as u32)))
            .collect();
        assert_eq!(causal.impulse_series(7).unwrap(), expected);
        assert_eq!(power.roc(), &RegionOfConvergence::Exterior(rational(1, 2)));
        assert_eq!(
            z_transform(z.clone(), CausalSequence::Geometric(int(0)))
                .unwrap()
                .expression(),
            &int(1)
        );
        assert_eq!(
            z_transform(
                z.clone(),
                CausalSequence::PowerGeometric {
                    power: 2,
                    ratio: int(0)
                }
            )
            .unwrap()
            .expression(),
            &int(0)
        );
        assert!(matches!(
            z_transform(
                z.clone(),
                CausalSequence::PowerGeometric {
                    power: 65,
                    ratio: int(1)
                }
            ),
            Err(ZTransformError::PowerLimit(65))
        ));
        assert!(matches!(
            z_transform(z, CausalSequence::Geometric(ze)),
            Err(ZTransformError::VariableDependentParameter)
        ));
    }

    #[test]
    fn z_transform_linearity_shifts_and_exponential_scaling() {
        let z = Symbol::new("z");
        let geometric = z_transform(z.clone(), CausalSequence::Geometric(rational(1, 2))).unwrap();
        let shifted = geometric.delay(2).unwrap();
        let restored = shifted.advance(&[int(0), int(0)]).unwrap();
        assert_eq!(exact(restored.expression()), exact(geometric.expression()));
        let advanced = geometric.advance(&[int(1)]).unwrap();
        assert_eq!(
            exact(advanced.expression()),
            exact(geometric.scale(rational(1, 2)).unwrap().expression())
        );
        let scaled = geometric.exponential_scale(int(-3), int(1)).unwrap();
        let expected = z_transform(z.clone(), CausalSequence::Geometric(rational(-3, 2))).unwrap();
        assert_eq!(exact(scaled.expression()), exact(expected.expression()));
        assert_eq!(scaled.roc(), &RegionOfConvergence::Exterior(rational(3, 2)));
        assert_eq!(
            geometric
                .exponential_scale(int(0), int(1))
                .unwrap()
                .expression(),
            &int(1)
        );
        let sum = geometric.add(&scaled).unwrap();
        assert_eq!(sum.roc(), &RegionOfConvergence::Exterior(rational(3, 2)));
        assert_eq!(
            exact(sum.expression()),
            exact(geometric.expression())
                .add(&exact(scaled.expression()))
                .unwrap()
        );
        assert!(matches!(
            geometric.add(&z_transform(Symbol::new("w"), CausalSequence::Step).unwrap()),
            Err(ZTransformError::VariableMismatch)
        ));
    }

    #[test]
    fn z_transform_damped_sinusoids_have_expected_impulse_and_roc() {
        let z = Symbol::new("z");
        let theta = Expr::symbol("theta");
        let sine = z_transform(
            z.clone(),
            CausalSequence::DampedSine {
                ratio: rational(1, 2),
                omega: theta.clone(),
            },
        )
        .unwrap();
        let cosine = z_transform(
            z.clone(),
            CausalSequence::DampedCosine {
                ratio: rational(1, 2),
                omega: theta,
            },
        )
        .unwrap();
        assert_eq!(sine.roc(), &RegionOfConvergence::Exterior(rational(1, 2)));
        assert_eq!(cosine.roc(), sine.roc());
        assert_eq!(
            z_transform(
                z.clone(),
                CausalSequence::DampedSine {
                    ratio: int(2),
                    omega: int(0)
                }
            )
            .unwrap()
            .expression(),
            &int(0)
        );
        let dc = z_transform(
            z.clone(),
            CausalSequence::DampedCosine {
                ratio: rational(1, 2),
                omega: int(0),
            },
        )
        .unwrap();
        assert_eq!(
            exact(dc.expression()),
            exact(
                z_transform(z, CausalSequence::Geometric(rational(1, 2)))
                    .unwrap()
                    .expression()
            )
        );
    }

    #[test]
    fn z_transform_roundtrips_repeated_and_zero_poles_exactly() {
        let z = Symbol::new("z");
        let ze = Expr::symbol(z.name());
        let root = rational(1, 2);
        let pole = Expr::add([ze.clone(), rational(-1, 2)]);
        let expr = Expr::add([
            int(4),
            Expr::mul([int(3), pow(pole.clone(), -2)]),
            Expr::mul([int(2), pow(pole, -1)]),
            pow(ze.clone(), -1),
        ]);
        let transfer = exact(&expr);
        let causal = CausalRational::new(&transfer, &z).unwrap();
        let inverse = inverse_z_transform(&transfer, &z).unwrap();
        assert_eq!(exact(&inverse.partial_fractions(&z)), transfer);
        assert_eq!(inverse.roc(), RegionOfConvergence::Exterior(root.clone()));
        assert!(
            causal
                .poles()
                .unwrap()
                .iter()
                .any(|pole| pole.location() == &root && pole.multiplicity() == 2)
        );
        let expected = vec![q(4, 1), q(3, 1), q(4, 1), q(7, 2), q(5, 2)];
        assert_eq!(causal.impulse_series(expected.len()).unwrap(), expected);
        for (n, q) in expected.iter().enumerate() {
            assert_eq!(inverse.sample(n).unwrap().as_rational(), Some(q));
        }
        assert!(matches!(
            CausalRational::new(&exact(&ze), &z),
            Err(RationalZError::NonCausal)
        ));
        assert!(matches!(
            causal.impulse_series(4097),
            Err(RationalZError::SampleLimit(4097))
        ));
    }

    #[test]
    fn z_transform_exact_complex_poles_for_irreducible_rational_denominator() {
        let z = Symbol::new("z");
        let expr = pow(
            Expr::add([pow(Expr::symbol(z.name()), 2), rational(1, 4)]),
            -2,
        );
        let causal = CausalRational::new(&exact(&expr), &z).unwrap();
        let poles = causal.poles().unwrap();
        assert_eq!(poles.len(), 2);
        assert_eq!(poles[0].multiplicity(), 2);
        assert_eq!(poles[1].multiplicity(), 2);
        assert_ne!(poles[0].location(), poles[1].location());
        let inverse = inverse_z_transform(&exact(&expr), &z).unwrap();
        assert_eq!(inverse.sample(0).unwrap(), int(0));
        assert_eq!(
            causal.impulse_series(7).unwrap(),
            vec![
                q(0, 1),
                q(0, 1),
                q(0, 1),
                q(0, 1),
                q(1, 1),
                q(0, 1),
                q(-1, 2)
            ]
        );
    }

    #[test]
    fn z_transform_second_order_iir_impulse_jury_and_frequency_response() {
        let z = Symbol::new("z");
        let stable = DigitalFilter::from_coefficients(
            z.clone(),
            &[int(1)],
            &[int(1), rational(-3, 4), rational(1, 8)],
        )
        .unwrap();
        assert!(stable.is_strictly_stable().unwrap());
        assert_eq!(
            stable.impulse_series(5).unwrap(),
            vec![q(1, 1), q(3, 4), q(7, 16), q(15, 64), q(31, 256)]
        );
        assert_eq!(
            stable.frequency_response(&int(0)).unwrap().as_rational(),
            Some(&q(8, 3))
        );
        assert_eq!(stable.poles().unwrap().len(), 2);
        let origin = stable.zeros().unwrap();
        assert_eq!(origin.len(), 1);
        assert_eq!(origin[0].location(), &int(0));
        assert_eq!(origin[0].multiplicity(), 2);
        let unstable = DigitalFilter::from_coefficients(
            z.clone(),
            &[int(1)],
            &[int(1), int(-2), rational(1, 2)],
        )
        .unwrap();
        assert!(!unstable.is_strictly_stable().unwrap());
        let marginal =
            DigitalFilter::from_coefficients(z.clone(), &[int(1)], &[int(1), int(0), int(1)])
                .unwrap();
        assert!(!marginal.is_strictly_stable().unwrap());
        let canceled =
            DigitalFilter::from_coefficients(z, &[int(1), int(-2)], &[int(1), int(-2)]).unwrap();
        assert!(!canceled.is_strictly_stable().unwrap());
        assert_eq!(canceled.transfer().unwrap(), RationalFunction::one());
    }

    #[test]
    fn z_transform_symbolic_filter_has_exact_jury_conditions_and_recurrence() {
        let z = Symbol::new("z");
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let filter = DigitalFilter::from_coefficients(
            z.clone(),
            std::slice::from_ref(&b),
            &[int(1), a.clone()],
        )
        .unwrap();
        let expected = Expr::add([int(1), Expr::mul([int(-1), pow(a.clone(), 2)])]);
        assert_eq!(filter.jury_margins().unwrap(), vec![expected]);
        assert!(matches!(
            filter.is_strictly_stable(),
            Err(DigitalFilterError::SymbolicJuryDecision)
        ));
        assert!(matches!(
            filter.poles(),
            Err(DigitalFilterError::RationalZ(
                RationalZError::NonRationalCoefficient
            ))
        ));
        let n = Expr::symbol("n");
        let expected = Expr::add([
            Expr::mul([b.clone(), Expr::apply("x", [n.clone()])]),
            Expr::mul([
                int(-1),
                a,
                Expr::apply("y", [Expr::add([n.clone(), int(-1)])]),
            ]),
        ]);
        assert_eq!(
            filter
                .recurrence(&n, &FunctionSymbol::new("x"), &FunctionSymbol::new("y"))
                .unwrap(),
            expected
        );
        let with_leading =
            DigitalFilter::from_coefficients(z, &[int(1)], &[b.clone(), int(1)]).unwrap();
        assert!(
            with_leading
                .coefficient_domain()
                .contains(&DomainCondition::NonZero(b))
        );
    }

    #[test]
    fn z_transform_tustin_roundtrip_preserves_symbolic_rational_transfer() {
        let s = Symbol::new("s");
        let z = Symbol::new("z");
        let a = Symbol::new("a");
        let analog = exact(&pow(
            Expr::add([Expr::symbol(s.name()), Expr::symbol(a.name())]),
            -1,
        ));
        let filter = DigitalFilter::from_analog(&analog, &s, z.clone(), &rational(1, 1)).unwrap();
        assert_eq!(
            filter.to_analog(s.clone(), &rational(1, 1)).unwrap(),
            analog
        );
        let discrete = filter.transfer().unwrap();
        let values = HashMap::from([(z.clone(), q(1, 1)), (a, q(3, 1))]);
        assert_eq!(discrete.evaluate(&values).unwrap(), q(1, 3));
        assert!(matches!(
            DigitalFilter::from_analog(&analog, &s, z, &rational(0, 1)),
            Err(DigitalFilterError::InvalidSamplePeriod)
        ));
    }

    #[test]
    fn z_transform_exact_quarter_turn_and_resonant_frequency() {
        let z = Symbol::new("z");
        let angle = Expr::mul([rational(-1, 2), pi()]);
        let sine = z_transform(
            z.clone(),
            CausalSequence::DampedSine {
                ratio: rational(1, 2),
                omega: angle.clone(),
            },
        )
        .unwrap();
        let causal = CausalRational::new(&exact(sine.expression()), &z).unwrap();
        assert_eq!(
            causal.impulse_series(6).unwrap(),
            vec![q(0, 1), q(-1, 2), q(0, 1), q(1, 8), q(0, 1), q(-1, 32)]
        );
        assert_eq!(
            z_transform(
                z.clone(),
                CausalSequence::DampedSine {
                    ratio: rational(1, 2),
                    omega: pi()
                }
            )
            .unwrap()
            .roc(),
            &RegionOfConvergence::EntirePlane
        );
        let resonant =
            DigitalFilter::from_coefficients(z, &[int(1)], &[int(1), int(0), int(1)]).unwrap();
        assert!(matches!(
            resonant.frequency_response(&angle),
            Err(DigitalFilterError::Expression(_))
        ));
    }

    #[test]
    fn z_transform_symbolic_second_order_jury_matches_rational_specialization() {
        let z = Symbol::new("z");
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let symbolic =
            DigitalFilter::from_coefficients(z.clone(), &[int(1)], &[int(1), a.clone(), b.clone()])
                .unwrap();
        let margins = symbolic.jury_margins().unwrap();
        assert_eq!(margins.len(), 2);
        for (a_value, b_value, stable) in [
            (rational(-3, 4), rational(1, 8), true),
            (int(-2), rational(1, 2), false),
            (int(0), int(1), false),
        ] {
            let signs_agree = margins.iter().all(|margin| {
                let margin = substitute(
                    margin,
                    &HashMap::from([(a.clone(), a_value.clone()), (b.clone(), b_value.clone())]),
                )
                .unwrap();
                margin.as_rational().unwrap() > &q(0, 1)
            });
            assert_eq!(signs_agree, stable);
            let rational_filter =
                DigitalFilter::from_coefficients(z.clone(), &[int(1)], &[int(1), a_value, b_value])
                    .unwrap();
            assert_eq!(rational_filter.is_strictly_stable().unwrap(), stable);
        }
    }

    #[test]
    fn z_transform_rejects_invalid_feedback_and_coefficient_aliases() {
        let z = Symbol::new("z");
        assert!(matches!(
            DigitalFilter::from_coefficients(z.clone(), &[int(1)], &[int(0), int(1)]),
            Err(DigitalFilterError::MissingLeadingFeedback)
        ));
        assert!(matches!(
            DigitalFilter::from_coefficients(z.clone(), &[Expr::symbol(z.name())], &[int(1)]),
            Err(DigitalFilterError::VariableDependentCoefficient(_))
        ));
        let coefficient = pow(Expr::symbol("a"), -1);
        let guarded_zero = Expr::add([coefficient.clone(), Expr::mul([int(-1), coefficient])]);
        let guarded_delta = z_transform(z, CausalSequence::Geometric(guarded_zero)).unwrap();
        assert_eq!(guarded_delta.expression().as_rational(), Some(&q(1, 1)));
        assert_eq!(
            guarded_delta.expression().domain_conditions(),
            &[DomainCondition::NonZero(Expr::symbol("a"))]
        );
    }

    #[test]
    fn z_transform_symbolic_geometric_inverse_roundtrip() {
        let z = Symbol::new("z");
        let a = Expr::symbol("a");
        let transform = z_transform(z.clone(), CausalSequence::Geometric(a.clone())).unwrap();
        let inverse = inverse_z_transform_expression(transform.expression(), &z).unwrap();
        assert!(inverse.conditions().is_empty());
        assert_eq!(
            inverse.roc(),
            RegionOfConvergence::Exterior(Expr::apply("abs", [a.clone()]))
        );
        for n in 0..4 {
            assert_eq!(
                exact(&inverse.sample(n).unwrap()),
                exact(&pow(a.clone(), n as i32))
            );
        }
        assert_eq!(
            exact(&inverse.partial_fractions(&z)),
            exact(transform.expression())
        );
        assert!(matches!(
            inverse_z_transform_expression(
                &pow(Expr::add([pow(Expr::symbol(z.name()), 2), a.clone()]), -1),
                &z
            ),
            Err(RationalZError::SymbolicDenominatorDegree(2))
        ));
        let guarded_a = a.clone().with_domain_condition(DomainCondition::predicate(
            "test::real_positive",
            [a.clone()],
        ));
        let guarded = z_transform(z.clone(), CausalSequence::Geometric(guarded_a)).unwrap();
        let inverse = inverse_z_transform_expression(guarded.expression(), &z).unwrap();
        assert_eq!(
            inverse.conditions(),
            &[DomainCondition::predicate(
                "test::real_positive",
                [a.clone()]
            )]
        );
        assert!(
            inverse
                .sample(2)
                .unwrap()
                .domain_conditions()
                .contains(&DomainCondition::predicate("test::real_positive", [a]))
        );
        let conditional_hole = pow(Expr::symbol(z.name()), -1).with_domain_condition(
            DomainCondition::NonZero(Expr::add([Expr::symbol(z.name()), int(-2)])),
        );
        assert!(matches!(
            inverse_z_transform_expression(&conditional_hole, &z),
            Err(RationalZError::UnsupportedZCondition(_))
        ));
    }

    #[test]
    fn z_transform_symbolic_tustin_period_preserves_transfer() {
        let s = Symbol::new("s");
        let z = Symbol::new("z");
        let t = Expr::symbol("T");
        let positive_t = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [t.clone()]);
        let period = t.clone().with_domain_condition(positive_t.clone());
        let analog = exact(&pow(Expr::add([Expr::symbol(s.name()), int(1)]), -1));
        let filter = DigitalFilter::from_analog(&analog, &s, z.clone(), &period).unwrap();
        assert!(filter.coefficient_domain().contains(&positive_t));
        let expected = exact(&Expr::mul([
            t.clone(),
            Expr::add([Expr::symbol(z.name()), int(1)]),
            pow(
                Expr::add([
                    Expr::mul([Expr::add([t.clone(), int(2)]), Expr::symbol(z.name())]),
                    Expr::add([t.clone(), int(-2)]),
                ]),
                -1,
            ),
        ]));
        assert_eq!(filter.transfer().unwrap(), expected);
        assert_eq!(filter.to_analog(s.clone(), &period).unwrap(), analog);
        assert!(matches!(
            DigitalFilter::from_analog(&analog, &s, z.clone(), &Expr::symbol("T")),
            Err(DigitalFilterError::InvalidSamplePeriod)
        ));
        assert!(matches!(
            DigitalFilter::from_analog(&analog, &s, z, &Expr::symbol(s.name())),
            Err(DigitalFilterError::InvalidSamplePeriod)
        ));
    }

    #[test]
    #[allow(clippy::mutable_key_type)] // Expr keys are immutable; only their derived hash cache is interior-mutable.
    fn z_transform_index_weighted_damped_sinusoids_match_differentiation() {
        let z = Symbol::new("z");
        let a = Expr::symbol("a");
        let omega = Expr::symbol("theta");
        let replacements = HashMap::from([
            (Expr::apply("cos", [omega.clone()]), Expr::symbol("c")),
            (Expr::apply("sin", [omega.clone()]), Expr::symbol("s")),
        ]);
        for (sequence, base) in [
            (
                CausalSequence::IndexWeightedDampedCosine {
                    ratio: a.clone(),
                    omega: omega.clone(),
                },
                CausalSequence::DampedCosine {
                    ratio: a.clone(),
                    omega: omega.clone(),
                },
            ),
            (
                CausalSequence::IndexWeightedDampedSine {
                    ratio: a.clone(),
                    omega: omega.clone(),
                },
                CausalSequence::DampedSine {
                    ratio: a.clone(),
                    omega: omega.clone(),
                },
            ),
        ] {
            let weighted = z_transform(z.clone(), sequence).unwrap();
            let base = z_transform(z.clone(), base).unwrap();
            let expected = Expr::mul([
                int(-1),
                Expr::symbol(z.name()),
                symrs::diff(base.expression(), z.clone()).unwrap(),
            ]);
            let weighted_expression = substitute(weighted.expression(), &replacements).unwrap();
            let expected_expression = substitute(&expected, &replacements).unwrap();
            assert_eq!(exact(&weighted_expression), exact(&expected_expression));
            assert_eq!(
                weighted.roc(),
                &RegionOfConvergence::Exterior(Expr::apply("abs", [a.clone()]))
            );
        }
        let zero_frequency = z_transform(
            z.clone(),
            CausalSequence::IndexWeightedDampedCosine {
                ratio: a.clone(),
                omega: int(0),
            },
        )
        .unwrap();
        let geometric = z_transform(
            z.clone(),
            CausalSequence::PowerGeometric {
                ratio: a.clone(),
                power: 1,
            },
        )
        .unwrap();
        assert_eq!(
            exact(zero_frequency.expression()),
            exact(geometric.expression())
        );
        let zero_sine = z_transform(
            z.clone(),
            CausalSequence::IndexWeightedDampedSine {
                ratio: a,
                omega: pi(),
            },
        )
        .unwrap();
        assert_eq!(zero_sine.expression().as_rational(), Some(&q(0, 1)));
        assert!(matches!(
            z_transform(
                z,
                CausalSequence::IndexWeightedDampedCosine {
                    ratio: int(1),
                    omega: Expr::symbol("z"),
                },
            ),
            Err(ZTransformError::VariableDependentParameter)
        ));
    }

    #[test]
    fn z_transform_complex_pole_inverse_uses_exact_recurrence() {
        let z = Symbol::new("z");
        let transfer = exact(&pow(
            Expr::add([pow(Expr::symbol(z.name()), 2), rational(1, 4)]),
            -1,
        ));
        let inverse = inverse_z_transform(&transfer, &z).unwrap();
        assert_eq!(inverse.roc(), RegionOfConvergence::Exterior(rational(1, 2)));
        assert_eq!(inverse.sample(1).unwrap(), int(0));
        assert_eq!(inverse.sample(2).unwrap(), int(1));
        assert_eq!(inverse.sample(3).unwrap(), int(0));
        assert_eq!(inverse.sample(4).unwrap(), rational(-1, 4));
        let causal = CausalRational::new(&transfer, &z).unwrap();
        assert_eq!(causal.poles().unwrap().len(), 2);
    }
}
