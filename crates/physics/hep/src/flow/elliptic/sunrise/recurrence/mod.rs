use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::{ParametricPolynomial, RationalFunction};
use symrs_core::Symbol;

use super::super::{FrobeniusLimits, PicardFuchsOperator, Result, scalar};
use super::EqualMassSunrise;

/// The four regular singularities of the equal-mass sunrise equation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SunriseSingularity {
    Zero,
    Pseudothreshold,
    Threshold,
    Infinity,
}

impl SunriseSingularity {
    fn finite_center(self) -> Option<i64> {
        match self {
            Self::Zero => Some(0),
            Self::Pseudothreshold => Some(1),
            Self::Threshold => Some(9),
            Self::Infinity => None,
        }
    }

    fn exponents(self, epsilon: &RationalFunction) -> Result<[RationalFunction; 2]> {
        Ok(match self {
            Self::Zero => [scalar(0), epsilon.clone()],
            Self::Pseudothreshold | Self::Threshold => [scalar(0), scalar(-2).mul(epsilon)?],
            Self::Infinity => [
                scalar(1).add(epsilon)?,
                scalar(1).add(&scalar(2).mul(epsilon)?)?,
            ],
        })
    }
}

/// `t^r Σ aₙtⁿ`, with exponent and coefficients in `ℚ(ε)`.
/// Terms beyond the inclusive requested order are unknown.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegulatedFrobeniusSeries {
    exponent: RationalFunction,
    coefficients: Vec<RationalFunction>,
}

impl RegulatedFrobeniusSeries {
    pub fn exponent(&self) -> &RationalFunction {
        &self.exponent
    }

    pub fn coefficients(&self) -> &[RationalFunction] {
        &self.coefficients
    }
}

impl EqualMassSunrise {
    /// Computes both branches over `ℚ(ε)` without specializing the regulator.
    /// At a resonant specialization, use the specialized operator's Frobenius basis
    /// instead of substituting into individual coefficients that may have poles.
    pub fn regulated_frobenius(
        &self,
        center: SunriseSingularity,
        order: usize,
        limits: FrobeniusLimits,
    ) -> Result<[RegulatedFrobeniusSeries; 2]> {
        limits.check::<RationalFunction>(order)?;
        let [first, second] =
            center.exponents(&RationalFunction::variable(self.regulator().clone()))?;
        let recurrence = EulerRecurrence::new(self.operator(), center)?;
        debug_assert!(
            recurrence.evaluate(0, &first)?.is_zero() && recurrence.evaluate(0, &second)?.is_zero()
        );
        Ok([
            recurrence.expand(first, scalar(1), None, order)?,
            recurrence.expand(second, scalar(1), None, order)?,
        ])
    }

    /// Zero-constant Taylor particular solution of the normalized uncut equation
    /// at `s=0`. Add the zero-exponent homogeneous branch times the boundary value.
    pub fn regulated_particular_at_zero(
        &self,
        order: usize,
        limits: FrobeniusLimits,
    ) -> Result<RegulatedFrobeniusSeries> {
        limits.check::<RationalFunction>(order)?;
        let source = RationalFunction::from_rational(self.normalized_source());
        EulerRecurrence::new(self.operator(), SunriseSingularity::Zero)?.expand(
            scalar(0),
            scalar(0),
            Some(&source),
            order,
        )
    }
}

/// Coefficient arrays of the indicial polynomials `[c, b, a]` in Euler degree.
/// For finite centers the differential equation is multiplied by `t`; at
/// infinity `t = 1/s` and `∂s = -t θ` before the same multiplication.
struct EulerRecurrence([[RationalFunction; 3]; 3]);

impl EulerRecurrence {
    fn new(operator: &PicardFuchsOperator, center: SunriseSingularity) -> Result<Self> {
        let variable = operator.variable();
        let a = operator.coefficients();
        let finite = center.finite_center();
        let polynomial = |f| coefficient_polynomial(f, variable, finite);
        let [a0, a1, a2] = [polynomial(&a[0])?, polynomial(&a[1])?, polynomial(&a[2])?];
        let coefficient = |k: usize| -> Result<[RationalFunction; 3]> {
            if finite.is_some() {
                let quadratic = a2.coefficient(k + 1);
                let linear = a1.coefficient(k).sub(&quadratic)?;
                let constant = k
                    .checked_sub(1)
                    .map_or_else(RationalFunction::zero, |n| a0.coefficient(n));
                Ok([constant, linear, quadratic])
            } else {
                let quadratic = a2.coefficient(3 - k);
                let linear = quadratic.sub(&a1.coefficient(2 - k))?;
                let constant = 1_usize
                    .checked_sub(k)
                    .map_or_else(RationalFunction::zero, |n| a0.coefficient(n));
                Ok([constant, linear, quadratic])
            }
        };
        Ok(Self([coefficient(0)?, coefficient(1)?, coefficient(2)?]))
    }

    fn expand(
        &self,
        exponent: RationalFunction,
        constant: RationalFunction,
        source: Option<&RationalFunction>,
        order: usize,
    ) -> Result<RegulatedFrobeniusSeries> {
        let mut coefficients = vec![constant];
        for n in 1..=order {
            symrs_core::check_cancelled()?;
            let mut rhs = if n == 1 {
                source.cloned().unwrap_or_default()
            } else {
                RationalFunction::zero()
            };
            for k in 1..=n.min(2) {
                let power = exponent.add(&index(n - k))?;
                rhs = rhs.sub(&self.evaluate(k, &power)?.mul(&coefficients[n - k])?)?;
            }
            coefficients.push(rhs.div(&self.evaluate(0, &exponent.add(&index(n))?)?)?);
        }
        Ok(RegulatedFrobeniusSeries {
            exponent,
            coefficients,
        })
    }

    fn evaluate(&self, k: usize, power: &RationalFunction) -> Result<RationalFunction> {
        let [constant, linear, quadratic] = &self.0[k];
        Ok(quadratic
            .mul(power)?
            .add(linear)?
            .mul(power)?
            .add(constant)?)
    }
}

fn coefficient_polynomial(
    function: &RationalFunction,
    variable: &Symbol,
    center: Option<i64>,
) -> Result<ParametricPolynomial> {
    let f = if let Some(point) = center.filter(|point| *point != 0) {
        let translated = RationalFunction::variable(variable.clone()).add(&scalar(point))?;
        function.substitute(&HashMap::from([(variable.clone(), translated)]))?
    } else {
        function.clone()
    };
    Ok(ParametricPolynomial::from_expr(&f.to_expr()?, variable)?)
}

fn index(n: usize) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(BigInt::from(n)))
}
