use std::alloc::Layout;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::{RationalFunction, UniPolynomial};
use symrs_core::Symbol;

use super::{EllipticError, PicardFuchsOperator, Result, integer};

/// Bounds the dense input degree and output precision of an exact local expansion.
#[derive(Clone, Copy, Debug)]
pub struct FrobeniusLimits {
    max_order: usize,
    max_input_degree: usize,
}

impl Default for FrobeniusLimits {
    fn default() -> Self {
        Self {
            max_order: 128,
            max_input_degree: 256,
        }
    }
}

impl FrobeniusLimits {
    #[must_use]
    pub const fn with_max_order(mut self, max_order: usize) -> Self {
        self.max_order = max_order;
        self
    }

    #[must_use]
    pub const fn with_max_input_degree(mut self, max_input_degree: usize) -> Self {
        self.max_input_degree = max_input_degree;
        self
    }

    pub(super) fn check(self, order: usize) -> Result<()> {
        if order > self.max_order
            || order
                .checked_add(1)
                .is_none_or(|n| Layout::array::<BigRational>(n).is_err())
        {
            return Err(EllipticError::LimitExceeded("series order"));
        }
        Ok(())
    }
}

/// The local coordinate is `t = s − center`, or `t = 1/s` at infinity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrobeniusCenter {
    Finite(BigRational),
    Infinity,
}

/// Coefficients of `t^exponent ∑ₙ aₙtⁿ`, in increasing degree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrobeniusSeries {
    exponent: BigRational,
    coefficients: Vec<BigRational>,
}

impl FrobeniusSeries {
    pub fn exponent(&self) -> &BigRational {
        &self.exponent
    }

    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }
}

/// If logarithmic, the second solution is `second + first * log(t)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrobeniusBasis {
    first: FrobeniusSeries,
    second: FrobeniusSeries,
    logarithmic: bool,
}

impl FrobeniusBasis {
    pub fn first(&self) -> &FrobeniusSeries {
        &self.first
    }

    pub fn second(&self) -> &FrobeniusSeries {
        &self.second
    }

    pub fn is_logarithmic(&self) -> bool {
        self.logarithmic
    }

    /// `scale * t * exp(second/first)` modulo the first omitted degree.
    /// The scale fixes the additive constant in the logarithmic period.
    pub fn nome(&self, scale: &BigRational) -> Result<Vec<BigRational>> {
        if !self.logarithmic || !self.first.exponent().is_zero() {
            return Err(EllipticError::NomeNeedsLogarithm);
        }
        let first = &self.first.coefficients;
        let second = &self.second.coefficients;
        let quotient = series_division(second, first, first.len() - 1);
        let count = first.len();
        let mut nome = vec![BigRational::zero(); count];
        if count > 1 {
            nome[1] = scale.clone();
        }
        for n in 1..count.saturating_sub(1) {
            nome[n + 1] = (1..=n)
                .map(|k| &quotient[k] * &nome[n + 1 - k] * index(k))
                .sum::<BigRational>()
                / index(n);
        }
        Ok(nome)
    }
}

impl PicardFuchsOperator {
    /// Homogeneous Frobenius basis at the given center, through inclusive `order`.
    /// Coefficient parameters must first be specialized to rational values.
    /// Distinct rational roots with a nontrivial integer resonance are reported
    /// separately from the supported repeated-root logarithmic case.
    pub fn frobenius(
        &self,
        center: FrobeniusCenter,
        order: usize,
        limits: FrobeniusLimits,
    ) -> Result<FrobeniusBasis> {
        let jet = EulerJet::new(self.variable(), self.coefficients(), &center, order, limits)?;
        let [smaller, larger] = jet.indicial_roots()?;
        let logarithmic = smaller == larger;
        let (first, log_companion) = jet.branch(&smaller, logarithmic)?;
        let second = if logarithmic {
            log_companion
        } else {
            jet.branch(&larger, false)?.0
        };
        Ok(FrobeniusBasis {
            first: FrobeniusSeries {
                exponent: smaller,
                coefficients: first,
            },
            second: FrobeniusSeries {
                exponent: larger,
                coefficients: second,
            },
            logarithmic,
        })
    }

    /// Analytic particular solution of `L y = source` with the supplied constant
    /// term at a finite ordinary or regular singular point. At an ordinary point
    /// the derivative is set to zero. A nonzero compatibility obstruction is an error.
    pub fn analytic_solution(
        &self,
        center: BigRational,
        source: &RationalFunction,
        constant: BigRational,
        order: usize,
        limits: FrobeniusLimits,
    ) -> Result<FrobeniusSeries> {
        let center = FrobeniusCenter::Finite(center);
        let jet = EulerJet::new(self.variable(), self.coefficients(), &center, order, limits)?;
        let source = local_series(
            &source.div(&self.coefficients()[2])?,
            self.variable(),
            &center,
            2,
            order,
            limits,
        )?;
        if jet.evaluate(0, &BigRational::zero()) * &constant != source[0] {
            return Err(EllipticError::Resonance(0));
        }
        let mut coefficients = vec![constant];
        for (n, rhs) in source.into_iter().enumerate().skip(1) {
            let numerator = rhs - jet.tail(&coefficients, &BigRational::zero());
            coefficients.push(solve_step(n, numerator, &jet.evaluate(0, &index(n)))?);
        }
        Ok(FrobeniusSeries {
            exponent: BigRational::zero(),
            coefficients,
        })
    }
}

struct EulerJet {
    linear: Vec<BigRational>,
    constant: Vec<BigRational>,
}

impl EulerJet {
    fn new(
        variable: &Symbol,
        coefficients: &[RationalFunction; 3],
        center: &FrobeniusCenter,
        order: usize,
        limits: FrobeniusLimits,
    ) -> Result<Self> {
        limits.check(order)?;
        let [a0, a1, a2] = coefficients;
        let p = a1.div(a2)?;
        let q = a0.div(a2)?;
        let (linear, constant) = match center {
            FrobeniusCenter::Finite(_) => (
                local_series(&p, variable, center, 1, order, limits)?,
                local_series(&q, variable, center, 2, order, limits)?,
            ),
            FrobeniusCenter::Infinity => {
                let mut linear = local_series(&p.neg(), variable, center, -1, order, limits)?;
                linear[0] += integer(2);
                (
                    linear,
                    local_series(&q, variable, center, -2, order, limits)?,
                )
            }
        };
        Ok(Self { linear, constant })
    }

    fn indicial_roots(&self) -> Result<[BigRational; 2]> {
        let b = &self.linear[0] - integer(1);
        let discriminant = &b * &b - integer(4) * &self.constant[0];
        if discriminant.is_negative() {
            return Err(EllipticError::IrrationalExponent);
        }
        let (numerator, denominator) = discriminant.into_raw();
        let n = numerator.sqrt();
        let d = denominator.sqrt();
        if &n * &n != numerator || &d * &d != denominator {
            return Err(EllipticError::IrrationalExponent);
        }
        let root = BigRational::new(n, d);
        Ok([(-&b - &root) / integer(2), (root - b) / integer(2)])
    }

    fn branch(
        &self,
        exponent: &BigRational,
        logarithmic: bool,
    ) -> Result<(Vec<BigRational>, Vec<BigRational>)> {
        // At a double indicial root, differentiating the solution with
        // respect to the exponent also differentiates t^exponent into log(t).
        let mut coefficients = vec![BigRational::one()];
        let mut tangent = vec![BigRational::zero()];
        for n in 1..self.linear.len() {
            let argument = exponent + index(n);
            let divisor = self.evaluate(0, &argument);
            let value = solve_step(n, -self.tail(&coefficients, exponent), &divisor)?;
            if logarithmic {
                let derivative = &argument * integer(2) + &self.linear[0] - integer(1);
                let cross = coefficients
                    .iter()
                    .enumerate()
                    .map(|(k, a)| &self.linear[n - k] * a)
                    .sum::<BigRational>();
                tangent.push(
                    (-self.tail(&tangent, exponent) - cross - derivative * &value) / &divisor,
                );
            }
            coefficients.push(value);
        }
        Ok((coefficients, tangent))
    }

    fn tail(&self, coefficients: &[BigRational], exponent: &BigRational) -> BigRational {
        let n = coefficients.len();
        coefficients
            .iter()
            .enumerate()
            .map(|(k, a)| a * self.evaluate(n - k, &(exponent + index(k))))
            .sum()
    }

    fn evaluate(&self, degree: usize, r: &BigRational) -> BigRational {
        let mut value = &self.linear[degree] * r + &self.constant[degree];
        if degree == 0 {
            value += r * (r - integer(1));
        }
        value
    }
}

fn local_series(
    value: &RationalFunction,
    variable: &Symbol,
    center: &FrobeniusCenter,
    weight: i8,
    order: usize,
    limits: FrobeniusLimits,
) -> Result<Vec<BigRational>> {
    if value.is_zero() {
        return Ok(vec![BigRational::zero(); order + 1]);
    }
    let convert = |poly| UniPolynomial::from_polynomial(poly, variable, limits.max_input_degree);
    let numerator = convert(value.numerator())?;
    let denominator = convert(value.denominator())?;
    let (numerator, denominator, power) = match center {
        FrobeniusCenter::Finite(point) => {
            let numerator = translate(&numerator, point);
            let denominator = translate(&denominator, point);
            let n = valuation(numerator.coefficients());
            let d = valuation(denominator.coefficients());
            (
                numerator.coefficients()[n..].to_vec(),
                denominator.coefficients()[d..].to_vec(),
                n as i128 - d as i128,
            )
        }
        FrobeniusCenter::Infinity => (
            numerator.coefficients().iter().rev().cloned().collect(),
            denominator.coefficients().iter().rev().cloned().collect(),
            denominator.coefficients().len() as i128 - numerator.coefficients().len() as i128,
        ),
    };
    let power = power + i128::from(weight);
    if power < 0 {
        return Err(EllipticError::IrregularPoint);
    }
    if power > order as i128 {
        return Ok(vec![BigRational::zero(); order + 1]);
    }
    let power = power as usize;
    let mut result = vec![BigRational::zero(); power];
    result.extend(series_division(&numerator, &denominator, order - power + 1));
    Ok(result)
}

fn translate(poly: &UniPolynomial, point: &BigRational) -> UniPolynomial {
    let affine = UniPolynomial::from_coefficients([point.clone(), BigRational::one()]);
    poly.coefficients()
        .iter()
        .rev()
        .fold(UniPolynomial::zero(), |out, coefficient| {
            out.mul(&affine)
                .add(&UniPolynomial::constant(coefficient.clone()))
        })
}

fn valuation(coefficients: &[BigRational]) -> usize {
    coefficients
        .iter()
        .position(|a| !a.is_zero())
        .expect("nonzero polynomial")
}

fn series_division(
    numerator: &[BigRational],
    denominator: &[BigRational],
    count: usize,
) -> Vec<BigRational> {
    let mut quotient = Vec::with_capacity(count);
    for n in 0..count {
        let tail = (1..denominator.len().min(n + 1))
            .map(|k| &denominator[k] * &quotient[n - k])
            .sum::<BigRational>();
        let a = numerator.get(n).cloned().unwrap_or_default();
        quotient.push((a - tail) / &denominator[0]);
    }
    quotient
}

fn solve_step(degree: usize, numerator: BigRational, divisor: &BigRational) -> Result<BigRational> {
    if divisor.is_zero() {
        return if numerator.is_zero() {
            Ok(numerator)
        } else {
            Err(EllipticError::Resonance(degree))
        };
    }
    Ok(numerator / divisor)
}

fn index(n: usize) -> BigRational {
    BigRational::from_integer(BigInt::from(n))
}
