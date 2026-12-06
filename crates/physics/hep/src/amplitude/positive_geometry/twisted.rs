//! Exact Laurent-residue computation for nonresonant rational logarithmic twists.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::rational::univariate::UniPolynomial;

use super::PositiveGeometryError;

/// The coefficient of `dz`, represented as a reduced rational function.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RationalOneForm {
    numerator: UniPolynomial,
    denominator: UniPolynomial,
}

impl RationalOneForm {
    pub fn new(
        numerator: UniPolynomial,
        denominator: UniPolynomial,
    ) -> Result<Self, PositiveGeometryError> {
        if denominator.is_zero() {
            return Err(PositiveGeometryError::Parameters);
        }
        let gcd = numerator.gcd(&denominator);
        let denominator = denominator.exact_quotient(&gcd).unwrap();
        let scale = denominator.leading_coefficient().unwrap().recip();
        Ok(Self {
            numerator: numerator.exact_quotient(&gcd).unwrap().scale(&scale),
            denominator: denominator.scale(&scale),
        })
    }

    pub fn evaluate_coefficient(&self, x: &BigRational) -> Option<BigRational> {
        let denominator = self.denominator.evaluate(x);
        (!denominator.is_zero()).then(|| self.numerator.evaluate(x) / denominator)
    }
}

/// `ω = Σ a_i dz/(z-p_i)` for distinct finite rational poles, with nonintegral
/// residues at each pole and infinity. This excludes local resonance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LogarithmicTwist {
    residues: BTreeMap<BigRational, BigRational>,
    infinity: BigRational,
}

impl LogarithmicTwist {
    pub fn new(
        residues: impl IntoIterator<Item = (BigRational, BigRational)>,
    ) -> Result<Self, PositiveGeometryError> {
        let mut poles = BTreeMap::new();
        for (pole, residue) in residues {
            if residue.is_integer() || poles.insert(pole, residue).is_some() {
                return Err(PositiveGeometryError::TwistedPoles);
            }
        }
        let infinity = -poles.values().sum::<BigRational>();
        if infinity.is_integer() {
            return Err(PositiveGeometryError::TwistedPoles);
        }
        Ok(Self {
            residues: poles,
            infinity,
        })
    }

    /// Applies `∇_ω = d + ω∧` to a rational zero-form (its coefficient is passed as num/den).
    pub fn covariant_derivative(
        &self,
        numerator: &UniPolynomial,
        denominator: &UniPolynomial,
    ) -> Result<RationalOneForm, PositiveGeometryError> {
        let df = numerator
            .derivative()
            .mul(denominator)
            .sub(&numerator.mul(&denominator.derivative()));
        let mut result = RationalOneForm::new(df, denominator.mul(denominator))?;
        for (pole, residue) in &self.residues {
            let term_den = denominator.mul(&factor(pole));
            let term_num = numerator.scale(residue);
            result = RationalOneForm::new(
                result
                    .numerator
                    .mul(&term_den)
                    .add(&term_num.mul(&result.denominator)),
                result.denominator.mul(&term_den),
            )?;
        }
        Ok(result)
    }

    /// Computes `Σ Res(ψ_p φ_−)` with local `∇_ω ψ_p = φ_+`, including infinity.
    pub fn intersection(
        &self,
        left: &RationalOneForm,
        right: &RationalOneForm,
    ) -> Result<BigRational, PositiveGeometryError> {
        if !self.supports(left) || !self.supports(right) {
            return Err(PositiveGeometryError::TwistedPoles);
        }
        if left.numerator.is_zero() || right.numerator.is_zero() {
            return Ok(BigRational::zero());
        }
        let infinity = local_residue(
            Laurent::at_infinity(left),
            Laurent::at_infinity(right),
            &self.infinity,
            |power| {
                -self
                    .residues
                    .iter()
                    .map(|(p, r)| r * pow(p, power + 1))
                    .sum::<BigRational>()
            },
        );
        Ok(self.residues.iter().fold(infinity, |sum, (p, residue)| {
            sum + local_residue(
                Laurent::at_pole(left, p),
                Laurent::at_pole(right, p),
                residue,
                |power| {
                    self.residues
                        .iter()
                        .filter(|(other, _)| *other != p)
                        .map(|(other, r)| {
                            let inverse = (p - other).recip();
                            r * pow(&-inverse, power) * (p - other).recip()
                        })
                        .sum()
                },
            )
        }))
    }

    pub(super) fn add_log_pole(
        mut self,
        pole: BigRational,
        residue: BigRational,
    ) -> Result<Self, PositiveGeometryError> {
        *self.residues.entry(pole).or_default() += residue;
        self.residues.retain(|_, r| !r.is_zero());
        Self::new(self.residues)
    }

    fn supports(&self, form: &RationalOneForm) -> bool {
        let mut remaining = form.denominator.clone();
        for pole in self.residues.keys() {
            let linear = factor(pole);
            while let Some(quotient) = remaining.exact_quotient(&linear) {
                remaining = quotient;
            }
        }
        remaining.degree() == Some(0)
    }
}

/// Recursive fiber/base pairing on a product twist, by linearity in sums of
/// decomposable two-forms (base one-form first, fiber one-form second).
pub fn product_twisted_intersection(
    base: &LogarithmicTwist,
    fiber: &LogarithmicTwist,
    left: &[(&RationalOneForm, &RationalOneForm)],
    right: &[(&RationalOneForm, &RationalOneForm)],
) -> Result<BigRational, PositiveGeometryError> {
    let mut sum = BigRational::zero();
    for &(a, b) in left {
        for &(c, d) in right {
            sum += fiber.intersection(b, d)? * base.intersection(a, c)?;
        }
    }
    Ok(sum)
}

struct Laurent {
    numerator: Vec<BigRational>,
    denominator: Vec<BigRational>,
    valuation: i64,
}

impl Laurent {
    fn at_pole(form: &RationalOneForm, pole: &BigRational) -> Self {
        Self::new(
            shift(&form.numerator, pole),
            shift(&form.denominator, pole),
            0,
        )
    }

    fn at_infinity(form: &RationalOneForm) -> Self {
        let num = form.numerator.coefficients();
        let den = form.denominator.coefficients();
        Self::new(
            num.iter().rev().map(|c| -c).collect(),
            den.iter().rev().cloned().collect(),
            den.len() as i64 - num.len() as i64 - 2,
        )
    }

    fn new(numerator: Vec<BigRational>, denominator: Vec<BigRational>, shift: i64) -> Self {
        let ni = numerator.iter().position(|v| !v.is_zero()).unwrap();
        let di = denominator.iter().position(|v| !v.is_zero()).unwrap();
        Self {
            numerator: numerator[ni..].to_vec(),
            denominator: denominator[di..].to_vec(),
            valuation: shift + ni as i64 - di as i64,
        }
    }

    fn coefficients(&self, count: usize) -> Vec<BigRational> {
        let mut series = Vec::with_capacity(count);
        for n in 0..count {
            let sum = self
                .denominator
                .iter()
                .skip(1)
                .take(n)
                .rev()
                .zip(&series[n.saturating_sub(self.denominator.len() - 1)..])
                .map(|(d, c)| d * c)
                .sum::<BigRational>();
            let numerator = self.numerator.get(n).cloned().unwrap_or_default();
            series.push((numerator - sum) / &self.denominator[0]);
        }
        series
    }
}

fn local_residue(
    left: Laurent,
    right: Laurent,
    residue: &BigRational,
    regular: impl Fn(usize) -> BigRational,
) -> BigRational {
    let first = left.valuation + 1;
    let last = -1 - right.valuation;
    if first > last {
        return BigRational::zero();
    }
    let count = (last - first + 1) as usize;
    let regular: Vec<_> = (0..count - 1).map(regular).collect();
    let mut psi = Vec::with_capacity(count);
    for (i, coefficient) in left.coefficients(count).into_iter().enumerate() {
        let convolution: BigRational = regular[..i]
            .iter()
            .zip(psi.iter().rev())
            .map(|(a, b)| a * b)
            .sum();
        psi.push(
            (coefficient - convolution)
                / (residue + BigRational::from_integer((first + i as i64).into())),
        );
    }
    psi.iter()
        .rev()
        .zip(right.coefficients(count))
        .map(|(a, b)| a * b)
        .sum()
}

fn factor(pole: &BigRational) -> UniPolynomial {
    UniPolynomial::from_coefficients([-pole, BigRational::one()])
}

fn shift(poly: &UniPolynomial, point: &BigRational) -> Vec<BigRational> {
    let translate = UniPolynomial::from_coefficients([point.clone(), BigRational::one()]);
    let shifted = poly
        .coefficients()
        .iter()
        .rev()
        .fold(UniPolynomial::zero(), |p, c| {
            p.mul(&translate).add(&UniPolynomial::constant(c.clone()))
        });
    shifted.coefficients().to_vec()
}

fn pow(value: &BigRational, mut exponent: usize) -> BigRational {
    let mut value = value.clone();
    let mut result = BigRational::one();
    while exponent != 0 {
        if exponent & 1 != 0 {
            result *= &value;
        }
        exponent >>= 1;
        if exponent != 0 {
            value = &value * &value;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(a: i64, b: i64) -> BigRational {
        BigRational::new(a.into(), b.into())
    }

    #[test]
    fn beta_and_product_intersections_with_exact_forms_and_infinity() {
        let twist = LogarithmicTwist::new([(q(0, 1), q(1, 2)), (q(1, 1), q(1, 3))]).unwrap();
        let z = factor(&q(0, 1));
        let pt = RationalOneForm::new(UniPolynomial::one(), z.mul(&factor(&q(1, 1)))).unwrap();
        let log = RationalOneForm::new(UniPolynomial::one(), z).unwrap();
        assert_eq!(twist.intersection(&pt, &pt).unwrap(), q(5, 1));
        assert_eq!(twist.intersection(&log, &log).unwrap(), q(4, 5));
        let exact = twist
            .covariant_derivative(&UniPolynomial::one(), &UniPolynomial::one())
            .unwrap();
        assert!(twist.intersection(&exact, &pt).unwrap().is_zero());
        assert_eq!(
            product_twisted_intersection(&twist, &twist, &[(&pt, &log)], &[(&pt, &log)]).unwrap(),
            q(4, 1)
        );
    }

    #[test]
    fn hypergeometric_higher_pole_uses_nonlogarithmic_local_series() {
        let twist =
            LogarithmicTwist::new([(q(0, 1), q(1, 2)), (q(1, 1), q(1, 3)), (q(2, 1), q(1, 5))])
                .unwrap();
        let z = factor(&q(0, 1));
        let left = RationalOneForm::new(UniPolynomial::one(), z.mul(&z)).unwrap();
        let right = RationalOneForm::new(UniPolynomial::one(), z).unwrap();
        assert_eq!(twist.intersection(&left, &right).unwrap(), q(-26, 15));
    }
}
