use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs::{Polynomial, Symbol};
use symrs_algebra::{Monomial, RationalFunction as Rat};

use crate::polynomial::{ExpansionError, PolynomialLimits, Work};

use super::{CertificateError, Result as CertificateResult, validate_polynomial};

/// The forward-shift or differential form of creative telescoping.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WzTelescopingKind {
    Discrete,
    Continuous,
}

/// A formal creative-telescoping identity for a rank-one hypergeometric or
/// hyperexponential term `F`, described by its two compatible ratios.
///
/// In discrete mode the ratios are `F(n+1,k)/F(n,k)` and `F(n,k+1)/F(n,k)`;
/// the claim is `L(F) = (S_k - 1)(R F)` for `L = sum_j c_j S_n^j`.
/// In continuous mode the ratios are `D_n(F)/F` and `D_k(F)/F`;
/// the claim is `L(F) = D_k(R F)` for `L = sum_j c_j D_n^j`.
/// All other symbols are fixed parameters of both operators.
///
/// Replay checks these identities after formal division by `F`, in the
/// rational-function field. It supplies neither pointwise validity at poles
/// nor boundary conditions or a closed form for a sum or integral.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WzTelescopingCertificate {
    pub kind: WzTelescopingKind,
    pub parameter: Symbol,
    pub index: Symbol,
    /// Coefficients in ascending operator order. None may depend on `index`.
    pub coefficients: Vec<Rat>,
    pub parameter_ratio: Rat,
    pub index_ratio: Rat,
    /// The rational multiplier `R` in the flux `R F`.
    pub multiplier: Rat,
}

pub(super) enum WzReplay {
    Discrete {
        parameter_shifts: Vec<ReplayFraction>,
        multiplier_index_shifted: ReplayFraction,
        parameter_ratio_index_shifted: ReplayFraction,
        index_ratio_parameter_shifted: ReplayFraction,
    },
    Continuous {
        parameter_derivatives: Vec<ReplayFraction>,
        multiplier_index_derivative: ReplayFraction,
        parameter_ratio_index_derivative: ReplayFraction,
        index_ratio_parameter_derivative: ReplayFraction,
    },
}

impl WzTelescopingCertificate {
    pub(super) fn check(&self, work: &mut Work) -> CertificateResult<()> {
        let mut left = ReplayFraction::zero();
        let right = match self.replay_with_work(work)? {
            WzReplay::Discrete {
                parameter_shifts,
                multiplier_index_shifted,
                parameter_ratio_index_shifted,
                index_ratio_parameter_shifted,
            } => {
                let nk = parameter_ratio_index_shifted
                    .mul(&ReplayFraction::from_ratio(&self.index_ratio), work)?;
                let kn = index_ratio_parameter_shifted
                    .mul(&ReplayFraction::from_ratio(&self.parameter_ratio), work)?;
                if !nk.equal(&kn, work)? {
                    return Err(CertificateError::IncompatibleRatios);
                }
                let mut ratio = ReplayFraction::one();
                for (j, coefficient) in self.coefficients.iter().enumerate() {
                    symrs_core::check_cancelled()?;
                    let term = ratio.mul(&ReplayFraction::from_ratio(coefficient), work)?;
                    left = left.add(&term, work)?;
                    if let Some(shift) = parameter_shifts.get(j) {
                        ratio = ratio.mul(shift, work)?;
                    }
                }
                let advanced = multiplier_index_shifted
                    .mul(&ReplayFraction::from_ratio(&self.index_ratio), work)?;
                advanced.sub(&ReplayFraction::from_ratio(&self.multiplier), work)?
            }
            WzReplay::Continuous {
                parameter_derivatives,
                multiplier_index_derivative,
                parameter_ratio_index_derivative,
                index_ratio_parameter_derivative,
            } => {
                if !parameter_ratio_index_derivative
                    .equal(&index_ratio_parameter_derivative, work)?
                {
                    return Err(CertificateError::IncompatibleRatios);
                }
                for (coefficient, ratio) in self.coefficients.iter().zip(&parameter_derivatives) {
                    symrs_core::check_cancelled()?;
                    let term = ratio.mul(&ReplayFraction::from_ratio(coefficient), work)?;
                    left = left.add(&term, work)?;
                }
                let term = ReplayFraction::from_ratio(&self.index_ratio)
                    .mul(&ReplayFraction::from_ratio(&self.multiplier), work)?;
                multiplier_index_derivative.add(&term, work)?
            }
        };
        if !left.equal(&right, work)? {
            return Err(CertificateError::IdentityMismatch);
        }
        Ok(())
    }

    pub(super) fn replay(&self) -> CertificateResult<WzReplay> {
        self.replay_with_work(&mut Work::new(PolynomialLimits::unbounded()))
    }

    fn replay_with_work(&self, work: &mut Work) -> CertificateResult<WzReplay> {
        self.validate(work)?;
        let order = self.coefficients.len() - 1;
        let parameter_ratio = ReplayFraction::from_ratio(&self.parameter_ratio);
        let index_ratio = ReplayFraction::from_ratio(&self.index_ratio);
        let multiplier = ReplayFraction::from_ratio(&self.multiplier);
        match self.kind {
            WzTelescopingKind::Discrete => Ok(WzReplay::Discrete {
                parameter_shifts: (0..order)
                    .map(|amount| parameter_ratio.shift(&self.parameter, amount, work))
                    .collect::<Result<_, _>>()?,
                multiplier_index_shifted: multiplier.shift(&self.index, 1, work)?,
                parameter_ratio_index_shifted: parameter_ratio.shift(&self.index, 1, work)?,
                index_ratio_parameter_shifted: index_ratio.shift(&self.parameter, 1, work)?,
            }),
            WzTelescopingKind::Continuous => {
                let mut parameter_derivatives = Vec::new();
                let mut ratio = ReplayFraction::one();
                for _ in 0..order {
                    symrs_core::check_cancelled()?;
                    let derivative = ratio.differentiate(&self.parameter, work)?;
                    let product = parameter_ratio.mul(&ratio, work)?;
                    parameter_derivatives.push(ratio);
                    ratio = derivative.add(&product, work)?;
                }
                parameter_derivatives.push(ratio);
                Ok(WzReplay::Continuous {
                    parameter_derivatives,
                    multiplier_index_derivative: multiplier.differentiate(&self.index, work)?,
                    parameter_ratio_index_derivative: parameter_ratio
                        .differentiate(&self.index, work)?,
                    index_ratio_parameter_derivative: index_ratio
                        .differentiate(&self.parameter, work)?,
                })
            }
        }
    }

    fn validate(&self, work: &mut Work) -> CertificateResult<()> {
        if self.parameter == self.index {
            return Err(CertificateError::IdenticalTelescopingVariables);
        }
        if self.coefficients.last().is_none_or(Rat::is_zero) {
            return Err(CertificateError::ZeroTelescoper);
        }
        for (j, coefficient) in self.coefficients.iter().enumerate() {
            for polynomial in [coefficient.numerator(), coefficient.denominator()] {
                validate_polynomial(polynomial, work)?;
                if polynomial.variables().contains(&self.index) {
                    return Err(CertificateError::IndexDependentCoefficient(j));
                }
            }
        }
        for value in [&self.parameter_ratio, &self.index_ratio, &self.multiplier] {
            validate_polynomial(value.numerator(), work)?;
            validate_polynomial(value.denominator(), work)?;
        }
        if self.kind == WzTelescopingKind::Discrete
            && (self.parameter_ratio.is_zero() || self.index_ratio.is_zero())
        {
            return Err(CertificateError::ZeroShiftRatio);
        }
        Ok(())
    }
}

// Unreduced fractions keep replay independent of polynomial GCD or modular algorithms.
#[derive(Clone)]
pub(super) struct ReplayFraction {
    numerator: Polynomial,
    denominator: Polynomial,
}

impl ReplayFraction {
    pub(super) fn numerator(&self) -> &Polynomial {
        &self.numerator
    }

    pub(super) fn denominator(&self) -> &Polynomial {
        &self.denominator
    }

    fn from_ratio(ratio: &Rat) -> Self {
        Self {
            numerator: ratio.numerator().clone(),
            denominator: ratio.denominator().clone(),
        }
    }

    fn zero() -> Self {
        Self {
            numerator: Polynomial::zero(),
            denominator: Polynomial::one(),
        }
    }

    fn one() -> Self {
        Self {
            numerator: Polynomial::one(),
            denominator: Polynomial::one(),
        }
    }

    fn equal(&self, rhs: &Self, work: &mut Work) -> Result<bool, ExpansionError> {
        if self.denominator == rhs.denominator {
            return Ok(work.sub(&self.numerator, &rhs.numerator)?.is_zero());
        }
        let left = work.mul(&self.numerator, &rhs.denominator)?;
        let right = work.mul(&rhs.numerator, &self.denominator)?;
        Ok(work.sub(&left, &right)?.is_zero())
    }

    fn add(&self, rhs: &Self, work: &mut Work) -> Result<Self, ExpansionError> {
        if self.numerator.is_zero() {
            return Ok(rhs.clone());
        }
        self.combine(rhs, Work::add, work)
    }

    fn sub(&self, rhs: &Self, work: &mut Work) -> Result<Self, ExpansionError> {
        self.combine(rhs, Work::sub, work)
    }

    fn mul(&self, rhs: &Self, work: &mut Work) -> Result<Self, ExpansionError> {
        if self.numerator.is_zero() || rhs.numerator.is_zero() {
            return Ok(Self::zero());
        }
        Ok(Self {
            numerator: work.mul(&self.numerator, &rhs.numerator)?,
            denominator: work.mul(&self.denominator, &rhs.denominator)?,
        })
    }

    fn combine(
        &self,
        rhs: &Self,
        operation: fn(&mut Work, &Polynomial, &Polynomial) -> Result<Polynomial, ExpansionError>,
        work: &mut Work,
    ) -> Result<Self, ExpansionError> {
        if rhs.numerator.is_zero() {
            return Ok(self.clone());
        }
        if self.denominator == rhs.denominator {
            return Ok(Self {
                numerator: operation(work, &self.numerator, &rhs.numerator)?,
                denominator: self.denominator.clone(),
            });
        }
        let left = work.mul(&self.numerator, &rhs.denominator)?;
        let right = work.mul(&rhs.numerator, &self.denominator)?;
        let numerator = operation(work, &left, &right)?;
        if numerator.is_zero() {
            return Ok(Self::zero());
        }
        Ok(Self {
            numerator,
            denominator: work.mul(&self.denominator, &rhs.denominator)?,
        })
    }

    fn shift(
        &self,
        variable: &Symbol,
        amount: usize,
        work: &mut Work,
    ) -> Result<Self, ExpansionError> {
        if amount == 0 {
            return Ok(self.clone());
        }
        let x = work.monomial(std::slice::from_ref(variable), &[1])?;
        let increment = work.constant(BigRational::from_integer(amount.into()))?;
        let replacements = BTreeMap::from([(variable.clone(), work.add(&x, &increment)?)]);
        Ok(Self {
            numerator: work.compose(&self.numerator, &replacements)?,
            denominator: work.compose(&self.denominator, &replacements)?,
        })
    }

    fn differentiate(&self, variable: &Symbol, work: &mut Work) -> Result<Self, ExpansionError> {
        let dp = polynomial_derivative(&self.numerator, variable, work)?;
        let dq = polynomial_derivative(&self.denominator, variable, work)?;
        if dq.is_zero() {
            return Ok(if dp.is_zero() {
                Self::zero()
            } else {
                Self {
                    numerator: dp,
                    denominator: self.denominator.clone(),
                }
            });
        }
        let left = work.mul(&dp, &self.denominator)?;
        let right = work.mul(&self.numerator, &dq)?;
        Ok(Self {
            numerator: work.sub(&left, &right)?,
            denominator: work.mul(&self.denominator, &self.denominator)?,
        })
    }
}

fn polynomial_derivative(
    polynomial: &Polynomial,
    variable: &Symbol,
    work: &mut Work,
) -> Result<Polynomial, ExpansionError> {
    let Ok(index) = polynomial.variables().binary_search(variable) else {
        return Ok(Polynomial::zero());
    };
    let derivative = Polynomial {
        variables: polynomial.variables().to_vec(),
        terms: polynomial
            .terms()
            .filter_map(|(powers, coefficient)| {
                let exponent = powers[index];
                if exponent == 0 {
                    return None;
                }
                let mut powers = powers.to_vec().into_boxed_slice();
                powers[index] -= 1;
                Some((
                    Monomial(powers),
                    coefficient * BigRational::from_integer(exponent.into()),
                ))
            })
            .collect(),
    };
    work.validate(&derivative)?;
    Ok(derivative)
}
