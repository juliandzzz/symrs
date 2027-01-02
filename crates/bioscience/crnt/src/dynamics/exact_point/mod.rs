//! Exact complex-balance residuals in the square classes of positive rationals.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Pow, Signed, Zero};
use symrs::{Expr, ExprView, Polynomial, Symbol};
use symrs_core::check_cancelled;

use crate::network::ReactionNetwork;
use crate::{CrntError, Result};

impl ReactionNetwork {
    /// Checks balance at a complete strictly positive rational assignment.
    pub fn is_complex_balanced(&self, point: &BTreeMap<Symbol, BigRational>) -> Result<bool> {
        self.is_complex_balanced_with_limits(point, u64::MAX)
    }

    /// Checks balance under an explicit bit bound on each rational in the assignment.
    pub fn is_complex_balanced_with_limits(
        &self,
        point: &BTreeMap<Symbol, BigRational>,
        max_value_bits: u64,
    ) -> Result<bool> {
        self.check_balance(point, |value, symbol| {
            if value.numer().bits().max(value.denom().bits()) > max_value_bits {
                return Err(CrntError::PointValueLimit {
                    symbol: symbol.clone(),
                    limit: max_value_bits,
                });
            }
            if value.denom().is_zero() || !value.is_positive() {
                return Err(CrntError::NonPositiveValue(symbol.clone()));
            }
            Ok(Surd {
                coefficient: BigRational::new(value.numer().clone(), value.denom().clone()),
                radicand: BigRational::one(),
            })
        })
    }

    /// Checks balance at positive rational values and rational multiples of
    /// square roots of positive rationals, without numerical approximation.
    pub fn is_complex_balanced_exact(&self, point: &BTreeMap<Symbol, Expr>) -> Result<bool> {
        self.check_balance(point, Surd::coordinate)
    }

    fn check_balance<T>(
        &self,
        point: &BTreeMap<Symbol, T>,
        coordinate: impl Fn(&T, &Symbol) -> Result<Surd>,
    ) -> Result<bool> {
        let mut sample = BTreeMap::new();
        for symbol in self.mass_action_inputs() {
            check_cancelled()?;
            let value = point
                .get(&symbol)
                .ok_or_else(|| CrntError::MissingValue(symbol.clone()))?;
            let value = coordinate(value, &symbol)?;
            sample.insert(symbol, value);
        }
        for residual in self.complex_balance_residuals()? {
            if !vanishes(&residual, &sample)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

struct Surd {
    coefficient: BigRational,
    radicand: BigRational,
}

impl Surd {
    fn coordinate(value: &Expr, symbol: &Symbol) -> Result<Self> {
        let unsupported = || CrntError::UnsupportedPointValue(symbol.clone());
        if !value.domain_conditions().is_empty() {
            return Err(unsupported());
        }
        let factors = match value.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(value),
        };
        let mut coefficient = BigRational::one();
        let mut radicand = BigRational::one();
        for factor in factors {
            check_cancelled()?;
            let root = match factor.view() {
                ExprView::Rational(rational) => {
                    coefficient *= rational;
                    continue;
                }
                ExprView::RationalPow { base, exponent }
                    if exponent.numer().is_one() && exponent.denom() == &2.into() =>
                {
                    base
                }
                ExprView::Function {
                    function,
                    args: [argument],
                } if function.name().eq_ignore_ascii_case("sqrt") => argument,
                _ => return Err(unsupported()),
            };
            let base = root.as_rational().ok_or_else(unsupported)?;
            if !base.is_positive() {
                return Err(CrntError::NonPositiveValue(symbol.clone()));
            }
            radicand *= base;
        }
        if !coefficient.is_positive() {
            return Err(CrntError::NonPositiveValue(symbol.clone()));
        }
        Ok(Self {
            coefficient,
            radicand,
        })
    }

    fn multiply_power(&mut self, value: &Self, exponent: u32) {
        self.coefficient *= Pow::pow(&value.coefficient, exponent);
        if !value.radicand.is_one() {
            self.coefficient *= Pow::pow(&value.radicand, exponent / 2);
            if exponent % 2 == 1 {
                self.radicand *= &value.radicand;
            }
        }
    }
}

fn vanishes(residual: &Polynomial, sample: &BTreeMap<Symbol, Surd>) -> Result<bool> {
    let values: Vec<_> = residual
        .variables()
        .iter()
        .map(|symbol| &sample[symbol])
        .collect();
    let mut classes: Vec<Surd> = Vec::new();
    // Square roots from distinct classes in Q*/Q*² are linearly independent
    // over Q. Comparing ratios avoids factoring and building a compositum.
    'terms: for (powers, coefficient) in residual.terms() {
        check_cancelled()?;
        let mut term = Surd {
            coefficient: coefficient.clone(),
            radicand: BigRational::one(),
        };
        for (&exponent, value) in powers.iter().zip(&values) {
            if exponent != 0 {
                term.multiply_power(value, exponent);
            }
        }
        for class in &mut classes {
            check_cancelled()?;
            if class.radicand == term.radicand {
                class.coefficient += term.coefficient;
                continue 'terms;
            }
            let ratio = &term.radicand / &class.radicand;
            let root = BigRational::new_raw(ratio.numer().sqrt(), ratio.denom().sqrt());
            if &root * &root == ratio {
                class.coefficient += term.coefficient * root;
                continue 'terms;
            }
        }
        classes.push(term);
    }
    Ok(classes.iter().all(|class| class.coefficient.is_zero()))
}

#[cfg(test)]
mod tests;
