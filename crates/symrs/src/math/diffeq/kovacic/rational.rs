use num_rational::BigRational;
use symrs_algebra::extension::{AlgExtElem, AlgebraicExtension, ExtPoly, ExtensionError};
use symrs_algebra::rational::rational_function::RationalFunction;
use symrs_algebra::rational::univariate::{PolynomialConversionError, UniPolynomial};
use symrs_core::{Expr, Symbol};

use super::KovacicError;

/// Canonical element of K(x) over a simple number field K.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Rat {
    numerator: ExtPoly,
    denominator: ExtPoly,
}

impl Rat {
    pub(super) fn new(numerator: ExtPoly, denominator: ExtPoly) -> Result<Self, ExtensionError> {
        let leading = denominator
            .leading_coefficient()
            .ok_or(ExtensionError::DivisionByZero)?;
        if denominator.is_one() {
            return Ok(Self {
                numerator,
                denominator,
            });
        }
        let common = numerator.gcd(&denominator)?;
        let scale = leading.inverse()?;
        Ok(Self {
            numerator: numerator.exact_div(&common)?.scale(&scale)?,
            denominator: denominator.exact_div(&common)?.scale(&scale)?,
        })
    }

    pub(super) fn from_base(
        value: &RationalFunction,
        x: &Symbol,
        field: &AlgebraicExtension,
    ) -> Result<Self, KovacicError> {
        let embed = |p| {
            let p =
                UniPolynomial::from_polynomial(p, x, usize::MAX).map_err(|error| match error {
                    PolynomialConversionError::VariableMismatch(_) => KovacicError::NotUnivariate,
                    PolynomialConversionError::DegreeLimit { .. } => KovacicError::DegreeOverflow,
                })?;
            Ok::<_, KovacicError>(ExtPoly::from_rationals(
                field,
                p.degree()
                    .into_iter()
                    .flat_map(|degree| 0..=degree)
                    .map(|i| p.coefficient(i)),
            ))
        };
        Ok(Self::new(
            embed(value.numerator())?,
            embed(value.denominator())?,
        )?)
    }

    pub(super) fn from_poly(field: &AlgebraicExtension, numerator: ExtPoly) -> Self {
        let denominator = ExtPoly::one(field);
        Self {
            numerator,
            denominator,
        }
    }

    pub(super) fn zero(field: &AlgebraicExtension) -> Self {
        Self::from_poly(field, ExtPoly::zero(field))
    }

    pub(super) fn one(field: &AlgebraicExtension) -> Self {
        Self::from_poly(field, ExtPoly::one(field))
    }

    pub(super) fn numerator(&self) -> &ExtPoly {
        &self.numerator
    }

    pub(super) fn denominator(&self) -> &ExtPoly {
        &self.denominator
    }

    pub(super) fn is_zero(&self) -> bool {
        self.numerator.is_zero()
    }

    pub(super) fn add(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.combine(other, ExtPoly::add)
    }

    pub(super) fn sub(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.combine(other, ExtPoly::sub)
    }

    pub(super) fn mul(&self, other: &Self) -> Result<Self, ExtensionError> {
        Self::new(
            self.numerator.mul(&other.numerator)?,
            self.denominator.mul(&other.denominator)?,
        )
    }

    pub(super) fn div(&self, other: &Self) -> Result<Self, ExtensionError> {
        Self::new(
            self.numerator.mul(&other.denominator)?,
            self.denominator.mul(&other.numerator)?,
        )
    }

    pub(super) fn scale(&self, scalar: &AlgExtElem) -> Result<Self, ExtensionError> {
        if scalar.is_zero() {
            return Ok(Self::zero(scalar.field()));
        }
        Ok(Self {
            numerator: self.numerator.scale(scalar)?,
            denominator: self.denominator.clone(),
        })
    }

    pub(super) fn derivative(&self) -> Result<Self, ExtensionError> {
        if self.denominator.is_one() {
            return Ok(Self {
                numerator: self.numerator.derivative(),
                denominator: self.denominator.clone(),
            });
        }
        Self::new(
            self.numerator
                .derivative()
                .mul(&self.denominator)?
                .sub(&self.numerator.mul(&self.denominator.derivative())?)?,
            self.denominator.mul(&self.denominator)?,
        )
    }

    pub(super) fn neg(&self, field: &AlgebraicExtension) -> Self {
        self.scale(&field.one().neg())
            .expect("coefficient belongs to the polynomial field")
    }

    pub(super) fn to_expr(&self, x: &Expr, generator: &Expr) -> Expr {
        let polynomial = |f: &ExtPoly| {
            Expr::add(f.degree().into_iter().flat_map(|d| {
                (0..=d).map(|i| {
                    let value = f.coefficient(i);
                    let coefficient = value.as_rational().map_or_else(
                        || {
                            Expr::add((0..value.field().degree()).filter_map(|j| {
                                let c = value.coefficient(j);
                                (c != BigRational::from_integer(0.into())).then(|| {
                                    Expr::mul([
                                        Expr::from_normalized_rational(c),
                                        power(generator, j),
                                    ])
                                })
                            }))
                        },
                        Expr::from_normalized_rational,
                    );
                    Expr::mul([coefficient, power(x, i)])
                })
            }))
        };
        if self.denominator.is_one() {
            polynomial(&self.numerator)
        } else {
            let denominator = Expr::pow(polynomial(&self.denominator), -1)
                .expect("nonzero polynomial denominator");
            Expr::mul([polynomial(&self.numerator), denominator])
        }
    }

    fn combine(
        &self,
        other: &Self,
        combine_numerators: fn(&ExtPoly, &ExtPoly) -> Result<ExtPoly, ExtensionError>,
    ) -> Result<Self, ExtensionError> {
        if self.denominator == other.denominator {
            return Self::new(
                combine_numerators(&self.numerator, &other.numerator)?,
                self.denominator.clone(),
            );
        }
        let common = self.denominator.gcd(&other.denominator)?;
        let left = self.denominator.exact_div(&common)?;
        let right = other.denominator.exact_div(&common)?;
        Self::new(
            combine_numerators(&self.numerator.mul(&right)?, &other.numerator.mul(&left)?)?,
            self.denominator.mul(&right)?,
        )
    }
}

fn power(base: &Expr, exponent: usize) -> Expr {
    if exponent == 0 {
        Expr::integer(1)
    } else {
        Expr::pow(base.clone(), exponent).expect("positive integer power is defined")
    }
}
