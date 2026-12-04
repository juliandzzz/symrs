use num_rational::BigRational;

use super::{AlgExtElem, AlgebraicExtension, ExtensionError};
use crate::univariate::UniPolynomial;
use crate::{Expr, Symbol};

/// A dense univariate polynomial with exact coefficients in one number field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExtPoly {
    field: AlgebraicExtension,
    coefficients: Vec<AlgExtElem>,
}

impl ExtPoly {
    /// Constructs a polynomial from ascending coefficients in the given field.
    pub fn new(
        field: &AlgebraicExtension,
        coefficients: Vec<AlgExtElem>,
    ) -> Result<Self, ExtensionError> {
        for coefficient in &coefficients {
            field.require_same(coefficient.field())?;
        }
        Ok(Self::normalized(field, coefficients))
    }

    /// Embeds a rational polynomial, with coefficients in ascending order.
    pub fn from_rationals(
        field: &AlgebraicExtension,
        coefficients: impl IntoIterator<Item = BigRational>,
    ) -> Self {
        Self::normalized(
            field,
            coefficients
                .into_iter()
                .map(|c| field.from_rational(c))
                .collect(),
        )
    }

    pub fn zero(field: &AlgebraicExtension) -> Self {
        Self::normalized(field, Vec::new())
    }

    pub fn one(field: &AlgebraicExtension) -> Self {
        Self::constant(field.one())
    }

    pub fn constant(value: AlgExtElem) -> Self {
        let field = value.field().clone();
        Self::normalized(&field, vec![value])
    }

    pub fn field(&self) -> &AlgebraicExtension {
        &self.field
    }

    /// Degree, or `None` for the zero polynomial.
    pub fn degree(&self) -> Option<usize> {
        self.coefficients.len().checked_sub(1)
    }

    pub fn leading_coefficient(&self) -> Option<&AlgExtElem> {
        self.coefficients.last()
    }

    pub fn coefficient(&self, degree: usize) -> AlgExtElem {
        self.coefficients
            .get(degree)
            .cloned()
            .unwrap_or_else(|| self.field.zero())
    }

    pub fn is_zero(&self) -> bool {
        self.coefficients.is_empty()
    }

    pub fn is_one(&self) -> bool {
        self.degree() == Some(0) && self.coefficients[0].is_one()
    }

    pub fn add(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.combine(other, AlgExtElem::add)
    }

    pub fn sub(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.combine(other, AlgExtElem::sub)
    }

    pub fn mul(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.field.require_same(&other.field)?;
        if self.is_zero() || other.is_zero() {
            return Ok(Self::zero(&self.field));
        }
        let mut result =
            vec![self.field.zero(); self.coefficients.len() + other.coefficients.len() - 1];
        for (i, a) in self
            .coefficients
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
        {
            for (j, b) in other
                .coefficients
                .iter()
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
            {
                result[i + j] = result[i + j].add(&a.mul(b)?)?;
            }
        }
        Ok(Self::normalized(&self.field, result))
    }

    pub fn scale(&self, scalar: &AlgExtElem) -> Result<Self, ExtensionError> {
        self.field.require_same(scalar.field())?;
        let result = self
            .coefficients
            .iter()
            .map(|c| c.mul(scalar))
            .collect::<Result<_, _>>()?;
        Ok(Self::normalized(&self.field, result))
    }

    pub fn pow(&self, mut exponent: u32) -> Result<Self, ExtensionError> {
        let mut result = Self::one(&self.field);
        let mut base = self.clone();
        while exponent != 0 {
            if exponent & 1 == 1 {
                result = result.mul(&base)?;
            }
            exponent >>= 1;
            if exponent != 0 {
                base = base.mul(&base)?;
            }
        }
        Ok(result)
    }

    /// Long division with a degree-bounded remainder.
    pub fn div_rem(&self, divisor: &Self) -> Result<(Self, Self), ExtensionError> {
        self.field.require_same(&divisor.field)?;
        let leading = divisor
            .leading_coefficient()
            .ok_or(ExtensionError::DivisionByZero)?;
        if self.coefficients.len() < divisor.coefficients.len() {
            return Ok((Self::zero(&self.field), self.clone()));
        }
        let inv = leading.inverse()?;
        let mut remainder = self.coefficients.clone();
        let mut quotient =
            vec![self.field.zero(); self.coefficients.len() - divisor.coefficients.len() + 1];
        for offset in (0..quotient.len()).rev() {
            let top = remainder.pop().expect("descending long division");
            if top.is_zero() {
                continue;
            }
            let coefficient = top.mul(&inv)?;
            for (r, d) in remainder[offset..].iter_mut().zip(&divisor.coefficients) {
                *r = r.sub(&coefficient.mul(d)?)?;
            }
            quotient[offset] = coefficient;
        }
        Ok((
            Self::normalized(&self.field, quotient),
            Self::normalized(&self.field, remainder),
        ))
    }

    pub fn exact_div(&self, divisor: &Self) -> Result<Self, ExtensionError> {
        let (quotient, remainder) = self.div_rem(divisor)?;
        if remainder.is_zero() {
            Ok(quotient)
        } else {
            Err(ExtensionError::InexactDivision)
        }
    }

    /// The monic associate of a nonzero polynomial (and zero otherwise).
    pub fn monic(&self) -> Result<Self, ExtensionError> {
        match self.leading_coefficient() {
            Some(leading) if !leading.is_one() => self.scale(&leading.inverse()?),
            _ => Ok(self.clone()),
        }
    }

    /// The monic Euclidean GCD; gcd(0, 0) = 0.
    pub fn gcd(&self, other: &Self) -> Result<Self, ExtensionError> {
        self.field.require_same(other.field())?;
        let (mut a, mut b) = (self.clone(), other.clone());
        while !b.is_zero() {
            let (_, remainder) = a.div_rem(&b)?;
            (a, b) = (b, remainder);
        }
        a.monic()
    }

    pub fn derivative(&self) -> Self {
        let coefficients = self
            .coefficients
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, c)| {
                c.mul(
                    &self
                        .field
                        .from_rational(BigRational::from_integer(i.into())),
                )
                .expect("coefficient field")
            })
            .collect();
        Self::normalized(&self.field, coefficients)
    }

    /// Substitutes x + amount for x.
    pub fn shift(&self, amount: &AlgExtElem) -> Result<Self, ExtensionError> {
        self.field.require_same(amount.field())?;
        if amount.is_zero() {
            return Ok(self.clone());
        }
        let x_plus = Self::normalized(&self.field, vec![amount.clone(), self.field.one()]);
        self.coefficients
            .iter()
            .rev()
            .try_fold(Self::zero(&self.field), |p, c| {
                p.mul(&x_plus)?.add(&Self::constant(c.clone()))
            })
    }

    /// Evaluates this polynomial in its coefficient field.
    pub fn evaluate(&self, point: &AlgExtElem) -> Result<AlgExtElem, ExtensionError> {
        self.field.require_same(point.field())?;
        self.coefficients
            .iter()
            .rev()
            .try_fold(self.field.zero(), |p, c| p.mul(point)?.add(c))
    }

    /// Yun decomposition into monic square-free components and multiplicities.
    /// The input leading coefficient is not part of the result.
    pub fn square_free(&self) -> Result<Vec<(Self, u32)>, ExtensionError> {
        if self.is_zero() {
            return Err(ExtensionError::ZeroPolynomial);
        }
        let f = self.monic()?;
        let mut common = f.gcd(&f.derivative())?;
        let mut distinct = f.exact_div(&common)?;
        let mut factors = Vec::new();
        let mut multiplicity = 1u32;
        while !distinct.is_one() {
            let overlap = distinct.gcd(&common)?;
            let factor = distinct.exact_div(&overlap)?;
            if !factor.is_one() {
                factors.push((factor, multiplicity));
            }
            common = common.exact_div(&overlap)?;
            distinct = overlap;
            multiplicity = multiplicity
                .checked_add(1)
                .ok_or(ExtensionError::ResourceLimit)?;
        }
        debug_assert!(common.is_one());
        Ok(factors)
    }

    /// Renders the polynomial without introducing a symbol for the field generator.
    pub fn to_expr(&self, variable: &Symbol) -> Expr {
        let x = Expr::symbol(variable.name());
        Expr::add(
            self.coefficients
                .iter()
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
                .map(|(degree, c)| {
                    if degree == 0 {
                        c.to_expr()
                    } else {
                        Expr::mul([
                            c.to_expr(),
                            Expr::pow(x.clone(), degree).expect("positive power"),
                        ])
                    }
                }),
        )
    }

    pub(super) fn embed(field: &AlgebraicExtension, value: &UniPolynomial) -> Self {
        Self::from_rationals(field, super::rational::coefficients(value))
    }

    fn combine(
        &self,
        other: &Self,
        operation: impl Fn(&AlgExtElem, &AlgExtElem) -> Result<AlgExtElem, ExtensionError>,
    ) -> Result<Self, ExtensionError> {
        self.field.require_same(&other.field)?;
        let result = (0..self.coefficients.len().max(other.coefficients.len()))
            .map(|i| operation(&self.coefficient(i), &other.coefficient(i)))
            .collect::<Result<_, _>>()?;
        Ok(Self::normalized(&self.field, result))
    }

    fn normalized(field: &AlgebraicExtension, mut coefficients: Vec<AlgExtElem>) -> Self {
        while coefficients.last().is_some_and(AlgExtElem::is_zero) {
            coefficients.pop();
        }
        Self {
            field: field.clone(),
            coefficients,
        }
    }
}
