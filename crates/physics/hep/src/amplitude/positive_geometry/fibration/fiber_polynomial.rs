use num_rational::BigRational;
use symrs_algebra::{Polynomial, RationalFunction, UniPolynomial};
use symrs_core::Symbol;

use super::{GeometryResult, PositiveGeometryError, RF};

/// Dense polynomials in the fiber coordinate over the exact base field Q(z₂).
#[derive(Clone, Debug, Default)]
pub(super) struct FiberPolynomial(Vec<RF>);

impl FiberPolynomial {
    pub(super) fn from_polynomial(
        poly: &Polynomial,
        fiber: &Symbol,
        base: &Symbol,
    ) -> GeometryResult<Self> {
        if poly
            .variables()
            .iter()
            .any(|variable| variable != fiber && variable != base)
        {
            return Err(PositiveGeometryError::CoupledCoordinates);
        }
        let x = poly.variables().iter().position(|v| v == fiber);
        let y = poly.variables().iter().position(|v| v == base);
        let mut rows = Vec::<Vec<BigRational>>::new();
        for (powers, value) in poly.terms() {
            let i = x.map_or(0, |j| powers[j] as usize);
            let j = y.map_or(0, |k| powers[k] as usize);
            if rows.len() <= i {
                rows.resize_with(i + 1, Vec::new);
            }
            if rows[i].len() <= j {
                rows[i].resize(j + 1, BigRational::default());
            }
            rows[i][j] = value.clone();
        }
        Ok(Self::new(
            rows.into_iter()
                .map(|row| {
                    UniPolynomial::from_coefficients(row)
                        .to_polynomial(base)
                        .into()
                })
                .collect(),
        ))
    }

    pub(super) fn monomial(power: usize, coefficient: RF) -> Self {
        let mut coefficients = vec![RF::zero(); power + 1];
        coefficients[power] = coefficient;
        Self::new(coefficients)
    }

    pub(super) fn one() -> Self {
        Self(vec![RF::one()])
    }

    pub(super) fn degree(&self) -> Option<usize> {
        self.0.len().checked_sub(1)
    }

    pub(super) fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn into_coefficients(mut self, count: usize) -> Vec<RF> {
        assert!(self.0.len() <= count);
        self.0.resize(count, RF::zero());
        self.0
    }

    pub(super) fn coefficient(&self, index: usize) -> RF {
        self.0.get(index).cloned().unwrap_or_else(RF::zero)
    }

    pub(super) fn add(&self, rhs: &Self) -> GeometryResult<Self> {
        Ok(Self::new(
            (0..self.0.len().max(rhs.0.len()))
                .map(|i| self.coefficient(i).add(&rhs.coefficient(i)))
                .collect::<Result<_, _>>()?,
        ))
    }

    pub(super) fn sub(&self, rhs: &Self) -> GeometryResult<Self> {
        Ok(Self::new(
            (0..self.0.len().max(rhs.0.len()))
                .map(|i| self.coefficient(i).sub(&rhs.coefficient(i)))
                .collect::<Result<_, _>>()?,
        ))
    }

    pub(super) fn mul(&self, rhs: &Self) -> GeometryResult<Self> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::default());
        }
        let mut coefficients = vec![RF::zero(); self.0.len() + rhs.0.len() - 1];
        for (i, a) in self.0.iter().enumerate() {
            for (j, b) in rhs.0.iter().enumerate() {
                coefficients[i + j] = coefficients[i + j].add(&a.mul(b)?)?;
            }
        }
        Ok(Self::new(coefficients))
    }

    pub(super) fn scale(&self, scalar: &RF) -> GeometryResult<Self> {
        Ok(Self::new(
            self.0
                .iter()
                .map(|c| c.mul(scalar))
                .collect::<Result<_, _>>()?,
        ))
    }

    pub(super) fn derivative(&self) -> GeometryResult<Self> {
        Ok(Self::new(
            self.0
                .iter()
                .enumerate()
                .skip(1)
                .map(|(i, c)| c.mul(&RF::from(BigRational::from_integer(i.into()))))
                .collect::<Result<_, _>>()?,
        ))
    }

    pub(super) fn base_derivative(&self, base: &Symbol) -> GeometryResult<Self> {
        Ok(Self::new(
            self.0
                .iter()
                .map(|c| super::differentiate(c, base))
                .collect::<GeometryResult<_>>()?,
        ))
    }

    pub(super) fn quotient(&self, rhs: &Self) -> GeometryResult<Option<Self>> {
        let (q, r) = self.div_rem(rhs)?;
        Ok(r.is_zero().then_some(q))
    }

    pub(super) fn exact_div(&self, rhs: &Self) -> GeometryResult<Self> {
        self.quotient(rhs)?
            .ok_or(PositiveGeometryError::FibrationInvariant(
                "non-exact fiber polynomial division",
            ))
    }

    pub(super) fn rem(&self, rhs: &Self) -> GeometryResult<Self> {
        Ok(self.div_rem(rhs)?.1)
    }

    pub(super) fn gcd(&self, rhs: &Self) -> GeometryResult<Self> {
        let (mut a, mut b) = (self.clone(), rhs.clone());
        while !b.is_zero() {
            (a, b) = (b.clone(), a.rem(&b)?);
        }
        a.monic()
    }

    pub(super) fn inverse_mod(&self, modulus: &Self) -> GeometryResult<Self> {
        let (mut a, mut b) = (modulus.clone(), self.rem(modulus)?);
        let (mut u, mut v) = (Self::default(), Self::one());
        while !b.is_zero() {
            let (q, r) = a.div_rem(&b)?;
            (a, b) = (b, r);
            (u, v) = (v.clone(), u.sub(&q.mul(&v)?)?);
        }
        if a.degree() != Some(0) {
            return Err(PositiveGeometryError::FiberResonance);
        }
        u.scale(&a.0[0].reciprocal()?)
    }

    fn new(mut coefficients: Vec<RF>) -> Self {
        while coefficients.last().is_some_and(RationalFunction::is_zero) {
            coefficients.pop();
        }
        Self(coefficients)
    }

    fn monic(&self) -> GeometryResult<Self> {
        match self.0.last() {
            Some(c) => self.scale(&c.reciprocal()?),
            None => Ok(Self::default()),
        }
    }

    fn div_rem(&self, rhs: &Self) -> GeometryResult<(Self, Self)> {
        let degree = rhs.degree().expect("fiber polynomial divisor is nonzero");
        let mut remainder = self.clone();
        let mut quotient = vec![RF::zero(); self.0.len().saturating_sub(degree)];
        while let Some(power) = remainder.degree().filter(|&n| n >= degree) {
            let shift = power - degree;
            let scale = remainder.0[power].div(&rhs.0[degree])?;
            remainder.0.pop();
            for j in 0..degree {
                remainder.0[shift + j] = remainder.0[shift + j].sub(&scale.mul(&rhs.0[j])?)?;
            }
            while remainder.0.last().is_some_and(RF::is_zero) {
                remainder.0.pop();
            }
            quotient[shift] = scale;
        }
        Ok((Self::new(quotient), remainder))
    }
}

pub(super) fn base_polynomial(poly: &Polynomial, base: &Symbol) -> GeometryResult<UniPolynomial> {
    UniPolynomial::from_polynomial(poly, base, usize::MAX)
        .map_err(|_| PositiveGeometryError::CoupledCoordinates)
}
