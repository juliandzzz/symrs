use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial as Poly;
use symrs_algebra::extension::{AlgExtElem as Element, AlgebraicExtension};
use symrs_algebra::factorization::{FactorizationOutcome, factor_univariate_polynomial};
use symrs_core::{Expr, Symbol};

use super::super::{GeometryResult, PositiveGeometryError, RF, base_polynomial};

pub(super) struct LocalPoint<'a> {
    base: &'a Symbol,
    factor: Option<Poly>,
    field: AlgebraicExtension,
}

impl<'a> LocalPoint<'a> {
    pub(super) fn finite(base: &'a Symbol, factor: Poly) -> GeometryResult<Self> {
        let field = AlgebraicExtension::new(
            factor.coefficients().iter().cloned(),
            Expr::from(base.clone()),
        )?;
        Ok(Self {
            base,
            factor: Some(factor),
            field,
        })
    }

    pub(super) fn infinity(base: &'a Symbol) -> GeometryResult<Self> {
        let field = AlgebraicExtension::new(
            [BigRational::zero(), BigRational::one()],
            Expr::from(base.clone()),
        )?;
        Ok(Self {
            base,
            factor: None,
            field,
        })
    }

    /// Multiplier for changing y-derivative to the local derivative at infinity.
    pub(super) fn jacobian(&self) -> GeometryResult<RF> {
        Ok(if self.factor.is_some() {
            RF::one()
        } else {
            RF::variable(self.base.clone()).pow(2)?.neg()
        })
    }

    /// A uniformizer times the Jacobian (a unit times the chosen local coordinate).
    pub(super) fn logarithmic_multiplier(&self) -> RF {
        self.factor.as_ref().map_or_else(
            || RF::variable(self.base.clone()).neg(),
            |p| p.to_polynomial(self.base).into(),
        )
    }

    pub(super) fn order(&self, value: &RF) -> GeometryResult<Option<i64>> {
        if value.is_zero() {
            return Ok(None);
        }
        let (p, q) = self.polynomials(value)?;
        Ok(Some(self.prepare(p).0 - self.prepare(q).0))
    }

    pub(super) fn series(&self, value: &RF, through: i64) -> GeometryResult<Series> {
        if value.is_zero() {
            return Ok(Series {
                order: 0,
                coefficients: Vec::new(),
                zero: self.field.zero(),
            });
        }
        let (p, q) = self.polynomials(value)?;
        let (a, p) = self.prepare(p);
        let (b, q) = self.prepare(q);
        let order = a - b;
        let count = usize::try_from((through - order + 1).max(0)).expect("finite Laurent window");
        if count == 0 {
            return Ok(Series {
                order,
                coefficients: Vec::new(),
                zero: self.field.zero(),
            });
        }
        let mut p = self.shifted(p, count)?;
        let mut q = self.shifted(q, count)?;
        if let Some(factor) = &self.factor {
            let mut factor = self.shifted(factor.clone(), count + 1)?;
            // p(y) is t times a unit for t = y - root; restore that unit
            // after stripping exact powers of p(y) from numerator/denominator.
            assert!(factor[0].is_zero());
            factor.remove(0);
            if order > 0 {
                p = power_times(p, &factor, order)?;
            } else if order < 0 {
                q = power_times(q, &factor, -order)?;
            }
        }
        let inverse = q[0].inverse()?;
        let mut coefficients: Vec<Element> = Vec::with_capacity(count);
        for (i, mut next) in p.into_iter().enumerate() {
            for j in 1..=i {
                next = next.sub(&q[j].mul(&coefficients[i - j])?)?;
            }
            coefficients.push(next.mul(&inverse)?);
        }
        Ok(Series {
            order,
            coefficients,
            zero: self.field.zero(),
        })
    }

    /// Trace of multiplication by the residue element, not an arbitrary embedding.
    pub(super) fn trace(&self, value: &Element) -> GeometryResult<BigRational> {
        let mut sum = BigRational::zero();
        let mut image = value.clone();
        let root = self.field.generator();
        for i in 0..self.field.degree() {
            sum += image.coefficient(i);
            image = image.mul(&root)?;
        }
        Ok(sum)
    }

    fn polynomials(&self, value: &RF) -> GeometryResult<(Poly, Poly)> {
        Ok((
            base_polynomial(value.numerator(), self.base)?,
            base_polynomial(value.denominator(), self.base)?,
        ))
    }

    fn prepare(&self, mut poly: Poly) -> (i64, Poly) {
        if let Some(factor) = &self.factor {
            let mut order = 0;
            while let Some(quotient) = poly.exact_quotient(factor) {
                order += 1;
                poly = quotient;
            }
            (order, poly)
        } else {
            let degree = poly.degree().expect("nonzero local polynomial") as i64;
            (
                -degree,
                Poly::from_coefficients(poly.coefficients().iter().rev().cloned()),
            )
        }
    }

    fn shifted(&self, poly: Poly, count: usize) -> GeometryResult<Vec<Element>> {
        if self.factor.is_none() {
            return Ok((0..count)
                .map(|i| self.field.from_rational(poly.coefficient(i)))
                .collect());
        }
        let mut coefficients = vec![self.field.zero(); count];
        let root = self.field.generator();
        for p in poly.coefficients().iter().rev() {
            for i in (1..count).rev() {
                coefficients[i] = coefficients[i].mul(&root)?.add(&coefficients[i - 1])?;
            }
            coefficients[0] = coefficients[0]
                .mul(&root)?
                .add(&self.field.from_rational(p.clone()))?;
        }
        Ok(coefficients)
    }
}

pub(super) struct Series {
    order: i64,
    coefficients: Vec<Element>,
    zero: Element,
}

impl Series {
    pub(super) fn coefficient(&self, power: i64) -> &Element {
        power
            .checked_sub(self.order)
            .and_then(|offset| usize::try_from(offset).ok())
            .and_then(|i| self.coefficients.get(i))
            .unwrap_or(&self.zero)
    }
}

pub(super) fn factors(poly: &Poly, variable: &Symbol) -> GeometryResult<Vec<Poly>> {
    if poly.degree() == Some(0) {
        return Ok(Vec::new());
    }
    let result = factor_univariate_polynomial(&poly.to_polynomial(variable))
        .map_err(|_| PositiveGeometryError::BaseFactorization)?;
    let FactorizationOutcome::Complete(result) = result else {
        return Err(PositiveGeometryError::BaseFactorization);
    };
    result
        .factors()
        .iter()
        .map(|factor| base_polynomial(factor.polynomial(), variable))
        .collect()
}

fn power_times(
    mut value: Vec<Element>,
    unit: &[Element],
    mut exponent: i64,
) -> GeometryResult<Vec<Element>> {
    let mut unit = unit.to_vec();
    while exponent > 0 {
        if exponent % 2 == 1 {
            value = truncated_product(&value, &unit)?;
        }
        exponent /= 2;
        if exponent > 0 {
            unit = truncated_product(&unit, &unit)?;
        }
    }
    Ok(value)
}

fn truncated_product(left: &[Element], right: &[Element]) -> GeometryResult<Vec<Element>> {
    let zero = left[0].field().zero();
    (0..left.len())
        .map(|n| {
            (0..=n).try_fold(zero.clone(), |acc, i| {
                Ok(acc.add(&left[i].mul(&right[n - i])?)?)
            })
        })
        .collect()
}
