use symrs_algebra::factorization::multivariate_factorization::{
    MultivariateFactorizationOutcome, factor_multivariate_polynomial,
};
use symrs_algebra::linear::FieldContext;
use symrs_core::Symbol;

use super::super::{GeometryResult, Poly, PositiveGeometryError, RF};

/// At a finite pole, residues lie in K[y]/(factor), K = Q(parameters).
/// At infinity they are constants in K.
pub(super) struct LocalPoint<'a> {
    base: &'a Symbol,
    factor: Option<Poly>,
}

impl<'a> LocalPoint<'a> {
    pub(super) fn finite(base: &'a Symbol, factor: Poly) -> Self {
        Self {
            base,
            factor: Some(factor),
        }
    }

    pub(super) fn infinity(base: &'a Symbol) -> Self {
        Self { base, factor: None }
    }

    pub(super) fn degree(&self) -> usize {
        self.factor.as_ref().and_then(Poly::degree).unwrap_or(1)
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
    pub(super) fn logarithmic_multiplier(&self) -> GeometryResult<RF> {
        match &self.factor {
            Some(p) => base_function(p),
            None => Ok(RF::variable(self.base.clone()).neg()),
        }
    }

    pub(super) fn order(&self, value: &RF) -> GeometryResult<Option<i64>> {
        if value.is_zero() {
            return Ok(None);
        }
        let (p, q) = self.polynomials(value)?;
        Ok(Some(self.prepare(p)?.0 - self.prepare(q)?.0))
    }

    pub(super) fn series(&self, value: &RF, through: i64) -> GeometryResult<Series> {
        if value.is_zero() {
            return Ok(Series {
                order: 0,
                coefficients: Vec::new(),
                zero: self.zero(),
            });
        }
        let (p, q) = self.polynomials(value)?;
        let (a, p) = self.prepare(p)?;
        let (b, q) = self.prepare(q)?;
        let order = a - b;
        let count = usize::try_from((i128::from(through) - i128::from(order) + 1).max(0))
            .ok()
            .filter(|n| {
                n.checked_add(1)
                    .is_some_and(|len| std::alloc::Layout::array::<Poly>(len).is_ok())
            })
            .ok_or(PositiveGeometryError::BaseLaurentOrder)?;
        if count == 0 {
            return Ok(Series {
                order,
                coefficients: Vec::new(),
                zero: self.zero(),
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
                p = power_times(self, p, &factor, order)?;
            } else if order < 0 {
                q = power_times(self, q, &factor, -order)?;
            }
        }
        let inverse = self
            .try_inverse(&q[0])?
            .ok_or(PositiveGeometryError::BaseResonance)?;
        let mut coefficients: Vec<Poly> = Vec::with_capacity(count);
        for (i, mut next) in p.into_iter().enumerate() {
            for j in 1..=i {
                next = next.sub(&self.mul(&q[j], &coefficients[i - j])?)?;
            }
            coefficients.push(self.mul(&next, &inverse)?);
        }
        Ok(Series {
            order,
            coefficients,
            zero: self.zero(),
        })
    }

    /// Trace of multiplication by the residue element, not an arbitrary embedding.
    pub(super) fn trace(&self, value: &Poly) -> GeometryResult<RF> {
        let mut sum = value.coefficient(0);
        let mut image = value.clone();
        let root = Poly::indeterminate(self.base.clone());
        for i in 1..self.degree() {
            image = self.mul(&image, &root)?;
            sum = sum.add(&image.coefficient(i))?;
        }
        Ok(sum)
    }

    fn polynomials(&self, value: &RF) -> GeometryResult<(Poly, Poly)> {
        Ok((
            Poly::from_polynomial(value.numerator(), self.base)?,
            Poly::from_polynomial(value.denominator(), self.base)?,
        ))
    }

    fn prepare(&self, mut poly: Poly) -> GeometryResult<(i64, Poly)> {
        if let Some(factor) = &self.factor {
            let mut order = 0;
            loop {
                let (quotient, remainder) = poly.div_rem(factor)?;
                if !remainder.is_zero() {
                    break;
                }
                order += 1;
                poly = quotient;
            }
            Ok((order, poly))
        } else {
            let degree = poly.degree().expect("nonzero local polynomial") as i64;
            let mut coefficients = poly.into_coefficients();
            coefficients.reverse();
            Ok((
                -degree,
                Poly::from_coefficients(self.base.clone(), coefficients)?,
            ))
        }
    }

    fn shifted(&self, poly: Poly, count: usize) -> GeometryResult<Vec<Poly>> {
        if self.factor.is_none() {
            return Ok((0..count)
                .map(|i| Poly::constant(self.base.clone(), poly.coefficient(i)))
                .collect());
        }
        let mut coefficients = vec![self.zero(); count];
        let root = Poly::indeterminate(self.base.clone());
        for p in poly.coefficients().iter().rev() {
            for i in (1..count).rev() {
                coefficients[i] = self
                    .mul(&coefficients[i], &root)?
                    .add(&coefficients[i - 1])?;
            }
            coefficients[0] = self
                .mul(&coefficients[0], &root)?
                .add(&Poly::constant(self.base.clone(), p.clone()))?;
        }
        Ok(coefficients)
    }
}

impl FieldContext<Poly> for LocalPoint<'_> {
    type Error = PositiveGeometryError;

    fn zero(&self) -> Poly {
        Poly::zero(self.base.clone())
    }

    fn one(&self) -> Poly {
        Poly::one(self.base.clone())
    }

    fn is_zero(&self, x: &Poly) -> bool {
        x.is_zero()
    }

    fn add(&self, x: &Poly, y: &Poly) -> GeometryResult<Poly> {
        Ok(x.add(y)?)
    }

    fn sub(&self, x: &Poly, y: &Poly) -> GeometryResult<Poly> {
        Ok(x.sub(y)?)
    }

    fn mul(&self, left: &Poly, right: &Poly) -> GeometryResult<Poly> {
        let product = left.mul(right)?;
        match &self.factor {
            Some(modulus) if product.degree() >= modulus.degree() => {
                Ok(product.div_rem(modulus)?.1)
            }
            _ => Ok(product),
        }
    }

    fn neg(&self, x: &Poly) -> Poly {
        x.neg()
    }

    fn try_inv(&self, x: &Poly) -> Option<Poly> {
        self.try_inverse(x).ok().flatten()
    }

    fn try_inverse(&self, x: &Poly) -> GeometryResult<Option<Poly>> {
        match x.degree() {
            None => Ok(None),
            Some(0) => Ok(Some(Poly::constant(
                self.base.clone(),
                x.coefficient(0).reciprocal()?,
            ))),
            Some(_) => {
                let modulus =
                    self.factor
                        .as_ref()
                        .ok_or(PositiveGeometryError::FibrationInvariant(
                            "invalid residue at infinity",
                        ))?;
                Ok(x.inverse_mod(modulus)?)
            }
        }
    }
}

fn base_function(poly: &Poly) -> GeometryResult<RF> {
    let y = RF::variable(poly.variable().clone());
    poly.coefficients()
        .iter()
        .rev()
        .try_fold(RF::zero(), |acc, c| {
            symrs_core::check_cancelled()?;
            Ok(acc.mul(&y)?.add(c)?)
        })
}

pub(super) struct Series {
    order: i64,
    coefficients: Vec<Poly>,
    zero: Poly,
}

impl Series {
    pub(super) fn coefficient(&self, power: i64) -> &Poly {
        power
            .checked_sub(self.order)
            .and_then(|offset| usize::try_from(offset).ok())
            .and_then(|i| self.coefficients.get(i))
            .unwrap_or(&self.zero)
    }
}

pub(super) fn factors(poly: &Poly) -> GeometryResult<Vec<Poly>> {
    if poly.degree() <= Some(0) {
        return Ok(Vec::new());
    }
    if poly.degree() == Some(1) {
        return Ok(vec![poly.monic()?]);
    }
    // Gauss’s lemma: clear parameter denominators and discard factors in K*.
    let value = base_function(poly)?;
    let result = match factor_multivariate_polynomial(value.numerator())? {
        MultivariateFactorizationOutcome::Complete(result) => result,
        MultivariateFactorizationOutcome::ResourceExhausted(limit) => {
            return Err(PositiveGeometryError::BaseFactorizationLimit(limit));
        }
        MultivariateFactorizationOutcome::Zero => {
            return Err(PositiveGeometryError::BaseFactorization);
        }
    };
    let mut factors = Vec::new();
    for factor in result.factors() {
        let p = Poly::from_polynomial(factor.polynomial(), poly.variable())?;
        if p.degree() > Some(0) {
            factors.push(p.monic()?);
        }
    }
    Ok(factors)
}

fn power_times(
    local: &LocalPoint<'_>,
    mut value: Vec<Poly>,
    unit: &[Poly],
    mut exponent: i64,
) -> GeometryResult<Vec<Poly>> {
    let mut unit = unit.to_vec();
    while exponent > 0 {
        if exponent % 2 == 1 {
            value = truncated_product(local, &value, &unit)?;
        }
        exponent /= 2;
        if exponent > 0 {
            unit = truncated_product(local, &unit, &unit)?;
        }
    }
    Ok(value)
}

fn truncated_product(
    local: &LocalPoint<'_>,
    left: &[Poly],
    right: &[Poly],
) -> GeometryResult<Vec<Poly>> {
    (0..left.len())
        .map(|n| {
            (0..=n).try_fold(local.zero(), |acc, i| {
                Ok(acc.add(&local.mul(&left[i], &right[n - i])?)?)
            })
        })
        .collect()
}
