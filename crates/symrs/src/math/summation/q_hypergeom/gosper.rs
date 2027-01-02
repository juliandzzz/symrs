//! q-Gosper normalization and bounded exact Laurent coefficient solving.

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

use crate::Symbol;
use crate::math::rational_function::RationalFunction as Rat;

use super::field::{
    QHypergeometricError, QHypergeometricLimits, coefficients, degree, from_coefficients, kernel,
    shift, validate_variables,
};

/// An antidifference `g(k) = multiplier(q^k) * t(k)` for a given q-term ratio.
#[derive(Clone, Debug)]
pub struct QGosperCertificate {
    ratio: Rat,
    multiplier: Rat,
    q: Symbol,
    k: Symbol,
}

impl QGosperCertificate {
    pub fn multiplier(&self) -> &Rat {
        &self.multiplier
    }

    /// Checks the rational identity `ratio(k) multiplier(k+1) - multiplier(k) = 1`.
    pub fn verify(&self) -> Result<bool, QHypergeometricError> {
        let shifted = shift(&self.multiplier, &self.q, &self.k, 1)?;
        Ok(self.ratio.mul(&shifted)?.sub(&self.multiplier)?.is_one())
    }
}

/// Computes and verifies a rational antidifference over `Q(q)(q^k)`.
pub fn q_gosper(
    ratio: &Rat,
    q: &Symbol,
    k: &Symbol,
    limits: QHypergeometricLimits,
) -> Result<QGosperCertificate, QHypergeometricError> {
    validate_variables(ratio, &[q, k], limits)?;
    let form = NormalForm::new(ratio, q, k, limits)?;
    let (_, multiplier) = form
        .solve(&[Rat::one()], q, k, limits)?
        .ok_or(QHypergeometricError::NoRationalAntidifference)?;
    let certificate = QGosperCertificate {
        ratio: ratio.clone(),
        multiplier,
        q: q.clone(),
        k: k.clone(),
    };
    if !certificate.verify()? {
        return Err(QHypergeometricError::InvalidCertificate);
    }
    Ok(certificate)
}

// r = (a/b) c(q K)/c(K), with gcd(a(K), b(q^i K)) = 1 for i > 0 in the coefficient field.
pub(super) struct NormalForm {
    a: Rat,
    b: Rat,
    c: Rat,
}

impl NormalForm {
    pub(super) fn new(
        ratio: &Rat,
        q: &Symbol,
        k: &Symbol,
        limits: QHypergeometricLimits,
    ) -> Result<Self, QHypergeometricError> {
        if ratio.is_zero() {
            return Err(QHypergeometricError::ZeroShiftQuotient);
        }
        let mut a = Rat::from_polynomial(ratio.numerator().clone());
        let mut b = Rat::from_polynomial(ratio.denominator().clone());
        let mut c = Rat::one();
        let bound = dispersion_bound(&a, &b, q, k, limits)?;
        limits.check_dispersion(bound)?;
        for h in 1..=i32::try_from(bound).map_err(|_| QHypergeometricError::DimensionOverflow)? {
            symrs_core::check_cancelled()?;
            let reduced = a.div(&shift(&b, q, k, h)?)?;
            let a_next = Rat::from_polynomial(reduced.numerator().clone());
            if degree(a_next.numerator(), k) == degree(a.numerator(), k) {
                continue;
            }
            let common = a.div(&a_next)?;
            b = b.div(&shift(&common, q, k, -h)?)?;
            a = a_next;
            for j in 1..=h {
                c = c.mul(&shift(&common, q, k, -j)?)?;
                limits.check_size(&c)?;
            }
            limits.check_size(&a)?;
            limits.check_size(&b)?;
        }
        if a.div(&b)?.mul(&shift(&c, q, k, 1)?)?.div(&c)? != *ratio {
            return Err(QHypergeometricError::InvalidCertificate);
        }
        Ok(Self { a, b, c })
    }

    /// Solves `a f(qK) - b(K/q) f = c sum_j lambda_j p_j` in Laurent polynomials.
    /// Returns `(lambda, b(K/q) f/c)` for a nonzero vector `lambda`.
    pub(super) fn solve(
        &self,
        rhs: &[Rat],
        q: &Symbol,
        k: &Symbol,
        limits: QHypergeometricLimits,
    ) -> Result<Option<(Vec<Rat>, Rat)>, QHypergeometricError> {
        let b = shift(&self.b, q, k, -1)?;
        let a_coeff = coefficients(&self.a, k, limits)?;
        let b_coeff = coefficients(&b, k, limits)?;
        let rhs = rhs
            .iter()
            .map(|p| coefficients(&self.c.mul(p)?.neg(), k, limits))
            .collect::<Result<Vec<_>, _>>()?;
        let degree_rhs = rhs
            .iter()
            .map(|p| p.len() - 1)
            .max()
            .expect("at least one right-hand side");
        let (low, high) = laurent_bounds(&a_coeff, &b_coeff, degree_rhs, q)?;
        let low = if high < low { 0 } else { low };
        let lower_offset = low.unsigned_abs() as usize;
        limits.check_degree(lower_offset.max(high.max(0) as usize))?;
        let equation_degree = degree_rhs
            .max(high.max(0) as usize + a_coeff.len().max(b_coeff.len()) - 1)
            + lower_offset;
        let num_f = usize::try_from((i64::from(high) - i64::from(low) + 1).max(0))
            .map_err(|_| QHypergeometricError::DimensionOverflow)?;
        limits.check_matrix(equation_degree + 1, num_f + rhs.len())?;
        let columns = equation_columns(&a_coeff, &b_coeff, rhs, low, high, q)?;
        let solution = kernel(columns, limits)?;
        for j in 0..solution.columns() {
            let vector: Vec<_> = solution.iter_rows().map(|row| row[j].clone()).collect();
            let (f, lambda) = vector.split_at(num_f);
            if let Some(pivot) = lambda.iter().rev().find(|c| !c.is_zero()) {
                let lambda = lambda
                    .iter()
                    .map(|c| c.div(pivot))
                    .collect::<Result<Vec<_>, _>>()?;
                let f = from_coefficients(f, k, limits)?
                    .div(pivot)?
                    .div(&Rat::variable(k.clone()).pow(lower_offset as u32)?)?;
                let multiplier = b.mul(&f)?.div(&self.c)?;
                limits.check_size(&multiplier)?;
                return Ok(Some((lambda, multiplier)));
            }
        }
        Ok(None)
    }
}

fn dispersion_bound(
    a: &Rat,
    b: &Rat,
    q: &Symbol,
    k: &Symbol,
    limits: QHypergeometricLimits,
) -> Result<usize, QHypergeometricError> {
    let Some((min_a, _)) = root_valuation_range(&coefficients(a, k, limits)?, q) else {
        return Ok(0);
    };
    let Some((_, max_b)) = root_valuation_range(&coefficients(b, k, limits)?, q) else {
        return Ok(0);
    };
    let value = max_b - min_a;
    Ok(if value > BigRational::zero() {
        value
            .to_integer()
            .to_usize()
            .expect("bounded valuation range")
    } else {
        0
    })
}

fn root_valuation_range(p: &[Rat], q: &Symbol) -> Option<(BigRational, BigRational)> {
    // At a nonzero root, at least two coefficient-term valuations are tied for the minimum.
    let coefficients: Vec<_> = p
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(i, c)| (i, valuation(c, q)))
        .collect();
    let mut candidates = coefficients.iter().enumerate().flat_map(|(i, (power, v))| {
        coefficients[i + 1..]
            .iter()
            .map(move |(power2, v2)| BigRational::new((v - v2).into(), (power2 - power).into()))
    });
    let first = candidates.next()?;
    Some(
        candidates.fold((first.clone(), first), |(min, max), value| {
            (min.min(value.clone()), max.max(value))
        }),
    )
}

fn laurent_bounds(
    a: &[Rat],
    b: &[Rat],
    degree_rhs: usize,
    q: &Symbol,
) -> Result<(i32, i32), QHypergeometricError> {
    let last_a = a.last().expect("nonzero polynomial");
    let last_b = b.last().expect("nonzero polynomial");
    let degree_lhs = a.len().max(b.len()) - 1;
    let mut high = i32::try_from(degree_rhs as i64 - degree_lhs as i64)
        .map_err(|_| QHypergeometricError::DimensionOverflow)?;
    if a.len() == b.len()
        && let Some(resonance) = power_of_q(&last_b.div(last_a)?, q)?
    {
        high = high.max(resonance);
    }
    let low = if a[0].is_zero() || b[0].is_zero() {
        0
    } else {
        power_of_q(&b[0].div(&a[0])?, q)?.unwrap_or(0).min(0)
    };
    Ok((low, high))
}

fn power_of_q(value: &Rat, q: &Symbol) -> Result<Option<i32>, QHypergeometricError> {
    let exponent =
        i32::try_from(valuation(value, q)).map_err(|_| QHypergeometricError::DimensionOverflow)?;
    let power = Rat::variable(q.clone()).pow(exponent.unsigned_abs())?;
    let power = if exponent < 0 {
        power.reciprocal()?
    } else {
        power
    };
    Ok((power == *value).then_some(exponent))
}

fn valuation(value: &Rat, q: &Symbol) -> i64 {
    let v = |p: &crate::Polynomial| {
        p.variables().iter().position(|v| v == q).map_or(0, |i| {
            p.terms()
                .map(|(e, _)| i64::from(e[i]))
                .min()
                .expect("nonzero polynomial")
        })
    };
    v(value.numerator()) - v(value.denominator())
}

fn equation_columns(
    a: &[Rat],
    b: &[Rat],
    rhs: Vec<Vec<Rat>>,
    low: i32,
    high: i32,
    q: &Symbol,
) -> Result<Vec<Vec<Rat>>, QHypergeometricError> {
    let variable = Rat::variable(q.clone());
    let mut columns = Vec::new();
    for d in low..=high {
        let q_power = variable.pow(d.unsigned_abs())?;
        let q_power = if d < 0 {
            q_power.reciprocal()?
        } else {
            q_power
        };
        let offset = (d - low) as usize;
        let mut column = vec![Rat::zero(); offset + a.len().max(b.len())];
        for (i, a) in a.iter().enumerate() {
            column[offset + i] = a.mul(&q_power)?;
        }
        for (i, b) in b.iter().enumerate() {
            column[offset + i] = column[offset + i].sub(b)?;
        }
        columns.push(column);
    }
    for p in rhs {
        let mut shifted = vec![Rat::zero(); low.unsigned_abs() as usize];
        shifted.extend(p);
        columns.push(shifted);
    }
    Ok(columns)
}
