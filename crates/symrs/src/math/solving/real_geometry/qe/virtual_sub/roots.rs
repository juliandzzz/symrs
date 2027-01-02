//! Exact signs at a guarded section (n ± √D) / d.
use crate::Polynomial;
use crate::math::solving::real_geometry::formula::{Matrix, RelationOp};
use crate::math::solving::real_geometry::limits::{GeometryError, Work};
use crate::math::solving::real_geometry::polynomials::{
    add, constant_value, from_terms, multiply, scale,
};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use std::collections::BTreeMap;

pub(super) struct Root {
    pub(super) numerator: Polynomial,
    pub(super) denominator: Polynomial,
    pub(super) radicand: Option<Polynomial>,
}

impl Root {
    pub(super) fn branches(&self) -> &'static [bool] {
        if self.radicand.as_ref().is_some_and(|d| !d.is_zero()) {
            &[false, true]
        } else {
            &[false]
        }
    }

    pub(super) fn linear(b: &Polynomial, c: &Polynomial) -> Self {
        Self {
            numerator: -c,
            denominator: b.clone(),
            radicand: None,
        }
    }

    pub(super) fn quadratic(
        a: &Polynomial,
        b: &Polynomial,
        c: &Polynomial,
        work: &mut Work,
    ) -> Result<Self, GeometryError> {
        let (numerator, denominator, radicand) = if b.is_zero() {
            if let Some((scalar, sqrt_monomial)) = positive_monomial_square(a) {
                let denom = scale(&sqrt_monomial, &scalar);
                let rad = scale(c, &-scalar);
                (Polynomial::zero(), denom, rad)
            } else {
                let rad = scale(&multiply(a, c, work)?, &-BigRational::one());
                (Polynomial::zero(), a.clone(), rad)
            }
        } else {
            let radicand = discriminant(a, b, c, work)?;
            (
                scale(b, &-BigRational::one()),
                scale(a, &BigRational::from_integer(2.into())),
                radicand,
            )
        };
        work.validate_polynomial(&denominator)?;
        work.validate_polynomial(&radicand)?;
        Ok(Self {
            numerator,
            denominator,
            radicand: Some(radicand),
        })
    }

    pub(super) fn compare(
        &self,
        coefficients: &BTreeMap<u32, Polynomial>,
        relation: RelationOp,
        minus: bool,
        work: &mut Work,
    ) -> Result<Matrix, GeometryError> {
        let Some((&d, leading)) = coefficients.last_key_value() else {
            return Ok(Matrix::Constant(relation.holds(std::cmp::Ordering::Equal)));
        };
        if d == 1
            && let Some(c1) = coefficients.get(&1)
            && let Some(q1) = monomial_quotient(c1, &self.denominator)
        {
            let c0 = coefficients
                .get(&0)
                .cloned()
                .unwrap_or_else(Polynomial::zero);
            work.validate_polynomial(&q1)?;
            let rational = add(&multiply(&q1, &self.numerator, work)?, &c0, work)?;
            let mut radical = if self.radicand.is_some() {
                q1
            } else {
                Polynomial::zero()
            };
            if minus {
                radical = scale(&radical, &-BigRational::one());
            }
            return self.finish_evaluated(rational, radical, relation, work);
        }
        let mut rational = leading.clone();
        let mut radical = Polynomial::zero();
        let mut denominator_power = Polynomial::one();
        // Homogeneous Horner evaluation avoids dividing by a symbolic denominator.
        for index in (0..d).rev() {
            let next_rational = multiply(&rational, &self.numerator, work)?;
            if let Some(discriminant) = &self.radicand {
                let correction = multiply(&radical, discriminant, work)?;
                let next_radical = multiply(&radical, &self.numerator, work)?;
                radical = add(&rational, &next_radical, work)?;
                rational = add(&next_rational, &correction, work)?;
            } else {
                rational = next_rational;
            }
            denominator_power = multiply(&denominator_power, &self.denominator, work)?;
            if let Some(coefficient) = coefficients.get(&index) {
                let scaled = multiply(coefficient, &denominator_power, work)?;
                rational = add(&rational, &scaled, work)?;
            }
        }
        let minus_one = -BigRational::one();
        if minus {
            radical = scale(&radical, &minus_one);
        }
        let odd_degree = d % 2 == 1;
        if !odd_degree {
            return self.finish_evaluated(rational, radical, relation, work);
        }
        if let Some(denom_const) = constant_value(&self.denominator) {
            if denom_const.is_negative() {
                rational = scale(&rational, &minus_one);
                radical = scale(&radical, &minus_one);
            }
            return self.finish_evaluated(rational, radical, relation, work);
        }
        let pos_branch = Matrix::and_all([
            Matrix::atom(self.denominator.clone(), RelationOp::Gt),
            self.finish_evaluated(rational.clone(), radical.clone(), relation, work)?,
        ]);
        let neg_branch = Matrix::and_all([
            Matrix::atom(self.denominator.clone(), RelationOp::Lt),
            self.finish_evaluated(
                scale(&rational, &minus_one),
                scale(&radical, &minus_one),
                relation,
                work,
            )?,
        ]);
        Ok(Matrix::or_all([pos_branch, neg_branch]))
    }

    fn finish_evaluated(
        &self,
        rational: Polynomial,
        radical: Polynomial,
        relation: RelationOp,
        work: &mut Work,
    ) -> Result<Matrix, GeometryError> {
        match &self.radicand {
            Some(discriminant) => radical_test(rational, radical, discriminant, relation, work),
            None => Ok(Matrix::atom(rational, relation)),
        }
    }
}

pub(super) fn discriminant(
    a: &Polynomial,
    b: &Polynomial,
    c: &Polynomial,
    work: &mut Work,
) -> Result<Polynomial, GeometryError> {
    let squared = multiply(b, b, work)?;
    let product = multiply(a, c, work)?;
    add(
        &squared,
        &scale(&product, &BigRational::from_integer((-4).into())),
        work,
    )
}

fn radical_test(
    u: Polynomial,
    v: Polynomial,
    d: &Polynomial,
    relation: RelationOp,
    work: &mut Work,
) -> Result<Matrix, GeometryError> {
    use RelationOp::{Eq, Gt, Lt};
    if v.is_zero() || d.is_zero() {
        return Ok(Matrix::atom(u, relation));
    }
    let u_squared = multiply(&u, &u, work)?;
    let v_squared = multiply(&v, &v, work)?;
    let product = multiply(d, &v_squared, work)?;
    let n = add(&u_squared, &scale(&product, &-BigRational::one()), work)?;
    let greater = |u: &Polynomial, v: &Polynomial| {
        let atom = Matrix::atom;
        Matrix::or_all([
            Matrix::and_all([
                atom(u.clone(), Gt),
                Matrix::or_all([atom(v.clone(), RelationOp::Ge), atom(n.clone(), Gt)]),
            ]),
            Matrix::and_all([
                atom(v.clone(), Gt),
                atom(d.clone(), Gt),
                Matrix::or_all([atom(u.clone(), RelationOp::Ge), atom(n.clone(), Lt)]),
            ]),
        ])
    };
    match relation {
        Gt => Ok(greater(&u, &v)),
        Lt => Ok(greater(
            &scale(&u, &-BigRational::one()),
            &scale(&v, &-BigRational::one()),
        )),
        RelationOp::Le | RelationOp::Ge => {
            let complement = if relation == RelationOp::Le {
                greater(&u, &v)
            } else {
                greater(
                    &scale(&u, &-BigRational::one()),
                    &scale(&v, &-BigRational::one()),
                )
            };
            Ok(complement.negated())
        }
        Eq | RelationOp::Ne => {
            let product = multiply(&u, &v, work)?;
            let equal =
                Matrix::and_all([Matrix::atom(n, Eq), Matrix::atom(product, RelationOp::Le)]);
            Ok(if relation == Eq {
                equal
            } else {
                equal.negated()
            })
        }
    }
}

fn positive_monomial_square(polynomial: &Polynomial) -> Option<(BigRational, Polynomial)> {
    let mut terms = polynomial.terms();
    let (powers, coeff) = terms.next()?;
    if terms.next().is_some() || !coeff.is_positive() {
        return None;
    }
    if powers.iter().any(|&p| p % 2 != 0) {
        return None;
    }
    let half_powers: Vec<u32> = powers.iter().map(|&p| p / 2).collect();
    let root_monomial = from_terms(polynomial.variables(), [(half_powers, BigRational::one())]);
    Some((coeff.clone(), root_monomial))
}

fn monomial_quotient(dividend: &Polynomial, divisor: &Polynomial) -> Option<Polynomial> {
    if dividend.is_zero() {
        return Some(Polynomial::zero());
    }
    let mut div_terms = divisor.terms();
    let (div_powers, div_coeff) = div_terms.next()?;
    if div_terms.next().is_some() || div_coeff.is_zero() {
        return None;
    }
    let mut needed = Vec::new();
    for (var, &power) in divisor.variables().iter().zip(div_powers) {
        if power != 0 {
            let idx = dividend.variables().binary_search(var).ok()?;
            needed.push((idx, power));
        }
    }
    let inv_coeff = div_coeff.recip();
    let mut out_terms = Vec::new();
    for (powers, coeff) in dividend.terms() {
        let mut next_powers = powers.to_vec();
        for &(idx, sub) in &needed {
            if next_powers[idx] < sub {
                return None;
            }
            next_powers[idx] -= sub;
        }
        out_terms.push((next_powers, coeff * &inv_coeff));
    }
    Some(from_terms(dividend.variables(), out_terms))
}
