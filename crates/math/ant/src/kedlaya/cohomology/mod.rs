//! Frobenius lift and reduction in the odd Monsky–Washnitzer cohomology.

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Zero};
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_core::check_cancelled;

use super::extension::{Element, UnramifiedRing};
use super::polynomial::{self as poly, Polynomial, UnitDivisor};
use crate::galois::FiniteFieldExtension;
use crate::{AntError, Result};

pub(super) struct ReductionPlan {
    p: usize,
    terms: usize,
    pole: usize,
    infinity_degree: usize,
    guard_digits: u32,
    work_digits: u32,
    scale: u32,
}

impl ReductionPlan {
    pub(super) fn new(
        p: u64,
        degree: usize,
        digits: u32,
        max_degree: usize,
        max_digits: u32,
    ) -> Result<Self> {
        let exceeded = AntError::ResourceLimit("Kedlaya Frobenius numerator degree");
        let scale = matrix_scale(p, degree);
        let p = usize::try_from(p).map_err(|_| exceeded.clone())?;
        let shift = p.checked_mul(degree - 1).ok_or_else(|| exceeded.clone())? - 1;
        let dp = p.checked_mul(degree).ok_or_else(|| exceeded.clone())?;
        let allocation_limit = isize::MAX as usize / size_of::<Element>();

        // For binomial term k, the factors p^(k+1) precede reduction. At a
        // branch point take y as parameter: integral Laurent coefficients of
        // the polar part integrate with odd denominators at most p(2k+1)-2.
        // Recovering the primitive in x from the local expansions is triangular
        // with unit Vandermonde determinant on the distinct lifted roots of Q.
        // At infinity take x=t^(-2) (a tame double cover in even degree).
        // The polynomial part has degree at most (degree-2)(p+1)/2.
        // Any logarithmic residue stays in the degree-2 basis range.
        // Its polar primitive divides by at most p(degree-2), by the same
        // integral Laurent expansion and triangular leading-term cancellation.
        // Thus all terms become integral after p^scale scaling; at infinity
        // scaled term k has valuation >= k. At the branch points the lower
        // bound k+1-floor(log_p(p(2k+1)-2)) is nondecreasing and unbounded.
        let mut terms = usize::try_from(digits).expect("precision fits usize");
        let pole = loop {
            if dp
                .checked_mul(terms - 1)
                .and_then(|d| d.checked_add(shift))
                .is_none_or(|d| d > max_degree || d >= allocation_limit)
            {
                return Err(exceeded);
            }
            let first_omitted_denom = terms
                .checked_mul(2)
                .and_then(|k| k.checked_add(1))
                .and_then(|k| p.checked_mul(k))
                .ok_or_else(|| exceeded.clone())?
                - 2;
            if terms + 1 - first_omitted_denom.ilog(p) as usize >= digits as usize {
                break first_omitted_denom.div_ceil(2) - p;
            }
            terms += 1;
        };
        let infinity_degree = shift - degree * ((p - 1) / 2);
        let guard_digits = (1..=pole)
            .map(|j| denominator_parts(2 * j - 1, p).0)
            .chain(
                (0..=infinity_degree.saturating_sub(degree - 1))
                    .map(|k| denominator_parts(2 * k + degree, p).0),
            )
            .try_fold(0u32, |sum, lost| {
                check_cancelled()?;
                sum.checked_add(lost)
                    .ok_or(AntError::ResourceLimit("Kedlaya reduction guard digits"))
            })?;
        let work_digits = digits
            .checked_add(guard_digits)
            .filter(|&n| n <= max_digits)
            .ok_or(AntError::ResourceLimit("Kedlaya working p-adic precision"))?;
        Ok(Self {
            p,
            terms,
            pole,
            infinity_degree,
            guard_digits,
            work_digits,
            scale,
        })
    }

    pub(super) fn scaled_frobenius(
        &self,
        field: &FiniteFieldExtension,
        qx: &Polynomial,
        inverse_derivative_mod_p: &Polynomial,
    ) -> Result<DenseMatrix<Element>> {
        let ring = UnramifiedRing::new(field, self.work_digits);
        let guard_scale = BigInt::from(self.p).pow(self.guard_digits);
        let numerator = self.lift_numerator(&ring, qx)?;
        let derivative = poly::derivative(&ring, qx);
        let divider = UnitDivisor::new(&ring, qx)?;
        let inverse = divider.lift_inverse(
            &derivative,
            inverse_derivative_mod_p.clone(),
            self.work_digits,
        )?;
        let mut columns = Vec::with_capacity(qx.len() - 2);
        for i in 1..=qx.len() - 2 {
            check_cancelled()?;
            let mut column = vec![Vec::new(); self.p * i - 1];
            column.extend_from_slice(&numerator);
            let (polynomial, vertical, vertical_scale) =
                self.vertical(&ring, &divider, &derivative, &inverse, column)?;
            let mut polynomial = poly::scale(&ring, &polynomial, &vertical_scale);
            poly::add_assign(&ring, &mut polynomial, &vertical);
            let reduced = self.horizontal(&ring, qx, &derivative, polynomial)?;
            let mut column = divide_guard_digits(reduced, &guard_scale)?;
            column.resize_with(qx.len() - 2, Vec::new);
            columns.push(column);
        }
        let width = columns.len();
        Ok(
            DenseMatrix::new(width, width, columns.into_iter().flatten().collect())
                .expect("one cohomology vector per basis element")
                .transpose(),
        )
    }

    fn lift_numerator(&self, ring: &UnramifiedRing<'_>, qx: &Polynomial) -> Result<Polynomial> {
        // F(x)=x^p and F(y)=y^p sqrt(1 + delta/y^(2p)), with sqrt ≡ 1 mod p.
        // Use the common denominator y^(2*pole+1) for the inverse square root.
        let xp = poly::pow(ring, qx.clone(), self.p)?;
        let root = ring.frobenius_root()?;
        let mut delta = poly::zero_polynomial((qx.len() - 1) * self.p + 1)?;
        for (i, coefficient) in qx.iter().enumerate() {
            delta[i * self.p] = ring.evaluate(coefficient, &root);
        }
        poly::sub_assign(ring, &mut delta, &xp);
        debug_assert!(
            delta
                .iter()
                .flatten()
                .all(|x| x.is_multiple_of(&BigInt::from(self.p)))
        );

        let one = vec![vec![BigInt::one()]];
        let mut numerator = one.clone();
        let mut power = one;
        let mut central_binomial = BigInt::one();
        let inverse_negative_four = ring.scalar_inverse(&BigInt::from(-4));
        let mut weight = BigInt::one();
        for k in 1..self.terms {
            power = poly::mul(ring, &power, &delta)?;
            central_binomial *= BigInt::from(4 * k - 2);
            central_binomial /= k;
            weight = ring.scalar_product(&weight, &inverse_negative_four);
            numerator = poly::mul(ring, &numerator, &xp)?;
            let term = poly::scale(ring, &power, &(&central_binomial * &weight));
            poly::add_assign(ring, &mut numerator, &term);
        }
        Ok(poly::scale(
            ring,
            &numerator,
            &BigInt::from(self.p).pow(self.scale + 1),
        ))
    }

    fn vertical(
        &self,
        ring: &UnramifiedRing<'_>,
        divider: &UnitDivisor<'_, '_>,
        derivative: &Polynomial,
        inverse_derivative: &Polynomial,
        mut numerator: Polynomial,
    ) -> Result<(Polynomial, Polynomial, BigInt)> {
        // At pole j split A = B Q′ + C Q (deg B < deg Q); subtract the
        // exact differential of -2B/y^(2j-1)/(2j-1). Clearing the p-part
        // of each denominator consumes its valuation in guard digits.
        let mut cumulative = BigInt::one();
        let mut reduced = Vec::new();
        for j in (1..=self.pole).rev() {
            check_cancelled()?;
            let digit;
            (numerator, digit) = divider.div_rem(numerator)?;
            poly::add_assign(ring, &mut reduced, &poly::scale(ring, &digit, &cumulative));
            let (_, b) = divider.div_rem(poly::mul(ring, &reduced, inverse_derivative)?)?;
            poly::sub_assign(ring, &mut reduced, &poly::mul(ring, &b, derivative)?);
            let (c, remainder) = divider.div_rem(reduced)?;
            debug_assert!(remainder.is_empty());
            let (_, p_part, unit) = denominator_parts(2 * j - 1, self.p);
            let derivative_term = poly::scale(
                ring,
                &poly::derivative(ring, &b),
                &(2 * ring.scalar_inverse(&BigInt::from(unit))),
            );
            reduced = poly::scale(ring, &c, &BigInt::from(p_part));
            poly::add_assign(ring, &mut reduced, &derivative_term);
            cumulative *= p_part;
        }
        Ok((numerator, reduced, cumulative))
    }

    fn horizontal(
        &self,
        ring: &UnramifiedRing<'_>,
        qx: &Polynomial,
        derivative: &Polynomial,
        mut numerator: Polynomial,
    ) -> Result<Polynomial> {
        // Subtract a multiple of 2 d(x^k y); its polynomial leading term is
        // (2k+d)lc(Q) x^(k+d-1). This leaves d−1 basis forms.
        let d = qx.len() - 1;
        let inverse_leading = ring.inverse(&qx[d])?;
        debug_assert!(numerator.len() <= self.infinity_degree + 1);
        numerator.resize_with(self.infinity_degree + 1, Vec::new);
        for k in (0..=self.infinity_degree - (d - 1)).rev() {
            check_cancelled()?;
            let leading = numerator
                .pop()
                .expect("polynomial padded to horizontal degree");
            let (_, p_part, unit) = denominator_parts(2 * k + d, self.p);
            let unit_inverse = ring.scalar_inverse(&BigInt::from(unit));
            let factor = ring.scale(&ring.mul(&leading, &inverse_leading), &unit_inverse);
            if p_part != 1 {
                let p_part = BigInt::from(p_part);
                for coefficient in &mut numerator {
                    *coefficient = ring.scale(coefficient, &p_part);
                }
            }
            for (dest, coefficient) in numerator[k..].iter_mut().zip(derivative) {
                ring.sub_assign(dest, &ring.mul(coefficient, &factor));
            }
            if k != 0 {
                let factor = ring.scale(&factor, &BigInt::from(2 * k));
                for (dest, coefficient) in numerator[k - 1..].iter_mut().zip(qx) {
                    ring.sub_assign(dest, &ring.mul(coefficient, &factor));
                }
            }
        }
        Ok(numerator)
    }
}

pub(super) fn matrix_scale(p: u64, degree: usize) -> u32 {
    (degree as u64 - 2).ilog(p)
}

fn denominator_parts(mut denominator: usize, p: usize) -> (u32, usize, usize) {
    let mut digits = 0;
    let mut p_part = 1;
    while denominator.is_multiple_of(p) {
        denominator /= p;
        digits += 1;
        p_part *= p;
    }
    (digits, p_part, denominator)
}

fn divide_guard_digits(mut polynomial: Polynomial, divisor: &BigInt) -> Result<Polynomial> {
    for coordinate in polynomial.iter_mut().flatten() {
        let (quotient, remainder) = coordinate.div_rem(divisor);
        if !remainder.is_zero() {
            return Err(AntError::Arithmetic(
                "Kedlaya scaled Frobenius is not integral",
            ));
        }
        *coordinate = quotient;
    }
    Ok(polynomial)
}
