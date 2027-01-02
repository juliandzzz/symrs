//! Exact binary form reduction and compact searches for definite forms.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::rational::univariate_prs::{IntUniPoly, count_real_roots_in_interval};

use crate::number_field::{certify_irreducible, nearest_integer, translate};
use crate::{AntError, Result};

use super::{NormEquation, ThueLimits};

pub(super) fn solve(
    coefficients: &[BigInt],
    m: &BigInt,
    limits: ThueLimits,
) -> Result<Vec<(BigInt, BigInt)>> {
    if coefficients.len() < 4 || coefficients.last().is_some_and(Zero::is_zero) {
        return Err(AntError::InvalidInput(
            "Thue form must have degree at least three",
        ));
    }
    let mut form = coefficients.to_vec();
    let transform = reduce(&mut form)?;
    let polynomial = IntUniPoly::from_coefficients(form.iter().cloned());
    let mut solutions =
        if form.len() % 2 == 1 && count_real_roots_in_interval(&polynomial, None, None)? == 0 {
            certify_irreducible(&polynomial.to_monic())?;
            definite(&form, m, limits.max_solution_candidates)?
        } else {
            NormEquation::new(&form, m)?.solve(limits)?
        };
    let [[a, b], [c, d]] = transform;
    for (x, y) in &mut solutions {
        symrs_core::check_cancelled()?;
        (*x, *y) = (&a * &*x + &b * &*y, &c * &*x + &d * &*y);
    }
    solutions.sort_unstable();
    Ok(solutions)
}

/// Descent in integral coefficient height. Center each affine chart at the
/// mean root and check neighboring shears. Every step is unimodular; the
/// columns record the old coordinates of the new axes.
fn reduce(form: &mut [BigInt]) -> Result<[[BigInt; 2]; 2]> {
    let n = form.len() - 1;
    let mut transform = [
        [BigInt::one(), BigInt::zero()],
        [BigInt::zero(), BigInt::one()],
    ];
    let height = |p: &[BigInt]| p.iter().map(|x| x * x).sum::<BigInt>();
    let mut score = height(form);
    loop {
        symrs_core::check_cancelled()?;
        if form[0].is_zero() {
            return Err(AntError::InvalidInput(
                "defining polynomial is reducible over Q",
            ));
        }
        // The norm target is multiplied by the leading coefficient to power n−1.
        if form[0].abs() < form[n].abs() {
            form.reverse();
            for row in &mut transform {
                row.swap(0, 1);
            }
        }
        let mut best = None;
        for reverse in [false, true] {
            let mut chart = form.to_vec();
            if reverse {
                chart.reverse();
            }
            let center = nearest_integer(&BigRational::new(-&chart[n - 1], &chart[n] * n));
            for shear in [&center - 1_u32, center.clone(), &center + 1_u32] {
                if shear.is_zero() {
                    continue;
                }
                let mut candidate = chart.clone();
                translate(&mut candidate, &shear);
                let next = height(&candidate);
                if next < score {
                    score = next;
                    best = Some((candidate, reverse, shear));
                }
            }
        }
        let Some((candidate, reverse, shear)) = best else {
            return Ok(transform);
        };
        form.clone_from_slice(&candidate);
        for row in &mut transform {
            if reverse {
                row.swap(0, 1);
            }
            let [u, v] = row;
            *v += &*u * &shear;
        }
    }
}

/// If Y^d F(t,1) − m has no real zero, then |y| < Y: the continuous
/// definite form has fixed sign and |F(t,1)| > |m| / Y^d everywhere.
fn axis_bound(form: &[BigInt], m: &BigInt) -> Result<BigInt> {
    let d = u32::try_from(form.len() - 1).map_err(|_| AntError::ResourceLimit("Thue degree"))?;
    let mut bound = (m.abs() / form[0].abs()).nth_root(d) + 1_u32;
    loop {
        symrs_core::check_cancelled()?;
        let scale = bound.pow(d);
        let mut coefficients: Vec<_> = form.iter().map(|x| x * &scale).collect();
        coefficients[0] -= m;
        if count_real_roots_in_interval(&IntUniPoly::from_coefficients(coefficients), None, None)?
            == 0
        {
            return Ok(bound - 1_u32);
        }
        bound <<= 1_usize;
    }
}

fn definite(form: &[BigInt], m: &BigInt, mut budget: usize) -> Result<Vec<(BigInt, BigInt)>> {
    if m.is_zero() {
        return Ok(vec![(BigInt::zero(), BigInt::zero())]);
    }
    if m.sign() != form[0].sign() {
        return Ok(Vec::new());
    }
    let y_bound = axis_bound(form, m)?;
    let x_bound = axis_bound(&form.iter().rev().cloned().collect::<Vec<_>>(), m)?;
    let mut solutions = Vec::new();
    let mut y = BigInt::zero();
    while y <= y_bound {
        symrs_core::check_cancelled()?;
        let mut power = BigInt::one();
        let mut row = form.to_vec();
        for c in row.iter_mut().rev() {
            *c *= &power;
            power *= &y;
        }
        row[0] -= m;
        let slice = IntUniPoly::from_coefficients(row);
        let mut intervals = vec![(
            if y.is_zero() {
                BigInt::zero()
            } else {
                -&x_bound
            },
            x_bound.clone(),
        )];
        while let Some((lo, hi)) = intervals.pop() {
            symrs_core::check_cancelled()?;
            budget = budget
                .checked_sub(1)
                .ok_or(AntError::ResourceLimit("Thue solution candidates"))?;
            let x = (&lo + &hi) >> 1_usize;
            if slice.eval_sign_at_dyadic(&x, 0)? == num_bigint::Sign::NoSign {
                solutions.push((x.clone(), y.clone()));
                solutions.push((-&x, -&y));
            }
            if lo == hi {
                continue;
            }
            let middle = BigRational::from_integer(x.clone());
            if lo < x
                && count_real_roots_in_interval(
                    &slice,
                    Some(&BigRational::from_integer(&lo - 1)),
                    Some(&middle),
                )? != 0
            {
                intervals.push((lo, &x - 1));
            }
            if x < hi
                && count_real_roots_in_interval(
                    &slice,
                    Some(&middle),
                    Some(&BigRational::from_integer(&hi + 1)),
                )? != 0
            {
                intervals.push((x + 1, hi));
            }
        }
        y += 1_u32;
    }
    Ok(solutions)
}
