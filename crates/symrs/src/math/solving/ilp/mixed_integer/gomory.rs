//! Select and reconstruct Gomory inequalities in the current node coordinates.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::math::solving::linear_program::{
    LinearProgramLimits, LinearProgramOutcome, StandardFormLinearProgram,
};

use super::{MilpError, Relaxation, checked, denominator_lcm, dot};

pub(super) fn cutting_row(
    lp: &StandardFormLinearProgram,
    point: &[BigRational],
    fractional: usize,
    limits: LinearProgramLimits,
) -> Result<Option<Vec<BigRational>>, MilpError> {
    // A row of one sign bounds x by b/a. If the upper child is impossible,
    // the normalized row is itself a separating cut: x + t = b/a with t >= 0,
    // and the Gomory weights are at most the corresponding coefficients of t.
    let upper_child = point[fractional].ceil();
    let mut bounded = false;
    for (i, (row, rhs)) in lp.matrix.iter().zip(&lp.rhs).enumerate() {
        crate::check_cancelled()?;
        let coefficient = &row[fractional];
        if coefficient.is_zero()
            || row
                .iter()
                .any(|a| !a.is_zero() && a.is_positive() != coefficient.is_positive())
        {
            continue;
        }
        bounded = true;
        if checked(rhs / coefficient, limits)? < upper_child {
            let mut multipliers = vec![BigRational::zero(); lp.constraint_count()];
            multipliers[i] = coefficient.recip();
            return Ok(Some(multipliers));
        }
    }
    // A split strictly shrinks a finite integer interval on both sides. A
    // succession of mixed cuts need not remove even one of its integer values.
    if bounded {
        return Ok(None);
    }
    support_row(lp, point, fractional, limits).map(Some)
}

fn support_row(
    relaxation: &StandardFormLinearProgram,
    point: &[BigRational],
    fractional: usize,
    limits: LinearProgramLimits,
) -> Result<Vec<BigRational>, MilpError> {
    // Positive columns of a simplex basic feasible point are independent. Choose y so
    // its weighted equality has coefficient 1 at the fractional column and 0 on the rest
    // of the positive support. The resulting row has a fractional RHS and cuts off point.
    let rows = relaxation.rhs.len();
    let support: Vec<_> = point
        .iter()
        .enumerate()
        .filter(|(_, x)| x.is_positive())
        .map(|(j, _)| j)
        .collect();
    limits.check_dimensions(2 * rows, support.len())?;
    let matrix = support
        .iter()
        .map(|&j| {
            relaxation
                .matrix
                .iter()
                .map(|row| row[j].clone())
                .chain(relaxation.matrix.iter().map(|row| -&row[j]))
                .collect()
        })
        .collect();
    let rhs = support
        .iter()
        .map(|&j| {
            if j == fractional {
                BigRational::one()
            } else {
                BigRational::zero()
            }
        })
        .collect();
    let lp = StandardFormLinearProgram::new(matrix, rhs, vec![BigRational::zero(); 2 * rows])
        .expect("weighted equality LP has one row per supported variable");
    let LinearProgramOutcome::Optimal(solution) = lp.solve_with_limits(limits)? else {
        unreachable!(
            "positive simplex columns are independent and the auxiliary objective is zero"
        );
    };
    let (positive, negative) = solution.primal.split_at(rows);
    Ok(positive
        .iter()
        .zip(negative)
        .map(|(p, n)| checked(p - n, limits))
        .collect::<Result<_, _>>()?)
}

pub(super) fn append(
    relaxation: &mut Relaxation,
    multipliers: &[BigRational],
    limits: LinearProgramLimits,
) -> Result<bool, MilpError> {
    if multipliers.len() != relaxation.lp.constraint_count() {
        return Ok(false);
    }
    let rhs = dot(&relaxation.lp.rhs, multipliers, limits)?;
    let fraction = frac(&rhs);
    if fraction.is_zero() {
        return Ok(false);
    }
    let pure = relaxation.integer.iter().all(|&integer| integer);
    let slope = checked(&fraction / (BigRational::one() - &fraction), limits)?;
    let mut cut = Vec::with_capacity(relaxation.lp.variable_count());
    for (column, &integer) in relaxation.integer.iter().enumerate() {
        crate::check_cancelled()?;
        let coefficient = relaxation
            .lp
            .matrix
            .iter()
            .zip(multipliers)
            .filter(|(row, multiplier)| !multiplier.is_zero() && !row[column].is_zero())
            .try_fold(BigRational::zero(), |sum, (row, multiplier)| {
                checked(sum + &row[column] * multiplier, limits)
            })?;
        let weight = if pure {
            frac(&coefficient)
        } else if integer {
            let part = frac(&coefficient);
            if part <= fraction {
                part
            } else {
                &slope * (BigRational::one() - part)
            }
        } else if coefficient.is_negative() {
            -&slope * coefficient
        } else {
            coefficient
        };
        cut.push(checked(-weight, limits)?);
    }
    let mut rhs = -fraction;
    if pure {
        // An integer scaling allows subsequent pure-integer cuts to include this slack.
        let scale = denominator_lcm(cut.iter().chain(std::iter::once(&rhs)), limits)?;
        rhs = checked(rhs * &scale, limits)?;
        for coefficient in &mut cut {
            *coefficient = checked(&*coefficient * &scale, limits)?;
        }
    }
    relaxation.append_inequality(cut, rhs, pure, limits)?;
    Ok(true)
}

fn frac(value: &BigRational) -> BigRational {
    value - value.floor()
}
