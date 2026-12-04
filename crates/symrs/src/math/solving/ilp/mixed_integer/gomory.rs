use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::math::solving::linear_program::{
    LinearProgramLimits, LinearProgramOutcome, StandardFormLinearProgram,
};

use super::model::{MilpError, Relaxation, check_dimensions, checked, denominator_lcm, dot};

pub(super) fn cutting_row(
    relaxation: &Relaxation,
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
    check_dimensions(2 * rows, support.len(), limits)?;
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
    if multipliers.len() != relaxation.rhs.len() {
        return Ok(false);
    }
    let rhs = dot(&relaxation.rhs, multipliers, limits)?;
    let fraction = frac(&rhs);
    if fraction.is_zero() {
        return Ok(false);
    }
    let pure = relaxation.integer.iter().all(|&integer| integer);
    let slope = checked(&fraction / (BigRational::one() - &fraction), limits)?;
    let mut cut = Vec::with_capacity(relaxation.objective.len());
    for (column, &integer) in relaxation.integer.iter().enumerate() {
        let coefficient = relaxation
            .matrix
            .iter()
            .zip(multipliers)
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
