//! Jacobi–Trudi in Frobenius coordinates (Giambelli). Eliminating the
//! unit staircase leaves one row and column per diagonal box.

use symrs_algebra::linear::{
    DenseMatrix, RingContext, charpoly::characteristic_polynomial_with, exact_field::FieldError,
};

use super::SymmetricError;
use super::expansion::{BasisRing, Expansion, add_term};

pub(super) fn expand(schur: &Expansion, dual: bool) -> Result<Expansion, SymmetricError> {
    let mut result = Expansion::new();
    let mut elementary = vec![BasisRing.one()];
    for (shape, coefficient) in schur {
        crate::check_cancelled()?;
        let mut arms = Vec::new();
        let mut legs = Vec::new();
        for (i, &width) in shape.iter().enumerate() {
            if width <= i {
                break;
            }
            arms.push(width - i - 1);
            legs.push(shape.partition_point(|&height| height > i) - i - 1);
        }
        if dual {
            std::mem::swap(&mut arms, &mut legs);
        }
        let n = arms.len();
        let mut matrix = DenseMatrix::from_fn(n, n, |_, _| Expansion::new())
            .map_err(|_| SymmetricError::SizeOverflow)?;
        for (i, &arm) in arms.iter().enumerate() {
            for (j, &leg) in legs.iter().enumerate() {
                matrix[(i, j)] = hook(arm, leg, &mut elementary)?;
            }
        }
        // The constant term of det(tI - A) is (-1)^n det(A).
        let mut polynomial = characteristic_polynomial_with(&BasisRing, &matrix)
            .map_err(|error| match error {
                FieldError::Cancelled(e) | FieldError::Arithmetic(e) => {
                    SymmetricError::Cancelled(e)
                }
                FieldError::Shape(_) => SymmetricError::SizeOverflow,
                FieldError::NonUnit => unreachable!("Berkowitz uses no division"),
            })?
            .expect("square hook matrix");
        for (index, scalar) in polynomial.pop().expect("monic characteristic polynomial") {
            let value = scalar * coefficient;
            add_term(
                &mut result,
                index,
                if n.is_multiple_of(2) { value } else { -value },
            );
        }
    }
    Ok(result)
}

// s_(a|b) = sum_j (-1)^j h_(a+1+j) e_(b-j). For a = 0 this
// recurrence builds the elementary column cache itself.
fn hook(
    arm: usize,
    leg: usize,
    elementary: &mut Vec<Expansion>,
) -> Result<Expansion, crate::Cancelled> {
    while elementary.len() <= leg {
        let column = hook_sum(0, elementary)?;
        elementary.push(column);
    }
    hook_sum(arm, &elementary[..=leg])
}

fn hook_sum(arm: usize, columns: &[Expansion]) -> Result<Expansion, crate::Cancelled> {
    let mut result = Expansion::new();
    for (j, column) in columns.iter().rev().enumerate() {
        // Every hook lies inside the degree-checked input partition.
        let part = arm + 1 + j;
        for (shape, value) in column {
            crate::check_cancelled()?;
            let mut index = shape.clone();
            index.insert(index.partition_point(|&p| p > part), part);
            add_term(
                &mut result,
                index,
                if j.is_multiple_of(2) {
                    value.clone()
                } else {
                    -value
                },
            );
        }
    }
    Ok(result)
}
