use super::{ExtPoly, ExtensionError};
use crate::univariate::UniPolynomial;

impl ExtPoly {
    /// The norm in Q[x], equivalently Res_t(m(t), f(x,t)).
    pub fn norm(&self) -> Result<UniPolynomial, ExtensionError> {
        let Some(degree) = self.degree() else {
            return Ok(UniPolynomial::zero());
        };
        let field = self.field();
        let d = field.degree();
        let mut column: Vec<_> = (0..d)
            .map(|row| {
                UniPolynomial::from_coefficients(
                    (0..=degree).map(|j| self.coefficient(j).coefficient(row)),
                )
            })
            .collect();
        let modulus: Vec<_> = field.minimal_polynomial().take(d).collect();
        let mut multiplication = vec![vec![UniPolynomial::zero(); d]; d];
        for j in 0..d {
            for (row, value) in multiplication.iter_mut().zip(&column) {
                row[j] = value.clone();
            }
            if j + 1 < d {
                // The next column represents t^(j+1) f, reduced by the monic modulus.
                column.rotate_right(1);
                let top = std::mem::take(&mut column[0]);
                for (entry, coefficient) in column.iter_mut().zip(&modulus) {
                    *entry -= top.scale(coefficient);
                }
            }
        }
        bareiss(multiplication)
    }
}

fn bareiss(mut matrix: Vec<Vec<UniPolynomial>>) -> Result<UniPolynomial, ExtensionError> {
    let dimension = matrix.len();
    let mut previous = UniPolynomial::one();
    let mut negative = false;
    for k in 0..dimension - 1 {
        let Some(row) = (k..dimension).find(|&row| !matrix[row][k].is_zero()) else {
            return Ok(UniPolynomial::zero());
        };
        if row != k {
            matrix.swap(row, k);
            negative = !negative;
        }
        let (upper, lower) = matrix.split_at_mut(k + 1);
        let pivot_row = &upper[k];
        let pivot = &pivot_row[k];
        for row in lower {
            let below = std::mem::take(&mut row[k]);
            for (entry, beside) in row[k + 1..].iter_mut().zip(&pivot_row[k + 1..]) {
                let cross = pivot.mul(entry);
                *entry = if below.is_zero() || beside.is_zero() {
                    cross
                } else {
                    cross.sub(&below.mul(beside))
                }
                .exact_quotient(&previous)
                .ok_or(ExtensionError::CertificationFailed)?;
            }
        }
        previous = pivot.clone();
    }
    let determinant = matrix
        .pop()
        .and_then(|mut row| row.pop())
        .expect("positive field dimension");
    Ok(if negative {
        determinant.neg()
    } else {
        determinant
    })
}
