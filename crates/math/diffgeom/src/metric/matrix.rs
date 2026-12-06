//! Exact metric matrix validation, inversion, and inertia.

use std::cmp::Ordering;

use symrs::{
    Expr, PredicateDecision, SymbolicExprMatrix, exact_equal, exact_not_equal, is_exact_negative,
    is_exact_positive,
};

use crate::GeometryError;
use crate::chart::{MAX_CHART_DIMENSION, check_dimension};
use crate::scalar::{check_expression, is_zero, negate, normalize};

use super::Signature;

pub(crate) fn determinant(rows: &[Vec<Expr>]) -> Result<Expr, GeometryError> {
    let n = rows.len();
    if n > MAX_CHART_DIMENSION {
        check_dimension(n)?;
    }
    validate_square(rows, n)?;
    let mut minors = vec![Expr::integer(0); 1 << n];
    minors[0] = Expr::integer(1);
    for subset in 1..minors.len() {
        let row = subset.count_ones() as usize - 1;
        let terms = (0..n)
            .filter(|column| subset & (1 << column) != 0)
            .enumerate()
            .filter_map(|(local, column)| {
                let entry = &rows[row][column];
                let previous = &minors[subset ^ (1 << column)];
                if is_zero(entry) || is_zero(previous) {
                    return None;
                }
                let term = Expr::mul([entry.clone(), previous.clone()]);
                Some(if (row + local).is_multiple_of(2) {
                    term
                } else {
                    negate(term)
                })
            });
        minors[subset] = Expr::add(terms);
        check_expression(&minors[subset])?;
    }
    normalize(
        minors.pop().expect("empty minor is one").with_conditions(
            rows.iter()
                .flatten()
                .flat_map(|value| value.domain_conditions().iter().cloned()),
        ),
    )
}

pub(super) fn validate_square(rows: &[Vec<Expr>], n: usize) -> Result<(), GeometryError> {
    if rows.len() != n {
        return Err(GeometryError::Shape {
            expected: n,
            actual: rows.len(),
        });
    }
    if let Some(row) = rows.iter().find(|row| row.len() != n) {
        return Err(GeometryError::Shape {
            expected: n,
            actual: row.len(),
        });
    }
    Ok(())
}

pub(super) fn invert_blocks(
    rows: &[Vec<Expr>],
) -> Result<(Expr, SymbolicExprMatrix), GeometryError> {
    let n = rows.len();
    let mut determinants = Vec::new();
    let mut entries = Vec::new();
    let mut visited = vec![false; n];
    for start in 0..n {
        if visited[start] {
            continue;
        }
        let block = connected_block(rows, start, &mut visited);
        let submatrix: Vec<Vec<_>> = block
            .iter()
            .map(|&i| block.iter().map(|&j| rows[i][j].clone()).collect())
            .collect();
        let det = determinant(&submatrix)?;
        if is_zero(&det) {
            return Err(GeometryError::SingularMetric);
        }
        let reciprocal = Expr::pow(det.clone(), -1)?;
        determinants.push(det);
        for (i, &row) in block.iter().enumerate() {
            for (j, &column) in block.iter().enumerate().skip(i) {
                let minor: Vec<Vec<_>> = submatrix
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| *index != i)
                    .map(|(_, row)| {
                        row.iter()
                            .enumerate()
                            .filter(|(index, _)| *index != j)
                            .map(|(_, x)| x.clone())
                            .collect()
                    })
                    .collect();
                let cofactor = determinant(&minor)?;
                let cofactor = if (i + j) % 2 == 0 {
                    cofactor
                } else {
                    negate(cofactor)
                };
                let entry = Expr::mul([cofactor, reciprocal.clone()]);
                entries.push((row, column, entry.clone()));
                if i != j {
                    entries.push((column, row, entry));
                }
            }
        }
    }
    Ok((
        Expr::mul(determinants),
        SymbolicExprMatrix::from_triplets(n, n, entries)?,
    ))
}

fn connected_block(rows: &[Vec<Expr>], start: usize, visited: &mut [bool]) -> Vec<usize> {
    let mut block = vec![start];
    visited[start] = true;
    let mut next = 0;
    while let Some(&row) = block.get(next) {
        for (i, value) in rows[row].iter().enumerate() {
            if !visited[i] && !is_zero(value) {
                visited[i] = true;
                block.push(i);
            }
        }
        next += 1;
    }
    block
}

pub(super) fn inertia(mut rows: Vec<Vec<Expr>>) -> Result<Signature, GeometryError> {
    let mut signature = Signature::new(0, 0);
    while !rows.is_empty() {
        if let Some((index, sign)) = (0..rows.len()).find_map(|i| {
            exact_sign(&rows[i][i])
                .filter(|&sign| sign != Ordering::Equal)
                .map(|sign| (i, sign))
        }) {
            move_axis(&mut rows, index, 0);
            let inverse = Expr::pow(rows[0][0].clone(), -1)?;
            rows = schur_complement(&rows, &[vec![inverse]])?;
            if sign == Ordering::Greater {
                signature.positive += 1;
            } else {
                signature.negative += 1;
            }
        } else if let Some((i, j)) = nonzero_null_pair(&rows) {
            move_axis(&mut rows, i, 0);
            move_axis(&mut rows, if j == 0 { i } else { j }, 1);
            let inverse = Expr::pow(rows[0][1].clone(), -1)?;
            let inverse_00 = negate(Expr::mul([
                rows[1][1].clone(),
                Expr::pow(inverse.clone(), 2)?,
            ]));
            rows = schur_complement(
                &rows,
                &[
                    vec![inverse_00, inverse.clone()],
                    vec![inverse, Expr::integer(0)],
                ],
            )?;
            signature.positive += 1;
            signature.negative += 1;
        } else if rows.iter().flatten().all(is_zero) {
            return Err(GeometryError::SingularMetric);
        } else {
            return Err(GeometryError::UndeterminedSignature);
        }
    }
    Ok(signature)
}

pub(super) fn exact_sign(value: &Expr) -> Option<Ordering> {
    if exact_equal(value, &Expr::integer(0)) == PredicateDecision::True {
        Some(Ordering::Equal)
    } else if is_exact_positive(value) == PredicateDecision::True {
        Some(Ordering::Greater)
    } else if is_exact_negative(value) == PredicateDecision::True {
        Some(Ordering::Less)
    } else {
        None
    }
}

fn move_axis(rows: &mut [Vec<Expr>], old: usize, new: usize) {
    rows.swap(old, new);
    for row in rows {
        row.swap(old, new);
    }
}

fn nonzero_null_pair(rows: &[Vec<Expr>]) -> Option<(usize, usize)> {
    (0..rows.len())
        .filter(|&i| is_zero(&rows[i][i]))
        .find_map(|i| {
            (0..rows.len())
                .find(|&j| {
                    i != j
                        && exact_not_equal(&rows[i][j], &Expr::integer(0))
                            == PredicateDecision::True
                })
                .map(|j| (i, j))
        })
}

fn schur_complement(
    rows: &[Vec<Expr>],
    pivot_inverse: &[Vec<Expr>],
) -> Result<Vec<Vec<Expr>>, GeometryError> {
    let k = pivot_inverse.len();
    (k..rows.len())
        .map(|i| {
            (k..rows.len())
                .map(|j| {
                    let correction = pivot_inverse.iter().enumerate().flat_map(|(p, pivot_row)| {
                        pivot_row.iter().enumerate().map(move |(q, value)| {
                            Expr::mul([rows[i][p].clone(), value.clone(), rows[q][j].clone()])
                        })
                    });
                    normalize(Expr::add(
                        std::iter::once(rows[i][j].clone()).chain(correction.map(negate)),
                    ))
                })
                .collect()
        })
        .collect()
}
