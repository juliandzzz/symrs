use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_algebra::UniPolynomial as Poly;
use symrs_algebra::extension::AlgExtElem as Element;
use symrs_core::Symbol;

use super::super::{GeometryResult, Matrix, PositiveGeometryError};
use super::local::{LocalPoint, Series, factors};

pub(super) fn residue(local: &LocalPoint<'_>, connection: &Matrix) -> GeometryResult<Vec<Element>> {
    connection
        .entries()
        .iter()
        .map(|value| Ok(local.series(value, -1)?.coefficient(-1).clone()))
        .collect()
}

pub(super) fn integer_resonances(
    base: &Symbol,
    residue: &[Element],
    size: usize,
) -> GeometryResult<Vec<i64>> {
    let field = residue[0].field();
    let mut traces = Vec::with_capacity(size);
    let mut power = residue.to_vec();
    let mut characteristic = vec![field.one()];
    for k in 1..=size {
        let trace = (0..size).try_fold(field.zero(), |sum, i| sum.add(&power[i * size + i]))?;
        traces.push(trace);
        let mut coefficient = field.zero();
        for (c, trace) in characteristic.iter().zip(traces.iter().rev()) {
            coefficient = coefficient.sub(&c.mul(trace)?)?;
        }
        characteristic
            .push(coefficient.div(&field.from_rational(BigRational::from_integer(k.into())))?);
        if k != size {
            power = (0..size * size)
                .map(|i| {
                    let (row, column) = (i / size, i % size);
                    (0..size).try_fold(field.zero(), |sum, j| {
                        sum.add(&power[row * size + j].mul(&residue[j * size + column])?)
                    })
                })
                .collect::<Result<_, _>>()?;
        }
    }
    // A rational root must annihilate every coordinate of the characteristic
    // polynomial in the power basis of the residue field.
    let common = (0..field.degree())
        .map(|i| Poly::from_coefficients(characteristic.iter().rev().map(|c| c.coefficient(i))))
        .reduce(|a, b| a.gcd(&b))
        .expect("the residue field has positive degree");
    factors(&common, base)?
        .into_iter()
        .filter(|p| p.degree() == Some(1))
        .filter_map(|p| {
            let n = p.coefficient(0);
            n.is_integer().then(|| {
                n.to_integer()
                    .to_i64()
                    .filter(|n| *n != i64::MIN)
                    .ok_or(PositiveGeometryError::BaseLaurentOrder)
            })
        })
        .collect()
}

pub(super) struct Primitive {
    lower: i64,
    upper: i64,
    coefficients: Vec<Element>,
}

impl Primitive {
    pub(super) fn residue_pair(
        &self,
        local: &LocalPoint<'_>,
        dual: &Matrix,
    ) -> GeometryResult<Element> {
        let dual = dual
            .entries()
            .iter()
            .map(|value| local.series(value, -1 - self.lower))
            .collect::<GeometryResult<Vec<_>>>()?;
        let mut paired = dual[0].coefficient(-1).field().zero();
        for (n, psi) in (self.lower..=self.upper).zip(self.coefficients.chunks_exact(dual.len())) {
            for (p, q) in psi.iter().zip(&dual) {
                paired = paired.add(&p.mul(q.coefficient(-1 - n))?)?;
            }
        }
        Ok(paired)
    }
}

pub(super) fn primitive(
    local: &LocalPoint<'_>,
    connection: &Matrix,
    rhs: &Matrix,
    resonances: &[i64],
    target: Option<i64>,
) -> GeometryResult<Primitive> {
    let rhs_order = minimum_order(local, rhs)?;
    let upper = target
        .into_iter()
        .chain(resonances.iter().copied())
        .max()
        .unwrap_or(-1);
    let lower = rhs_order
        .map(|n| n + 1)
        .into_iter()
        .chain(resonances.iter().copied())
        .min()
        .unwrap_or(0);
    if lower > upper {
        return Ok(Primitive {
            lower,
            upper,
            coefficients: Vec::new(),
        });
    }
    let r = connection.rows();
    let width = upper
        .checked_sub(lower)
        .and_then(|n| n.checked_add(1))
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(PositiveGeometryError::BaseLaurentOrder)?;
    let count = width
        .checked_mul(r)
        .ok_or(PositiveGeometryError::BaseLaurentOrder)?;
    let affine = connection
        .entries()
        .iter()
        .map(|value| local.series(value, upper - 1 - lower))
        .collect::<GeometryResult<Vec<_>>>()?;
    let rhs = rhs
        .entries()
        .iter()
        .map(|value| local.series(value, upper - 1))
        .collect::<GeometryResult<Vec<_>>>()?;
    let zero = affine[0].coefficient(-1).field().zero();
    let coefficients = if resonances.is_empty() {
        triangular_solution(&zero, r, lower..=upper, &affine, &rhs)?
    } else {
        // Laurent equations through the last integer resonance certify existence.
        // Keeping singular rows in a block system allows later rows to constrain
        // earlier homogeneous coefficients, instead of setting them to zero early.
        let mut rows = vec![vec![zero.clone(); count + 1]; count];
        for (step, n) in (lower..=upper).enumerate() {
            for j in 0..r {
                let row = &mut rows[step * r + j];
                for (prev, m) in (lower..=n).enumerate() {
                    for k in 0..r {
                        row[prev * r + k] = affine[j * r + k].coefficient(n - 1 - m).clone();
                    }
                }
                append_derivative(row, step * r + j, n)?;
                row[count] = rhs[j].coefficient(n - 1).clone();
            }
        }
        solve(rows, zero)?
    };
    Ok(Primitive {
        lower,
        upper,
        coefficients,
    })
}

pub(super) fn minimum_order(
    local: &LocalPoint<'_>,
    matrix: &Matrix,
) -> GeometryResult<Option<i64>> {
    matrix.entries().iter().try_fold(None, |min, value| {
        Ok(min.into_iter().chain(local.order(value)?).min())
    })
}

fn triangular_solution(
    zero: &Element,
    size: usize,
    powers: std::ops::RangeInclusive<i64>,
    affine: &[Series],
    rhs: &[Series],
) -> GeometryResult<Vec<Element>> {
    let mut coefficients: Vec<Element> = Vec::new();
    let lower = *powers.start();
    for n in powers {
        let mut rows = vec![vec![zero.clone(); size + 1]; size];
        for (j, row) in rows.iter_mut().enumerate() {
            let mut value = rhs[j].coefficient(n - 1).clone();
            for (index, g) in coefficients.iter().enumerate() {
                let m = lower + (index / size) as i64;
                let a = affine[j * size + index % size].coefficient(n - 1 - m);
                if !a.is_zero() {
                    value = value.sub(&a.mul(g)?)?;
                }
            }
            for (k, entry) in row[..size].iter_mut().enumerate() {
                *entry = affine[j * size + k].coefficient(-1).clone();
            }
            append_derivative(row, j, n)?;
            row[size] = value;
        }
        coefficients.extend(solve(rows, zero.clone())?);
    }
    Ok(coefficients)
}

fn append_derivative(row: &mut [Element], index: usize, n: i64) -> GeometryResult<()> {
    let entry = &mut row[index];
    *entry = entry.add(
        &entry
            .field()
            .from_rational(BigRational::from_integer(n.into())),
    )?;
    Ok(())
}

fn solve(mut rows: Vec<Vec<Element>>, zero: Element) -> GeometryResult<Vec<Element>> {
    let count = rows.len();
    let mut pivot_columns = Vec::with_capacity(count);
    for column in 0..count {
        let rank = pivot_columns.len();
        let Some(pivot) = (rank..count).find(|&r| !rows[r][column].is_zero()) else {
            continue;
        };
        rows.swap(rank, pivot);
        let (pivots, remaining) = rows.split_at_mut(rank + 1);
        let pivot_row = &pivots[rank];
        let inverse = pivot_row[column].inverse()?;
        for row in remaining.iter_mut().filter(|row| !row[column].is_zero()) {
            let factor = row[column].mul(&inverse)?;
            for (entry, pivot) in row[column..].iter_mut().zip(&pivot_row[column..]) {
                *entry = entry.sub(&factor.mul(pivot)?)?;
            }
        }
        pivot_columns.push(column);
    }
    if rows[pivot_columns.len()..]
        .iter()
        .any(|r| !r[count].is_zero())
    {
        return Err(PositiveGeometryError::BaseResonance);
    }
    let mut answer = vec![zero; count];
    for (row, column) in pivot_columns.into_iter().enumerate().rev() {
        let equation = &rows[row];
        let mut rhs = equation[count].clone();
        for (a, x) in equation[column + 1..count]
            .iter()
            .zip(&answer[column + 1..])
        {
            rhs = rhs.sub(&a.mul(x)?)?;
        }
        answer[column] = rhs.div(&equation[column])?;
    }
    Ok(answer)
}
