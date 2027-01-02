use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_algebra::linear::{
    FieldContext,
    charpoly::characteristic_polynomial_with,
    exact_field::{FieldError, rref_augmented_with},
    fraction_free::FieldRing,
    normal_forms::DenseMatrix,
};

use super::super::{GeometryResult, Matrix, Poly, Poly as Element, PositiveGeometryError, RF};
use super::local::{LocalPoint, Series, factors};

pub(super) fn integer_resonances(
    local: &LocalPoint<'_>,
    connection: &Matrix,
) -> GeometryResult<Vec<i64>> {
    let entries = connection
        .entries()
        .iter()
        .map(|value| Ok(local.series(value, -1)?.coefficient(-1).clone()))
        .collect::<GeometryResult<_>>()?;
    let residue = DenseMatrix::new(connection.rows(), connection.columns(), entries)?;
    let characteristic = characteristic_polynomial_with(&FieldRing(local), &residue)?.ok_or(
        PositiveGeometryError::FibrationInvariant("nonsquare residue matrix"),
    )?;
    // A rational root must annihilate every coordinate of the characteristic
    // polynomial in the power basis of the residue field.
    let mut common = local.zero();
    for i in 0..local.degree() {
        let component = Poly::from_coefficients(
            common.variable().clone(),
            characteristic
                .iter()
                .rev()
                .map(|c| c.coefficient(i))
                .collect(),
        )?;
        common = common.gcd(&component)?;
    }
    factors(&common)?
        .into_iter()
        .filter(|p| p.degree() == Some(1))
        .filter_map(|p| {
            let n = p.coefficient(0).as_rational()?;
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
        let mut paired = local.zero();
        for (n, psi) in (self.lower..=self.upper).zip(self.coefficients.chunks_exact(dual.len())) {
            for (p, q) in psi.iter().zip(&dual) {
                paired = paired.add(&local.mul(p, q.coefficient(-1 - n))?)?;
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
        .filter(|&count| count < usize::MAX)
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
    let coefficients = if resonances.is_empty() {
        triangular_solution(local, r, lower..=upper, &affine, &rhs)?
    } else {
        // Laurent equations through the last integer resonance certify existence.
        // Keeping singular rows in a block system allows later rows to constrain
        // earlier homogeneous coefficients, instead of setting them to zero early.
        let mut rows = DenseMatrix::from_fn(count, count + 1, |_, _| local.zero())?;
        for (step, n) in (lower..=upper).enumerate() {
            symrs_core::check_cancelled()?;
            for j in 0..r {
                let row = step * r + j;
                for (prev, m) in (lower..=n).enumerate() {
                    for k in 0..r {
                        rows[(row, prev * r + k)] =
                            affine[j * r + k].coefficient(n - 1 - m).clone();
                    }
                }
                append_derivative(&mut rows[(row, row)], n)?;
                rows[(row, count)] = rhs[j].coefficient(n - 1).clone();
            }
        }
        solve(local, rows)?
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
    local: &LocalPoint<'_>,
    size: usize,
    powers: std::ops::RangeInclusive<i64>,
    affine: &[Series],
    rhs: &[Series],
) -> GeometryResult<Vec<Element>> {
    let mut coefficients: Vec<Element> = Vec::new();
    let lower = *powers.start();
    for n in powers {
        let mut rows = DenseMatrix::from_fn(size, size + 1, |_, _| local.zero())?;
        for j in 0..size {
            let mut value = rhs[j].coefficient(n - 1).clone();
            for (index, g) in coefficients.iter().enumerate() {
                let m = lower + (index / size) as i64;
                let a = affine[j * size + index % size].coefficient(n - 1 - m);
                if !a.is_zero() {
                    value = value.sub(&local.mul(a, g)?)?;
                }
            }
            for k in 0..size {
                rows[(j, k)] = affine[j * size + k].coefficient(-1).clone();
            }
            append_derivative(&mut rows[(j, j)], n)?;
            rows[(j, size)] = value;
        }
        coefficients.extend(solve(local, rows)?);
    }
    Ok(coefficients)
}

fn append_derivative(entry: &mut Element, n: i64) -> GeometryResult<()> {
    let n = RF::from(BigRational::from_integer(n.into()));
    *entry = entry.add(&Poly::constant(entry.variable().clone(), n))?;
    Ok(())
}

fn solve(local: &LocalPoint<'_>, rows: DenseMatrix<Element>) -> GeometryResult<Vec<Element>> {
    let count = rows.rows();
    let reduced = rref_augmented_with(local, rows, count)?;
    if (reduced.pivots.len()..count).any(|row| !reduced.matrix[(row, count)].is_zero()) {
        return Err(PositiveGeometryError::BaseResonance);
    }
    let mut answer = vec![local.zero(); count];
    for (row, column) in reduced.pivots.into_iter().enumerate() {
        answer[column] = reduced.matrix[(row, count)].clone();
    }
    Ok(answer)
}

impl From<FieldError<PositiveGeometryError>> for PositiveGeometryError {
    fn from(error: FieldError<Self>) -> Self {
        match error {
            FieldError::Cancelled(e) => Self::Cancelled(e),
            FieldError::Shape(e) => Self::Shape(e),
            FieldError::Arithmetic(e) => e,
            FieldError::NonUnit => Self::BaseResonance,
        }
    }
}
