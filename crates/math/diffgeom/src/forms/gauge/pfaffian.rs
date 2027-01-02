//! Exact skew block elimination over the even exterior algebra.

use std::collections::BTreeMap;

use symrs::Expr;

use super::super::{DifferentialForm, signed, wedge_blades};
use super::matrix::gauge_scalar;
use super::{GaugeError, MatrixForm};
use crate::GeometryError;
use crate::scalar::is_zero;

pub(super) fn skew_pfaffian(matrix: &MatrixForm) -> Result<DifferentialForm, GaugeError> {
    symrs::check_cancelled().map_err(GeometryError::from)?;
    let n = matrix.rank();
    let degree = isize::try_from(n).map_err(|_| GeometryError::SizeOverflow)?;
    let mut result = DifferentialForm::zero(matrix.chart().clone(), degree);
    result.domain.extend(matrix.domain_conditions().cloned());
    if n > matrix.chart().dimension() {
        return Ok(result);
    }

    // Pair actual neighbors first to avoid fill on permuted block matrices.
    let mut axes: Vec<_> = (0..n).collect();
    let mut odd = false;
    for k in (0..n).step_by(2) {
        for j in k + 1..n {
            if !matrix.entry(axes[k], axes[j])?.is_zero() {
                axes.swap(k + 1, j);
                odd ^= j != k + 1;
                break;
            }
        }
    }
    let mut rows = Vec::with_capacity(n);
    for (i, &row) in axes.iter().enumerate() {
        symrs::check_cancelled().map_err(GeometryError::from)?;
        let mut entries = vec![Even::default(); n];
        for j in i + 1..n {
            entries[j] = Even(matrix.entry(row, axes[j])?.terms.clone());
        }
        rows.push(entries);
    }

    // Two-forms are zero divisors. Instead eliminate J + A, J = diag([[0,1],
    // [-1,0]], ...). Each pivot is 1 + nilpotent and the degree-n part of
    // Pf(J + A) is exactly Pf(A). J stays implicit in the trailing matrix.
    let mut pivots = Vec::with_capacity(n / 2);
    for k in (0..n).step_by(2) {
        symrs::check_cancelled().map_err(GeometryError::from)?;
        let pivot = std::mem::take(&mut rows[k][k + 1]);
        eliminate_pair(&mut rows, k, &pivot)?;
        pivots.push(pivot);
    }

    // A prefix of k pivots equals a principal Pfaffian of degree at most 2k.
    // Accumulating backwards lets us discard every unreachable lower degree.
    let mut product = Even::one();
    for (k, mut pivot) in pivots.into_iter().enumerate().rev() {
        pivot.0.insert(Vec::new(), Expr::integer(1));
        product = product.multiply(&pivot, n - 2 * k, n)?;
        if product.0.is_empty() {
            break;
        }
    }
    result.terms = product.0;
    Ok(result.with_sign(odd))
}

fn eliminate_pair(rows: &mut [Vec<Even>], k: usize, pivot: &Even) -> Result<(), GeometryError> {
    let n = rows.len();
    let (leading, trailing) = rows.split_at_mut(k + 2);
    let (a, b) = (&leading[k], &leading[k + 1]);
    let mut inverse = None;
    for (offset, row) in trailing.iter_mut().enumerate() {
        let i = k + 2 + offset;
        if a[i].0.is_empty() && b[i].0.is_empty() {
            continue;
        }
        for j in i + 1..n {
            symrs::check_cancelled()?;
            let mut correction = a[j].multiply(&b[i], 0, n)?;
            correction.accumulate(a[i].multiply(&b[j], 0, n)?, true)?;
            if correction.0.is_empty() {
                continue;
            }
            if !pivot.0.is_empty() {
                if inverse.is_none() {
                    inverse = Some(pivot.inverse_shifted(n)?);
                }
                correction =
                    correction.multiply(inverse.as_ref().expect("computed inverse"), 0, n)?;
            }
            row[j].accumulate(correction, false)?;
        }
    }
    Ok(())
}

/// Inhomogeneous even blades; original domain guards live on the result.
#[derive(Clone, Default)]
struct Even(BTreeMap<Vec<usize>, Expr>);

impl Even {
    fn one() -> Self {
        Self(BTreeMap::from([(Vec::new(), Expr::integer(1))]))
    }

    fn multiply(&self, rhs: &Self, min: usize, max: usize) -> Result<Self, GeometryError> {
        let mut terms = BTreeMap::<_, Vec<Expr>>::new();
        for (a, x) in &self.0 {
            for (b, y) in &rhs.0 {
                symrs::check_cancelled()?;
                if (min..=max).contains(&(a.len() + b.len()))
                    && let Some((axes, odd)) = wedge_blades(a, b)
                {
                    terms.entry(axes).or_default().push(signed(x * y, odd));
                }
            }
        }
        let mut result = Self::default();
        for (axes, values) in terms {
            let value = gauge_scalar(Expr::add(values))?;
            if !is_zero(&value) {
                result.0.insert(axes, value);
            }
        }
        Ok(result)
    }

    fn accumulate(&mut self, rhs: Self, subtract: bool) -> Result<(), GeometryError> {
        for (axes, value) in rhs.0 {
            symrs::check_cancelled()?;
            let mut value = signed(value, subtract);
            if let Some(old) = self.0.remove(&axes) {
                value = gauge_scalar(old + value)?;
            }
            if !is_zero(&value) {
                self.0.insert(axes, value);
            }
        }
        Ok(())
    }

    // (1 + p)⁻¹ = 1 − p + p² − … terminates since p has positive even degree.
    fn inverse_shifted(&self, max: usize) -> Result<Self, GeometryError> {
        let mut inverse = Self::one();
        let mut power = self.clone();
        let mut subtract = true;
        while !power.0.is_empty() {
            let next = power.multiply(self, 0, max)?;
            inverse.accumulate(power, subtract)?;
            subtract = !subtract;
            power = next;
        }
        Ok(inverse)
    }
}
