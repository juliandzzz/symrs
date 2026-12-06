//! Golub–Welsch spectral construction on a real symmetric tridiagonal matrix.

use std::cmp::Ordering;

use num_rational::BigRational;
use symrs_algebra::high_precision::{
    BinaryPrecision, HighPrecisionError, HighPrecisionReal as Real, MAX_BINARY_PRECISION_BITS,
    MAX_NUMERIC_MAGNITUDE_BITS,
};

use super::measure::{GaussianRuleError, Measure, binary_step, rational, small_scale_bits};

pub(super) fn golub_welsch(
    measure: &Measure,
    requested: BinaryPrecision,
) -> Result<Vec<(Real, BigRational)>, GaussianRuleError> {
    let coefficients = measure.coefficients();
    let order = coefficients.len();
    let scale_bits = coefficients.iter().fold(0, |bits, (diagonal, coupling)| {
        bits.max(small_scale_bits(diagonal))
            .max(small_scale_bits(coupling))
    });
    let precision = BinaryPrecision::new(
        (requested.bits() + 32 + 2 * order.ilog2() + scale_bits.max(measure.mass_guard_bits()))
            .min(MAX_BINARY_PRECISION_BITS),
    )?;
    let matrix = Tridiagonal::new(coefficients, precision)?;
    let mass = measure.numeric_mass(precision)?.to_rational();
    let bounds = matrix.bounds()?;
    let mut points = Vec::with_capacity(order);
    for index in 0..order {
        let node = if let Some(endpoint) = measure.fixed_node(index) {
            Real::from_integer(&endpoint.into(), precision)?
        } else if measure.is_symmetric() && order % 2 == 1 && index == order / 2 {
            Real::zero(precision)
        } else {
            matrix.eigenvalue(index, &bounds)?
        };
        // Normalizing the eigenvector with first component one gives
        // its squared first component as the reciprocal squared norm.
        let norm = matrix.evaluate(&node)?.norm.to_rational();
        points.push((node, &mass / norm));
    }
    Ok(points)
}

struct Tridiagonal {
    rows: Vec<Row>,
    one: Real,
    two: Real,
    negative_pivot: Real,
    tolerance: Real,
}

struct Row {
    diagonal: Real,
    coupling: Real,
    coupling_squared: Real,
}

struct Evaluation {
    polynomial: Real,
    derivative: Real,
    norm: Real,
}

impl Tridiagonal {
    fn new(
        coefficients: Vec<(BigRational, BigRational)>,
        precision: BinaryPrecision,
    ) -> Result<Self, GaussianRuleError> {
        let rows = coefficients
            .into_iter()
            .enumerate()
            .map(|(index, (diagonal, squared))| {
                let coupling_squared = Real::from_rational(&squared, precision)?;
                if index != 0 && !coupling_squared.is_positive() {
                    return Err(GaussianRuleError::InsufficientPrecision);
                }
                Ok(Row {
                    diagonal: Real::from_rational(&diagonal, precision)?,
                    coupling: coupling_squared.sqrt()?,
                    coupling_squared,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let one = Real::one(precision);
        let two = one.checked_add(&one)?;
        Ok(Self {
            rows,
            one,
            two,
            negative_pivot: binary_step(precision, 0)?.negated(),
            tolerance: binary_step(precision, 4)?,
        })
    }

    fn bounds(&self) -> Result<(Real, Real), HighPrecisionError> {
        let mut radius = Real::zero(self.one.precision());
        for (index, row) in self.rows.iter().enumerate() {
            let mut extent = row.diagonal.abs().checked_add(&row.coupling)?;
            if let Some(next) = self.rows.get(index + 1) {
                extent = extent.checked_add(&next.coupling)?;
            }
            if extent.compare(&radius)? == Ordering::Greater {
                radius = extent;
            }
        }
        let outer = radius.checked_add(&self.one)?;
        Ok((outer.negated(), outer))
    }

    fn eigenvalue(&self, index: usize, bounds: &(Real, Real)) -> Result<Real, HighPrecisionError> {
        if self.rows.len() == 1 {
            return Ok(self.rows[0].diagonal.clone());
        }
        let (mut lower, mut upper) = bounds.clone();
        let (mut low_count, mut high_count) = (0, self.rows.len());
        let mut probe = self.midpoint(&lower, &upper)?;
        let local_width = Real::from_rational(&rational(1, 16), self.one.precision())?;
        let limit = self.one.precision().bits() as usize + MAX_NUMERIC_MAGNITUDE_BITS as usize + 64;
        for _ in 0..limit {
            let width = upper.checked_sub(&lower)?;
            if width.compare(&self.tolerance)? != Ordering::Greater {
                return self.midpoint(&lower, &upper);
            }
            let mut newton = None;
            if low_count == index
                && high_count == index + 1
                && width.compare(&local_width)? != Ordering::Greater
            {
                let evaluation = self.evaluate(&probe)?;
                if !evaluation.derivative.is_zero() {
                    let step = evaluation.polynomial.checked_div(&evaluation.derivative)?;
                    let candidate = probe.checked_sub(&step)?;
                    if strictly_between(&candidate, &lower, &upper)? {
                        if step.abs().compare(&self.tolerance)? != Ordering::Greater {
                            return Ok(candidate);
                        }
                        newton = Some(candidate);
                    }
                }
            }

            let count = self.sturm_count(&probe)?;
            if count <= index {
                lower = probe;
                low_count = count;
            } else {
                upper = probe;
                high_count = count;
            }
            probe = match newton {
                Some(candidate) if strictly_between(&candidate, &lower, &upper)? => candidate,
                _ => self.midpoint(&lower, &upper)?,
            };
        }
        Err(HighPrecisionError::ResourceLimit {
            resource: "Gaussian tridiagonal eigensolve",
            limit,
        })
    }

    fn midpoint(&self, lower: &Real, upper: &Real) -> Result<Real, HighPrecisionError> {
        lower.checked_add(upper)?.checked_div(&self.two)
    }

    fn sturm_count(&self, node: &Real) -> Result<usize, HighPrecisionError> {
        let mut negatives = 0;
        let mut pivot = self.one.clone();
        for row in &self.rows {
            pivot = row
                .diagonal
                .checked_sub(node)?
                .checked_sub(&row.coupling_squared.checked_div(&pivot)?)?;
            // Use the negative-sided limit at a zero LDL pivot (count eigenvalues <= node).
            if pivot.is_zero() {
                pivot = self.negative_pivot.clone();
            }
            negatives += usize::from(pivot.is_negative());
        }
        Ok(negatives)
    }

    fn evaluate(&self, node: &Real) -> Result<Evaluation, HighPrecisionError> {
        let zero = Real::zero(self.one.precision());
        let mut previous = zero.clone();
        let mut current = self.one.clone();
        let mut previous_derivative = zero.clone();
        let mut derivative = zero.clone();
        let mut norm = zero;
        for (index, row) in self.rows.iter().enumerate() {
            norm = norm.checked_add(&current.checked_mul(&current)?)?;
            let offset = node.checked_sub(&row.diagonal)?;
            let mut next = offset
                .checked_mul(&current)?
                .checked_sub(&row.coupling.checked_mul(&previous)?)?;
            let mut next_derivative = offset
                .checked_mul(&derivative)?
                .checked_add(&current)?
                .checked_sub(&row.coupling.checked_mul(&previous_derivative)?)?;
            if let Some(next_row) = self.rows.get(index + 1) {
                next = next.checked_div(&next_row.coupling)?;
                next_derivative = next_derivative.checked_div(&next_row.coupling)?;
            }
            (previous, current) = (current, next);
            (previous_derivative, derivative) = (derivative, next_derivative);
        }
        Ok(Evaluation {
            polynomial: current,
            derivative,
            norm,
        })
    }
}

fn strictly_between(value: &Real, lower: &Real, upper: &Real) -> Result<bool, HighPrecisionError> {
    Ok(value.compare(lower)? == Ordering::Greater && value.compare(upper)? == Ordering::Less)
}
