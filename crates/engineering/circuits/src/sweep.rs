//! Ordered binary64 frequency and parameter sweeps of exact rational responses.

use std::f64::consts::{PI, TAU};

use symrs_algebra::RationalFunction;
use symrs_core::Symbol;
use symrs_sparse_ad::ad::{SparseBatchError, SparseMatrix};
use thiserror::Error;

use crate::{SensitivityError, sensitivity::Quadrature};

/// Linear magnitude and principal phase at one point of a frequency sweep.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodePoint {
    pub magnitude: f64,
    /// `None` at a response zero, where no phase is defined.
    pub phase_radians: Option<f64>,
}

/// Invalid sweep inputs or an undefined frequency response.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SweepError {
    #[error(transparent)]
    Frequency(#[from] SensitivityError),
    #[error(transparent)]
    Batch(#[from] SparseBatchError),
    #[error("zero frequency response denominator at point {point}")]
    Pole { point: usize },
    #[error("nonfinite frequency sweep input or result at point {point}")]
    NonFinite { point: usize },
}

/// Evaluate `H(jω)` on paired angular-frequency and parameter columns.
///
/// Each variable has one equally long column. Results preserve point order;
/// large batches use the shared Rayon evaluator. With no variables a constant
/// response produces one point. As for [`crate::BodeSensitivity`], the domain
/// is that of the reduced rational function, not a pre-cancellation expression.
/// Numerator and denominator quadratures are evaluated separately so poles
/// remain detectable without removing any expression guards.
///
/// # Errors
/// Returns an error for a frequency symbol already in use, invalid bindings,
/// batch limits, a zero denominator, or nonfinite inputs or results.
pub fn bode_sweep(
    response: &RationalFunction,
    laplace: &Symbol,
    angular_frequency: &Symbol,
    variables: &[Symbol],
    columns: &[&[f64]],
) -> Result<Vec<BodePoint>, SweepError> {
    let [num, den] = Quadrature::from_response(response, laplace, angular_frequency)?;
    let outputs = SparseMatrix::column(vec![num.real, num.imaginary, den.real, den.imaginary])
        .expect("four scalar outputs fit the sparse dimension and entry limits");
    let values = outputs.eval_batch_columns_f64(variables, columns)?;
    (0..values[0].len())
        .map(|point| {
            if columns.iter().any(|column| !column[point].is_finite()) {
                return Err(SweepError::NonFinite { point });
            }
            let (a, b) = (values[0][point], values[1][point]);
            let (c, d) = (values[2][point], values[3][point]);
            let denominator = c.hypot(d);
            if denominator == 0.0 {
                return Err(SweepError::Pole { point });
            }
            let numerator = a.hypot(b);
            let magnitude = numerator / denominator;
            if !denominator.is_finite() || !magnitude.is_finite() {
                return Err(SweepError::NonFinite { point });
            }
            let phase_radians = (numerator != 0.0).then(|| {
                let phase = b.atan2(a) - d.atan2(c);
                if phase > PI {
                    phase - TAU
                } else if phase <= -PI {
                    phase + TAU
                } else {
                    phase
                }
            });
            Ok(BodePoint {
                magnitude,
                phase_radians,
            })
        })
        .collect()
}
