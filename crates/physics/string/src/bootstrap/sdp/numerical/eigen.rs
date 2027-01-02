//! Gershgorin lower bound and Rayleigh cut direction for Gram separation.

use symrs_algebra::linear::{MatrixViewMut, numeric::HermitianEigen};

pub(super) struct Spectrum {
    pub(super) lower: f64,
    pub(super) direction: Vec<f64>,
    pub(super) rayleigh: f64,
}

pub(super) fn probe(matrix: &[f64], order: usize, tolerance: f64) -> Option<Spectrum> {
    let scale = matrix.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let scale = if scale > 0.0 { scale } else { 1.0 };
    let mut work: Vec<_> = matrix.iter().map(|x| x / scale).collect();
    let threshold = (tolerance / (8.0 * order as f64) / scale).min(f64::MAX);
    let eigen = HermitianEigen::factor_with_tolerance(
        MatrixViewMut::new(order, order, &mut work).ok()?,
        threshold,
    )
    .ok()?;
    let lower = work
        .chunks_exact(order)
        .enumerate()
        .map(|(i, row)| {
            let radius: f64 = row
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, x)| x.abs())
                .sum();
            row[i] - radius
        })
        .fold(f64::INFINITY, f64::min)
        * scale;
    let direction: Vec<_> = (0..order).map(|i| eigen.vectors[(i, 0)]).collect();
    let rayleigh = matrix
        .chunks_exact(order)
        .zip(&direction)
        .map(|(row, v)| {
            v * row
                .iter()
                .zip(&direction)
                .map(|(a, w)| (a / scale) * w)
                .sum::<f64>()
        })
        .sum::<f64>()
        * scale;
    (lower.is_finite() && rayleigh.is_finite()).then_some(Spectrum {
        lower,
        direction,
        rayleigh,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separation_distinguishes_the_lower_bound_from_the_cut() {
        let gram = [0.0, 0.001, 0.001, -1.0];
        let coarse = probe(&gram, 2, 0.1).unwrap();
        assert!(coarse.lower < coarse.rayleigh);
        assert_eq!(coarse.direction, [0.0, 1.0]);
        let fine = probe(&gram, 2, 1e-12).unwrap();
        assert!(fine.rayleigh < coarse.rayleigh);
        assert!((fine.lower - fine.rayleigh).abs() < 1e-14);
    }
}
