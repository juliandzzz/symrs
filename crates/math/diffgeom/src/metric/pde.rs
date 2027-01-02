//! Certified handoff from a coordinate metric to the scalar PDE operator.

use symrs::math::diffeq::pde::{PdeAnalysisError, curvilinear::OrthogonalChart};
use symrs::math::{PredicateDecision, exact_equal};
use symrs::{Expr, check_cancelled};

use super::MetricTensor;

impl MetricTensor {
    /// Converts a Riemannian orthogonal metric on its regular locus.
    /// The caller chooses smooth signed roots of the diagonal entries, avoiding
    /// a spurious absolute value (e.g. `sqrt(r²)` on a cylindrical patch).
    /// This rejects a non-diagonal metric rather than discarding cross terms.
    pub fn orthogonal_chart(
        &self,
        mut scales: Vec<Expr>,
    ) -> Result<OrthogonalChart, PdeAnalysisError> {
        if scales.len() != self.dimension() {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        for (row, column, value) in self.metric.iter_stored() {
            check_cancelled()?;
            let expected = if row == column {
                Expr::pow(scales[row].clone(), 2)?
            } else {
                Expr::integer(0)
            };
            if exact_equal(value, &expected) != PredicateDecision::True {
                return Err(PdeAnalysisError::VerificationFailed(
                    "metric must equal diag(h_i²)",
                ));
            }
        }
        for scale in &mut scales {
            *scale = scale
                .clone()
                .with_conditions(self.domain_conditions().iter().cloned());
        }
        OrthogonalChart::new(self.chart.coordinates().to_vec(), scales)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Chart;
    use symrs::Symbol;

    #[test]
    fn metric_to_polar_laplacian_rejects_bad_roots_and_cross_terms() {
        let chart = Chart::new(vec![Symbol::new("r"), Symbol::new("theta")]).unwrap();
        let r = Expr::symbol("r");
        let square = Expr::pow(r.clone(), 2).unwrap();
        let polar = MetricTensor::new(
            chart.clone(),
            vec![vec![1.into(), 0.into()], vec![0.into(), square.clone()]],
        )
        .unwrap();
        let pde = polar.orthogonal_chart(vec![1.into(), r]).unwrap();
        let laplacian = pde.laplace_beltrami(&square).unwrap();
        assert_eq!(
            exact_equal(&laplacian, &Expr::integer(4)),
            PredicateDecision::True
        );
        assert!(polar.orthogonal_chart(vec![1.into(), 1.into()]).is_err());
        let oblique = MetricTensor::new(
            chart,
            vec![vec![1.into(), 1.into()], vec![1.into(), 4.into()]],
        )
        .unwrap();
        assert!(oblique.orthogonal_chart(vec![1.into(), 2.into()]).is_err());
    }
}
