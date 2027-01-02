//! Exact symbolic residuals, dispersion relations, and constitutive laws for continuum physics.
#![warn(unused_crate_dependencies)]

pub mod elasticity;
pub mod fluids;
pub mod integrable_pde;
pub mod plasma;

mod symbolic;

pub use symbolic::NormalizationError;

use symrs::math::diffeq::pde::{PdeAnalysisError, curvilinear::ChartPde};
use symrs_core::Expr;
use symrs_diffgeom::MetricTensor;

/// Heat or scalar diffusion on a stationary orthogonal spatial metric.
pub fn metric_diffusion_residual(
    metric: &MetricTensor,
    scales: Vec<Expr>,
    time: symrs::Symbol,
    diffusivity: Expr,
    field: &Expr,
) -> Result<Expr, PdeAnalysisError> {
    let chart = metric.orthogonal_chart(scales)?;
    chart.residual(&ChartPde::Diffusion { time, diffusivity }, field)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::Symbol;
    use symrs_diffgeom::Chart;

    #[test]
    fn polar_diffusion_includes_the_radial_volume_term() {
        let r = Expr::symbol("r");
        let r2 = Expr::pow(r.clone(), 2).unwrap();
        let metric = MetricTensor::new(
            Chart::new(["r", "phi"].map(Symbol::new).into()).unwrap(),
            vec![vec![1.into(), 0.into()], vec![0.into(), r2.clone()]],
        )
        .unwrap();
        let profile = r2 + Expr::integer(8) * Expr::symbol("t");
        let residual = metric_diffusion_residual(
            &metric,
            vec![1.into(), r],
            Symbol::new("t"),
            2.into(),
            &profile,
        )
        .unwrap();
        assert_eq!(residual.without_conditions(), Expr::integer(0));
    }
}
