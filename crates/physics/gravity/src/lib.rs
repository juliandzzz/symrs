//! Exact perturbation theory and few-body gravity in geometrized units (`G = c = 1`,
//! except where a coupling is explicitly supplied). Domain guards belong to the
//! underlying symbolic expressions; mode and normalization conventions are documented
//! at each physics entry point.

pub mod bhpt;
pub mod cosmology;
pub mod pn_eft;

use symrs::math::diffeq::pde::{PdeAnalysisError, curvilinear::ChartPde};
use symrs_core::Expr;
use symrs_diffgeom::MetricTensor;

/// Massless scalar wave residual on the ultrastatic product `-dt² + g`.
pub fn ultrastatic_wave_residual(
    metric: &MetricTensor,
    scales: Vec<Expr>,
    time: symrs::Symbol,
    field: &Expr,
) -> Result<Expr, PdeAnalysisError> {
    let chart = metric.orthogonal_chart(scales)?;
    chart.residual(
        &ChartPde::Wave {
            time,
            speed: Expr::integer(1),
        },
        field,
    )
}

/// Coefficients of `a(x) y″ + b(x) y′ + c(x) y = 0`, without dividing through
/// by the leading coefficient (so a singular point is still recognizable).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecondOrderOde {
    pub second: Expr,
    pub first: Expr,
    pub value: Expr,
}

impl SecondOrderOde {
    /// Left-hand side evaluated on the value, slope and curvature of a trial field.
    pub fn residual(&self, value: &Expr, first: &Expr, second: &Expr) -> Expr {
        &self.second * second + &self.first * first + &self.value * value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::Symbol;
    use symrs_diffgeom::Chart;

    #[test]
    fn ultrastatic_cartesian_wave_has_zero_residual() {
        let axes = ["x", "y", "z"].map(Symbol::new);
        let metric = MetricTensor::new(
            Chart::new(axes.into()).unwrap(),
            vec![
                vec![1.into(), 0.into(), 0.into()],
                vec![0.into(), 1.into(), 0.into()],
                vec![0.into(), 0.into(), 1.into()],
            ],
        )
        .unwrap();
        let wave = Expr::pow(Expr::symbol("t") - Expr::symbol("x"), 4).unwrap();
        let residual =
            ultrastatic_wave_residual(&metric, vec![1.into(); 3], Symbol::new("t"), &wave).unwrap();
        assert_eq!(residual, Expr::integer(0));
    }
}
