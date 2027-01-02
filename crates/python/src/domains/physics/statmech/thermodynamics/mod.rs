//! Python interface to exact chemical thermodynamics and certified phase stability.

use pyo3::prelude::*;
use symrs::math::ball::RealBall;
use symrs_statmech::thermodynamics::phase_stability as phase;

mod activity;
mod eos;
mod phase_stability;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<TpdLimits>()?;
    eos::register(module)?;
    activity::register(module)?;
    phase_stability::register(module)
}

/// Work and precision limits for certified tangent-plane stability.
#[pyclass(frozen, module = "symrs.statmech.thermodynamics")]
struct TpdLimits(phase::TpdLimits);

crate::support::py_limits! {
    TpdLimits(phase::TpdLimits);
    builders {
        precision_bits: u32 => with_precision_bits,
        max_cells: usize => with_max_cells,
        max_depth: usize => with_max_depth,
        max_components: usize => with_max_components,
    }
}

#[pymethods]
impl TpdLimits {
    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

fn interval_text(ball: &RealBall) -> String {
    format!("[{}, {}]", ball.lower(), ball.upper())
}
