//! Python interface to exact chemical thermodynamics and certified phase stability.

use pyo3::prelude::*;
use symrs::ball::RealBall;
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

#[pymethods]
impl TpdLimits {
    #[new]
    #[pyo3(signature = (*, precision_bits=None, max_cells=None, max_depth=None, max_components=None))]
    fn new(
        precision_bits: Option<u32>,
        max_cells: Option<usize>,
        max_depth: Option<usize>,
        max_components: Option<usize>,
    ) -> Self {
        let mut limits = phase::TpdLimits::default();
        if let Some(value) = precision_bits {
            limits = limits.with_precision_bits(value);
        }
        if let Some(value) = max_cells {
            limits = limits.with_max_cells(value);
        }
        if let Some(value) = max_depth {
            limits = limits.with_max_depth(value);
        }
        if let Some(value) = max_components {
            limits = limits.with_max_components(value);
        }
        Self(limits)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

fn interval_text(ball: &RealBall) -> String {
    format!("[{}, {}]", ball.lower(), ball.upper())
}
