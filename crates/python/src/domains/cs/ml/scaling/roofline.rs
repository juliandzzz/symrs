//! Exact FLOP, HBM, wire-traffic, and ideal-overlap estimates.

use std::num::NonZeroU64;

use pyo3::prelude::*;
use symrs_ml::scaling::roofline::{
    KernelWork, PipelineTraffic, Rates, RingTraffic, Roofline, ServiceTimes, TrainingCosts,
    TrainingRun, Work,
};

use crate::coerce::Scalar;
use crate::core::PyExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTrainingRun>()?;
    module.add_class::<PyTrainingCosts>()?;
    module.add_class::<PyRates>()?;
    module.add_class::<PyWork>()?;
    module.add_class::<PyKernelWork>()?;
    module.add_class::<PyRingTraffic>()?;
    module.add_class::<PyPipelineTraffic>()?;
    module.add_class::<PyServiceTimes>()?;
    module.add_class::<PyRoofline>()
}

/// `model = (layers, hidden, feed_forward, heads)`;
/// `batch = (sequence, microbatch_size, microbatches)`.
#[pyclass(frozen, name = "TrainingRun", module = "symrs.ml.scaling")]
struct PyTrainingRun(TrainingRun);

#[pymethods]
impl PyTrainingRun {
    #[new]
    #[pyo3(signature = (model, batch, bytes_per_element, *, tensor_parallel=1, pipeline_parallel=1, sequence_parallel=false))]
    fn new(
        model: (Scalar, Scalar, Scalar, Scalar),
        batch: (Scalar, Scalar, Scalar),
        bytes_per_element: Scalar,
        tensor_parallel: u64,
        pipeline_parallel: u64,
        sequence_parallel: bool,
    ) -> PyResult<Self> {
        let (layers, hidden, feed_forward, heads) = model;
        let (sequence, microbatch_size, microbatches) = batch;
        Ok(Self(TrainingRun {
            layers: layers.0,
            hidden: hidden.0,
            feed_forward: feed_forward.0,
            heads: heads.0,
            sequence: sequence.0,
            microbatch_size: microbatch_size.0,
            microbatches: microbatches.0,
            bytes_per_element: bytes_per_element.0,
            tensor_parallel: NonZeroU64::new(tensor_parallel)
                .ok_or_else(|| symrs_error("tensor_parallel must be positive"))?,
            pipeline_parallel: NonZeroU64::new(pipeline_parallel)
                .ok_or_else(|| symrs_error("pipeline_parallel must be positive"))?,
            sequence_parallel,
        }))
    }

    fn costs(&self, py: Python<'_>) -> PyResult<PyTrainingCosts> {
        py.detach(|| self.0.costs())
            .map(PyTrainingCosts)
            .map_err(symrs_error)
    }
}

/// Rates per rank: FLOP/s compute, aggregate HBM bytes/s, and per-direction network bytes/s.
#[pyclass(frozen, name = "Rates", module = "symrs.ml.scaling")]
struct PyRates(Rates);

#[pymethods]
impl PyRates {
    #[new]
    fn new(compute: Scalar, hbm: Scalar, network: Scalar) -> Self {
        Self(Rates {
            compute: compute.0,
            hbm: hbm.0,
            network: network.0,
        })
    }
}

#[pyclass(frozen, name = "TrainingCosts", module = "symrs.ml.scaling")]
struct PyTrainingCosts(TrainingCosts);

#[pymethods]
impl PyTrainingCosts {
    /// Work per microbatch for one TP lane at the given zero-based stage.
    fn rank_microbatch(&self, py: Python<'_>, stage: u64) -> PyResult<PyWork> {
        py.detach(|| self.0.rank_microbatch(stage))
            .map(PyWork)
            .map_err(symrs_error)
    }

    /// Work over all ranks and microbatches in one training replica.
    fn global_step(&self, py: Python<'_>) -> PyWork {
        PyWork(py.detach(|| self.0.global_step()))
    }

    /// Evaluates the paced, ideal-overlap model, not an attainable runtime guarantee.
    fn ideal_overlap(&self, py: Python<'_>, rates: &PyRates) -> PyResult<PyRoofline> {
        py.detach(|| self.0.ideal_overlap(&rates.0))
            .map(PyRoofline)
            .map_err(symrs_error)
    }
}

#[pyclass(frozen, name = "Work", module = "symrs.ml.scaling")]
struct PyWork(Work);

#[pymethods]
impl PyWork {
    #[getter]
    fn forward(&self) -> PyKernelWork {
        (&self.0.forward).into()
    }

    #[getter]
    fn backward(&self) -> PyKernelWork {
        (&self.0.backward).into()
    }

    #[getter]
    fn tensor_per_phase(&self) -> PyRingTraffic {
        (&self.0.tensor_per_phase).into()
    }

    #[getter]
    fn pipeline_forward(&self) -> PyPipelineTraffic {
        (&self.0.pipeline_forward).into()
    }

    #[getter]
    fn pipeline_backward(&self) -> PyPipelineTraffic {
        (&self.0.pipeline_backward).into()
    }
}

#[pyclass(frozen, get_all, name = "KernelWork", module = "symrs.ml.scaling")]
struct PyKernelWork {
    flops: PyExpr,
    hbm_read_bytes: PyExpr,
    hbm_write_bytes: PyExpr,
}

impl From<&KernelWork> for PyKernelWork {
    fn from(value: &KernelWork) -> Self {
        Self {
            flops: PyExpr::from_expr(value.flops.clone()),
            hbm_read_bytes: PyExpr::from_expr(value.hbm_read_bytes.clone()),
            hbm_write_bytes: PyExpr::from_expr(value.hbm_write_bytes.clone()),
        }
    }
}

#[pyclass(frozen, get_all, name = "RingTraffic", module = "symrs.ml.scaling")]
struct PyRingTraffic {
    all_reduce_calls: PyExpr,
    all_gather_calls: PyExpr,
    reduce_scatter_calls: PyExpr,
    rounds: PyExpr,
    bytes_per_direction: PyExpr,
}

impl From<&RingTraffic> for PyRingTraffic {
    fn from(value: &RingTraffic) -> Self {
        Self {
            all_reduce_calls: PyExpr::from_expr(value.all_reduce_calls.clone()),
            all_gather_calls: PyExpr::from_expr(value.all_gather_calls.clone()),
            reduce_scatter_calls: PyExpr::from_expr(value.reduce_scatter_calls.clone()),
            rounds: PyExpr::from_expr(value.rounds.clone()),
            bytes_per_direction: PyExpr::from_expr(value.bytes_per_direction.clone()),
        }
    }
}

#[pyclass(frozen, get_all, name = "PipelineTraffic", module = "symrs.ml.scaling")]
struct PyPipelineTraffic {
    sends: PyExpr,
    receives: PyExpr,
    sent_bytes: PyExpr,
    received_bytes: PyExpr,
}

impl From<&PipelineTraffic> for PyPipelineTraffic {
    fn from(value: &PipelineTraffic) -> Self {
        Self {
            sends: PyExpr::from_expr(value.sends.clone()),
            receives: PyExpr::from_expr(value.receives.clone()),
            sent_bytes: PyExpr::from_expr(value.sent_bytes.clone()),
            received_bytes: PyExpr::from_expr(value.received_bytes.clone()),
        }
    }
}

#[pyclass(frozen, get_all, name = "ServiceTimes", module = "symrs.ml.scaling")]
struct PyServiceTimes {
    compute: PyExpr,
    hbm: PyExpr,
    network: PyExpr,
}

impl From<&ServiceTimes> for PyServiceTimes {
    fn from(value: &ServiceTimes) -> Self {
        Self {
            compute: PyExpr::from_expr(value.compute.clone()),
            hbm: PyExpr::from_expr(value.hbm.clone()),
            network: PyExpr::from_expr(value.network.clone()),
        }
    }
}

#[pyclass(frozen, name = "Roofline", module = "symrs.ml.scaling")]
struct PyRoofline(Roofline);

#[pymethods]
impl PyRoofline {
    #[getter]
    fn forward(&self) -> PyServiceTimes {
        (&self.0.forward).into()
    }

    #[getter]
    fn backward(&self) -> PyServiceTimes {
        (&self.0.backward).into()
    }

    #[getter]
    fn bubble_fraction(&self) -> PyExpr {
        PyExpr::from_expr(self.0.bubble_fraction.clone())
    }

    #[getter]
    fn step_seconds(&self) -> PyExpr {
        PyExpr::from_expr(self.0.step_seconds.clone())
    }
}
