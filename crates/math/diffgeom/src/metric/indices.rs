//! The covariant and inverse metric in coordinate tensor form.

use super::MetricTensor;
use crate::tensor::{IndexMetric, sealed};
use crate::{CoordinateTensor, GeometryError};

impl sealed::Sealed for MetricTensor {}

impl IndexMetric for MetricTensor {
    fn covariant_tensor(&self) -> Result<CoordinateTensor, GeometryError> {
        MetricTensor::covariant_tensor(self)
    }

    fn contravariant_tensor(&self) -> Result<CoordinateTensor, GeometryError> {
        self.tensor_from_fn(2, 0, |ij| self.inverse_component(ij[0], ij[1]))
    }
}
