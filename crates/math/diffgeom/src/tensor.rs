//! Exact tensor components in a coordinate basis.

use rayon::prelude::*;
use symrs::{Expr, Symbol};

use crate::GeometryError;
use crate::chart::Chart;
use crate::scalar::{check_expression, is_zero, negate, normalize, partial};

const MAX_RANK: usize = 12;
const MAX_COMPONENTS: usize = 131_072;
const MAX_DERIVATIVE_WORK: usize = 2_000_000;
const PARALLEL_COMPONENTS: usize = 1_024;

/// A dense coordinate tensor of variance (p, q). Upper slots precede lower
/// slots, and the final slot varies fastest in row-major component order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CoordinateTensor {
    chart: Chart,
    upper: usize,
    lower: usize,
    components: Vec<Expr>,
}

impl CoordinateTensor {
    pub fn from_components(
        chart: Chart,
        upper: usize,
        lower: usize,
        components: Vec<Expr>,
    ) -> Result<Self, GeometryError> {
        let (_, expected) = layout(chart.dimension(), upper, lower)?;
        if components.len() != expected {
            return Err(GeometryError::Shape {
                expected,
                actual: components.len(),
            });
        }
        let components = components
            .into_iter()
            .map(normalize)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            chart,
            upper,
            lower,
            components,
        })
    }

    /// Builds all components by evaluating a function of the ordered slot indices.
    /// The callback may run concurrently on larger tensors.
    pub fn from_fn(
        chart: Chart,
        upper: usize,
        lower: usize,
        function: impl Fn(&[usize]) -> Expr + Sync,
    ) -> Result<Self, GeometryError> {
        Self::try_from_fn(chart, upper, lower, |indices| normalize(function(indices)))
    }

    pub fn vector(chart: Chart, components: Vec<Expr>) -> Result<Self, GeometryError> {
        Self::from_components(chart, 1, 0, components)
    }

    pub fn chart(&self) -> &Chart {
        &self.chart
    }

    pub fn variance(&self) -> (usize, usize) {
        (self.upper, self.lower)
    }

    pub fn component(&self, indices: &[usize]) -> Result<&Expr, GeometryError> {
        let expected = self.upper + self.lower;
        if indices.len() != expected {
            return Err(GeometryError::Rank {
                expected,
                actual: indices.len(),
            });
        }
        for &index in indices {
            self.chart.coordinate(index)?;
        }
        Ok(self.at(indices))
    }

    /// Tests whether every component has exact zero value on its domain.
    pub fn is_zero(&self) -> bool {
        self.components.iter().all(is_zero)
    }

    /// The coordinate Lie derivative along a contravariant vector field.
    pub fn lie_derivative(&self, vector: &Self) -> Result<Self, GeometryError> {
        vector.require_vector_on(&self.chart)?;
        let chart = &self.chart;
        let dim = chart.dimension();
        let rank = self.upper + self.lower;
        self.check_derivative_work(dim * (rank + 1))?;
        let jacobian = Self::try_from_fn(chart.clone(), 1, 1, |indices| {
            partial(vector.at(&indices[..1]), &chart.coordinates()[indices[1]])
        })?;
        Self::try_from_fn(chart.clone(), self.upper, self.lower, |indices| {
            let mut terms = Vec::new();
            for (axis, coordinate) in chart.coordinates().iter().enumerate() {
                let velocity = vector.at(&[axis]);
                if !is_zero(velocity) {
                    terms.push(Expr::mul([
                        velocity.clone(),
                        self.partial_at(indices, coordinate)?,
                    ]));
                }
            }
            let mut replaced = indices.to_vec();
            for (slot, &index) in indices.iter().enumerate() {
                for axis in 0..dim {
                    replaced[slot] = axis;
                    let upper = slot < self.upper;
                    let jac = if upper {
                        jacobian.at(&[index, axis])
                    } else {
                        jacobian.at(&[axis, index])
                    };
                    let term = Expr::mul([jac.clone(), self.at(&replaced).clone()]);
                    terms.push(if upper { negate(term) } else { term });
                }
                replaced[slot] = index;
            }
            normalize(Expr::add(terms))
        })
    }

    pub(crate) fn try_from_fn(
        chart: Chart,
        upper: usize,
        lower: usize,
        function: impl Fn(&[usize]) -> Result<Expr, GeometryError> + Sync,
    ) -> Result<Self, GeometryError> {
        let (rank, count) = layout(chart.dimension(), upper, lower)?;
        let fill = |offset| function(&unravel(offset, chart.dimension(), rank));
        let components = if count >= PARALLEL_COMPONENTS {
            (0..count)
                .into_par_iter()
                .map(fill)
                .collect::<Vec<_>>()
                .into_iter()
                .collect::<Result<_, _>>()?
        } else {
            (0..count).map(fill).collect::<Result<_, _>>()?
        };
        Ok(Self {
            chart,
            upper,
            lower,
            components,
        })
    }

    pub(crate) fn try_map_components(
        &self,
        f: impl Fn(&[usize], &Expr) -> Result<Expr, GeometryError> + Sync,
    ) -> Result<Self, GeometryError> {
        let (upper, lower) = self.variance();
        Self::try_from_fn(self.chart.clone(), upper, lower, |indices| {
            f(indices, self.at(indices))
        })
    }

    pub(crate) fn at(&self, indices: &[usize]) -> &Expr {
        let n = self.chart.dimension();
        &self.components[indices.iter().fold(0, |offset, &index| offset * n + index)]
    }

    pub(crate) fn partial_at(
        &self,
        indices: &[usize],
        coordinate: &Symbol,
    ) -> Result<Expr, GeometryError> {
        partial(self.at(indices), coordinate)
    }

    pub(crate) fn check_derivative_work(
        &self,
        work_per_component: usize,
    ) -> Result<(), GeometryError> {
        if self.components.len().saturating_mul(work_per_component) > MAX_DERIVATIVE_WORK {
            return Err(GeometryError::Limit {
                resource: "coordinate tensor derivative terms",
                limit: MAX_DERIVATIVE_WORK,
            });
        }
        Ok(())
    }

    pub(crate) fn require_vector_on(&self, chart: &Chart) -> Result<(), GeometryError> {
        self.require_chart(chart)?;
        if self.variance() != (1, 0) {
            return Err(GeometryError::Variance {
                expected_upper: 1,
                expected_lower: 0,
                actual_upper: self.upper,
                actual_lower: self.lower,
            });
        }
        Ok(())
    }

    pub(crate) fn require_chart(&self, chart: &Chart) -> Result<(), GeometryError> {
        if &self.chart != chart {
            return Err(GeometryError::ChartMismatch);
        }
        Ok(())
    }
}

fn layout(dimension: usize, upper: usize, lower: usize) -> Result<(usize, usize), GeometryError> {
    let rank = upper.saturating_add(lower);
    if rank > MAX_RANK {
        return Err(GeometryError::Limit {
            resource: "coordinate tensor rank",
            limit: MAX_RANK,
        });
    }
    let count = dimension.pow(rank as u32);
    if count > MAX_COMPONENTS {
        return Err(GeometryError::Limit {
            resource: "coordinate tensor components",
            limit: MAX_COMPONENTS,
        });
    }
    Ok((rank, count))
}

fn unravel(mut offset: usize, dimension: usize, rank: usize) -> Vec<usize> {
    let mut indices = vec![0; rank];
    for index in indices.iter_mut().rev() {
        *index = offset % dimension;
        offset /= dimension;
    }
    indices
}

pub(crate) fn check_vector_values(dimension: usize, values: &[Expr]) -> Result<(), GeometryError> {
    if values.len() != dimension {
        return Err(GeometryError::Shape {
            expected: dimension,
            actual: values.len(),
        });
    }
    for value in values {
        check_expression(value)?;
    }
    Ok(())
}
