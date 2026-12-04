//! Arnowitt–Deser–Misner decomposition on spacelike coordinate slices.

use num_rational::BigRational;
use symrs::{
    DomainCondition, Expr, PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, Symbol,
    is_exact_positive,
};
use thiserror::Error;

use crate::metric::determinant;
use crate::scalar::{negate, normalize, partial, scale};
use crate::{CoordinateTensor, GeometryError, MetricTensor, Signature};

/// ADM data on the regular part of a coordinate foliation.
///
/// The spatial metric is positive definite in either spacetime signature convention.
/// The shift satisfies ∂ₜ = N n + β with n oriented toward increasing t, and
/// K = (ℒ_β γ − ∂ₜγ)/(2N). In 1+1 dimensions, where inertia (1, 1) does not
/// distinguish conventions, only the time-negative convention is supported.
#[derive(Clone, Debug)]
pub struct AdmDecomposition {
    time_index: usize,
    spatial_indices: Vec<usize>,
    lapse: Expr,
    shift: CoordinateTensor,
    spatial_metric: MetricTensor,
    extrinsic_curvature: CoordinateTensor,
}

/// An inadmissible ADM foliation or an error computing its tensors.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum AdmError {
    #[error("ADM decomposition requires at least one spatial coordinate")]
    NoSpatialCoordinates,
    #[error(
        "ADM decomposition requires Lorentzian inertia, got {positive} positive and {negative} negative directions"
    )]
    NonLorentzian { positive: usize, negative: usize },
    #[error("the selected constant-coordinate slices are not spacelike")]
    NonSpacelikeSlice,
    #[error(transparent)]
    Geometry(#[from] GeometryError),
}

impl AdmDecomposition {
    /// Uses `time_index` as the time coordinate, keeping the other axes in chart order.
    ///
    /// The spacetime signature must be known exactly or declared on the chosen
    /// metric domain. A proven non-spacelike slice is rejected; when the normal
    /// sign is undecidable, the result requires strictly positive lapse squared.
    pub fn new(metric: &MetricTensor, time_index: usize) -> Result<Self, AdmError> {
        let time = metric.coordinate(time_index)?;
        let spatial_indices: Vec<_> = (0..metric.dimension())
            .filter(|&axis| axis != time_index)
            .collect();
        if spatial_indices.is_empty() {
            return Err(AdmError::NoSpatialCoordinates);
        }
        let signature = metric.signature()?;
        let sign = if signature.negative() == 1 {
            1
        } else if signature.positive() == 1 {
            -1
        } else {
            return Err(AdmError::NonLorentzian {
                positive: signature.positive(),
                negative: signature.negative(),
            });
        };
        let spatial_metric = spatial_metric(metric, &spatial_indices, sign)?;
        let (lapse, shift) =
            lapse_and_shift(metric, &spatial_metric, time_index, &spatial_indices, sign)?;
        let extrinsic_curvature = extrinsic_curvature(&spatial_metric, time, &lapse, &shift)?;
        Ok(Self {
            time_index,
            spatial_indices,
            lapse,
            shift,
            spatial_metric,
            extrinsic_curvature,
        })
    }

    pub fn time_index(&self) -> usize {
        self.time_index
    }

    /// Maps each spatial slot to its original spacetime coordinate index.
    pub fn spatial_indices(&self) -> &[usize] {
        &self.spatial_indices
    }

    /// The positive lapse N.
    pub fn lapse(&self) -> &Expr {
        &self.lapse
    }

    /// The contravariant spatial shift βⁱ.
    pub fn shift(&self) -> &CoordinateTensor {
        &self.shift
    }

    /// The positive spatial metric γ. All ADM fields are subject to
    /// [`Self::domain_conditions`], including when used outside this container.
    pub fn spatial_metric(&self) -> &MetricTensor {
        &self.spatial_metric
    }

    /// The covariant extrinsic curvature Kᵢⱼ.
    pub fn extrinsic_curvature(&self) -> &CoordinateTensor {
        &self.extrinsic_curvature
    }

    /// Regular-locus restrictions of both metrics and any unresolved lapse
    /// positivity requirement, represented by the real-positive domain predicate.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        self.lapse.domain_conditions()
    }

    /// The vacuum Hamiltonian residual R(γ) + (tr K)² − KᵢⱼKⁱʲ.
    pub fn hamiltonian_constraint(&self) -> Result<Expr, AdmError> {
        let scalar = self.spatial_metric.ricci_scalar()?;
        if self.extrinsic_curvature.is_zero() {
            return Ok(scalar.with_conditions(self.domain_conditions().iter().cloned()));
        }
        let mixed = self.mixed_curvature()?;
        let n = self.spatial_metric.dimension();
        let trace = trace(&mixed, n)?;
        let squared_norm = Expr::add((0..n).flat_map(|i| {
            let mixed = &mixed;
            (0..n).map(move |j| Expr::mul([mixed.at(&[i, j]).clone(), mixed.at(&[j, i]).clone()]))
        }));
        Ok(normalize(Expr::add([
            scalar,
            Expr::pow(trace, 2).map_err(GeometryError::from)?,
            negate(squared_norm),
        ]))?
        .with_conditions(self.domain_conditions().iter().cloned()))
    }

    /// The covariant vacuum momentum residual DⱼKʲᵢ − Dᵢ(tr K).
    pub fn momentum_constraint(&self) -> Result<CoordinateTensor, AdmError> {
        let spatial = &self.spatial_metric;
        let on_domain =
            |value: Expr| value.with_conditions(self.domain_conditions().iter().cloned());
        if self.extrinsic_curvature.is_zero() {
            return Ok(spatial.tensor_from_fn(0, 1, |_| Ok(on_domain(Expr::integer(0))))?);
        }
        let mixed = self.mixed_curvature()?;
        let trace = trace(&mixed, spatial.dimension())?;
        let divergence = spatial
            .connection()?
            .covariant_divergence(&self.extrinsic_curvature)?;
        Ok(spatial.tensor_from_fn(0, 1, |indices| {
            let gradient = partial(&trace, spatial.coordinate(indices[0])?)?;
            Ok(on_domain(normalize(Expr::add([
                divergence.at(indices).clone(),
                negate(gradient),
            ]))?))
        })?)
    }

    fn mixed_curvature(&self) -> Result<CoordinateTensor, GeometryError> {
        let spatial = &self.spatial_metric;
        spatial.tensor_from_fn(1, 1, |indices| {
            let (i, j) = (indices[0], indices[1]);
            let sum = (0..spatial.dimension())
                .map(|k| {
                    Ok(Expr::mul([
                        spatial.inverse_component(i, k)?,
                        self.extrinsic_curvature.at(&[k, j]).clone(),
                    ]))
                })
                .sum::<Result<Expr, GeometryError>>()?;
            normalize(sum)
        })
    }
}

fn spatial_metric(
    metric: &MetricTensor,
    axes: &[usize],
    sign: i64,
) -> Result<MetricTensor, AdmError> {
    let chart = metric.subchart(axes)?;
    let rows = axes
        .iter()
        .map(|&i| {
            axes.iter()
                .map(|&j| Ok(scale(metric.component(i, j)?, sign, 1)))
                .collect::<Result<Vec<_>, GeometryError>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (i, row) in rows.iter().enumerate() {
        if is_exact_positive(&row[i]) == PredicateDecision::False {
            return Err(AdmError::NonSpacelikeSlice);
        }
    }
    // A definite block has positive leading principal minors, even when exact
    // inertia cannot decide the signs of all its pivots.
    for size in 2..axes.len() {
        let minor: Vec<_> = rows[..size]
            .iter()
            .map(|row| row[..size].to_vec())
            .collect();
        if is_exact_positive(&determinant(&minor)?) == PredicateDecision::False {
            return Err(AdmError::NonSpacelikeSlice);
        }
    }
    MetricTensor::with_signature(chart, rows, Signature::new(axes.len(), 0)).map_err(|error| {
        match error {
            GeometryError::SingularMetric | GeometryError::InvalidSignature => {
                AdmError::NonSpacelikeSlice
            }
            error => error.into(),
        }
    })
}

fn lapse_and_shift(
    metric: &MetricTensor,
    spatial: &MetricTensor,
    time_index: usize,
    axes: &[usize],
    sign: i64,
) -> Result<(Expr, CoordinateTensor), AdmError> {
    let lowered = axes
        .iter()
        .map(|&axis| Ok(scale(metric.component(time_index, axis)?, sign, 1)))
        .collect::<Result<Vec<_>, GeometryError>>()?;
    let raised = (0..axes.len())
        .map(|i| {
            let sum = lowered
                .iter()
                .enumerate()
                .map(|(j, value)| Ok(Expr::mul([spatial.inverse_component(i, j)?, value.clone()])))
                .sum::<Result<Expr, GeometryError>>()?;
            normalize(sum)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let squared_norm = lowered
        .into_iter()
        .zip(&raised)
        .map(|(low, high)| Expr::mul([low, high.clone()]));
    let signed_tt = scale(metric.component(time_index, time_index)?, -sign, 1);
    // The Schur complement gives N² = γᵢⱼβⁱβʲ − sign · gₜₜ.
    let squared = normalize(Expr::add(squared_norm.chain([signed_tt])))?;
    let decision = is_exact_positive(&squared);
    if decision == PredicateDecision::False {
        return Err(AdmError::NonSpacelikeSlice);
    }
    let mut lapse = Expr::pow_rational(squared.clone(), BigRational::new(1.into(), 2.into()))
        .map_err(GeometryError::from)?
        .with_conditions(
            metric
                .domain_conditions()
                .iter()
                .chain(spatial.domain_conditions())
                .cloned(),
        );
    if decision == PredicateDecision::Unknown {
        lapse = lapse.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [squared],
        ));
    }
    let shift = spatial.tensor_from_fn(1, 0, |indices| {
        Ok(raised[indices[0]].with_conditions(lapse.domain_conditions().iter().cloned()))
    })?;
    Ok((lapse, shift))
}

fn extrinsic_curvature(
    spatial: &MetricTensor,
    time: &Symbol,
    lapse: &Expr,
    shift: &CoordinateTensor,
) -> Result<CoordinateTensor, GeometryError> {
    let lie = spatial.covariant_tensor()?.lie_derivative(shift)?;
    let factor = scale(Expr::pow(lapse.clone(), -1)?, 1, 2);
    spatial.tensor_from_fn(0, 2, |indices| {
        let dt = partial(&spatial.component(indices[0], indices[1])?, time)?;
        let change = normalize(Expr::add([lie.at(indices).clone(), negate(dt)]))?;
        normalize(Expr::mul([factor.clone(), change]))
    })
}

fn trace(mixed: &CoordinateTensor, dimension: usize) -> Result<Expr, GeometryError> {
    normalize((0..dimension).map(|i| mixed.at(&[i, i])).sum())
}

#[cfg(test)]
mod tests;
