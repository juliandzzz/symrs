//! Arnowitt–Deser–Misner decomposition on spacelike coordinate slices.

use num_rational::BigRational;
use symrs::math::{PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, is_exact_positive};
use symrs::{DomainCondition, Expr, Symbol};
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
mod tests {
    use std::collections::HashMap;

    use symrs::math::exact_equal;
    use symrs::substitute;

    use super::*;
    use crate::Chart;

    #[test]
    fn schwarzschild_exterior_is_time_symmetric_vacuum() {
        let mass = Expr::symbol("M");
        let metric = MetricTensor::schwarzschild(mass.clone()).unwrap();
        let adm = AdmDecomposition::new(&metric, 0).unwrap();
        assert_eq!(adm.spatial_indices(), &[1, 2, 3]);
        assert_eq!(
            adm.spatial_metric().signature().unwrap(),
            Signature::new(3, 0)
        );
        assert!(adm.shift().is_zero());
        assert!(adm.extrinsic_curvature().is_zero());
        let hamiltonian = adm.hamiltonian_constraint().unwrap();
        assert!(crate::scalar::is_zero(&hamiltonian));
        let momentum = adm.momentum_constraint().unwrap();
        assert!(momentum.is_zero());

        let r = Expr::symbol("r");
        let symrs::ExprView::RationalPow { base, exponent } = adm.lapse().view() else {
            panic!("expected a principal square root for the exterior lapse");
        };
        assert_eq!(exponent, &BigRational::new(1.into(), 2.into()));
        assert_exact(
            base.clone(),
            Expr::add([
                Expr::integer(1),
                scale(
                    Expr::mul([mass.clone(), Expr::pow(r.clone(), -1).unwrap()]),
                    -2,
                    1,
                ),
            ]),
        );
        let sample = |value: &Expr, radius: i64| {
            substitute(
                value,
                &HashMap::from([
                    (mass.clone(), Expr::integer(3)),
                    (r.clone(), Expr::integer(radius)),
                ]),
            )
            .unwrap()
        };
        // At r=8 and M=3 the analytic lapse is 1/2.
        assert_exact(sample(adm.lapse(), 8), Expr::rational(1, 2).unwrap());
        let (guard, squared) = adm
            .domain_conditions()
            .iter()
            .find_map(|condition| match condition {
                DomainCondition::Predicate { name, args }
                    if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE =>
                {
                    Some((condition, &args[0]))
                }
                _ => None,
            })
            .expect("symbolic spacelikeness requires exterior lapse positivity");
        assert_eq!(
            is_exact_positive(&sample(squared, 8)),
            PredicateDecision::True
        );
        assert_eq!(
            is_exact_positive(&sample(squared, 1)),
            PredicateDecision::False
        );
        assert!(hamiltonian.domain_conditions().contains(guard));
        assert!(
            momentum
                .component(&[0])
                .unwrap()
                .domain_conditions()
                .contains(guard)
        );
    }

    #[test]
    fn nonconstant_shift_in_either_signature_drives_extrinsic_curvature_and_momentum() {
        let chart = chart(&["x", "t", "y"]);
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let beta = Expr::mul([x.clone(), y.clone()]);
        let g_tt = Expr::add([Expr::integer(-1), Expr::pow(beta.clone(), 2).unwrap()]);
        let rows = [
            [Expr::integer(1), beta.clone(), Expr::integer(0)],
            [beta.clone(), g_tt, Expr::integer(0)],
            [Expr::integer(0), Expr::integer(0), Expr::integer(1)],
        ];
        for sign in [1, -1] {
            let rows = rows
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|value| scale(value.clone(), sign, 1))
                        .collect()
                })
                .collect();
            let metric = MetricTensor::new(chart.clone(), rows).unwrap();
            let adm = AdmDecomposition::new(&metric, 1).unwrap();
            assert_eq!(adm.time_index(), 1);
            assert_eq!(adm.spatial_indices(), &[0, 2]);
            assert_eq!(
                adm.spatial_metric().chart().coordinates(),
                &[Symbol::new("x"), Symbol::new("y")]
            );
            assert_eq!(
                adm.spatial_metric().signature().unwrap(),
                Signature::new(2, 0)
            );
            assert_eq!(adm.shift().variance(), (1, 0));
            assert_exact(adm.lapse().clone(), Expr::integer(1));
            assert_exact(adm.shift().component(&[0]).unwrap().clone(), beta.clone());
            assert_exact(
                adm.shift().component(&[1]).unwrap().clone(),
                Expr::integer(0),
            );
            let k = adm.extrinsic_curvature();
            assert_eq!(k.variance(), (0, 2));
            assert_exact(k.component(&[0, 0]).unwrap().clone(), y.clone());
            assert_exact(
                k.component(&[0, 1]).unwrap().clone(),
                scale(x.clone(), 1, 2),
            );
            assert_exact(
                k.component(&[1, 0]).unwrap().clone(),
                scale(x.clone(), 1, 2),
            );
            assert_exact(k.component(&[1, 1]).unwrap().clone(), Expr::integer(0));
            assert_exact(
                adm.hamiltonian_constraint().unwrap(),
                scale(Expr::pow(x.clone(), 2).unwrap(), -1, 2),
            );
            let momentum = adm.momentum_constraint().unwrap();
            assert_eq!(momentum.variance(), (0, 1));
            assert_exact(momentum.component(&[0]).unwrap().clone(), Expr::integer(0));
            assert_exact(
                momentum.component(&[1]).unwrap().clone(),
                Expr::rational(-1, 2).unwrap(),
            );
        }
    }

    #[test]
    fn moving_flrw_chart_preserves_the_expanding_slice() {
        // Flat FLRW with a(t)=t, in a Cartesian chart shifting x by +t/2.
        let chart = chart(&["t", "x", "y", "z"]);
        let t = Expr::symbol("t");
        let a2 = Expr::pow(t.clone(), 2).unwrap();
        let g_tx = scale(a2.clone(), -1, 2);
        let g_tt = Expr::add([Expr::integer(-1), scale(a2.clone(), 1, 4)]);
        let zero = Expr::integer(0);
        let metric = MetricTensor::with_signature(
            chart,
            vec![
                vec![g_tt, g_tx.clone(), zero.clone(), zero.clone()],
                vec![g_tx, a2.clone(), zero.clone(), zero.clone()],
                vec![zero.clone(), zero.clone(), a2.clone(), zero.clone()],
                vec![zero.clone(), zero.clone(), zero, a2],
            ],
            Signature::new(3, 1),
        )
        .unwrap();
        let adm = AdmDecomposition::new(&metric, 0).unwrap();
        assert_exact(adm.lapse().clone(), Expr::integer(1));
        assert_exact(
            adm.shift().component(&[0]).unwrap().clone(),
            Expr::rational(-1, 2).unwrap(),
        );
        for i in 0..3 {
            assert_exact(
                adm.extrinsic_curvature()
                    .component(&[i, i])
                    .unwrap()
                    .clone(),
                negate(t.clone()),
            );
        }
        assert_exact(
            adm.hamiltonian_constraint().unwrap(),
            scale(Expr::pow(t, -2).unwrap(), 6, 1),
        );
        assert!(adm.momentum_constraint().unwrap().is_zero());
    }

    #[test]
    fn momentum_includes_spatial_connection_and_inverse_metric() {
        // In polar coordinates γ = diag(1, x²), with β = y ∂ₓ and unit lapse.
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let x_squared = Expr::pow(x.clone(), 2).unwrap();
        let g_tt = Expr::add([Expr::pow(y.clone(), 2).unwrap(), Expr::integer(-1)]);
        let z = Expr::integer(0);
        let metric = MetricTensor::with_signature(
            chart(&["t", "x", "y"]),
            vec![
                vec![g_tt, y.clone(), z.clone()],
                vec![y, Expr::integer(1), z.clone()],
                vec![z.clone(), z, x_squared],
            ],
            Signature::new(2, 1),
        )
        .unwrap();
        let adm = AdmDecomposition::new(&metric, 0).unwrap();
        let momentum = adm.momentum_constraint().unwrap();
        assert_exact(momentum.component(&[0]).unwrap().clone(), Expr::integer(0));
        assert_exact(
            momentum.component(&[1]).unwrap().clone(),
            scale(Expr::pow(x, -1).unwrap(), 1, 2),
        );
    }

    #[test]
    fn rejects_non_lorentzian_null_and_timelike_slices() {
        let integer_rows = |rows: [[i64; 2]; 2]| {
            rows.into_iter()
                .map(|row| row.into_iter().map(Expr::integer).collect())
                .collect()
        };
        let coordinates = chart(&["t", "x"]);
        let euclidean =
            MetricTensor::new(coordinates.clone(), integer_rows([[1, 0], [0, 1]])).unwrap();
        assert!(matches!(
            AdmDecomposition::new(&euclidean, 0),
            Err(AdmError::NonLorentzian {
                positive: 2,
                negative: 0
            })
        ));
        let null = MetricTensor::new(coordinates, integer_rows([[0, -1], [-1, 0]])).unwrap();
        assert!(matches!(
            AdmDecomposition::new(&null, 0),
            Err(AdmError::NonSpacelikeSlice)
        ));
        let minkowski = MetricTensor::minkowski(2).unwrap();
        let adm = AdmDecomposition::new(&minkowski, 0).unwrap();
        assert_eq!(adm.spatial_indices(), &[1]);
        assert!(adm.extrinsic_curvature().is_zero());
        assert!(adm.momentum_constraint().unwrap().is_zero());
        assert!(matches!(
            AdmDecomposition::new(&minkowski, 1),
            Err(AdmError::NonSpacelikeSlice)
        ));
        assert!(matches!(
            AdmDecomposition::new(&minkowski, 2),
            Err(AdmError::Geometry(GeometryError::Index {
                index: 2,
                dimension: 2
            }))
        ));
        let line = MetricTensor::new(chart(&["t"]), vec![vec![Expr::integer(-1)]]).unwrap();
        assert!(matches!(
            AdmDecomposition::new(&line, 0),
            Err(AdmError::NoSpatialCoordinates)
        ));
    }

    #[test]
    fn rejects_known_bad_spatial_direction_even_when_other_signs_are_symbolic() {
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let zero = Expr::integer(0);
        let metric = MetricTensor::with_signature(
            chart(&["t", "x", "y"]),
            vec![
                vec![a, zero.clone(), zero.clone()],
                vec![zero.clone(), b, zero.clone()],
                vec![zero.clone(), zero, Expr::integer(-1)],
            ],
            Signature::new(2, 1),
        )
        .unwrap();
        assert!(matches!(
            AdmDecomposition::new(&metric, 0),
            Err(AdmError::NonSpacelikeSlice)
        ));
    }

    fn chart(names: &[&str]) -> Chart {
        Chart::new(names.iter().map(|name| Symbol::new(*name)).collect()).unwrap()
    }

    fn assert_exact(value: Expr, expected: Expr) {
        let difference = normalize(Expr::add([value.clone(), negate(expected.clone())])).unwrap();
        assert_eq!(
            exact_equal(&difference, &Expr::integer(0)),
            PredicateDecision::True,
            "{value} != {expected}"
        );
    }
}
