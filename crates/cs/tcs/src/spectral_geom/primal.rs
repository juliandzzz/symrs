//! Stratified primal lower bounds for the first intrinsic volume (unit segment = 1).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::ops::{Mul, Sub};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use rayon::prelude::*;
use symrs::Expr;
use symrs_algebra::{ball::RealBall, high_precision::BinaryPrecision};

use super::ir::{
    AxiomProfile, SpectralGeomLimits, WeightedHypergraphTensor, full_mask, mask_vertices, pair_mask,
};
use crate::{Result, TcsError};

const UNIT_TRIPOD: &str = "unit-arm tripod";
const STAR_TREE: &str = "calibrated star tree";

/// An exact placement. All maps use site-subset bitmasks, including pair distances.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Placement {
    Euclidean {
        dimension: usize,
        coordinates: Vec<Vec<BigRational>>,
    },
    CalibratedMetric {
        distances: BTreeMap<u16, BigRational>,
        subset_costs: BTreeMap<u16, BigRational>,
        label: String,
    },
}

/// A replayable witness for `sum_S W(S) V_1(S) / V_1(J)` under its stated profile.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrimalLowerBoundCertificate {
    pub tensor: WeightedHypergraphTensor,
    pub axiom_profile: AxiomProfile,
    pub placement: Placement,
    pub subset_values: BTreeMap<u16, RealBall>,
    pub exact_subset_exprs: Option<BTreeMap<u16, Expr>>,
    pub numerator_ball: RealBall,
    pub denominator_ball: RealBall,
    pub ratio_ball: RealBall,
    pub exact_ratio: Option<BigRational>,
}

impl PrimalLowerBoundCertificate {
    #[must_use]
    pub fn certified_lower_bound(&self) -> BigRational {
        self.ratio_ball.lower()
    }

    #[must_use]
    pub fn certified_upper_bound(&self) -> BigRational {
        self.ratio_ball.upper()
    }

    /// Replays the placement at the recorded precision, subject to the supplied limits.
    pub fn verify(&self, limits: SpectralGeomLimits) -> Result<()> {
        limits.validate_sites(self.tensor.site_count())?;
        let precision = self.ratio_ball.precision();
        if precision.bits() > limits.ball_precision_bits {
            return Err(TcsError::LimitExceeded("primal certificate precision"));
        }
        let expected = certify(&self.tensor, self.placement.clone(), precision).map_err(
            |error| match error {
                TcsError::Cancelled(_) => error,
                _ => TcsError::InvalidCertificate("invalid primal placement"),
            },
        )?;
        if self != &expected {
            return Err(TcsError::InvalidCertificate(
                "primal witness does not replay",
            ));
        }
        Ok(())
    }

    /// Serializes exact rationals as strings and interval endpoints as rational pairs.
    #[must_use]
    pub fn to_json(&self) -> String {
        let tensor = format!(
            r#"{{"site_count":{},"weights":{}}}"#,
            self.tensor.site_count(),
            json_map(self.tensor.weights(), json_rational)
        );
        let profile = format!(
            r#"{{"name":{},"tags":{}}}"#,
            json_string(self.axiom_profile.name()),
            json_array(self.axiom_profile.tags().iter().map(|tag| json_string(tag)))
        );
        let expressions = self.exact_subset_exprs.as_ref().map_or_else(
            || "null".to_owned(),
            |exprs| json_map(exprs, |expr| json_string(&expr.to_string())),
        );
        let ratio = self
            .exact_ratio
            .as_ref()
            .map_or_else(|| "null".to_owned(), json_rational);
        format!(
            concat!(
                r#"{{"tensor":{},"axiom_profile":{},"placement":{},"#,
                r#""subset_values":{},"exact_subset_exprs":{},"numerator_ball":{},"#,
                r#""denominator_ball":{},"ratio_ball":{},"exact_ratio":{}}}"#
            ),
            tensor,
            profile,
            self.placement.to_json(),
            json_map(&self.subset_values, json_ball),
            expressions,
            json_ball(&self.numerator_ball),
            json_ball(&self.denominator_ball),
            json_ball(&self.ratio_ball),
            ratio
        )
    }

    /// Exports a Mathlib proof of the witness arithmetic in dimensions 1 and 2, or for a
    /// calibrated tree. Hull identification and external calibrations are replayed in Rust.
    /// For dimension 3 the output is a comment with exact hull data and certified intervals.
    pub fn export_lean4(&self, theorem_name: &str) -> Result<String> {
        if !lean_identifier(theorem_name) {
            return Err(TcsError::InvalidInput("invalid Lean theorem identifier"));
        }
        self.verify(
            SpectralGeomLimits::default()
                .with_ball_precision_bits(self.ratio_ball.precision().bits()),
        )?;
        let (_, formulas) = self.placement.formulas(&self.tensor)?;
        let Some(formulas) = formulas else {
            return Ok(self.lean_solid_metadata(theorem_name));
        };
        let full = full_mask(self.tensor.site_count());
        let mut numerator = RadicalSum::default();
        for (mask, weight) in self.tensor.weights() {
            for (root, coefficient) in &formulas[mask].0 {
                if self.exact_ratio.is_some() {
                    numerator.add(root, weight * coefficient);
                } else {
                    *numerator.0.entry(root.clone()).or_default() += weight * coefficient;
                }
            }
        }
        let denominator = if self.exact_ratio.is_some() {
            let mut basis = RadicalSum(
                numerator
                    .0
                    .keys()
                    .cloned()
                    .map(|root| (root, BigRational::zero()))
                    .collect(),
            );
            for (root, c) in &formulas[&full].0 {
                basis.add(root, c.clone());
            }
            basis.0.retain(|_, c| !c.is_zero());
            basis
        } else {
            RadicalSum(formulas[&full].0.clone())
        };
        let mut script = format!(
            "import Mathlib\n\n/- Primal witness (exact placement and replayed intrinsic volumes)\n{}\n-/\n",
            self.to_json()
        );
        append_lean_arithmetic(
            &mut script,
            theorem_name,
            &numerator,
            &denominator,
            &self.certified_lower_bound(),
            self.ratio_ball.precision(),
        )?;
        Ok(script)
    }

    fn lean_solid_metadata(&self, theorem_name: &str) -> String {
        let Placement::Euclidean { coordinates, .. } = &self.placement else {
            unreachable!()
        };
        let mut comment = format!(
            "/- Primal RealBall certificate: {theorem_name}\n{}\n",
            self.to_json()
        );
        for &mask in self.subset_values.keys() {
            let sites = mask_vertices(mask);
            let global =
                |boundary: &[usize]| boundary.iter().map(|&i| sites[i]).collect::<Vec<_>>();
            match exact_hull_3d(&subset_points::<3>(coordinates, mask)) {
                Hull3::Flat(boundary) => {
                    writeln!(comment, "subset {mask}: flat hull {:?}", global(&boundary)).unwrap();
                }
                Hull3::Solid { facets, edges } => {
                    writeln!(
                        comment,
                        "subset {mask}: {} facets, {} edges",
                        facets.len(),
                        edges.len()
                    )
                    .unwrap();
                    for (i, face) in facets.iter().enumerate() {
                        let normal = json_array(face.normal.iter().map(json_rational));
                        writeln!(
                            comment,
                            "  facet {i}: vertices {:?}, outward normal {normal}",
                            global(&face.boundary)
                        )
                        .unwrap();
                    }
                    for ((a, b), faces) in edges {
                        writeln!(
                            comment,
                            "  edge ({}, {}): adjacent facets {faces:?}",
                            sites[a], sites[b]
                        )
                        .unwrap();
                    }
                }
            }
        }
        comment.push_str("-/\n");
        comment
    }
}

/// The length of the convex hull of exact real coordinates.
#[must_use]
pub fn intrinsic_volume_1d(points: &[BigRational]) -> BigRational {
    match (points.iter().min(), points.iter().max()) {
        (Some(lo), Some(hi)) => hi - lo,
        _ => BigRational::zero(),
    }
}

/// Half the exact hull perimeter; the two orientations of a segment count as its two sides.
pub fn intrinsic_volume_2d(
    points: &[(BigRational, BigRational)],
    precision: BinaryPrecision,
) -> Result<(RealBall, Expr, Vec<usize>)> {
    let points: Vec<_> = points.iter().map(|(x, y)| [x.clone(), y.clone()]).collect();
    let hull = hull_2d(&points);
    let formula = perimeter(&points, &hull);
    Ok((formula.ball(precision)?, formula.expr(), hull))
}

/// The exterior-angle edge sum in affine rank three, or the intrinsic lower-rank formula.
/// Counts are those of a solid hull; both are zero if there is no solid hull.
pub fn intrinsic_volume_3d(
    points: &[(BigRational, BigRational, BigRational)],
    precision: BinaryPrecision,
) -> Result<(RealBall, usize, usize)> {
    let points: Vec<_> = points
        .iter()
        .map(|(x, y, z)| [x.clone(), y.clone(), z.clone()])
        .collect();
    let hull = exact_hull_3d(&points);
    let (facets, edges) = match &hull {
        Hull3::Flat(_) => (0, 0),
        Hull3::Solid { facets, edges } => (facets.len(), edges.len()),
    };
    Ok((volume_3d(&points, &hull, precision)?, facets, edges))
}

/// Exhaustive 1D optimization. The numerator is the sum of gap lengths times cut weights.
pub fn optimize_1d_exact(
    tensor: &WeightedHypergraphTensor,
    limits: SpectralGeomLimits,
) -> Result<PrimalLowerBoundCertificate> {
    certify_euclidean_placement(
        tensor,
        1,
        optimal_cut_coordinates(tensor, 1, limits)?,
        limits,
    )
}

/// Certifies an exact placement in Euclidean dimension 1, 2, or 3.
pub fn certify_euclidean_placement(
    tensor: &WeightedHypergraphTensor,
    dimension: usize,
    coordinates: Vec<Vec<BigRational>>,
    limits: SpectralGeomLimits,
) -> Result<PrimalLowerBoundCertificate> {
    certify_with_limits(
        tensor,
        Placement::Euclidean {
            dimension,
            coordinates,
        },
        limits,
    )
}

/// The lifted exact cut is optimal because Euclidean `V_1` is proportional to mean width.
/// A finite restart count requests additional numerical placements with rational replay.
pub fn search_euclidean_lower_bound(
    tensor: &WeightedHypergraphTensor,
    dimension: usize,
    limits: SpectralGeomLimits,
) -> Result<PrimalLowerBoundCertificate> {
    validate_dimension(dimension)?;
    if dimension == 1 {
        return optimize_1d_exact(tensor, limits);
    }
    if limits.max_rounding_denominator == 0 {
        return Err(TcsError::InvalidInput(
            "rational rounding denominator bound is zero",
        ));
    }
    let sites = tensor.site_count();
    let cut = optimal_cut_coordinates(tensor, dimension, limits)?;
    let mut best = certify_euclidean_placement(tensor, dimension, cut, limits)?;
    if limits.max_search_restarts == usize::MAX {
        return Ok(best);
    }
    let seeds = symmetric_seeds(sites, dimension);
    let objective = FloatObjective::new(tensor, dimension);
    let cancellation = symrs_core::cancel::snapshot();
    let search = |restart: usize| {
        let start = seeds
            .get(restart)
            .cloned()
            .unwrap_or_else(|| random_seed(restart, (sites - 1) * dimension));
        cancellation
            .enter(|| nelder_mead(start, limits.max_search_iterations, |p| objective.score(p)))
    };
    let mut seen = BTreeSet::new();
    let mut replay = |candidate: &[f64]| -> Result<()> {
        symrs_core::check_cancelled()?;
        let coordinates = round_coordinates(candidate, dimension, limits.max_rounding_denominator);
        if coordinates.iter().all(|point| point == &coordinates[0])
            || !seen.insert(coordinates.clone())
        {
            return Ok(());
        }
        let cert = certify_euclidean_placement(tensor, dimension, coordinates, limits)?;
        if cert.certified_lower_bound() > best.certified_lower_bound() {
            best = cert;
        }
        Ok(())
    };
    for seed in &seeds {
        replay(seed)?;
    }
    let batch_size = rayon::current_num_threads();
    for first in (0..limits.max_search_restarts).step_by(batch_size) {
        let end = first + (limits.max_search_restarts - first).min(batch_size);
        let candidates = if end - first >= 4 {
            (first..end)
                .into_par_iter()
                .map(search)
                .collect::<Result<Vec<_>>>()?
        } else {
            (first..end).map(search).collect::<Result<Vec<_>>>()?
        };
        for candidate in candidates {
            replay(&candidate)?;
        }
    }
    Ok(best)
}

/// Evaluates the explicitly calibrated unit-arm tripod on exactly three leaves.
pub fn evaluate_calibrated_tripod(
    tensor: &WeightedHypergraphTensor,
    limits: SpectralGeomLimits,
) -> Result<PrimalLowerBoundCertificate> {
    if tensor.site_count() != 3 {
        return Err(TcsError::InvalidInput(
            "unit-arm tripod requires exactly three sites",
        ));
    }
    certify_with_limits(tensor, unit_tripod(), limits)
}

/// Evaluates a star with an externally calibrated full-set cost and pair weights.
/// Use [`evaluate_calibrated_star_tree_with_subset_costs`] for non-pair proper subsets.
pub fn evaluate_calibrated_star_tree(
    tensor: &WeightedHypergraphTensor,
    arm_lengths: Vec<BigRational>,
    shared_cost: BigRational,
    limits: SpectralGeomLimits,
) -> Result<PrimalLowerBoundCertificate> {
    evaluate_calibrated_star_tree_with_subset_costs(
        tensor,
        arm_lengths,
        BTreeMap::from([(full_mask(tensor.site_count()), shared_cost)]),
        limits,
    )
}

/// Evaluates a star with explicitly supplied higher-order calibrations.
/// The profile records the calibration premise: arithmetic replay does not prove that premise.
pub fn evaluate_calibrated_star_tree_with_subset_costs(
    tensor: &WeightedHypergraphTensor,
    arm_lengths: Vec<BigRational>,
    subset_costs: BTreeMap<u16, BigRational>,
    limits: SpectralGeomLimits,
) -> Result<PrimalLowerBoundCertificate> {
    if arm_lengths.len() != tensor.site_count() || arm_lengths.iter().any(|a| !a.is_positive()) {
        return Err(TcsError::InvalidInput(
            "star tree requires a positive arm per site",
        ));
    }
    let distances = star_distances(&arm_lengths);
    certify_with_limits(
        tensor,
        Placement::CalibratedMetric {
            distances,
            subset_costs,
            label: STAR_TREE.to_owned(),
        },
        limits,
    )
}

fn certify_with_limits(
    tensor: &WeightedHypergraphTensor,
    placement: Placement,
    limits: SpectralGeomLimits,
) -> Result<PrimalLowerBoundCertificate> {
    limits.validate_sites(tensor.site_count())?;
    let precision = BinaryPrecision::new(limits.ball_precision_bits)
        .map_err(|_| TcsError::InvalidInput("invalid primal ball precision"))?;
    certify(tensor, placement, precision)
}

fn certify(
    tensor: &WeightedHypergraphTensor,
    placement: Placement,
    precision: BinaryPrecision,
) -> Result<PrimalLowerBoundCertificate> {
    let full = full_mask(tensor.site_count());
    let (axiom_profile, formulas) = placement.formulas(tensor)?;
    let (subset_values, exact_subset_exprs, formula_ratio) = if let Some(formulas) = formulas {
        let values = formulas
            .iter()
            .map(|(&mask, f)| {
                symrs_core::check_cancelled()?;
                Ok((mask, f.ball(precision)?))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let exact_ratio = weighted_formula(tensor, &formulas).ratio(&formulas[&full]);
        let exprs = formulas.iter().map(|(&mask, f)| (mask, f.expr())).collect();
        (values, Some(exprs), exact_ratio)
    } else {
        let Placement::Euclidean { coordinates, .. } = &placement else {
            unreachable!()
        };
        let values = required_masks(tensor)
            .into_iter()
            .map(|mask| {
                symrs_core::check_cancelled()?;
                let points = subset_points::<3>(coordinates, mask);
                Ok((
                    mask,
                    volume_3d(&points, &exact_hull_3d(&points), precision)?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        (values, None, None)
    };
    let denominator_ball = subset_values[&full].clone();
    if denominator_ball.upper().is_zero() {
        return Err(TcsError::InvalidInput(
            "placement has zero full-set intrinsic volume",
        ));
    }
    let numerator_ball = positive_sum(
        tensor
            .weights()
            .iter()
            .map(|(mask, weight)| scale_nonnegative(&subset_values[mask], weight)),
        precision,
    );
    let exact_ratio = formula_ratio.or_else(|| {
        (numerator_ball.radius().is_zero() && denominator_ball.radius().is_zero())
            .then(|| numerator_ball.midpoint() / denominator_ball.midpoint())
    });
    let ratio_ball = if let Some(ratio) = &exact_ratio {
        RealBall::from_rational(ratio, precision)
    } else {
        numerator_ball
            .div(&denominator_ball)
            .map_err(|_| TcsError::LimitExceeded("insufficient precision for primal ratio"))?
    };
    Ok(PrimalLowerBoundCertificate {
        tensor: tensor.clone(),
        axiom_profile,
        placement,
        subset_values,
        exact_subset_exprs,
        numerator_ball,
        denominator_ball,
        ratio_ball,
        exact_ratio,
    })
}

impl Placement {
    fn to_json(&self) -> String {
        match self {
            Self::Euclidean {
                dimension,
                coordinates,
            } => format!(
                r#"{{"kind":"euclidean","dimension":{dimension},"coordinates":{}}}"#,
                json_array(
                    coordinates
                        .iter()
                        .map(|point| json_array(point.iter().map(json_rational)))
                ),
            ),
            Self::CalibratedMetric {
                distances,
                subset_costs,
                label,
            } => format!(
                r#"{{"kind":"calibrated_metric","label":{},"distances":{},"subset_costs":{}}}"#,
                json_string(label),
                json_map(distances, json_rational),
                json_map(subset_costs, json_rational),
            ),
        }
    }

    fn formulas(
        &self,
        tensor: &WeightedHypergraphTensor,
    ) -> Result<(AxiomProfile, Option<BTreeMap<u16, RadicalSum>>)> {
        let masks = required_masks(tensor);
        match self {
            Self::Euclidean {
                dimension,
                coordinates,
            } => {
                validate_dimension(*dimension)?;
                if coordinates.len() != tensor.site_count()
                    || coordinates.iter().any(|point| point.len() != *dimension)
                {
                    return Err(TcsError::InvalidInput(
                        "Euclidean placement coordinate shape",
                    ));
                }
                let formulas = match dimension {
                    1 => Some(
                        masks
                            .into_iter()
                            .map(|mask| {
                                let points = mask_vertices(mask)
                                    .into_iter()
                                    .map(|site| coordinates[site][0].clone())
                                    .collect::<Vec<_>>();
                                (mask, RadicalSum::rational(intrinsic_volume_1d(&points)))
                            })
                            .collect(),
                    ),
                    2 => Some(
                        masks
                            .into_iter()
                            .map(|mask| {
                                let points = subset_points::<2>(coordinates, mask);
                                (mask, perimeter(&points, &hull_2d(&points)))
                            })
                            .collect(),
                    ),
                    _ => None,
                };
                Ok((AxiomProfile::euclidean_chart(*dimension)?, formulas))
            }
            Self::CalibratedMetric {
                distances,
                subset_costs,
                label,
            } => {
                let sites = tensor.site_count();
                match label.as_str() {
                    UNIT_TRIPOD if sites == 3 && self == &unit_tripod() => {}
                    STAR_TREE => validate_star(sites, distances, subset_costs)?,
                    _ => {
                        return Err(TcsError::InvalidInput(
                            "unknown or inconsistent metric calibration",
                        ));
                    }
                }
                let formulas = masks
                    .into_iter()
                    .map(|mask| {
                        let cost = distances
                            .get(&mask)
                            .or_else(|| subset_costs.get(&mask))
                            .ok_or(TcsError::InvalidInput("missing calibrated subset cost"))?;
                        Ok((mask, RadicalSum::rational(cost.clone())))
                    })
                    .collect::<Result<BTreeMap<_, _>>>()?;
                Ok((AxiomProfile::calibrated_tripod(), Some(formulas)))
            }
        }
    }
}

fn validate_dimension(dimension: usize) -> Result<()> {
    match dimension {
        1..=3 => Ok(()),
        0 => Err(TcsError::InvalidInput(
            "Euclidean placement dimension is zero",
        )),
        _ => Err(TcsError::Unsupported("primal Euclidean dimension above 3")),
    }
}

fn required_masks(tensor: &WeightedHypergraphTensor) -> BTreeSet<u16> {
    tensor
        .weights()
        .keys()
        .copied()
        .chain([full_mask(tensor.site_count())])
        .collect()
}

fn subset_points<const D: usize>(
    coordinates: &[Vec<BigRational>],
    mask: u16,
) -> Vec<[BigRational; D]> {
    mask_vertices(mask)
        .into_iter()
        .map(|i| std::array::from_fn(|j| coordinates[i][j].clone()))
        .collect()
}

fn optimal_cut_coordinates(
    tensor: &WeightedHypergraphTensor,
    dimension: usize,
    limits: SpectralGeomLimits,
) -> Result<Vec<Vec<BigRational>>> {
    limits.validate_sites(tensor.site_count())?;
    let full = full_mask(tensor.site_count());
    let mut best = (BigRational::zero(), 1);
    for cut in (1..full).step_by(2) {
        symrs_core::check_cancelled()?;
        let score: BigRational = tensor
            .weights()
            .iter()
            .filter(|&(&mask, _)| mask & cut != 0 && mask & (full ^ cut) != 0)
            .map(|(_, weight)| weight)
            .sum();
        if score > best.0 {
            best = (score, cut);
        }
    }
    Ok((0..tensor.site_count())
        .map(|i| {
            let mut point = vec![BigRational::zero(); dimension];
            point[0] = integer(i64::from(best.1 >> i & 1));
            point
        })
        .collect())
}

fn unit_tripod() -> Placement {
    Placement::CalibratedMetric {
        distances: star_distances(&[BigRational::one(), BigRational::one(), BigRational::one()]),
        subset_costs: BTreeMap::from([(full_mask(3), rational(8, 3))]),
        label: UNIT_TRIPOD.to_owned(),
    }
}

fn star_distances(arms: &[BigRational]) -> BTreeMap<u16, BigRational> {
    (0..arms.len())
        .flat_map(|i| ((i + 1)..arms.len()).map(move |j| (pair_mask(i, j), &arms[i] + &arms[j])))
        .collect()
}

fn validate_star(
    sites: usize,
    distances: &BTreeMap<u16, BigRational>,
    costs: &BTreeMap<u16, BigRational>,
) -> Result<()> {
    let full = full_mask(sites);
    let distance = |i, j| {
        distances
            .get(&pair_mask(i, j))
            .ok_or(TcsError::InvalidInput("missing star pair distance"))
    };
    let arm0 = if sites == 2 {
        distance(0, 1)? * rational(1, 2)
    } else {
        (distance(0, 1)? + distance(0, 2)? - distance(1, 2)?) * rational(1, 2)
    };
    let mut arms = vec![arm0];
    for i in 1..sites {
        arms.push(distance(0, i)? - &arms[0]);
    }
    if arms.iter().any(|arm| !arm.is_positive()) || &star_distances(&arms) != distances {
        return Err(TcsError::InvalidInput(
            "distances do not describe a positive star tree",
        ));
    }
    if !costs.contains_key(&full)
        || costs.iter().any(|(&mask, cost)| {
            mask & !full != 0
                || mask.count_ones() < 2
                || !cost.is_positive()
                || distances.get(&mask).is_some_and(|d| d != cost)
        })
    {
        return Err(TcsError::InvalidInput("invalid star subset calibration"));
    }
    // The three-site CalibratedTripod profile bounds each normalized pair by 3/4.
    if sites == 3
        && distances.values().max().expect("three pairs") > &(&costs[&full] * rational(3, 4))
    {
        return Err(TcsError::InvalidInput(
            "star costs violate the calibrated tripod pair bound",
        ));
    }
    // The tightest completion allowed by known calibrations is the minimum cost of a
    // connected cover. Propagate inexpensive covers to their subsets (monotonicity).
    let mut upper = vec![None; usize::from(full) + 1];
    for (&mask, cost) in distances.iter().chain(costs) {
        upper[usize::from(mask)] = Some(cost.clone());
    }
    for union in 1..=full {
        let mut left = (union - 1) & union;
        while left != 0 {
            symrs_core::check_cancelled()?;
            let missing = union ^ left;
            let mut overlap = left;
            while overlap != 0 {
                let right = missing | overlap;
                if right < union
                    && left < right
                    && let (Some(a), Some(b)) =
                        (&upper[usize::from(left)], &upper[usize::from(right)])
                {
                    let cost = a + b;
                    lower_cost(&mut upper[usize::from(union)], &cost);
                }
                overlap = (overlap - 1) & left;
            }
            left = (left - 1) & union;
        }
    }
    for mask in (1..=full).rev() {
        if let Some(cost) = upper[usize::from(mask)].clone() {
            for j in mask_vertices(mask) {
                lower_cost(&mut upper[usize::from(mask ^ (1 << j))], &cost);
            }
        }
    }
    if distances
        .iter()
        .chain(costs)
        .any(|(&mask, cost)| upper[usize::from(mask)].as_ref() != Some(cost))
    {
        return Err(TcsError::InvalidInput(
            "star costs violate monotonicity or connected subadditivity",
        ));
    }
    Ok(())
}

fn lower_cost(bound: &mut Option<BigRational>, cost: &BigRational) {
    if bound.as_ref().is_none_or(|value| cost < value) {
        *bound = Some(cost.clone());
    }
}

fn json_string(value: &str) -> String {
    let mut quoted = String::new();
    quoted.push('"');
    for ch in value.chars() {
        if matches!(ch, '"' | '\\') {
            quoted.push('\\');
        }
        if u32::from(ch) < 32 {
            write!(quoted, r"\u{:04x}", u32::from(ch)).unwrap();
        } else {
            quoted.push(ch);
        }
    }
    quoted.push('"');
    quoted
}

fn json_rational(value: &BigRational) -> String {
    json_string(&value.to_string())
}

fn json_array(items: impl Iterator<Item = String>) -> String {
    format!("[{}]", items.collect::<Vec<_>>().join(","))
}

fn json_map<T>(values: &BTreeMap<u16, T>, to_json: impl Fn(&T) -> String) -> String {
    let entries: Vec<_> = values
        .iter()
        .map(|(mask, value)| format!(r#""{mask}":{}"#, to_json(value)))
        .collect();
    format!("{{{}}}", entries.join(","))
}

fn json_ball(ball: &RealBall) -> String {
    format!(
        r#"{{"lower":{},"upper":{},"precision_bits":{}}}"#,
        json_rational(&ball.lower()),
        json_rational(&ball.upper()),
        ball.precision().bits()
    )
}

fn lean_identifier(name: &str) -> bool {
    name.split('.').all(|segment| {
        let mut chars = segment.bytes();
        chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
            && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'\''))
            && !matches!(
                segment,
                "_" | "by"
                    | "let"
                    | "if"
                    | "then"
                    | "else"
                    | "match"
                    | "with"
                    | "in"
                    | "where"
                    | "do"
                    | "fun"
                    | "theorem"
                    | "example"
                    | "axiom"
                    | "namespace"
                    | "section"
                    | "end"
                    | "open"
                    | "import"
                    | "def"
                    | "have"
                    | "show"
                    | "as"
            )
    })
}

fn lean_rational(value: &BigRational) -> String {
    if value.is_integer() {
        format!("({} : ℝ)", value.numer())
    } else {
        format!("(({} : ℝ) / {})", value.numer(), value.denom())
    }
}

fn lean_radical(value: &BigRational) -> String {
    format!("Real.sqrt {}", lean_rational(value))
}

fn lean_formula(formula: &RadicalSum) -> String {
    if formula.0.is_empty() {
        return "(0 : ℝ)".to_owned();
    }
    let terms: Vec<_> = formula
        .0
        .iter()
        .map(|(root, coefficient)| {
            let c = lean_rational(coefficient);
            if root.is_one() {
                c
            } else {
                format!("{c} * {}", lean_radical(root))
            }
        })
        .collect();
    format!("({})", terms.join(" + "))
}

fn append_lean_arithmetic(
    script: &mut String,
    name: &str,
    numerator: &RadicalSum,
    denominator: &RadicalSum,
    lower: &BigRational,
    precision: BinaryPrecision,
) -> Result<()> {
    let den = lean_formula(denominator);
    writeln!(
        script,
        "theorem {name} : {} ≤ {} / {den} := by",
        lean_rational(lower),
        lean_formula(numerator)
    )
    .unwrap();
    let roots: BTreeSet<_> = numerator
        .0
        .keys()
        .chain(denominator.0.keys())
        .filter(|r| !r.is_one())
        .collect();
    let mut hypotheses = Vec::new();
    for (i, root) in roots.into_iter().enumerate() {
        let atom = lean_radical(root);
        let bound = sqrt_ball(root, precision)?;
        writeln!(
            script,
            "  have sq_{i} : ({atom}) ^ 2 = {} := Real.sq_sqrt (by norm_num)",
            lean_rational(root)
        )
        .unwrap();
        for (side, endpoint, relation) in
            [("lo", bound.lower(), true), ("hi", bound.upper(), false)]
        {
            let name = format!("{side}_{i}");
            hypotheses.push(name.clone());
            let bound = lean_rational(&endpoint);
            let (lo, hi) = if relation {
                (&bound, &atom)
            } else {
                (&atom, &bound)
            };
            writeln!(script, "  have {name} : {lo} ≤ {hi} := by\n    by_contra! h\n    have hp : 0 < {lo} + {hi} := by positivity\n    have hm := mul_pos (sub_pos.mpr h) hp\n    nlinarith only [hm, sq_{i}]").unwrap();
        }
    }
    writeln!(
        script,
        "  have hden : 0 < {den} := by positivity\n  apply (le_div_iff₀ hden).2"
    )
    .unwrap();
    if hypotheses.is_empty() {
        script.push_str("  norm_num\n");
    } else {
        writeln!(script, "  linarith only [{}]", hypotheses.join(", ")).unwrap();
    }
    Ok(())
}

fn integer(n: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(n))
}
fn rational(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

/// A linear combination of nonnegative square roots, keyed by their rational square class.
#[derive(Default)]
struct RadicalSum(BTreeMap<BigRational, BigRational>);

impl RadicalSum {
    fn rational(value: BigRational) -> Self {
        let mut result = Self::default();
        result.add(&BigRational::one(), value);
        result
    }

    fn add(&mut self, root: &BigRational, coefficient: BigRational) {
        if root.is_zero() || coefficient.is_zero() {
            return;
        }
        if let Some(existing) = self.0.get_mut(root) {
            *existing += coefficient;
        } else if let Some(scale) = rational_sqrt(root) {
            *self.0.entry(BigRational::one()).or_default() += coefficient * scale;
        } else if let Some((class, factor)) = self
            .0
            .keys()
            .find_map(|class| rational_sqrt(&(root / class)).map(|factor| (class.clone(), factor)))
        {
            *self.0.get_mut(&class).expect("known square class") += coefficient * factor;
        } else {
            self.0.insert(root.clone(), coefficient);
        }
    }

    fn ball(&self, precision: BinaryPrecision) -> Result<RealBall> {
        let terms = self
            .0
            .iter()
            .map(|(root, coefficient)| {
                Ok(scale_nonnegative(&sqrt_ball(root, precision)?, coefficient))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(positive_sum(terms, precision))
    }

    fn expr(&self) -> Expr {
        Expr::add(self.0.iter().map(|(root, coefficient)| {
            let root =
                Expr::pow_rational(Expr::from_normalized_rational(root.clone()), rational(1, 2))
                    .expect("nonnegative radicand");
            Expr::mul([Expr::from_normalized_rational(coefficient.clone()), root])
        }))
    }

    fn ratio(&self, denominator: &Self) -> Option<BigRational> {
        let (root, coefficient) = denominator.0.first_key_value()?;
        let scale = self
            .0
            .iter()
            .find_map(|(r, c)| rational_sqrt(&(r / root)).map(|factor| factor * c / coefficient))
            .unwrap_or_default();
        let mut difference = Self(self.0.clone());
        for (root, c) in &denominator.0 {
            difference.add(root, -&scale * c);
        }
        difference.0.values().all(Zero::is_zero).then_some(scale)
    }
}

fn weighted_formula(
    tensor: &WeightedHypergraphTensor,
    formulas: &BTreeMap<u16, RadicalSum>,
) -> RadicalSum {
    let mut numerator = RadicalSum::default();
    for (mask, weight) in tensor.weights() {
        for (root, coefficient) in &formulas[mask].0 {
            numerator.add(root, weight * coefficient);
        }
    }
    numerator
}

fn rational_sqrt(value: &BigRational) -> Option<BigRational> {
    let n = value.numer().sqrt();
    let d = value.denom().sqrt();
    (&n * &n == *value.numer() && &d * &d == *value.denom()).then(|| BigRational::new(n, d))
}

fn sqrt_ball(value: &BigRational, precision: BinaryPrecision) -> Result<RealBall> {
    if let Some(exact) = rational_sqrt(value) {
        return Ok(RealBall::from_rational(&exact, precision));
    }
    // Keep every strictly positive radicand away from zero at fixed absolute ball precision.
    let scale = BigRational::new(value.numer().sqrt(), value.denom().sqrt());
    let normalized = value / (&scale * &scale);
    let ball = RealBall::from_rational(&normalized, precision)
        .sqrt()
        .map_err(|_| TcsError::LimitExceeded("primal square root"))?;
    Ok(scale_nonnegative(&ball, &scale))
}

fn scale_nonnegative(ball: &RealBall, scale: &BigRational) -> RealBall {
    RealBall::from_bounds(ball.lower() * scale, ball.upper() * scale, ball.precision())
        .expect("nonnegative scale preserves order")
}

fn positive_sum(terms: impl IntoIterator<Item = RealBall>, precision: BinaryPrecision) -> RealBall {
    let (lo, hi) = terms.into_iter().fold(
        (BigRational::zero(), BigRational::zero()),
        |(lo, hi), term| (lo + term.lower(), hi + term.upper()),
    );
    RealBall::from_bounds(lo, hi, precision).expect("sums preserve order")
}

fn perimeter<const D: usize>(points: &[[BigRational; D]], hull: &[usize]) -> RadicalSum {
    let mut result = RadicalSum::default();
    for (i, j) in boundary_edges(hull) {
        result.add(&squared_distance(&points[i], &points[j]), rational(1, 2));
    }
    result
}

fn squared_distance<const D: usize>(a: &[BigRational; D], b: &[BigRational; D]) -> BigRational {
    difference(a, b).iter().map(|d| d * d).sum()
}

fn volume_3d(
    points: &[[BigRational; 3]],
    hull: &Hull3<BigRational>,
    precision: BinaryPrecision,
) -> Result<RealBall> {
    let (facets, edges) = match hull {
        Hull3::Flat(boundary) => return perimeter(points, boundary).ball(precision),
        Hull3::Solid { facets, edges } => (facets, edges),
    };
    let pi = RealBall::pi(precision).map_err(|_| TcsError::LimitExceeded("primal pi enclosure"))?;
    let mut terms = Vec::with_capacity(edges.len());
    for (&(u, v), &[f, g]) in edges {
        let a = &facets[f].normal;
        let b = &facets[g].normal;
        let length = sqrt_ball(&squared_distance(&points[u], &points[v]), precision)?;
        let dot = dot3(a, b);
        if dot.is_zero() {
            terms.push(scale_nonnegative(&length, &rational(1, 4)));
            continue;
        }
        let cos_sq = &dot * &dot / (dot3(a, a) * dot3(b, b));
        let magnitude = sqrt_ball(&cos_sq, precision)?;
        let estimate = if dot.is_negative() {
            magnitude.neg()
        } else {
            magnitude
        };
        let clipped = RealBall::from_bounds(
            estimate.lower().max(-BigRational::one()),
            estimate.upper().min(BigRational::one()),
            precision,
        )
        .expect("Cauchy–Schwarz");
        let angle = clipped
            .acos()
            .map_err(|_| TcsError::LimitExceeded("primal exterior angle"))?;
        let fraction = angle
            .div(&pi)
            .map_err(|_| TcsError::LimitExceeded("primal angle normalization"))?;
        let lo = length.lower() * fraction.lower().max(BigRational::zero()) * rational(1, 2);
        let hi = length.upper() * fraction.upper().min(BigRational::one()) * rational(1, 2);
        terms.push(RealBall::from_bounds(lo, hi, precision).expect("angle and length enclosures"));
    }
    Ok(positive_sum(terms, precision))
}

/// The floating predicate is only used to rank candidate placements, never to certify them.
trait HullScalar: Clone + Signed + PartialOrd {
    fn side(&self) -> Ordering;
}

impl HullScalar for BigRational {
    fn side(&self) -> Ordering {
        self.cmp(&Self::zero())
    }
}

impl HullScalar for f64 {
    fn side(&self) -> Ordering {
        if self.abs() <= 1e-12 {
            Ordering::Equal
        } else {
            self.total_cmp(&0.0)
        }
    }
}

fn difference<T: Clone + Sub<Output = T>, const D: usize>(a: &[T; D], b: &[T; D]) -> [T; D] {
    std::array::from_fn(|i| a[i].clone() - b[i].clone())
}

fn dot3<T: Clone + Mul<Output = T> + std::iter::Sum>(a: &[T; 3], b: &[T; 3]) -> T {
    a.iter().zip(b).map(|(x, y)| x.clone() * y.clone()).sum()
}

fn cross3<T: HullScalar>(a: &[T; 3], b: &[T; 3]) -> [T; 3] {
    std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        a[j].clone() * b[k].clone() - a[k].clone() * b[j].clone()
    })
}

fn ordered_sites<T: HullScalar, const D: usize>(points: &[[T; D]]) -> Vec<usize> {
    let mut order: Vec<_> = (0..points.len()).collect();
    order.sort_by(|&i, &j| {
        points[i]
            .partial_cmp(&points[j])
            .expect("ordered coordinates")
    });
    order.dedup_by(|i, j| points[*i] == points[*j]);
    order
}

fn hull_2d<T: HullScalar>(points: &[[T; 2]]) -> Vec<usize> {
    let order = ordered_sites(points);
    if order.len() <= 2 {
        return order;
    }
    let chain = |sites: &mut dyn Iterator<Item = &usize>| {
        let mut hull: Vec<usize> = Vec::new();
        for &i in sites {
            while let [.., a, b] = hull.as_slice() {
                let [ux, uy] = difference(&points[*b], &points[*a]);
                let [vx, vy] = difference(&points[i], &points[*a]);
                if (ux * vy - uy * vx).side() == Ordering::Greater {
                    break;
                }
                hull.pop();
            }
            hull.push(i);
        }
        hull.pop();
        hull
    };
    let mut hull = chain(&mut order.iter());
    hull.extend(chain(&mut order.iter().rev()));
    hull
}

fn boundary_edges(hull: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    hull.iter()
        .copied()
        .zip(hull.iter().copied().cycle().skip(1))
        .filter(|(i, j)| i != j)
}

fn planar_boundary<T: HullScalar>(
    points: &[[T; 3]],
    sites: &[usize],
    normal: &[T; 3],
) -> Vec<usize> {
    let axis = (0..3)
        .max_by(|&i, &j| {
            normal[i]
                .abs()
                .partial_cmp(&normal[j].abs())
                .expect("ordered normal coordinates")
        })
        .expect("three axes");
    let projection: Vec<_> = sites
        .iter()
        .map(|&i| {
            [
                points[i][(axis + 1) % 3].clone(),
                points[i][(axis + 2) % 3].clone(),
            ]
        })
        .collect();
    hull_2d(&projection).into_iter().map(|i| sites[i]).collect()
}

struct Facet<T> {
    boundary: Vec<usize>,
    normal: [T; 3],
}

enum Hull3<T> {
    Flat(Vec<usize>),
    Solid {
        facets: Vec<Facet<T>>,
        edges: BTreeMap<(usize, usize), [usize; 2]>,
    },
}

fn exact_hull_3d(points: &[[BigRational; 3]]) -> Hull3<BigRational> {
    hull_3d(points).expect("every edge of an exact solid convex hull has two facets")
}

fn hull_3d<T: HullScalar + std::iter::Sum>(points: &[[T; 3]]) -> Option<Hull3<T>> {
    let order = ordered_sites(points);
    let [first, .., last] = order.as_slice() else {
        return Some(Hull3::Flat(order));
    };
    let origin = &points[*first];
    let axis = difference(&points[*last], origin);
    let Some(normal) = order
        .iter()
        .map(|&i| cross3(&axis, &difference(&points[i], origin)))
        .find(|normal| normal.iter().any(|entry| entry.side() != Ordering::Equal))
    else {
        return Some(Hull3::Flat(vec![*first, *last]));
    };
    if order
        .iter()
        .all(|&i| dot3(&normal, &difference(&points[i], origin)).side() == Ordering::Equal)
    {
        return Some(Hull3::Flat(planar_boundary(points, &order, &normal)));
    }

    // A supporting plane is identified by *all* sites it contains, not by its generating triple.
    let mut planes = BTreeMap::new();
    for (a, &i) in order.iter().enumerate() {
        let origin = &points[i];
        for (b, &j) in order.iter().enumerate().skip(a + 1) {
            let u = difference(&points[j], origin);
            for &k in &order[(b + 1)..] {
                let normal = cross3(&u, &difference(&points[k], origin));
                if normal.iter().all(|x| x.side() == Ordering::Equal) {
                    continue;
                }
                if let Some((sites, outward)) = supporting_plane(points, &order, origin, normal) {
                    planes.entry(sites).or_insert(outward);
                }
            }
        }
    }
    let facets: Vec<_> = planes
        .into_iter()
        .map(|(sites, normal)| Facet {
            boundary: planar_boundary(points, &sites, &normal),
            normal,
        })
        .collect();
    let mut adjacent = BTreeMap::<_, Vec<usize>>::new();
    for (facet, face) in facets.iter().enumerate() {
        for (a, b) in boundary_edges(&face.boundary) {
            adjacent
                .entry((a.min(b), a.max(b)))
                .or_default()
                .push(facet);
        }
    }
    let edges = adjacent
        .into_iter()
        .map(|(ends, faces)| {
            let [a, b] = faces.as_slice() else {
                return None;
            };
            (a != b).then_some((ends, [*a, *b]))
        })
        .collect::<Option<_>>()?;
    (facets.len() >= 4).then_some(Hull3::Solid { facets, edges })
}

fn supporting_plane<T: HullScalar + std::iter::Sum>(
    points: &[[T; 3]],
    order: &[usize],
    origin: &[T; 3],
    normal: [T; 3],
) -> Option<(Vec<usize>, [T; 3])> {
    let mut side = Ordering::Equal;
    let mut coplanar = Vec::new();
    for &i in order {
        let sign = dot3(&normal, &difference(&points[i], origin)).side();
        if sign == Ordering::Equal {
            coplanar.push(i);
        } else if side == Ordering::Equal {
            side = sign;
        } else if sign != side {
            return None;
        }
    }
    match side {
        Ordering::Less => Some((coplanar, normal)),
        Ordering::Greater => Some((coplanar, normal.map(|v| -v))),
        Ordering::Equal => None,
    }
}

fn symmetric_seeds(sites: usize, dimension: usize) -> Vec<Vec<f64>> {
    let ring = |size| -> Vec<[f64; 3]> {
        (0..size)
            .map(|i| {
                let theta = std::f64::consts::TAU
                    * f64::from(u32::try_from(i).expect("bounded sites"))
                    / f64::from(u32::try_from(size).expect("bounded sites"));
                [theta.cos(), theta.sin(), 0.0]
            })
            .collect()
    };
    let mut seeds = vec![ring(sites)];
    if dimension == 3 && sites >= 4 {
        if sites == 4 {
            seeds.push(vec![
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
            ]);
        } else {
            let mut bipyramid = ring(sites - 2);
            bipyramid.extend([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]);
            seeds.push(bipyramid);
        }
    }
    seeds
        .into_iter()
        .map(|seed| {
            seed[1..]
                .iter()
                .flat_map(|point| {
                    (0..dimension)
                        .map(|j| point[j] - seed[0][j])
                        .collect::<Vec<_>>()
                })
                .collect()
        })
        .collect()
}

fn random_seed(restart: usize, size: usize) -> Vec<f64> {
    let mut state = (restart as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..size)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let a = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let b = (a ^ (a >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let fraction = ((b ^ (b >> 31)) >> 32) as u32;
            2.0 * f64::from(fraction) / 4_294_967_296.0 - 1.0
        })
        .collect()
}

fn round_coordinates(candidate: &[f64], dimension: usize, max_denom: u64) -> Vec<Vec<BigRational>> {
    std::iter::once(vec![BigRational::zero(); dimension])
        .chain(candidate.chunks_exact(dimension).map(|point| {
            point
                .iter()
                .map(|&x| round_to_rational(x, max_denom))
                .collect()
        }))
        .collect()
}

fn round_to_rational(value: f64, max_denom: u64) -> BigRational {
    let target = BigRational::from_float(value).expect("finite search coordinate");
    let cap = BigInt::from(max_denom);
    if target.denom() <= &cap {
        return target;
    }
    let abs = target.abs();
    let (mut n, mut d) = (abs.numer().clone(), abs.denom().clone());
    let (mut p0, mut q0, mut p1, mut q1): (BigInt, BigInt, BigInt, BigInt) =
        (0.into(), 1.into(), 1.into(), BigInt::zero());
    loop {
        let term = &n / &d;
        let q = &q0 + &term * &q1;
        if q > cap {
            break;
        }
        (p0, p1) = (p1.clone(), p0 + &term * &p1);
        (q0, q1) = (q1, q);
        (n, d) = (d.clone(), n - term * &d);
    }
    let k = (cap - &q0) / &q1;
    let a = BigRational::new(p0 + &k * &p1, q0 + &k * &q1);
    let b = BigRational::new(p1, q1);
    let rounded = if (&b - &abs).abs() <= (&a - abs).abs() {
        b
    } else {
        a
    };
    if target.is_negative() {
        -rounded
    } else {
        rounded
    }
}

struct FloatObjective {
    dimension: usize,
    subsets: Vec<(Vec<usize>, f64)>,
}

impl FloatObjective {
    fn new(tensor: &WeightedHypergraphTensor, dimension: usize) -> Self {
        let max_weight = tensor.weights().values().max();
        let subsets = tensor
            .weights()
            .iter()
            .map(|(&mask, weight)| {
                let normalized = weight / max_weight.expect("nonempty weights");
                (
                    mask_vertices(mask),
                    normalized.to_f64().expect("bounded normalized weight"),
                )
            })
            .collect();
        Self { dimension, subsets }
    }

    fn score(&self, coordinates: &[f64]) -> f64 {
        let scale = coordinates
            .iter()
            .fold(0.0_f64, |scale, x| scale.max(x.abs()));
        if scale == 0.0 || !scale.is_finite() {
            return f64::NEG_INFINITY;
        }
        let points: Vec<_> = std::iter::once([0.0; 3])
            .chain(
                coordinates
                    .chunks_exact(self.dimension)
                    .map(|row| std::array::from_fn(|i| row.get(i).copied().unwrap_or(0.0) / scale)),
            )
            .collect();
        let Some(denominator) = approximate_volume(&points, self.dimension) else {
            return f64::NEG_INFINITY;
        };
        if denominator <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let mut total = 0.0;
        for (sites, weight) in &self.subsets {
            let subset: Vec<_> = sites.iter().map(|&site| points[site]).collect();
            let Some(value) = approximate_volume(&subset, self.dimension) else {
                return f64::NEG_INFINITY;
            };
            total += weight * value;
        }
        total / denominator
    }
}

fn approximate_volume(points: &[[f64; 3]], dimension: usize) -> Option<f64> {
    let length = |i: usize, j: usize| {
        let delta = difference(&points[i], &points[j]);
        dot3(&delta, &delta).sqrt()
    };
    let half_perimeter =
        |hull: &[usize]| boundary_edges(hull).map(|(i, j)| length(i, j)).sum::<f64>() / 2.0;
    if dimension == 2 {
        let projected: Vec<_> = points.iter().map(|p| [p[0], p[1]]).collect();
        return Some(half_perimeter(&hull_2d(&projected)));
    }
    match hull_3d(points)? {
        Hull3::Flat(hull) => Some(half_perimeter(&hull)),
        Hull3::Solid { facets, edges } => Some(
            edges
                .into_iter()
                .map(|((i, j), [f, g])| {
                    let a = &facets[f].normal;
                    let b = &facets[g].normal;
                    let cosine = dot3(a, b) / (dot3(a, a) * dot3(b, b)).sqrt();
                    length(i, j) * cosine.clamp(-1.0, 1.0).acos() / std::f64::consts::TAU
                })
                .sum(),
        ),
    }
}

fn nelder_mead(
    start: Vec<f64>,
    iterations: usize,
    objective: impl Fn(&[f64]) -> f64,
) -> Result<Vec<f64>> {
    let size = start.len();
    let evaluate = |point: Vec<f64>| (objective(&point), point);
    let mut simplex = vec![evaluate(start.clone())];
    simplex.extend((0..size).map(|i| {
        let mut point = start.clone();
        point[i] += 0.15;
        evaluate(point)
    }));
    for _ in 0..iterations {
        symrs_core::check_cancelled()?;
        simplex.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (worst_score, worst) = &simplex[size];
        let best = &simplex[0];
        if simplex[1..]
            .iter()
            .all(|(_, point)| point.iter().zip(&best.1).all(|(a, b)| (a - b).abs() < 1e-8))
        {
            break;
        }
        let dimensions = f64::from(u32::try_from(size).expect("bounded simplex dimension"));
        let center: Vec<_> = (0..size)
            .map(|i| simplex[..size].iter().map(|(_, p)| p[i]).sum::<f64>() / dimensions)
            .collect();
        let ray = |factor: f64| {
            evaluate(
                center
                    .iter()
                    .zip(worst)
                    .map(|(c, w)| c + factor * (c - w))
                    .collect(),
            )
        };
        let reflected = ray(1.0);
        if reflected.0 > best.0 {
            let expanded = ray(2.0);
            simplex[size] = if expanded.0 > reflected.0 {
                expanded
            } else {
                reflected
            };
        } else if reflected.0 > simplex[size - 1].0 {
            simplex[size] = reflected;
        } else {
            let outside = reflected.0 > *worst_score;
            let contracted = ray(if outside { 0.5 } else { -0.5 });
            if contracted.0 > if outside { reflected.0 } else { *worst_score } {
                simplex[size] = contracted;
            } else {
                let origin = best.1.clone();
                for vertex in &mut simplex[1..] {
                    for (coordinate, pivot) in vertex.1.iter_mut().zip(&origin) {
                        *coordinate = (*coordinate + pivot) * 0.5;
                    }
                    vertex.0 = objective(&vertex.1);
                }
            }
        }
    }
    simplex.sort_by(|a, b| b.0.total_cmp(&a.0));
    Ok(simplex.swap_remove(0).1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn precision() -> BinaryPrecision {
        BinaryPrecision::new(128).unwrap()
    }

    fn coordinates<const D: usize>(points: &[[i64; D]]) -> Vec<Vec<BigRational>> {
        points
            .iter()
            .map(|p| p.iter().copied().map(integer).collect())
            .collect()
    }

    fn tetrahedron() -> [(BigRational, BigRational, BigRational); 4] {
        [[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]]
            .map(|[a, b, c]| (integer(a), integer(b), integer(c)))
    }

    fn cube() -> Vec<(BigRational, BigRational, BigRational)> {
        (0..8)
            .map(|i| (integer(i & 1), integer(i >> 1 & 1), integer(i >> 2 & 1)))
            .collect()
    }

    #[test]
    fn segment_and_planar_hulls_handle_duplicate_collinear_and_projected_points() {
        let p = precision();
        let unit = BigRational::one();
        assert_eq!(intrinsic_volume_1d(&[]), BigRational::zero());
        assert_eq!(intrinsic_volume_1d(&[integer(5)]), BigRational::zero());
        assert_eq!(intrinsic_volume_1d(&[integer(0), unit.clone()]), unit);
        let square = vec![
            (integer(0), integer(0)),
            (integer(1), integer(0)),
            (integer(1), integer(1)),
            (integer(0), integer(1)),
            (rational(1, 2), integer(0)),
            (rational(1, 2), rational(1, 2)),
            (integer(1), integer(0)),
        ];
        let (ball, expr, hull) = intrinsic_volume_2d(&square, p).unwrap();
        assert_eq!(ball, RealBall::from_rational(&integer(2), p));
        assert_eq!(expr.as_rational(), Some(&integer(2)));
        assert_eq!(hull, vec![0, 1, 2, 3]);
        let (ball, _, endpoints) = intrinsic_volume_2d(&square[..2], p).unwrap();
        assert_eq!(ball, RealBall::one(p));
        assert_eq!(endpoints, vec![0, 1]);
        let embedded: Vec<_> = square
            .iter()
            .map(|(x, y)| (x.clone(), y.clone(), integer(0)))
            .collect();
        assert_eq!(
            intrinsic_volume_3d(&embedded, p).unwrap(),
            (RealBall::from_rational(&integer(2), p), 0, 0)
        );
        let tilted: Vec<_> = square
            .iter()
            .map(|(x, y)| (x * rational(3, 5), x * rational(4, 5), y.clone()))
            .collect();
        assert_eq!(
            intrinsic_volume_3d(&tilted, p).unwrap(),
            (RealBall::from_rational(&integer(2), p), 0, 0)
        );
        let segment = [0, 2, 1, 2].map(|i| (rational(3 * i, 10), rational(4 * i, 10), integer(0)));
        assert_eq!(
            intrinsic_volume_3d(&segment, p).unwrap(),
            (RealBall::one(p), 0, 0)
        );
        assert_eq!(
            intrinsic_volume_3d(&segment[..1], p).unwrap(),
            (RealBall::zero(p), 0, 0)
        );
    }

    #[test]
    fn cube_supporting_planes_merge_and_tetrahedron_matches_reference() {
        let p = precision();
        let mut points = cube();
        points.extend([
            (rational(1, 2), rational(1, 2), integer(0)),
            (rational(1, 2), integer(1), integer(0)),
            (integer(0), integer(0), integer(0)),
            (rational(1, 2), rational(1, 2), rational(1, 2)),
        ]);
        let (cube, facets, edges) = intrinsic_volume_3d(&points, p).unwrap();
        assert_eq!((facets, edges), (6, 12));
        assert_eq!(cube, RealBall::from_rational(&integer(3), p));
        let (tetra, facets, edges) = intrinsic_volume_3d(&tetrahedron(), p).unwrap();
        assert_eq!((facets, edges), (4, 6));
        let b = |v| RealBall::from_rational(&v, p);
        let pi = RealBall::pi(p).unwrap();
        let reference = b(integer(6))
            .mul(&b(integer(2)).sqrt().unwrap())
            .mul(&b(rational(-1, 3)).acos().unwrap())
            .div(&b(integer(2)).mul(&pi))
            .unwrap();
        let difference = tetra.sub(&reference).abs();
        let tolerance = BigRational::new(1.into(), BigInt::from(10).pow(30));
        assert!(difference.upper() < tolerance);
    }

    #[test]
    fn exact_cut_above_twelve_sites_honors_limits_and_cancellation() {
        let tensor = WeightedHypergraphTensor::from_graph_edges(13, [(0, 12, integer(3))]).unwrap();
        let limits = SpectralGeomLimits::default();
        assert_eq!(limits, SpectralGeomLimits::unbounded());
        let cut = search_euclidean_lower_bound(&tensor, 2, limits).unwrap();
        assert_eq!(cut.exact_ratio, Some(integer(3)));
        assert!(matches!(
            optimize_1d_exact(&tensor, limits.with_max_sites(12)),
            Err(TcsError::LimitExceeded(_))
        ));
        let interrupted = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            optimize_1d_exact(&tensor, limits.with_max_sites(13))
        });
        assert_eq!(
            interrupted,
            Err(TcsError::Cancelled(symrs_core::Cancelled::timeout()))
        );
    }

    #[test]
    fn triangle_accepts_exact_euclidean_and_calibrated_witnesses() {
        let tensor = WeightedHypergraphTensor::triangle();
        let limits = SpectralGeomLimits::default()
            .with_max_search_restarts(4)
            .with_max_search_iterations(32);
        let cut = optimize_1d_exact(&tensor, limits).unwrap();
        let planar = search_euclidean_lower_bound(&tensor, 2, limits).unwrap();
        let arbitrary =
            certify_euclidean_placement(&tensor, 2, coordinates(&[[0, 0], [2, 2], [3, 0]]), limits)
                .unwrap();
        let tripod = evaluate_calibrated_tripod(&tensor, limits).unwrap();
        for cert in [&cut, &planar, &arbitrary, &tripod] {
            cert.verify(limits).unwrap();
        }
        assert_eq!(cut.exact_ratio, Some(integer(2)));
        assert_eq!(planar.exact_ratio, Some(integer(2)));
        assert_eq!(arbitrary.exact_ratio, Some(integer(2)));
        assert_eq!(tripod.exact_ratio, Some(rational(9, 4)));
        assert_eq!(
            tripod.subset_values[&full_mask(3)].midpoint(),
            &rational(8, 3)
        );
        let repeated = search_euclidean_lower_bound(&tensor, 2, limits).unwrap();
        assert_eq!(planar, repeated);
    }

    #[test]
    fn five_cycle_preserves_the_cut_over_the_pentagon() {
        let limits = SpectralGeomLimits::default()
            .with_max_search_restarts(3)
            .with_max_search_iterations(30);
        let tensor = WeightedHypergraphTensor::cycle(5).unwrap();
        let cut = optimize_1d_exact(&tensor, limits).unwrap();
        let seed = symmetric_seeds(5, 2).remove(0);
        let pentagon =
            certify_euclidean_placement(&tensor, 2, round_coordinates(&seed, 2, 1000), limits)
                .unwrap();
        let searched = search_euclidean_lower_bound(&tensor, 2, limits).unwrap();
        for cert in [&cut, &pentagon, &searched] {
            cert.verify(limits).unwrap();
        }
        assert_eq!(cut.exact_ratio, Some(integer(4)));
        assert_eq!(pentagon.exact_ratio, Some(integer(2)));
        assert!(searched.certified_lower_bound() >= cut.certified_lower_bound());
    }

    #[test]
    fn k4_graph_and_three_uniform_tetrahedron_replay() {
        let limits = SpectralGeomLimits::default()
            .with_max_search_restarts(4)
            .with_max_search_iterations(20);
        for tensor in [
            WeightedHypergraphTensor::complete_graph(4).unwrap(),
            WeightedHypergraphTensor::complete_uniform_hypergraph(4, 3).unwrap(),
        ] {
            let cut = optimize_1d_exact(&tensor, limits).unwrap();
            let planar = certify_euclidean_placement(
                &tensor,
                2,
                coordinates(&[[0, 0], [1, 0], [1, 1], [0, 1]]),
                limits,
            )
            .unwrap();
            let solid = certify_euclidean_placement(
                &tensor,
                3,
                tetrahedron()
                    .into_iter()
                    .map(|(x, y, z)| vec![x, y, z])
                    .collect(),
                limits,
            )
            .unwrap();
            let searched = search_euclidean_lower_bound(&tensor, 3, limits).unwrap();
            for cert in [&cut, &planar, &solid, &searched] {
                cert.verify(limits).unwrap();
            }
            assert_eq!(cut.exact_ratio, Some(integer(4)));
            assert!(solid.certified_lower_bound() > rational(328, 100));
            assert!(solid.certified_upper_bound() < rational(330, 100));
            assert!(solid.exact_subset_exprs.is_none());
            assert!(searched.certified_lower_bound() >= cut.certified_lower_bound());
            assert!(searched.certified_lower_bound() >= solid.certified_lower_bound());
        }
    }

    #[test]
    fn certified_ratio_is_stable_under_tiny_rational_scaling() {
        let tensor = WeightedHypergraphTensor::from_graph_edges(3, [(0, 1, integer(1))]).unwrap();
        let limits = SpectralGeomLimits::default();
        let placement = coordinates(&[[0, 0], [1, 1], [2, 0]]);
        let scale = BigRational::new(1.into(), BigInt::from(10).pow(90));
        let tiny = placement
            .iter()
            .map(|point| point.iter().map(|x| x * &scale).collect())
            .collect();
        let unit = certify_euclidean_placement(&tensor, 2, placement, limits).unwrap();
        let small = certify_euclidean_placement(&tensor, 2, tiny, limits).unwrap();
        for cert in [&unit, &small] {
            cert.verify(limits).unwrap();
            assert!(cert.denominator_ball.lower().is_positive());
            assert!(cert.exact_ratio.is_none());
        }
        assert!(unit.ratio_ball.sub(&small.ratio_ball).abs().upper() < rational(1, 1_000_000_000));
    }

    #[test]
    fn calibrated_star_requires_consistent_explicit_subset_costs() {
        let limits = SpectralGeomLimits::default();
        let tensor = WeightedHypergraphTensor::new(
            4,
            [(vec![0, 1, 2], integer(1)), (vec![0, 3], integer(1))],
        )
        .unwrap();
        let arms = vec![integer(1); 4];
        assert!(evaluate_calibrated_star_tree(&tensor, arms.clone(), integer(4), limits).is_err());
        let costs = BTreeMap::from([(0b0111, rational(8, 3)), (0b1111, integer(4))]);
        let cert =
            evaluate_calibrated_star_tree_with_subset_costs(&tensor, arms.clone(), costs, limits)
                .unwrap();
        cert.verify(limits).unwrap();
        assert_eq!(cert.exact_ratio, Some(rational(7, 6)));
        let graph = WeightedHypergraphTensor::complete_graph(4).unwrap();
        assert!(evaluate_calibrated_star_tree(&graph, arms.clone(), integer(1), limits).is_err());
        assert!(evaluate_calibrated_star_tree(&graph, arms, integer(7), limits).is_err());
        let triangle = WeightedHypergraphTensor::triangle();
        let arms = vec![integer(1); 3];
        assert!(
            evaluate_calibrated_star_tree(&triangle, arms.clone(), integer(2), limits).is_err()
        );
        let calibrated =
            evaluate_calibrated_star_tree(&triangle, arms, rational(8, 3), limits).unwrap();
        calibrated.verify(limits).unwrap();
        assert_eq!(calibrated.exact_ratio, Some(rational(9, 4)));
    }

    #[test]
    fn certificate_rejects_tampered_geometry_profile_bounds_and_expressions() {
        let limits = SpectralGeomLimits::default();
        let cert = optimize_1d_exact(&WeightedHypergraphTensor::triangle(), limits).unwrap();
        let mut forged = cert.clone();
        let Placement::Euclidean { coordinates, .. } = &mut forged.placement else {
            panic!("cut placement")
        };
        coordinates[0][0] = integer(2);
        let invalid = |cert: &PrimalLowerBoundCertificate| {
            assert!(matches!(
                cert.verify(limits),
                Err(TcsError::InvalidCertificate(_))
            ));
        };
        invalid(&forged);
        forged = cert.clone();
        forged.ratio_ball = RealBall::from_rational(&integer(3), precision());
        invalid(&forged);
        forged = cert.clone();
        forged
            .subset_values
            .insert(full_mask(3), RealBall::zero(precision()));
        invalid(&forged);
        forged = cert.clone();
        forged.exact_subset_exprs = None;
        invalid(&forged);
        forged = cert.clone();
        forged.axiom_profile = AxiomProfile::calibrated_tripod();
        invalid(&forged);
        let mut forged = evaluate_calibrated_tripod(&cert.tensor, limits).unwrap();
        let Placement::CalibratedMetric { subset_costs, .. } = &mut forged.placement else {
            panic!("tripod placement")
        };
        subset_costs.insert(full_mask(3), integer(2));
        invalid(&forged);
    }

    #[test]
    fn rejects_invalid_placements_and_respects_limits() {
        let limits = SpectralGeomLimits::default();
        let tensor = WeightedHypergraphTensor::triangle();
        for (dim, coords) in [
            (0, vec![vec![]; 3]),
            (2, coordinates(&[[1], [2], [3]])),
            (3, coordinates(&[[1, 1, 1], [1, 1, 1], [1, 1, 1]])),
        ] {
            assert!(matches!(
                certify_euclidean_placement(&tensor, dim, coords, limits),
                Err(TcsError::InvalidInput(_))
            ));
        }
        assert!(matches!(
            search_euclidean_lower_bound(&tensor, 4, limits),
            Err(TcsError::Unsupported(_))
        ));
        assert!(matches!(
            optimize_1d_exact(&tensor, limits.with_max_sites(2)),
            Err(TcsError::LimitExceeded(_))
        ));
        let low = limits.with_ball_precision_bits(32);
        let cert = optimize_1d_exact(&tensor, low).unwrap();
        cert.verify(limits).unwrap();
        assert!(matches!(
            cert.verify(low.with_ball_precision_bits(16)),
            Err(TcsError::LimitExceeded(_))
        ));
    }

    #[test]
    fn exports_include_profiles_formulas_and_full_solid_metadata() {
        let limits = SpectralGeomLimits::default();
        let tensor = WeightedHypergraphTensor::triangle();
        let cut = optimize_1d_exact(&tensor, limits).unwrap();
        let planar =
            certify_euclidean_placement(&tensor, 2, coordinates(&[[0, 0], [2, 1], [3, 0]]), limits)
                .unwrap();
        let tripod = evaluate_calibrated_tripod(&tensor, limits).unwrap();
        let solid = certify_euclidean_placement(
            &WeightedHypergraphTensor::complete_graph(4).unwrap(),
            3,
            tetrahedron()
                .into_iter()
                .map(|(x, y, z)| vec![x, y, z])
                .collect(),
            limits,
        )
        .unwrap();
        for (cert, tag) in [
            (&cut, "euclidean_gram_psd_1d"),
            (&planar, "euclidean_gram_psd_2d"),
            (&tripod, "calibrated_tripod"),
            (&solid, "euclidean_gram_psd_3d"),
        ] {
            cert.verify(limits).unwrap();
            let json = cert.to_json();
            assert!(json.starts_with('{') && json.ends_with('}'));
            assert!(json.contains(r#""axiom_profile":{"name": "#.trim_end()));
            assert!(json.contains(&json_string(tag)));
            let lean = cert.export_lean4("primal_witness").unwrap();
            assert!(lean.contains(tag));
            assert!(lean.contains(&json));
            assert!(!lean.contains("sorry"));
            if cert == &solid {
                assert!(lean.contains("4 facets, 6 edges") && lean.contains("outward normal"));
            } else {
                assert!(lean.contains("theorem primal_witness") && lean.contains("le_div_iff₀"));
            }
        }
        assert!(
            planar
                .export_lean4("primal_witness")
                .unwrap()
                .contains("Real.sqrt")
        );
        assert!(cut.export_lean4("bad name").is_err());
    }

    #[test]
    fn continued_fractions_choose_bounded_convergents_or_semiconvergents() {
        assert_eq!(round_to_rational(0.5, 2), rational(1, 2));
        assert_eq!(round_to_rational(std::f64::consts::PI, 7), rational(22, 7));
        assert_eq!(round_to_rational(-3.25, 3), rational(-10, 3));
        assert_eq!(round_to_rational(0.125, 3), integer(0));
    }
}
