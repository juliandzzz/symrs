//! Vietoris–Rips and Čech filtrations with explicit scale conventions.

mod miniball;

use num_rational::BigRational;
use num_traits::Zero;

use super::{FilteredComplex, FilteredSimplex, FiltrationValue, order_simplices, sealed::Sealed};
use crate::{Result, TopologyError};
use miniball::{cech_from_euclidean_distances, cech_from_points, rounded_sqrt, squared_distance};

/// Vietoris–Rips filtration of Euclidean points, using diameter as the parameter.
/// Includes nonempty simplices up to `max_dimension` and `max_diameter`, inclusively.
/// Membership uses exact binary-rational coordinates and cutoff; births round to `f64`.
///
/// # Errors
/// Returns [`TopologyError::InvalidPointCloud`] for ragged/nonfinite points or a
/// negative/nonfinite cutoff.
pub fn vietoris_rips(
    points: &[Vec<f64>],
    max_dimension: usize,
    max_diameter: f64,
) -> Result<FilteredComplex<f64>> {
    let (points, cutoff) = float_cloud(points, max_diameter)?;
    Ok(rips(points.len(), max_dimension, |i, j| {
        let squared = squared_distance(&points[i], &points[j]);
        (squared <= cutoff).then(|| rounded_sqrt(&squared))
    }))
}

/// Vietoris–Rips filtration with exact squared Euclidean diameters.
///
/// # Errors
/// Returns [`TopologyError::InvalidPointCloud`] for ragged points, invalid
/// rational coordinates, or a negative/invalid squared cutoff.
pub fn vietoris_rips_squared_exact(
    points: &[Vec<BigRational>],
    max_dimension: usize,
    max_diameter_squared: BigRational,
) -> Result<FilteredComplex<BigRational>> {
    let (points, cutoff) = exact_cloud(points, max_diameter_squared)?;
    Ok(rips(points.len(), max_dimension, |i, j| {
        let squared = squared_distance(&points[i], &points[j]);
        (squared <= cutoff).then_some(squared)
    }))
}

/// Vietoris–Rips filtration of a finite symmetric dissimilarity matrix.
/// The parameter uses the supplied units; no triangle inequality is required.
///
/// # Errors
/// Returns [`TopologyError::InvalidDistanceMatrix`] for an invalid matrix or cutoff.
pub fn vietoris_rips_from_distances(
    distances: &[Vec<f64>],
    max_dimension: usize,
    max_scale: f64,
) -> Result<FilteredComplex<f64>> {
    rips_from_distances(distances, max_dimension, max_scale)
}

/// Vietoris–Rips filtration of an exact rational dissimilarity matrix.
/// The parameter uses the supplied units; no triangle inequality is required.
///
/// # Errors
/// Returns [`TopologyError::InvalidDistanceMatrix`] for an invalid matrix or cutoff.
pub fn vietoris_rips_from_distances_exact(
    distances: &[Vec<BigRational>],
    max_dimension: usize,
    max_scale: BigRational,
) -> Result<FilteredComplex<BigRational>> {
    rips_from_distances(distances, max_dimension, max_scale)
}

/// Čech filtration of closed Euclidean balls, using radius as the parameter.
/// Simplex membership is computed exactly on binary-rational input; births are rounded to `f64`.
///
/// # Errors
/// Returns [`TopologyError::InvalidPointCloud`] for ragged/nonfinite points or a
/// negative/nonfinite cutoff.
pub fn cech(
    points: &[Vec<f64>],
    max_dimension: usize,
    max_radius: f64,
) -> Result<FilteredComplex<f64>> {
    let (points, cutoff) = float_cloud(points, max_radius)?;
    Ok(cech_from_points(
        &points,
        max_dimension,
        &cutoff,
        rounded_sqrt,
    ))
}

/// Čech filtration of closed Euclidean balls with exact squared radii.
///
/// # Errors
/// Returns [`TopologyError::InvalidPointCloud`] for ragged points, invalid
/// rational coordinates, or a negative/invalid squared cutoff.
pub fn cech_squared_exact(
    points: &[Vec<BigRational>],
    max_dimension: usize,
    max_radius_squared: BigRational,
) -> Result<FilteredComplex<BigRational>> {
    let (points, cutoff) = exact_cloud(points, max_radius_squared)?;
    Ok(cech_from_points(
        &points,
        max_dimension,
        &cutoff,
        Clone::clone,
    ))
}

/// Čech filtration from a matrix of squared Euclidean distances supplied as `f64`.
/// The cutoff and births use radii, not squared radii. Each entry is interpreted as
/// an exact binary rational and births are rounded to `f64`. Prefer [`cech`] for
/// floating-point coordinates: independently rounded distances might not form a Euclidean matrix.
///
/// # Errors
/// Returns [`TopologyError::InvalidDistanceMatrix`] for an invalid matrix, a matrix that
/// does not admit a Euclidean embedding, or a negative/nonfinite radius cutoff.
pub fn cech_from_squared_distances(
    distances: &[Vec<f64>],
    max_dimension: usize,
    max_radius: f64,
) -> Result<FilteredComplex<f64>> {
    let cutoff = finite_rational(distance_cutoff(max_radius)?).pow(2);
    let distances: Vec<_> = canonical_distances(distances)?
        .into_iter()
        .map(|row| row.into_iter().map(finite_rational).collect())
        .collect();
    cech_from_euclidean_distances(&distances, max_dimension, &cutoff, rounded_sqrt)
        .ok_or(TopologyError::InvalidDistanceMatrix)
}

/// Čech filtration from a rational matrix of squared Euclidean distances.
/// The ambient geometry is the Euclidean affine span; simplex births and cutoff use squared radii.
///
/// # Errors
/// Returns [`TopologyError::InvalidDistanceMatrix`] for an invalid matrix, a matrix that
/// does not admit a Euclidean embedding, or a negative/invalid squared cutoff.
pub fn cech_from_squared_distances_exact(
    distances: &[Vec<BigRational>],
    max_dimension: usize,
    max_radius_squared: BigRational,
) -> Result<FilteredComplex<BigRational>> {
    let cutoff = distance_cutoff(max_radius_squared)?;
    let distances = canonical_distances(distances)?;
    cech_from_euclidean_distances(&distances, max_dimension, &cutoff, Clone::clone)
        .ok_or(TopologyError::InvalidDistanceMatrix)
}

fn distance_cutoff<F: FiltrationValue + Zero>(cutoff: F) -> Result<F> {
    cutoff
        .canonical()
        .filter(|x| x >= &F::zero())
        .ok_or(TopologyError::InvalidDistanceMatrix)
}

fn rips_from_distances<F: FiltrationValue + Zero>(
    distances: &[Vec<F>],
    max_dimension: usize,
    max_scale: F,
) -> Result<FilteredComplex<F>> {
    let cutoff = distance_cutoff(max_scale)?;
    let normalized = canonical_distances(distances)?;
    Ok(rips(normalized.len(), max_dimension, |i, j| {
        let edge = &normalized[i][j];
        (edge <= &cutoff).then(|| edge.clone())
    }))
}

fn canonical_distances<F: FiltrationValue + Zero>(distances: &[Vec<F>]) -> Result<Vec<Vec<F>>> {
    if distances.iter().any(|row| row.len() != distances.len()) {
        return Err(TopologyError::InvalidDistanceMatrix);
    }
    let normalized = canonical_rows(distances).ok_or(TopologyError::InvalidDistanceMatrix)?;
    for (i, row) in normalized.iter().enumerate() {
        if !row[i].is_zero() || (0..i).any(|j| row[j] < F::zero() || row[j] != normalized[j][i]) {
            return Err(TopologyError::InvalidDistanceMatrix);
        }
    }
    Ok(normalized)
}

fn rips<F: FiltrationValue + Zero>(
    count: usize,
    max_dimension: usize,
    distance: impl Fn(usize, usize) -> Option<F>,
) -> FilteredComplex<F> {
    let edges: Vec<Vec<_>> = (0..count)
        .map(|i| (0..i).map(|j| distance(i, j)).collect())
        .collect();
    build_complex(count, max_dimension, |prefix, vertex, parent| {
        let mut birth = parent.cloned().unwrap_or_else(F::zero);
        for &face_vertex in prefix {
            let edge = edges[vertex][face_vertex].as_ref()?;
            if edge > &birth {
                birth = edge.clone();
            }
        }
        Some((birth.clone(), birth))
    })
}

fn build_complex<F: FiltrationValue, S>(
    count: usize,
    max_dimension: usize,
    extend: impl Fn(&[usize], usize, Option<&S>) -> Option<(F, S)>,
) -> FilteredComplex<F> {
    let mut simplices = Vec::new();
    enumerate(
        &mut Vec::new(),
        0..count,
        max_dimension,
        None,
        &extend,
        &mut simplices,
    );
    order_simplices(&mut simplices);
    FilteredComplex { simplices }
}

fn enumerate<F, S>(
    prefix: &mut Vec<usize>,
    candidates: std::ops::Range<usize>,
    max_dimension: usize,
    parent: Option<&S>,
    extend: &impl Fn(&[usize], usize, Option<&S>) -> Option<(F, S)>,
    simplices: &mut Vec<FilteredSimplex<F>>,
) {
    let count = candidates.end;
    for vertex in candidates {
        if let Some((birth, state)) = extend(prefix, vertex, parent) {
            prefix.push(vertex);
            simplices.push(FilteredSimplex {
                vertices: prefix.clone(),
                birth,
            });
            if prefix.len() <= max_dimension {
                enumerate(
                    prefix,
                    vertex + 1..count,
                    max_dimension,
                    Some(&state),
                    extend,
                    simplices,
                );
            }
            prefix.pop();
        }
    }
}

fn float_cloud(points: &[Vec<f64>], cutoff: f64) -> Result<(Vec<Vec<BigRational>>, BigRational)> {
    validate_cloud(points, &cutoff, |x| x.is_finite())?;
    let points = points
        .iter()
        .map(|point| point.iter().copied().map(finite_rational).collect())
        .collect();
    Ok((points, finite_rational(cutoff).pow(2)))
}

fn exact_cloud(
    points: &[Vec<BigRational>],
    cutoff: BigRational,
) -> Result<(Vec<Vec<BigRational>>, BigRational)> {
    let cutoff = cutoff.canonical().ok_or(TopologyError::InvalidPointCloud)?;
    validate_cloud(points, &cutoff, |_| true)?;
    let points = canonical_rows(points).ok_or(TopologyError::InvalidPointCloud)?;
    Ok((points, cutoff))
}

fn validate_cloud<F: FiltrationValue + Zero>(
    points: &[Vec<F>],
    cutoff: &F,
    valid_coordinate: impl Fn(&F) -> bool,
) -> Result<()> {
    let dimension = points.first().map_or(0, Vec::len);
    if !valid_coordinate(cutoff)
        || cutoff < &F::zero()
        || points
            .iter()
            .any(|row| row.len() != dimension || !row.iter().all(&valid_coordinate))
    {
        return Err(TopologyError::InvalidPointCloud);
    }
    Ok(())
}

fn canonical_rows<F: FiltrationValue>(rows: &[Vec<F>]) -> Option<Vec<Vec<F>>> {
    rows.iter()
        .map(|row| row.iter().cloned().map(Sealed::canonical).collect())
        .collect()
}

fn finite_rational(value: f64) -> BigRational {
    BigRational::from_float(value).expect("validated finite coordinates and cutoff")
}
