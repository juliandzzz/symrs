//! Exact closest-point search in a Gram–Schmidt row space or a Kannan embedding.

use std::num::NonZeroUsize;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::GramSchmidt;
use super::combine_rows;
use super::enumeration::{Exhausted, Objective, SphereSearch};
use super::gso::Projection;

/// The exact CVP search strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CvpMethod {
    /// Search the lattice in Gram–Schmidt coordinates, seeded by Babai nearest-plane rounding.
    #[default]
    Enumeration,
    /// Search the Kannan embedding first. If an embedded shortest vector lies in the lattice
    /// layer instead of the target layer, use the remaining budget for the direct search.
    KannanEmbedding,
}

pub(super) fn closest_coefficients(
    basis: &[Vec<BigInt>],
    gso: &GramSchmidt,
    target: &[BigRational],
    method: CvpMethod,
    max_nodes: NonZeroUsize,
) -> Result<Vec<BigInt>, Exhausted> {
    let projected = gso.project_target(target);
    let babai = gso.nearest_plane_coefficients(&projected);
    let bound = gso.projected_distance(&projected, &babai);
    let mut search = SphereSearch::new(max_nodes);
    if bound.is_zero() {
        return Ok(babai);
    }
    if method == CvpMethod::KannanEmbedding
        && let Some(coefficients) = embedded_coefficients(basis, target, &babai, &mut search)?
    {
        return Ok(coefficients);
    }
    let closer = search.search(gso, 0..basis.len(), Objective::Closest(&projected), bound)?;
    Ok(closer.unwrap_or(babai))
}

fn embedded_coefficients(
    basis: &[Vec<BigInt>],
    target: &[BigRational],
    babai: &[BigInt],
    search: &mut SphereSearch,
) -> Result<Option<Vec<BigInt>>, Exhausted> {
    let scale = common_denominator(target);
    let mut rows: Vec<Vec<BigInt>> = basis
        .iter()
        .map(|row| {
            row.iter()
                .map(|x| x * &scale)
                .chain([BigInt::zero()])
                .collect()
        })
        .collect();
    let mut last: Vec<_> = target
        .iter()
        .map(|q| -q.numer() * (&scale / q.denom()))
        .collect();
    let incumbent = combine_rows(basis, babai);
    let residual: BigInt = incumbent
        .iter()
        .zip(&last)
        .map(|(x, y)| (x * &scale + y).pow(2))
        .sum();
    // The Babai lift has norm² R² + M² < 2M². All |k| >= 2 lifts have norm² >= 4M².
    last.push(residual.sqrt() + BigInt::one());
    rows.push(last);
    let embedded = GramSchmidt::compute(&rows).expect("nonzero height preserves independence");
    let Some(mut coefficients) = search.find_shorter(&embedded, 0..rows.len())? else {
        return Ok(None); // The first row is in layer zero.
    };
    let height = coefficients.pop().expect("embedding has a height row");
    if height.is_zero() {
        return Ok(None);
    }
    assert!(height.abs().is_one(), "higher layers exceed the Babai lift");
    if height.is_negative() {
        for c in &mut coefficients {
            *c = -std::mem::take(c);
        }
    }
    Ok(Some(coefficients))
}

fn common_denominator(target: &[BigRational]) -> BigInt {
    target.iter().fold(BigInt::one(), |scale, q| {
        let denominator = q.denom();
        let mut gcd = denominator.clone();
        let mut rest = &scale % denominator;
        while !rest.is_zero() {
            let remainder = &gcd % &rest;
            gcd = rest;
            rest = remainder;
        }
        (scale / gcd) * denominator
    })
}
