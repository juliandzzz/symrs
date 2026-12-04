//! Cartesian symmetric trace-free (STF) tensors and outgoing gravitational-wave energy flux.
//!
//! The radiative moments use [Thorne’s Cartesian STF convention](https://doi.org/10.1103/RevModPhys.52.299);
//! see also [Blanchet, §2.4.1](https://arxiv.org/html/1310.1528#S2.SS4.SSS1).
//! Cartesian indices are in a three-dimensional Euclidean orthonormal frame. A
//! symmetric component is specified by its counts `[nx, ny, nz]` of x, y and z slots.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{Expr, ExprError};
use thiserror::Error;

mod circular;

pub use circular::{circular_energy_flux_1pn, circular_relative_1pn_coefficient};

/// Radiative moment family in the Cartesian STF convention.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MultipoleKind {
    /// Mass-type radiative moment `U_L`.
    Mass,
    /// Current-type radiative moment `V_L`.
    Current,
}

/// Errors in constructing Cartesian components or evaluating a physical flux.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum RadiationError {
    /// The total rank does not fit in `usize`.
    #[error("Cartesian rank exceeds usize")]
    RankOverflow,
    /// Radiative energy flux begins at the quadrupole.
    #[error("radiative energy flux requires rank >= 2, got {0}")]
    NonRadiativeRank(usize),
    /// An exact expression could not be constructed.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Component of the homogeneous STF projection `v_<i1 … il>` of `v` tensor-powered to rank `l`.
///
/// Every trace subtraction uses `v · v`; this does not assume a unit vector.
/// On the unit sphere this gives the directional tensor `n_<L>`. Rank zero is 1.
///
/// # Errors
/// Returns [`RadiationError::RankOverflow`] if the counts cannot be summed in `usize`.
pub fn stf_direction_component(
    vector: &[Expr; 3],
    powers: [usize; 3],
) -> Result<Expr, RadiationError> {
    let rank = cartesian_rank(powers)?;
    let norm_squared = Expr::add(vector.iter().map(|v| positive_power(v, 2)));
    let mut terms = Vec::new();
    for_each_stf_term(powers, rank, |remaining, traces, coefficient| {
        let factors = std::iter::once(Expr::from_normalized_rational(coefficient)).chain(
            std::iter::once((&norm_squared, traces))
                .chain(vector.iter().zip(remaining))
                .filter(|&(_, exponent)| exponent != 0)
                .map(|(base, exponent)| positive_power(base, exponent)),
        );
        terms.push(Expr::mul(factors));
    });
    Ok(Expr::add(terms))
}

/// Normalized sphere average `(4π)⁻¹ ∫ n_x^a n_y^b n_z^c dΩ`.
///
/// # Errors
/// Returns [`RadiationError::RankOverflow`] if the powers cannot be summed in `usize`.
pub fn sphere_average_monomial(powers: [usize; 3]) -> Result<BigRational, RadiationError> {
    Ok(monomial_average(powers, cartesian_rank(powers)?))
}

/// Normalized sphere average of `n_<L> n_<M>` for two specified STF components.
///
/// Ranks that differ have zero overlap by orthogonality of spherical harmonics.
///
/// # Errors
/// Returns [`RadiationError::RankOverflow`] if either component rank, or the
/// combined rank of two equal-rank components, cannot fit in `usize`.
pub fn sphere_average_stf_product(
    left: [usize; 3],
    right: [usize; 3],
) -> Result<BigRational, RadiationError> {
    let rank = cartesian_rank(left)?;
    if rank != cartesian_rank(right)? {
        return Ok(BigRational::zero());
    }
    let product_rank = rank.checked_mul(2).ok_or(RadiationError::RankOverflow)?;
    let mut average = BigRational::zero();
    // Against a degree-l harmonic, the trace corrections to the other factor
    // restrict to lower-degree polynomials on the sphere and integrate to zero.
    for_each_stf_term(left, rank, |remaining, traces, coefficient| {
        let powers = std::array::from_fn(|axis| remaining[axis] + right[axis]);
        average += coefficient * monomial_average(powers, product_rank - 2 * traces);
    });
    Ok(average)
}

/// Full Cartesian contraction `A_L B_L` of two symmetric rank-`l` tensors.
///
/// Each callback supplies one component per distinct Cartesian count triple.
/// Every ordering of its slots contributes, with exact multinomial weight.
/// The contraction does not require the tensors to be trace-free.
#[must_use]
pub fn contract_symmetric(
    rank: usize,
    mut left: impl FnMut([usize; 3]) -> Expr,
    mut right: impl FnMut([usize; 3]) -> Expr,
) -> Expr {
    sum_symmetric_components(rank, |powers| Expr::mul([left(powers), right(powers)]))
}

/// Exact coefficient of one outgoing energy-flux term, excluding `G/c^(2l+1)`
/// (mass) or `G/c^(2l+3)` (current).
///
/// This is `a_l = (l+1)(l+2)/[l(l−1)l!(2l+1)!!]` or
/// `b_l = 4l² a_l/(l+1)²` in Blanchet’s Eq. (183a) and Table 1.
///
/// # Errors
/// Returns [`RadiationError::NonRadiativeRank`] below rank two.
pub fn multipole_energy_coefficient(
    kind: MultipoleKind,
    rank: usize,
) -> Result<BigRational, RadiationError> {
    if rank < 2 {
        return Err(RadiationError::NonRadiativeRank(rank));
    }
    Ok(multipole_energy_weight(kind, rank))
}

/// Contribution of a single radiative moment to the power carried away by waves.
///
/// `derivative` supplies the Cartesian STF components of `dU_L/dt` (mass) or
/// `dV_L/dt` (current), evaluated at retarded time. At leading order these
/// are the `(l+1)`-th time derivatives of the respective source moments. The
/// mass quadrupole, mass octupole and current quadrupole terms are respectively
/// `G/(5c^5) · I^(3)_ij I^(3)_ij`, `G/(189c^7) · I^(4)_ijk I^(4)_ijk`, and
/// `16G/(45c^7) · J^(3)_ij J^(3)_ij` at that order. The latter two terms alone
/// are not the full relative 1PN flux; this function does not compute moments.
///
/// # Errors
/// Returns [`RadiationError::NonRadiativeRank`] below rank two or an expression
/// error if `light_speed` is exactly zero.
pub fn multipole_energy_flux(
    kind: MultipoleKind,
    rank: usize,
    mut derivative: impl FnMut([usize; 3]) -> Expr,
    gravitational_constant: &Expr,
    light_speed: &Expr,
) -> Result<Expr, RadiationError> {
    let coefficient = multipole_energy_coefficient(kind, rank)?;
    let offset = match kind {
        MultipoleKind::Mass => 1u8,
        MultipoleKind::Current => 3u8,
    };
    let inverse_speed = Expr::pow(light_speed.clone(), -(BigInt::from(rank) * 2u8 + offset))?;
    Ok(Expr::mul([
        Expr::from_normalized_rational(coefficient),
        gravitational_constant.clone(),
        inverse_speed,
        sum_symmetric_components(rank, |powers| positive_power(&derivative(powers), 2)),
    ]))
}

/// Newtonian circular binary luminosity `32 G⁴ μ² M³ / (5 c⁵ r⁵)`.
///
/// This is the circular limit of [Peters–Mathews](https://doi.org/10.1103/PhysRev.131.435),
/// with total mass `M`, reduced mass `μ` and binary separation `r`, using
/// Kepler’s law `Ω² = GM/r³`. The physical domain has positive masses,
/// separation, light speed and gravitational constant.
///
/// # Errors
/// Returns an expression error when `light_speed` or `separation` is exactly zero.
pub fn peters_mathews_circular_flux(
    gravitational_constant: &Expr,
    light_speed: &Expr,
    total_mass: &Expr,
    reduced_mass: &Expr,
    separation: &Expr,
) -> Result<Expr, ExprError> {
    Ok(Expr::mul([
        Expr::from_normalized_rational(BigRational::new(32.into(), 5.into())),
        positive_power(gravitational_constant, 4),
        positive_power(reduced_mass, 2),
        positive_power(total_mass, 3),
        Expr::pow(light_speed.clone(), -5)?,
        Expr::pow(separation.clone(), -5)?,
    ]))
}

/// Orbit-averaged Newtonian luminosity of a bound eccentric Keplerian binary.
///
/// Uses the [Peters–Mathews](https://doi.org/10.1103/PhysRev.131.435)
/// enhancement `(1 + 73 e²/24 + 37 e⁴/96) / (1 − e²)^(7/2)` (also in Blanchet’s
/// [Eq. (563a)](https://arxiv.org/html/1310.1528#S3.E563)). The average is over
/// orbital time, not true or eccentric anomaly. The supplied `semi_major_axis`
/// is that of the relative orbit, and `eccentricity` is in `[0, 1)`.
///
/// # Errors
/// Returns an expression error for exactly zero light speed or semi-major
/// axis, or when an exact eccentricity makes `1 − e²` nonpositive.
pub fn peters_mathews_eccentric_flux(
    gravitational_constant: &Expr,
    light_speed: &Expr,
    total_mass: &Expr,
    reduced_mass: &Expr,
    semi_major_axis: &Expr,
    eccentricity: &Expr,
) -> Result<Expr, ExprError> {
    let e2 = positive_power(eccentricity, 2);
    let one_minus_e2 = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), e2.clone()])]);
    let reciprocal = Expr::pow_rational(one_minus_e2, BigRational::new((-7).into(), 2.into()))?;
    let enhancement = Expr::add([
        Expr::integer(1),
        Expr::mul([
            Expr::from_normalized_rational(BigRational::new(73.into(), 24.into())),
            e2,
        ]),
        Expr::mul([
            Expr::from_normalized_rational(BigRational::new(37.into(), 96.into())),
            positive_power(eccentricity, 4),
        ]),
    ]);
    Ok(Expr::mul([
        peters_mathews_circular_flux(
            gravitational_constant,
            light_speed,
            total_mass,
            reduced_mass,
            semi_major_axis,
        )?,
        enhancement,
        reciprocal,
    ]))
}

fn multipole_energy_weight(kind: MultipoleKind, rank: usize) -> BigRational {
    debug_assert!(rank >= 2);
    let l = BigInt::from(rank);
    let factorial = (2..=rank).fold(BigInt::one(), |product, k| product * k);
    let denominator = &l * (&l - 1u8) * factorial * odd_product(rank) * (2u8 * &l + 1u8);
    match kind {
        MultipoleKind::Mass => BigRational::new((&l + 1u8) * (&l + 2u8), denominator),
        MultipoleKind::Current => {
            BigRational::new(4u8 * l.pow(2) * (&l + 2u8), denominator * (&l + 1u8))
        }
    }
}

fn cartesian_rank(powers: [usize; 3]) -> Result<usize, RadiationError> {
    powers
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .ok_or(RadiationError::RankOverflow)
}

fn positive_power(base: &Expr, exponent: usize) -> Expr {
    debug_assert!(exponent > 0);
    Expr::pow(base.clone(), exponent).expect("positive integer powers are always defined")
}

fn for_each_stf_term(
    powers: [usize; 3],
    rank: usize,
    mut term: impl FnMut([usize; 3], usize, BigRational),
) {
    let [x, y, z] = powers.map(same_axis_pairings);
    let mut weights = vec![BigRational::one()];
    let max_pairs = (x.len() - 1) + (y.len() - 1) + (z.len() - 1);
    for k in 0..max_pairs {
        // Per-pairing weight: (-1)^k (2l-2k-1)!! / (2l-1)!!.
        let divisor = BigInt::from(rank - k) * 2u8 - 1u8;
        weights.push(-&weights[k] / divisor);
    }
    for (a, ways_x) in x.iter().enumerate() {
        for (b, ways_y) in y.iter().enumerate() {
            let ways_xy = ways_x * ways_y;
            for (c, ways_z) in z.iter().enumerate() {
                let traces = a + b + c;
                let remaining = [powers[0] - 2 * a, powers[1] - 2 * b, powers[2] - 2 * c];
                term(remaining, traces, &weights[traces] * (&ways_xy * ways_z));
            }
        }
    }
}

fn same_axis_pairings(slots: usize) -> Vec<BigInt> {
    let mut counts = vec![BigInt::one()];
    // Choose 2p slots and partition them into unordered pairs. Heterogeneous
    // pairs are excluded because δ_xy = δ_xz = δ_yz = 0.
    for p in 0..slots / 2 {
        let unpaired = slots - 2 * p;
        counts.push(&counts[p] * unpaired * (unpaired - 1) / (2 * (p + 1)));
    }
    counts
}

fn monomial_average(powers: [usize; 3], rank: usize) -> BigRational {
    if powers.iter().any(|power| power % 2 != 0) {
        return BigRational::zero();
    }
    let numerator: BigInt = powers
        .into_iter()
        .map(|power| odd_product(power / 2))
        .product();
    BigRational::new(numerator, odd_product(rank / 2 + 1))
}

/// Product of the first `n` positive odd integers, i.e. `(2n−1)!!`.
fn odd_product(n: usize) -> BigInt {
    (1..=n).fold(BigInt::one(), |product, k| {
        product * (BigInt::from(k) * 2u8 - 1u8)
    })
}

fn sum_symmetric_components(rank: usize, mut component: impl FnMut([usize; 3]) -> Expr) -> Expr {
    let weighted_components = binomial_row(rank).flat_map(|(x, choices_x)| {
        let remaining = rank - x;
        binomial_row(remaining)
            .map(move |(y, choices_y)| ([x, y, remaining - y], &choices_x * choices_y))
    });
    Expr::add(
        weighted_components.map(|(powers, multiplicity)| {
            Expr::mul([Expr::integer(multiplicity), component(powers)])
        }),
    )
}

fn binomial_row(n: usize) -> impl Iterator<Item = (usize, BigInt)> {
    (0..=n).scan(BigInt::one(), move |coefficient, k| {
        let current = coefficient.clone();
        if k < n {
            *coefficient = &current * (n - k) / (k + 1);
        }
        Some((k, current))
    })
}

#[cfg(test)]
mod tests;
