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
mod tests {
    use super::*;
    use symrs_core::{expand, int, rat, sym};

    #[test]
    fn harmonic_projection_has_known_symbolic_rank_four_components() {
        let v = [sym("x"), sym("y"), sym("z")];
        let squares = v.each_ref().map(|coordinate| power(coordinate, 2));
        let norm = Expr::add(squares.iter().cloned());
        let expected = Expr::add([
            Expr::mul([squares[0].clone(), squares[1].clone()]),
            Expr::mul([
                q(-1, 7),
                norm.clone(),
                Expr::add(squares[0..2].iter().cloned()),
            ]),
            Expr::mul([q(1, 35), power(&norm, 2)]),
        ]);
        let mixed = stf_direction_component(&v, [2, 2, 0]).unwrap();
        assert_eq!(expand(&mixed).unwrap(), expand(&expected).unwrap());
        assert_eq!(stf_direction_component(&v, [0; 3]).unwrap(), int(1));
        assert_eq!(stf_direction_component(&v, [0, 0, 1]).unwrap(), v[2]);
    }

    #[test]
    fn rank_six_is_traceless_before_imposing_any_unit_norm_relation() {
        let v = [sym("x"), sym("y"), sym("z")];
        let trace = Expr::add(
            [[4, 1, 1], [2, 3, 1], [2, 1, 3]]
                .map(|powers| stf_direction_component(&v, powers).unwrap()),
        );
        assert_eq!(expand(&trace).unwrap(), int(0));
    }

    #[test]
    fn directional_contraction_has_legendre_kernel() {
        let u = [q(3, 5), q(4, 5), int(0)];
        let v = [q(5, 13), int(0), q(12, 13)];
        let dot = ratio(3, 13);
        let (mut previous, mut legendre) = (BigRational::zero(), BigRational::one());
        let mut normalization = BigRational::one();
        for rank in 0..=7 {
            let value = contract_symmetric(
                rank,
                |powers| stf_direction_component(&u, powers).unwrap(),
                |powers| stf_direction_component(&v, powers).unwrap(),
            );
            assert_eq!(value.as_rational(), Some(&(&normalization * &legendre)));

            let l = BigInt::from(rank);
            let next = (&dot * &legendre * (2u8 * &l + 1u8) - &previous * &l) / (&l + 1u8);
            (previous, legendre) = (legendre, next);
            normalization *= BigRational::new(&l + 1u8, 2u8 * &l + 1u8);
        }
    }

    #[test]
    fn high_rank_projection_and_contraction_exceed_machine_integer_coefficients() {
        let direction = [int(1), int(0), int(0)];
        // For v=e_x the all-x component is P_l(1) divided by the leading
        // coefficient of P_l, namely 2^(-l) binomial(2l,l).
        let axial = stf_direction_component(&direction, [80, 0, 0]).unwrap();
        let expected = BigRational::new(
            BigInt::from(2).pow(80) * factorial(80).pow(2),
            factorial(160),
        );
        assert_eq!(axial.as_rational(), Some(&expected));

        let component = |powers| int(i64::from(powers == [30, 30, 30]));
        let contraction = contract_symmetric(90, component, component);
        let permutations = factorial(90) / factorial(30).pow(3);
        assert!(permutations > BigInt::from(u128::MAX));
        assert_eq!(contraction, Expr::integer(permutations));
    }

    #[test]
    fn sphere_monomials_respect_reflection_and_uniform_axial_distribution() {
        assert_eq!(sphere_average_monomial([0; 3]).unwrap(), ratio(1, 1));
        assert_eq!(sphere_average_monomial([1, 2, 3]).unwrap(), ratio(0, 1));
        assert_eq!(sphere_average_monomial([0, 0, 128]).unwrap(), ratio(1, 129));
        assert_eq!(sphere_average_monomial([2, 2, 2]).unwrap(), ratio(1, 105));
    }

    #[test]
    fn stf_angular_average_has_correct_projector_normalization() {
        // T_xx=n_x²-1/3 and T_xy=n_x n_y on the unit sphere.
        for (a, b, expected) in [
            ([2, 0, 0], [2, 0, 0], ratio(4, 45)),
            ([2, 0, 0], [0, 2, 0], ratio(-2, 45)),
            ([1, 1, 0], [1, 1, 0], ratio(1, 15)),
            ([1, 1, 0], [2, 0, 0], ratio(0, 1)),
            ([1, 0, 0], [3, 0, 0], ratio(0, 1)),
            ([0, 0, 0], [0, 0, 0], ratio(1, 1)),
            // T_xxxx=(8/35) P_4(n_x) and <P_4(n_x)^2>=1/9.
            ([4, 0, 0], [4, 0, 0], ratio(64, 11025)),
        ] {
            assert_eq!(sphere_average_stf_product(a, b).unwrap(), expected);
        }
    }

    #[test]
    fn multipole_flux_matches_direct_transverse_traceless_angular_integration() {
        use MultipoleKind::{Current, Mass};
        // For trace-free S, the squared TT norm is S:S - 2|S n|² + (n·S n)²/2.
        // Mass quadrupole: S=diag(1,-1,0). Mass octupole: S_ij=I_ijk n_k with all
        // six xyz permutations equal to 1, so S has off-diagonal entries n_z, n_y, n_x.
        let average = |powers| sphere_average_monomial(powers).unwrap();
        let quadrupole_tt = ratio(2, 1) - average([2, 0, 0]) * BigInt::from(4) + average([4, 0, 0])
            - average([2, 2, 0]);
        let octupole_tt = ratio(2, 1) - average([2, 2, 0]) * BigInt::from(24)
            + average([2, 2, 2]) * BigInt::from(18);
        // Current quadrupole with V=diag(1,-1,0): S_ab=n_c ε_cd(a V_b)d. Its
        // off-diagonal entries are n_z, -n_y/2, -n_x/2, and n·S n=0.
        let current_tt =
            average([2, 0, 0]) * BigInt::from(3) - average([2, 2, 0]) * BigInt::from(3);
        for (kind, rank, tt_norm) in [
            (Mass, 2, quadrupole_tt),
            (Mass, 3, octupole_tt),
            (Current, 2, current_tt),
        ] {
            let derivative = |powers: [usize; 3]| match (rank, powers) {
                (2, [2, 0, 0]) | (3, [1, 1, 1]) => int(1),
                (2, [0, 2, 0]) => int(-1),
                _ => int(0),
            };
            let flux = multipole_energy_flux(kind, rank, derivative, &int(1), &int(1)).unwrap();
            // The metric amplitude 4/l! is multiplied by 4/3 for a current
            // quadrupole. Combine with the energy normalization 1/(32π).
            let power_weight = match kind {
                Mass => BigRational::new(2.into(), factorial(rank).pow(2)),
                Current => ratio(8, 9),
            };
            assert_eq!(flux.as_rational(), Some(&(tt_norm * power_weight)));
        }
    }

    #[test]
    fn thorne_energy_coefficients_and_dimensional_current_flux() {
        use MultipoleKind::{Current, Mass};
        for (kind, rank, n, d) in [
            (Mass, 2, 1, 5),
            (Mass, 3, 1, 189),
            (Mass, 4, 1, 9072),
            (Current, 2, 16, 45),
            (Current, 3, 1, 84),
        ] {
            assert_eq!(
                multipole_energy_coefficient(kind, rank).unwrap(),
                ratio(n, d)
            );
        }
        let derivative = |powers| int(if powers == [1, 0, 1] { 3 } else { 0 });
        let flux = multipole_energy_flux(Current, 2, derivative, &int(5), &int(2)).unwrap();
        assert_eq!(flux, q(1, 4)); // (16/45) · 2·3² · (5/2⁷)
    }

    #[test]
    fn peters_mathews_flux_matches_third_derivative_of_circular_quadrupole() {
        let (g, c, total_mass, mu, r) = (int(2), int(5), int(12), q(8, 3), int(6));
        let omega = q(1, 3);
        assert_eq!(
            power(&omega, 2),
            Expr::mul([g.clone(), total_mass.clone(), power(&r, -3)])
        );
        // Newtonian circular position jets at phase zero: x=r cos(Ωt), y=r sin(Ωt).
        // The quadrupole trace correction is constant. The product rule computes the
        // derivative of the Cartesian products without using the circular flux formula.
        let jets = [
            [
                r.clone(),
                int(0),
                Expr::mul([int(-1), r.clone(), power(&omega, 2)]),
                int(0),
            ],
            [
                int(0),
                Expr::mul([r.clone(), omega.clone()]),
                int(0),
                Expr::mul([int(-1), r.clone(), power(&omega, 3)]),
            ],
            std::array::from_fn(|_| int(0)),
        ];
        let derivative = |powers: [usize; 3]| {
            let indices: Vec<_> = (0..3)
                .flat_map(|axis| std::iter::repeat_n(axis, powers[axis]))
                .collect();
            let (a, b) = (&jets[indices[0]], &jets[indices[1]]);
            Expr::add([1, 3, 3, 1].into_iter().enumerate().map(|(k, binomial)| {
                Expr::mul([int(binomial), mu.clone(), a[k].clone(), b[3 - k].clone()])
            }))
        };
        let computed = multipole_energy_flux(MultipoleKind::Mass, 2, derivative, &g, &c).unwrap();
        assert_eq!(
            computed,
            peters_mathews_circular_flux(&g, &c, &total_mass, &mu, &r).unwrap()
        );
    }

    #[test]
    fn circular_1pn_coefficient_follows_from_cartesian_orbital_kinematics() {
        use MultipoleKind::{Current, Mass};
        let phi = sym("phi");
        let x = sym("x");
        let nu = sym("nu");
        // Taylor jets about phase zero suffice for third and fourth phase derivatives.
        let cos = Expr::add([
            int(1),
            Expr::mul([q(-1, 2), power(&phi, 2)]),
            Expr::mul([q(1, 24), power(&phi, 4)]),
        ]);
        let sin = Expr::add([phi.clone(), Expr::mul([q(-1, 6), power(&phi, 3)])]);
        let n = [cos.clone(), sin.clone(), int(0)];
        let tangent = [Expr::mul([int(-1), sin]), cos, int(0)];
        let mass_octupole = multipole_energy_flux(
            Mass,
            3,
            |powers| derivative_at_zero(stf_direction_component(&n, powers).unwrap(), "phi", 4),
            &int(1),
            &int(1),
        )
        .unwrap();
        let current_quadrupole = multipole_energy_flux(
            Current,
            2,
            |powers| {
                // STF symmetrization of n_i z_j with n·z=0.
                match powers {
                    [1, 0, 1] => derivative_at_zero(Expr::mul([q(1, 2), n[0].clone()]), "phi", 3),
                    [0, 1, 1] => derivative_at_zero(Expr::mul([q(1, 2), n[1].clone()]), "phi", 3),
                    _ => int(0),
                }
            },
            &int(1),
            &int(1),
        )
        .unwrap();

        // Work at fixed Ω. To first order, γ=x in the source moment, while the
        // harmonic radius is r=r_N(Ω)[1+x(ν−3)/3]. Insert r²/r_N² before squaring.
        let radius_scale = Expr::add([
            int(1),
            Expr::mul([q(1, 3), x.clone(), Expr::add([nu.clone(), int(-3)])]),
        ]);
        let a = Expr::add([
            int(1),
            Expr::mul([
                x.clone(),
                Expr::add([q(-1, 42), Expr::mul([q(-13, 14), nu.clone()])]),
            ]),
        ]);
        let b = Expr::mul([
            x.clone(),
            Expr::add([q(11, 21), Expr::mul([q(-11, 7), nu.clone()])]),
        ]);
        let mass_quadrupole = multipole_energy_flux(
            Mass,
            2,
            |powers| {
                let source_shape = Expr::add([
                    Expr::mul([a.clone(), stf_direction_component(&n, powers).unwrap()]),
                    Expr::mul([
                        b.clone(),
                        stf_direction_component(&tangent, powers).unwrap(),
                    ]),
                ]);
                Expr::mul([
                    power(&radius_scale, 2),
                    derivative_at_zero(source_shape, "phi", 3),
                ])
            },
            &int(1),
            &int(1),
        )
        .unwrap();
        let leading = derivative_at_zero(mass_quadrupole.clone(), "x", 0);
        assert_eq!(leading, q(32, 5));
        assert_eq!(
            Expr::mul([mass_octupole.clone(), power(&leading, -1)]),
            q(1367, 1008)
        );
        assert_eq!(
            Expr::mul([current_quadrupole.clone(), power(&leading, -1)]),
            q(1, 36)
        );
        let asymmetry = Expr::add([int(1), Expr::mul([int(-4), nu.clone()])]);
        let total = Expr::mul([
            power(&leading, -1),
            Expr::add([
                derivative_at_zero(mass_quadrupole, "x", 1),
                Expr::mul([asymmetry, Expr::add([mass_octupole, current_quadrupole])]),
            ]),
        ]);
        assert_eq!(
            expand(&total).unwrap(),
            circular_relative_1pn_coefficient(&nu)
        );
    }

    #[test]
    fn circular_1pn_luminosity_recovers_invariant_published_normalization() {
        let (g, c, x, nu) = (sym("G"), sym("c"), sym("x"), sym("nu"));
        let coefficient = Expr::add([q(-1247, 336), Expr::mul([q(-35, 12), nu.clone()])]);
        assert_eq!(circular_relative_1pn_coefficient(&nu), coefficient);
        assert_eq!(circular_relative_1pn_coefficient(&q(1, 4)), q(-373, 84));
        let expected = Expr::mul([
            q(32, 5),
            power(&g, -1),
            power(&c, 5),
            power(&nu, 2),
            power(&x, 5),
            Expr::add([int(1), Expr::mul([coefficient, x.clone()])]),
        ]);
        assert_eq!(circular_energy_flux_1pn(&g, &c, &x, &nu).unwrap(), expected);
    }

    #[test]
    fn eccentric_peters_mathews_flux_matches_kepler_time_average() {
        let (g, c, total_mass, mu, semi_major_axis) = (int(2), int(7), int(12), q(8, 3), int(6));
        let circular =
            peters_mathews_circular_flux(&g, &c, &total_mass, &mu, &semi_major_axis).unwrap();
        let eccentric_flux = |eccentricity| {
            peters_mathews_eccentric_flux(&g, &c, &total_mass, &mu, &semi_major_axis, &eccentricity)
        };
        assert_eq!(eccentric_flux(int(0)).unwrap(), circular);
        for (eccentricity, root) in [(ratio(3, 5), ratio(4, 5)), (ratio(5, 13), ratio(12, 13))] {
            let d = &root * &root;
            // Let J_k=<D^(-k)>_E for D=1−e cos E. Integrating the derivative of
            // sin(E)/D^k gives this recurrence from J_0=1 and J_1=(1−e²)^(-1/2).
            let mut j = vec![ratio(1, 1), ratio(1, 1) / root];
            for k in 1..=4 {
                let next = (&j[k] * BigInt::from(2 * k - 1) - &j[k - 1] * BigInt::from(k - 1))
                    / (&d * BigInt::from(k));
                j.push(next);
            }
            // Instantaneous quadrupole luminosity ∝ (12 v²−11 ṙ²)/r⁴,
            // with v²=GM/a (2/D−1), ṙ²=GM/a e² sin²(E)/D² and dt∝D dE.
            let enhancement =
                (&j[4] * BigInt::from(2) - &j[3] + d * &j[5] * BigInt::from(11)) / BigInt::from(12);
            let observed = eccentric_flux(Expr::from_normalized_rational(eccentricity)).unwrap();
            let expected = Expr::mul([
                circular.clone(),
                Expr::from_normalized_rational(enhancement),
            ]);
            assert_eq!(observed, expected);
        }
        assert_eq!(eccentric_flux(int(1)), Err(ExprError::UndefinedZeroPower));
        assert_eq!(
            eccentric_flux(int(2)),
            Err(ExprError::NegativeBaseEvenDenominator)
        );
    }

    #[test]
    fn invalid_rank_and_zero_reciprocals_fail_at_the_api_boundary() {
        assert_eq!(
            multipole_energy_coefficient(MultipoleKind::Mass, 1),
            Err(RadiationError::NonRadiativeRank(1))
        );
        assert_eq!(
            sphere_average_monomial([usize::MAX, 1, 0]),
            Err(RadiationError::RankOverflow)
        );
        assert_eq!(
            sphere_average_stf_product([usize::MAX, 0, 0], [usize::MAX, 0, 0]),
            Err(RadiationError::RankOverflow)
        );
        assert_eq!(
            multipole_energy_flux(MultipoleKind::Mass, 2, |_| int(0), &int(1), &int(0)),
            Err(RadiationError::Expression(ExprError::UndefinedZeroPower))
        );
        assert_eq!(
            peters_mathews_circular_flux(&int(1), &int(1), &int(1), &int(1), &int(0)),
            Err(ExprError::UndefinedZeroPower)
        );
    }

    fn derivative_at_zero(mut value: Expr, variable: &str, order: usize) -> Expr {
        let symbol = symrs_core::Symbol::new(variable);
        for _ in 0..order {
            value = symrs::differentiate(&value, &symbol).unwrap();
        }
        symrs_core::substitute(&value, &[(sym(variable), int(0))].into_iter().collect()).unwrap()
    }

    fn ratio(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn q(numerator: i64, denominator: i64) -> Expr {
        rat(numerator, denominator).unwrap()
    }

    fn power(base: &Expr, exponent: i64) -> Expr {
        Expr::pow(base.clone(), exponent).unwrap()
    }

    fn factorial(n: usize) -> BigInt {
        (1..=n).map(BigInt::from).product()
    }
}
