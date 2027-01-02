//! Coordinate Bethe ansatz for a periodic spin-1/2 chain.
//!
//! The Hamiltonian is `1/2 Σ (σˣⱼσˣⱼ₊₁ + σʸⱼσʸⱼ₊₁ + Δ(σᶻⱼσᶻⱼ₊₁ − I))`.
//! A domain wall contributes `−Δ` on the diagonal and exchanges its two spins
//! with coefficient `+1`. The all-up state has energy zero; XXX is `Δ = 1`.
//! Momenta use `z = exp(ik)` and amplitudes use `z^x`, with sites starting at 0.

mod diagonalization;
mod gap_waves;
mod gaps;
mod small_chain;
mod strings;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::AlgebraicNumberError;
use symrs_algebra::linear::{exact_field::FieldError, normal_forms::MatrixShapeError};
use symrs_core::{ExactConstant, Expr, ExprError};
use thiserror::Error;

pub use diagonalization::exact_diagonalization;
pub use gaps::{GapSector, six_site_gap_matching};
pub use small_chain::{BetheFamily, BetheWave, small_chain_solutions};
pub use strings::{
    BetheString, TwoMagnonBoundState, two_magnon_bound_state, xxx_string, xxx_string_scattering,
    xxz_string, xxz_string_scattering,
};

/// Total coordinate phase `p = exp(2π i n/L)`, where `n` is the mode index.
/// In particular `ψ(x₁+1,…,xₘ+1) = p ψ(x₁,…,xₘ)` modulo the chain length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Momentum {
    sites: usize,
    mode: usize,
}

impl Momentum {
    fn six_site(mode: usize) -> Self {
        Self { sites: 6, mode }
    }

    /// The mode index `n`, between 0 and `L−1`.
    pub fn mode(self) -> usize {
        self.mode
    }

    /// The chain length `L`.
    pub fn sites(self) -> usize {
        self.sites
    }

    /// The exact phase as a symbolic exponential.
    pub fn phase(self) -> Expr {
        Expr::apply(
            "Exp",
            [Expr::mul([
                Expr::from_normalized_rational(BigRational::new(
                    (2 * self.mode).into(),
                    self.sites.into(),
                )),
                Expr::exact_constant(ExactConstant::Pi),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ])],
        )
    }

    fn relative_hopping(self) -> i32 {
        let distance = self.mode.min(self.sites - self.mode);
        if self.sites == 4 {
            [4, 2, 0][distance]
        } else {
            [4, 3, 1, 0][distance]
        }
    }
}

/// Invalid chain or momentum data, undefined arithmetic, or an unsupported solution request.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum BetheError {
    /// A periodic chain needs at least two sites.
    #[error("a periodic chain needs at least two sites, got {0}")]
    TooFewSites(usize),
    /// The number of down spins exceeds the number of sites.
    #[error("{magnons} magnons exceed the {sites} sites")]
    InvalidSector {
        /// Number of sites.
        sites: usize,
        /// Number of down spins.
        magnons: usize,
    },
    /// The bounded symbolic solver and diagonalization support four and six sites.
    #[error("small-chain routines only support four or six sites, got {0}")]
    UnsupportedSize(usize),
    /// A coefficient that must be real in the sixth-cyclotomic field was not rational.
    #[error("a six-site gap matching coefficient is not rational")]
    NonRationalGapCoefficient,
    /// The total-momentum cosine is outside its real domain.
    #[error("total-momentum cosine must be in [-1, 1]")]
    InvalidMomentumCosine,
    /// The symbolic expression contains undefined arithmetic.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// An exact number field operation failed.
    #[error(transparent)]
    Algebraic(#[from] AlgebraicNumberError),
    #[error(transparent)]
    MatrixShape(#[from] MatrixShapeError),
    #[error(transparent)]
    SpinSpectrum(#[from] FieldError<std::convert::Infallible>),
    #[error(transparent)]
    GapSpectrum(#[from] FieldError<AlgebraicNumberError>),
}

/// A ratio before cancellation; a vanishing denominator is not a regular value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BetheRatio {
    numerator: Expr,
    denominator: Expr,
}

impl BetheRatio {
    /// The numerator before cancellation.
    pub fn numerator(&self) -> &Expr {
        &self.numerator
    }

    /// The denominator before cancellation.
    pub fn denominator(&self) -> &Expr {
        &self.denominator
    }

    /// Convert to a domain-checked symbolic expression.
    ///
    /// # Errors
    /// Returns an expression error when the denominator is identically zero.
    pub fn value(&self) -> Result<Expr, ExprError> {
        self.numerator.div(&self.denominator)
    }
}

/// Polynomial residuals and the domain on which they encode the regular Bethe equations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BetheEquations {
    residuals: Vec<Expr>,
    nonzero_factors: Vec<Expr>,
}

impl BetheEquations {
    /// The cleared residuals, one per momentum, to be set equal to zero.
    pub fn residuals(&self) -> &[Expr] {
        &self.residuals
    }

    /// Factors required to be nonzero: every `zⱼ` and every ordered scattering denominator.
    /// This guard does not prove that the corresponding wavefunction is nonzero.
    pub fn nonzero_factors(&self) -> &[Expr] {
        &self.nonzero_factors
    }
}

/// Amplitude ratio `A(…, right, left, …)/A(…, left, right, …)` for an adjacent exchange.
///
/// The contact equation fixes `S(z,w) = −(1+zw−2Δw)/(1+zw−2Δz)`.
pub fn two_body_scattering(delta: &Expr, left: &Expr, right: &Expr) -> BetheRatio {
    let common = Expr::add([Expr::integer(1), Expr::mul([left.clone(), right.clone()])]);
    let coupling = Expr::mul([Expr::integer(-2), delta.clone()]);
    let contact = |z: &Expr| Expr::add([common.clone(), Expr::mul([coupling.clone(), z.clone()])]);
    BetheRatio {
        numerator: neg(contact(right)),
        denominator: contact(left),
    }
}

/// Build `zⱼ^L ∏ₖ≠ⱼ S(zⱼ,zₖ) = 1` for the supplied ordered momenta.
///
/// These polynomial equations impose periodicity on regular plane-wave sums.
/// At scattering poles, coincident roots, or vanishing momenta, use separate
/// wavefunction/limiting arguments: the cleared equations alone are not a solver.
///
/// # Errors
/// Returns an error if `sites < 2`, there are more momenta than sites, or the
/// power construction encounters an undefined expression.
pub fn periodic_equations(
    sites: usize,
    delta: &Expr,
    momenta: &[Expr],
) -> Result<BetheEquations, BetheError> {
    validate_sector(sites, momenta.len())?;
    let mut residuals = Vec::with_capacity(momenta.len());
    let mut nonzero_factors = momenta.to_vec();
    for (i, z) in momenta.iter().enumerate() {
        let mut numerators = vec![Expr::pow(z.clone(), sites)?];
        let mut denominators = Vec::new();
        for (_, w) in momenta.iter().enumerate().filter(|(j, _)| i != *j) {
            let scattering = two_body_scattering(delta, z, w);
            numerators.push(scattering.numerator);
            denominators.push(scattering.denominator.clone());
            nonzero_factors.push(scattering.denominator);
        }
        residuals.push(Expr::add([
            Expr::mul(numerators),
            neg(Expr::mul(denominators)),
        ]));
    }
    Ok(BetheEquations {
        residuals,
        nonzero_factors,
    })
}

/// Energy `Σⱼ (zⱼ + zⱼ⁻¹ − 2Δ)` for regular coordinate roots.
///
/// # Errors
/// Returns an expression error at a vanishing momentum.
pub fn regular_energy(delta: &Expr, momenta: &[Expr]) -> Result<Expr, ExprError> {
    let shift = Expr::mul([Expr::integer(-2), delta.clone()]);
    momenta
        .iter()
        .map(|z| {
            Ok(Expr::add([
                z.clone(),
                Expr::pow(z.clone(), -1)?,
                shift.clone(),
            ]))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Expr::add)
}

/// Convert the rescaled XXX rapidity `x = 2λ/i` to `z = (x+1)/(x−1)`.
pub fn xxx_rapidity_momentum(x: &Expr) -> BetheRatio {
    BetheRatio {
        numerator: offset(x, 1),
        denominator: offset(x, -1),
    }
}

/// Convert the multiplicative XXZ rapidity `t = exp(2λ)` at `q = exp(η)`
/// to `z = (qt−1)/(t−q)`, where `2Δ = q+q⁻¹`.
///
/// # Errors
/// Returns an expression error at `q = 0`.
pub fn xxz_rapidity_momentum(t: &Expr, q: &Expr) -> Result<BetheRatio, ExprError> {
    let (q, _) = xxz_parameter(q)?;
    Ok(xxz_momentum_ratio(t, &q))
}

fn xxz_parameter(q: &Expr) -> Result<(Expr, Expr), ExprError> {
    let inverse = Expr::pow(q.clone(), -1)?;
    Ok((
        q.with_conditions(inverse.domain_conditions().iter().cloned()),
        inverse,
    ))
}

fn xxz_momentum_ratio(t: &Expr, q: &Expr) -> BetheRatio {
    BetheRatio {
        numerator: offset(&Expr::mul([q.clone(), t.clone()]), -1),
        denominator: Expr::add([t.clone(), neg(q.clone())]),
    }
}

fn validate_sector(sites: usize, magnons: usize) -> Result<(), BetheError> {
    if sites < 2 {
        return Err(BetheError::TooFewSites(sites));
    }
    if magnons > sites {
        return Err(BetheError::InvalidSector { sites, magnons });
    }
    Ok(())
}

fn offset(value: &Expr, amount: i64) -> Expr {
    Expr::add([value.clone(), Expr::integer(amount)])
}

fn neg(expr: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expr])
}

fn jacobi_step(
    previous: &[BigRational],
    earlier: &[BigRational],
    shift: &BigRational,
    weight: &BigRational,
) -> Vec<BigRational> {
    let mut next = vec![BigRational::zero(); previous.len() + 1];
    for (i, coefficient) in previous.iter().enumerate() {
        next[i] += shift * coefficient;
        next[i + 1] += coefficient;
    }
    for (i, coefficient) in earlier.iter().enumerate() {
        next[i] -= weight * coefficient;
    }
    next
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use num_rational::BigRational;
    use num_traits::Zero;
    use symrs_algebra::{AlgebraicNumber, AlgebraicNumberField};

    use super::*;

    #[test]
    fn infinite_pair_distinguishes_bound_mode_threshold_and_scattering() {
        let bound = two_magnon_bound_state(&q(0), &q(1)).unwrap().unwrap();
        assert_eq!(bound.decay_ratio_squared(), &(q(1) / q(2)));
        assert_eq!(bound.energy(), &q(-1));

        let compact = two_magnon_bound_state(&q(-1), &q(-2)).unwrap().unwrap();
        assert!(compact.decay_ratio_squared().is_zero());
        assert_eq!(compact.energy(), &q(4));

        assert!(two_magnon_bound_state(&q(1), &q(1)).unwrap().is_none());
        assert!(
            two_magnon_bound_state(&q(1), &(q(1) / q(2)))
                .unwrap()
                .is_none()
        );
        assert!(two_magnon_bound_state(&q(-1), &q(0)).unwrap().is_none());
        assert!(matches!(
            two_magnon_bound_state(&q(2), &q(1)),
            Err(BetheError::InvalidMomentumCosine)
        ));
    }

    #[test]
    fn interacting_half_filled_gap_spectra_match_independent_spin_diagonalization() {
        for delta in [
            q(0),
            q(1),
            BigRational::new(3.into(), 2.into()),
            BigRational::new((-2).into(), 3.into()),
        ] {
            let blocks = six_site_gap_matching(&delta).unwrap();
            assert_eq!(
                blocks
                    .iter()
                    .map(|b| b.gap_basis().len())
                    .collect::<Vec<_>>(),
                [4, 3, 3, 4, 3, 3]
            );
            assert_eq!(blocks[1].energy_polynomial(), blocks[5].energy_polynomial());
            assert_eq!(blocks[2].energy_polynomial(), blocks[4].energy_polynomial());
            let combined = blocks.iter().fold(vec![q(1)], |poly, block| {
                poly_product(&poly, block.energy_polynomial())
            });
            assert_eq!(combined, exact_diagonalization(6, 3, &delta).unwrap());
        }
    }

    #[test]
    fn gap_matching_intertwines_the_spin_hamiltonian_at_each_momentum() {
        let delta = BigRational::new(3.into(), 2.into());
        for block in six_site_gap_matching(&delta).unwrap() {
            let matrix = block.matching_matrix();
            let field = matrix[0][0].field();
            let mode = block.momentum().mode();
            let mut powers = vec![field.one()];
            for i in 0..5 {
                powers.push(powers[i].multiply(&field.generator()).unwrap());
            }
            let amplitudes: Vec<_> = (0..matrix.len())
                .map(|i| scalar(field, 3 * i as i32 + 1))
                .collect();
            let psi = |state: u32| {
                let sites: Vec<_> = (0..6).filter(|j| state & (1 << j) != 0).collect();
                for j in 0..3 {
                    let x = sites[j];
                    let y = sites[(j + 1) % 3];
                    let z = sites[(j + 2) % 3];
                    let triple = [(y + 6 - x) % 6, (z + 6 - y) % 6, (x + 6 - z) % 6];
                    if let Some(column) =
                        block.gap_basis().iter().position(|&basis| basis == triple)
                    {
                        return powers[(mode * x) % 6]
                            .multiply(&amplitudes[column])
                            .unwrap();
                    }
                }
                field.zero()
            };
            for (row, &[a, b, _]) in block.gap_basis().iter().enumerate() {
                let state = 1_u32 | (1 << a) | (1 << (a + b));
                let mut action = field.zero();
                for j in 0..6 {
                    let bond = (1 << j) | (1 << ((j + 1) % 6));
                    if (state & bond).count_ones() == 1 {
                        let loss = psi(state)
                            .multiply(&field.from_rational(delta.clone()))
                            .unwrap();
                        action = action
                            .add(&psi(state ^ bond))
                            .unwrap()
                            .subtract(&loss)
                            .unwrap();
                    }
                }
                let matched = matrix[row]
                    .iter()
                    .zip(&amplitudes)
                    .fold(field.zero(), |sum, (entry, v)| {
                        sum.add(&entry.multiply(v).unwrap()).unwrap()
                    });
                assert_eq!(matched, action, "mode {mode}, gap row {row}");
            }
        }
    }

    #[test]
    fn scattering_orientation_poles_and_periodic_equations() {
        let d = Expr::integer(1);
        let (a, b) = (Expr::integer(3), Expr::integer(2));
        let forward = two_body_scattering(&d, &a, &b).value().unwrap();
        let backward = two_body_scattering(&d, &b, &a).value().unwrap();
        assert_eq!(forward, Expr::integer(-3));
        assert_eq!(Expr::mul([forward, backward]), Expr::integer(1));
        let pole = two_body_scattering(&d, &b, &Expr::rational(3, 2).unwrap());
        assert_eq!(pole.numerator(), &Expr::integer(-1));
        assert!(pole.value().is_err());

        let roots = [Expr::integer(1), Expr::integer(-1)];
        let regular = periodic_equations(6, &d, &roots).unwrap();
        assert_eq!(regular.residuals(), &[Expr::integer(0), Expr::integer(0)]);
        assert!(
            regular
                .nonzero_factors()
                .iter()
                .all(|f| f.as_rational().is_some_and(|q| !q.is_zero()))
        );
        assert_eq!(regular_energy(&d, &roots).unwrap(), Expr::integer(-4));
        let singular = periodic_equations(6, &Expr::integer(0), &roots).unwrap();
        assert_eq!(singular.residuals(), regular.residuals());
        assert!(singular.nonzero_factors().contains(&Expr::integer(0)));
        assert!(
            periodic_equations(4, &d, &[])
                .unwrap()
                .residuals()
                .is_empty()
        );
        assert!(matches!(
            periodic_equations(1, &d, &roots),
            Err(BetheError::TooFewSites(1))
        ));
    }

    #[test]
    fn string_collective_values_and_fusion_match_constituent_products() {
        let n = NonZeroU32::new(3).unwrap();
        let m = NonZeroU32::new(2).unwrap();
        let u = Expr::integer(13);
        let v = Expr::integer(3);
        let q = Expr::integer(2);
        let xxx_left = xxx_string(&u, n);
        let xxx_right = xxx_string(&v, m);
        let xxz_left = xxz_string(&u, &q, n).unwrap();
        let xxz_right = xxz_string(&v, &q, m).unwrap();
        let xxx_z = |x: &Expr| xxx_rapidity_momentum(x).value().unwrap();
        let xxz_z = |t: &Expr| xxz_rapidity_momentum(t, &q).unwrap().value().unwrap();
        let zero = Expr::integer(0);
        assert!(xxz_rapidity_momentum(&u, &zero).is_err());
        assert!(xxz_string(&u, &zero, n).is_err());
        assert!(xxz_string_scattering(&u, &v, &zero, n, m).is_err());
        let symbolic = Expr::symbol("q");
        let mapped = xxz_rapidity_momentum(&u, &symbolic).unwrap();
        assert!(
            mapped
                .numerator()
                .domain_conditions()
                .contains(&symrs_core::DomainCondition::NonZero(symbolic))
        );
        let cases = [
            (
                &xxx_left,
                &xxx_right,
                Expr::integer(1),
                xxx_left.rapidities().iter().map(xxx_z).collect::<Vec<_>>(),
                xxx_right.rapidities().iter().map(xxx_z).collect::<Vec<_>>(),
                xxx_string_scattering(&Expr::integer(10), n, m),
            ),
            (
                &xxz_left,
                &xxz_right,
                Expr::rational(5, 4).unwrap(),
                xxz_left.rapidities().iter().map(xxz_z).collect::<Vec<_>>(),
                xxz_right.rapidities().iter().map(xxz_z).collect::<Vec<_>>(),
                xxz_string_scattering(&u, &v, &q, n, m).unwrap(),
            ),
        ];
        for (left, right, delta, z, w, fused) in cases {
            assert_eq!(
                left.energy().value().unwrap(),
                regular_energy(&delta, &z).unwrap()
            );
            assert_eq!(
                right.energy().value().unwrap(),
                regular_energy(&delta, &w).unwrap()
            );
            assert_eq!(left.momentum().value().unwrap(), Expr::mul(z.clone()));
            assert_eq!(right.momentum().value().unwrap(), Expr::mul(w.clone()));
            let mut factors = Vec::new();
            for a in &z {
                for b in &w {
                    factors.push(two_body_scattering(&delta, a, b).value().unwrap());
                }
            }
            assert_eq!(fused.value().unwrap(), Expr::mul(factors));
        }
        let physical = xxx_string(&Expr::integer(0), m);
        assert_eq!(
            physical.rapidities(),
            &[Expr::integer(1), Expr::integer(-1)]
        );
        assert_eq!(physical.energy().value().unwrap(), Expr::integer(-2));
        assert_eq!(physical.momentum().value().unwrap(), Expr::integer(-1));
        assert!(
            xxx_rapidity_momentum(&physical.rapidities()[0])
                .value()
                .is_err()
        );
    }

    #[test]
    fn generic_half_filled_waves_satisfy_the_exact_coordinate_matching() -> Result<(), BetheError> {
        let delta = q(2);
        let blocks = six_site_gap_matching(&delta)?;
        let families = small_chain_solutions(6, 3, &delta)?;
        for family in families {
            let sector = &blocks[family.momentum().mode()];
            let BetheWave::GapTriple { gaps, polynomials } = family.wave() else {
                panic!("expected a gap-coordinate wave");
            };
            assert_eq!(sector.momentum(), family.momentum());
            assert_eq!(sector.gap_basis(), gaps);
            let energy = family.energy_polynomial();
            let degree = energy.len() - 1;
            assert!(polynomials.iter().flatten().any(|value| !value.is_zero()));
            for (row, entries) in sector.matching_matrix().iter().enumerate() {
                let field = entries[0].field();
                let leading = &polynomials[row][degree - 1];
                // (A − E)v(E) must equal −p(E) times the leading coefficient of v(E).
                for (power, coefficient) in energy.iter().enumerate() {
                    let mut residual =
                        field.from_rational(coefficient.clone()).multiply(leading)?;
                    if power > 0 {
                        residual = residual.subtract(&polynomials[row][power - 1])?;
                    }
                    if power < degree {
                        for (entry, column) in entries.iter().zip(polynomials) {
                            residual = residual.add(&entry.multiply(&column[power])?)?;
                        }
                    }
                    assert!(
                        residual.is_zero(),
                        "mode {}, row {row}, coefficient {power}",
                        sector.momentum().mode()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn every_supported_family_matches_independent_full_spin_spectrum() {
        let anisotropies = [
            q(0),
            q(1),
            q(2),
            q(-1),
            BigRational::new(3.into(), 2.into()),
            BigRational::new((-2).into(), 3.into()),
        ];
        for sites in [4, 6] {
            for magnons in 0..=sites {
                for delta in &anisotropies {
                    let diagonalized = exact_diagonalization(sites, magnons, delta).unwrap();
                    let families = small_chain_solutions(sites, magnons, delta).unwrap();
                    let bethe = families.iter().fold(vec![q(1)], |poly, family| {
                        poly_product(&poly, family.energy_polynomial())
                    });
                    assert_eq!(bethe, diagonalized, "L={sites}, M={magnons}, Δ={delta}");
                    assert!(
                        families
                            .iter()
                            .all(|f| f.is_spin_flipped() == (magnons > sites / 2))
                    );
                }
            }
        }
        assert_eq!(
            exact_diagonalization(4, 2, &q(1)).unwrap(),
            [0, 192, 368, 272, 96, 16, 1].map(q)
        );
    }

    #[test]
    fn compact_pair_survives_at_zero_anisotropy_with_correct_multiplicity() {
        for sites in [4, 6] {
            let families = small_chain_solutions(sites, 2, &q(0)).unwrap();
            let compact: Vec<_> = families
                .iter()
                .filter(|f| f.momentum().mode() == sites / 2)
                .collect();
            assert_eq!(compact.len(), 2);
            for (i, f) in compact.into_iter().enumerate() {
                assert_eq!(f.energy_polynomial(), &[q(0), q(1)]);
                assert_eq!(f.wave(), &BetheWave::CompactPair { separation: i + 1 });
            }
        }
    }

    #[test]
    fn regular_baxter_cubics_have_correct_energy_phase_and_nonzero_wave() {
        let families = small_chain_solutions(6, 3, &q(1)).unwrap();
        assert_eq!(
            families
                .iter()
                .filter(|f| f.lowering() != 0)
                .map(|f| f.energy_polynomial().len() - 1)
                .sum::<usize>(),
            15
        );
        let mut modes = Vec::new();
        for family in &families {
            let BetheWave::BaxterCubic {
                linear: b,
                constant: c,
            } = family.wave()
            else {
                continue;
            };
            let mode = family.momentum().mode();
            modes.push(mode);
            let f = b.field();
            let d = b
                .multiply(&scalar(f, 3))
                .unwrap()
                .subtract(&scalar(f, 3))
                .unwrap();
            let e = c.multiply(&scalar(f, 2)).unwrap();
            let g = b
                .multiply(b)
                .unwrap()
                .add(&b.multiply(&f.from_rational(q(1) / q(3))).unwrap())
                .unwrap()
                .subtract(&f.one())
                .unwrap();
            let left = [c.clone(), b.clone(), f.zero(), f.one()];
            let right = [g, e, d, f.zero(), f.one()];
            let a = alg_product(&shifted(&left, -1), &shifted(&right, 1));
            let b_shifted = alg_product(&shifted(&left, 1), &shifted(&right, -1));
            for (j, (plus, minus)) in a.iter().zip(b_shifted).enumerate() {
                assert_eq!(
                    plus.subtract(&minus).unwrap(),
                    scalar(f, if j == 6 { 2 } else { 0 })
                );
            }
            let slope = b.add(&scalar(f, 3)).unwrap();
            let q_minus = c.subtract(&b.add(&f.one()).unwrap()).unwrap();
            let q_plus = c.add(&b.add(&f.one()).unwrap()).unwrap();
            let z = q_minus.multiply(&q_plus.inverse().unwrap()).unwrap();
            assert_eq!(
                z,
                if mode == 3 {
                    scalar(f, -1)
                } else {
                    f.generator()
                }
            );
            let energy = q_minus
                .inverse()
                .unwrap()
                .subtract(&q_plus.inverse().unwrap())
                .unwrap()
                .multiply(&slope)
                .unwrap()
                .multiply(&scalar(f, 2))
                .unwrap();
            assert_eq!(
                energy,
                if mode == 3 {
                    f.generator()
                } else {
                    scalar(f, -4)
                }
            );
            assert!(evaluate(family.energy_polynomial(), &energy).is_zero());
            let discriminant = b
                .multiply(b)
                .unwrap()
                .multiply(b)
                .unwrap()
                .multiply(&scalar(f, -4))
                .unwrap()
                .add(&c.multiply(c).unwrap().multiply(&scalar(f, -27)).unwrap())
                .unwrap();
            assert!(!discriminant.is_zero());
            assert!(!alternating_amplitude(b, c).is_zero());
            for descendant in families
                .iter()
                .filter(|s| s.momentum().mode() == mode && s.lowering() != 0)
            {
                assert!(!evaluate(descendant.energy_polynomial(), &energy).is_zero());
            }
        }
        assert_eq!(modes, vec![1, 3, 5]);
    }

    #[test]
    fn singular_triple_is_a_nonzero_highest_weight_eigenvector() {
        let amplitude = |state: u32| -> i32 {
            (0..6)
                .map(|j| {
                    let bond = (1 << j) | (1 << ((j + 1) % 6));
                    if state & bond != bond {
                        return 0;
                    }
                    let t = (state ^ bond).trailing_zeros();
                    if (j + t).is_multiple_of(2) { 1 } else { -1 }
                })
                .sum()
        };
        assert_ne!(amplitude(0b001011), 0);
        for state in 0_u32..64 {
            if state.count_ones() == 3 {
                let hpsi: i32 = (0..6)
                    .map(|j| {
                        let bond = (1 << j) | (1 << ((j + 1) % 6));
                        if (state & bond).count_ones() == 1 {
                            amplitude(state ^ bond) - amplitude(state)
                        } else {
                            0
                        }
                    })
                    .sum();
                assert_eq!(hpsi, -6 * amplitude(state));
            } else if state.count_ones() == 2 {
                let raised: i32 = (0..6)
                    .filter(|j| state & (1 << j) == 0)
                    .map(|j| amplitude(state | (1 << j)))
                    .sum();
                assert_eq!(raised, 0);
            }
        }
    }

    fn q(n: i32) -> BigRational {
        BigRational::from_integer(n.into())
    }

    fn poly_product(a: &[BigRational], b: &[BigRational]) -> Vec<BigRational> {
        let mut product = vec![q(0); a.len() + b.len() - 1];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                product[i + j] += x * y;
            }
        }
        product
    }

    fn scalar(field: &AlgebraicNumberField, n: i32) -> AlgebraicNumber {
        field.from_rational(q(n))
    }

    fn shifted(poly: &[AlgebraicNumber], shift: i32) -> Vec<AlgebraicNumber> {
        let f = poly[0].field();
        let linear = [scalar(f, shift), f.one()];
        let mut shifted = vec![f.zero()];
        for coefficient in poly.iter().rev() {
            shifted = alg_product(&shifted, &linear);
            shifted[0] = shifted[0].add(coefficient).unwrap();
        }
        shifted
    }

    fn alg_product(a: &[AlgebraicNumber], b: &[AlgebraicNumber]) -> Vec<AlgebraicNumber> {
        let mut result = vec![a[0].field().zero(); a.len() + b.len() - 1];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                result[i + j] = result[i + j].add(&x.multiply(y).unwrap()).unwrap();
            }
        }
        result
    }

    fn evaluate(poly: &[BigRational], x: &AlgebraicNumber) -> AlgebraicNumber {
        let f = x.field();
        poly.iter().rev().fold(f.zero(), |acc, c| {
            acc.multiply(x)
                .unwrap()
                .add(&f.from_rational(c.clone()))
                .unwrap()
        })
    }

    fn alternating_amplitude(b: &AlgebraicNumber, c: &AlgebraicNumber) -> AlgebraicNumber {
        // For positions (0,1,2), clear ∏ᵢ(xᵢ−1)². Reduce the amplitude modulo
        // each Q(xᵢ); alternation makes it a multiple of the Vandermonde.
        let f = b.field();
        let local = |position: i32| {
            let coefficients = [
                scalar(f, if position == 1 { -1 } else { 1 }),
                scalar(f, 2 * (position - 1)),
                f.one(),
            ];
            let times_x = |a: &[AlgebraicNumber; 3]| {
                [
                    scalar(f, -1).multiply(c).unwrap().multiply(&a[2]).unwrap(),
                    a[0].subtract(&b.multiply(&a[2]).unwrap()).unwrap(),
                    a[1].clone(),
                ]
            };
            let first = times_x(&coefficients);
            let second = times_x(&first);
            [coefficients, first, second]
        };
        let local = [local(0), local(1), local(2)];
        let factor = |i, j| [(Some(i), 1), (Some(j), -1), (None, 2)];
        let mut result = f.zero();
        for a in factor(0, 1) {
            for d in factor(0, 2) {
                for e in factor(1, 2) {
                    let mut degree = [0; 3];
                    let mut weight = 1;
                    for (variable, coeff) in [a, d, e] {
                        weight *= coeff;
                        if let Some(i) = variable {
                            degree[i] += 1;
                        }
                    }
                    for (powers, sign) in [
                        ([0, 1, 2], 1),
                        ([0, 2, 1], -1),
                        ([1, 0, 2], -1),
                        ([1, 2, 0], 1),
                        ([2, 0, 1], 1),
                        ([2, 1, 0], -1),
                    ] {
                        let mut term = scalar(f, weight * sign);
                        for k in 0..3 {
                            term = term.multiply(&local[k][degree[k]][powers[k]]).unwrap();
                        }
                        result = result.add(&term).unwrap();
                    }
                }
            }
        }
        result
    }
}
