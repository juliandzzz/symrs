//! Bosonic-string and Ramond–Neveu–Schwarz BRST currents.

pub mod cohomology;

use num_rational::BigRational;
use symrs_core::{Expr, rat};

use super::algebras::{
    beta_gamma_stress, install_bc, install_beta_gamma, install_super_virasoro, install_virasoro,
};
use super::contour::ContourCharge;
use super::{CftError, Field, Generator, OpeAlgebra};

/// A Virasoro matter sector with the fermionic reparametrization ghosts.
#[derive(Clone, Debug)]
pub struct BosonicBrst {
    pub matter_stress: Generator,
    pub b: Generator,
    pub c: Generator,
    pub charge: ContourCharge,
}

/// An N=1 super-Virasoro sector with reparametrization ghosts and superghosts.
#[derive(Clone, Debug)]
pub struct RnsBrst {
    pub matter_stress: Generator,
    pub matter_supercurrent: Generator,
    pub b: Generator,
    pub c: Generator,
    pub beta: Generator,
    pub gamma: Generator,
    pub charge: ContourCharge,
}

impl BosonicBrst {
    /// Installs independent matter and ghost generators under `T_m`, `b`, `c`.
    ///
    /// # Errors
    /// A registration error leaves the algebra unchanged.
    pub fn install(algebra: &mut OpeAlgebra, matter_c: Expr) -> Result<Self, CftError> {
        let mut staged = algebra.clone();
        let matter_stress = install_virasoro(&mut staged, "T_m", matter_c)?;
        let (b, c) = install_bc(&mut staged, "b", "c", BigRational::from_integer(2.into()))?;
        let charge = bosonic_charge(&staged, &matter_stress.field(), &b, &c);
        *algebra = staged;
        Ok(Self {
            matter_stress,
            b,
            c,
            charge,
        })
    }
}

impl RnsBrst {
    /// Installs independent matter and ghosts under `T_m`, `G_m`, `b`,
    /// `c`, `beta`, and `gamma`.
    ///
    /// # Errors
    /// A registration error leaves the algebra unchanged.
    pub fn install(algebra: &mut OpeAlgebra, matter_c: Expr) -> Result<Self, CftError> {
        let mut staged = algebra.clone();
        let (matter_stress, matter_supercurrent) =
            install_super_virasoro(&mut staged, "T_m", "G_m", matter_c)?;
        let (b, c) = install_bc(&mut staged, "b", "c", BigRational::from_integer(2.into()))?;
        let (beta, gamma) = install_beta_gamma(
            &mut staged,
            "beta",
            "gamma",
            BigRational::new(3.into(), 2.into()),
        )?;
        let charge = rns_charge(
            &staged,
            &matter_stress.field(),
            &matter_supercurrent.field(),
            &b,
            &c,
            &beta,
            &gamma,
        );
        *algebra = staged;
        Ok(Self {
            matter_stress,
            matter_supercurrent,
            b,
            c,
            beta,
            gamma,
            charge,
        })
    }
}

/// Constructs the contour charge with current
/// `:c T_m: + :b c ∂c: + (3/2)∂²c`.
///
/// The matter sector must be regular with the fermionic `(b,c)` system of
/// weights `(2,-1)` and simple pole `b(z)c(w) ~ 1/(z-w)`.
pub fn bosonic_charge(
    algebra: &OpeAlgebra,
    matter_stress: &Field,
    b: &Generator,
    c: &Generator,
) -> ContourCharge {
    let improvement = algebra
        .derivative(&c.field(), 2)
        .scale(rat(3, 2).expect("fixed denominator"));
    ContourCharge::new(reparametrization_current(algebra, matter_stress, b, c).plus(&improvement))
}

/// Constructs the RNS contour charge with current
/// `:c(T_m + T_βγ): + :b c ∂c: + :γ G_m: - :b γ²:`.
///
/// The matter fields obey the OPEs of [`install_super_virasoro`] and are
/// regular with both ghost systems, in particular `G_m(z)G_m(w)` has
/// simple pole `2 T_m`. The ghosts have weights `(2,-1)` and `(3/2,-1/2)` as
/// installed by [`install_bc`] and [`install_beta_gamma`], respectively.
/// This representative omits total-derivative improvements.
pub fn rns_charge(
    algebra: &OpeAlgebra,
    matter_stress: &Field,
    matter_supercurrent: &Field,
    b: &Generator,
    c: &Generator,
    beta: &Generator,
    gamma: &Generator,
) -> ContourCharge {
    let gamma_field = gamma.field();
    let stress = matter_stress.plus(&beta_gamma_stress(algebra, beta, gamma));
    let supercurrent_term = algebra.normal(&gamma_field, matter_supercurrent);
    let gamma_squared = algebra.normal(&gamma_field, &gamma_field);
    let quadratic_ghost = algebra.normal(&b.field(), &gamma_squared);
    ContourCharge::new(
        reparametrization_current(algebra, &stress, b, c)
            .plus(&supercurrent_term)
            .minus(&quadratic_ghost),
    )
}

fn reparametrization_current(
    algebra: &OpeAlgebra,
    stress: &Field,
    b: &Generator,
    c: &Generator,
) -> Field {
    let c_field = c.field();
    let c_derivative = algebra.derivative(&c_field, 1);
    let ghost_pair = algebra.normal(&c_field, &c_derivative);
    algebra
        .normal(&c_field, stress)
        .plus(&algebra.normal(&b.field(), &ghost_pair))
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use symrs_core::{int, rat, sym};

    use super::*;
    use crate::cft::algebras::bc_stress;
    use crate::cft::contour::{is_total_derivative, mod_total_derivative};
    use crate::cft::{Jet, Parity};

    #[test]
    fn bosonic_anticommutator_has_exact_central_obstruction() {
        let mut algebra = OpeAlgebra::default();
        let central = sym("c_m");
        let brst = BosonicBrst::install(&mut algebra, central.clone()).unwrap();

        // The T_m fourth pole multiplies (∂³c)c/3!, equivalent to (∂c)(∂²c)/3!.
        let ghost = word([(&brst.c, 1), (&brst.c, 2)]);
        let expected = ghost.scale((central - int(26)) * rat(1, 12).unwrap());
        assert_eq!(brst.charge.bracket(&algebra, &brst.charge), expected);
        assert_eq!(
            brst.charge.act(&algebra, &brst.c.field()),
            word([(&brst.c, 0), (&brst.c, 1)])
        );
    }

    #[test]
    fn bosonic_current_matches_half_the_ghost_stress_convention() {
        let mut algebra = OpeAlgebra::default();
        let brst = BosonicBrst::install(&mut algebra, int(26)).unwrap();
        let combined_stress = brst
            .matter_stress
            .field()
            .plus(&bc_stress(&algebra, &brst.b, &brst.c).scale(rat(1, 2).unwrap()));
        let standard = algebra.normal(&brst.c.field(), &combined_stress);
        assert!(is_total_derivative(
            &algebra,
            &brst.charge.current().minus(&standard)
        ));
        assert!(!is_total_derivative(&algebra, &Field::one()));
    }

    #[test]
    fn failed_brst_installation_preserves_preexisting_ope_registrations() {
        let mut algebra = OpeAlgebra::default();
        install_bc(&mut algebra, "b", "c", BigRational::from_integer(2.into())).unwrap();
        assert!(matches!(
            BosonicBrst::install(&mut algebra, int(26)),
            Err(CftError::DuplicatePair(..))
        ));
        assert!(install_virasoro(&mut algebra, "T_m", int(26)).is_ok());

        let mut algebra = OpeAlgebra::default();
        let (beta, gamma) = install_beta_gamma(
            &mut algebra,
            "beta",
            "gamma",
            BigRational::new(3.into(), 2.into()),
        )
        .unwrap();
        assert!(matches!(
            RnsBrst::install(&mut algebra, int(15)),
            Err(CftError::DuplicatePair(..))
        ));
        assert!(install_super_virasoro(&mut algebra, "T_m", "G_m", int(15)).is_ok());
        assert!(install_bc(&mut algebra, "b", "c", BigRational::from_integer(2.into())).is_ok());
        assert_eq!(
            algebra.ope(&beta.field(), &gamma.field()).get(&1),
            Some(&Field::one())
        );
    }

    #[test]
    fn rns_anticommutator_has_both_exact_central_obstructions() {
        let mut algebra = OpeAlgebra::default();
        let central = sym("c_m");
        let brst = RnsBrst::install(&mut algebra, central.clone()).unwrap();

        // In addition to the Virasoro pole, G_m has a third pole. Its residue
        // contributes (c_m/3)γ∂²γ ≡ -(c_m/3)(∂γ)².
        let matter_delta = central - int(15);
        let expected = word([(&brst.c, 1), (&brst.c, 2)])
            .scale(matter_delta.clone() * rat(1, 12).unwrap())
            .plus(
                &word([(&brst.gamma, 1), (&brst.gamma, 1)])
                    .scale(matter_delta * rat(-1, 3).unwrap()),
            );
        assert_eq!(brst.charge.bracket(&algebra, &brst.charge), expected);
        assert_eq!(
            brst.charge.act(&algebra, &brst.c.field()),
            word([(&brst.c, 0), (&brst.c, 1)]).minus(&word([(&brst.gamma, 0), (&brst.gamma, 0)]))
        );
        assert_eq!(
            brst.charge.act(&algebra, &brst.gamma.field()),
            word([(&brst.c, 0), (&brst.gamma, 1)])
                .plus(&word([(&brst.c, 1), (&brst.gamma, 0)]).scale(rat(-1, 2).unwrap()))
        );
    }

    #[test]
    fn brackets_vanish_at_critical_but_not_neighboring_central_charges() {
        for (central, nilpotent) in [(25, false), (26, true), (27, false)] {
            let mut algebra = OpeAlgebra::default();
            let brst = BosonicBrst::install(&mut algebra, int(central)).unwrap();
            assert_eq!(
                brst.charge.bracket(&algebra, &brst.charge).is_zero(),
                nilpotent
            );
        }
        for (central, nilpotent) in [(14, false), (15, true), (16, false)] {
            let mut algebra = OpeAlgebra::default();
            let brst = RnsBrst::install(&mut algebra, int(central)).unwrap();
            assert_eq!(
                brst.charge.bracket(&algebra, &brst.charge).is_zero(),
                nilpotent
            );
        }
    }

    #[test]
    fn contour_bracket_is_independent_of_representatives_in_both_slots() {
        let mut algebra = OpeAlgebra::default();
        let brst = RnsBrst::install(&mut algebra, int(16)).unwrap();
        let shift = algebra.derivative(&brst.c.field(), 2);
        let shifted = ContourCharge::new(brst.charge.current().plus(&shift));
        let original = brst.charge.bracket(&algebra, &brst.charge);
        assert!(!original.is_zero());
        assert_eq!(shifted.bracket(&algebra, &brst.charge), original);
        assert_eq!(brst.charge.bracket(&algebra, &shifted), original);
    }

    #[test]
    fn contour_reduction_divides_by_leading_jet_multiplicity() {
        let algebra = OpeAlgebra::default();
        let u = Generator::new("u", Parity::Bosonic, BigRational::from_integer(1.into()));
        let v = Generator::new("v", Parity::Bosonic, BigRational::from_integer(1.into()));
        let pivot = word([(&u, 0), (&v, 0), (&v, 1)]);
        let remainder = word([(&u, 1), (&v, 0), (&v, 0)]).scale(rat(-1, 2).unwrap());
        assert_eq!(mod_total_derivative(&algebra, &pivot), remainder);
        assert_eq!(mod_total_derivative(&algebra, &remainder), remainder);
        assert_eq!(mod_total_derivative(&algebra, &Field::one()), Field::one());
    }

    #[test]
    fn contour_reduction_preserves_nonlinear_pbw_contractions() {
        let mut algebra = OpeAlgebra::default();
        let g = Generator::new("g", Parity::Fermionic, BigRational::from_integer(2.into()));
        let j = Generator::new("j", Parity::Bosonic, BigRational::from_integer(1.into()));
        let z = Generator::new("z", Parity::Bosonic, BigRational::from_integer(1.into()));
        algebra
            .register(&g, &g, [(1, word([(&j, 0), (&j, 0), (&j, 0)]))])
            .unwrap();
        let primitive = word([(&g, 0), (&g, 1), (&z, 0)]);
        let pivot = word([(&g, 0), (&g, 1), (&z, 1)]);

        // The equal fermionic jets give :∂g∂g: = (1/12)∂³(:j³:), not zero.
        // The spectator prevents integrating that correction to zero by itself.
        let lower = word([(&g, 0), (&g, 2), (&z, 0)])
            .plus(&word([(&j, 0), (&j, 0), (&j, 3), (&z, 0)]).scale(rat(1, 4).unwrap()))
            .plus(&word([(&j, 0), (&j, 1), (&j, 2), (&z, 0)]).scale(rat(3, 2).unwrap()))
            .plus(&word([(&j, 1), (&j, 1), (&j, 1), (&z, 0)]).scale(rat(1, 2).unwrap()));
        let derivative = algebra.derivative(&primitive, 1);
        assert_eq!(derivative, pivot.plus(&lower));
        assert_eq!(mod_total_derivative(&algebra, &derivative), Field::zero());
        assert_eq!(mod_total_derivative(&algebra, &pivot), lower.scale(int(-1)));
        let odd_pair = word([(&g, 0), (&g, 1)]);
        assert_eq!(mod_total_derivative(&algebra, &odd_pair), odd_pair);
        let unsorted = word([(&g, 1), (&g, 0)]);
        assert_eq!(
            mod_total_derivative(&algebra, &unsorted),
            odd_pair.scale(int(-1))
        );
    }

    fn word<const N: usize>(jets: [(&Generator, usize); N]) -> Field {
        Field::word(
            jets.into_iter()
                .map(|(generator, order)| Jet {
                    generator: generator.clone(),
                    order,
                })
                .collect(),
        )
    }
}
