//! Exact cold-plasma, ideal-MHD, and Maxwellian kinetic dispersion relations.

pub mod cold;
pub mod kinetic;
pub mod mhd;

use num_rational::BigRational;
use symrs_core::{Expr, ExprError};

fn square(value: &Expr) -> Expr {
    value * value
}

fn square_root(value: Expr) -> Result<Expr, ExprError> {
    Expr::pow_rational(value, BigRational::new(1.into(), 2.into()))
}

#[cfg(test)]
mod tests {
    use symrs_core::{DomainCondition, ExactConstant, Expr, Symbol};

    use super::cold::{ColdFrequencyError, ColdMode, ColdRoots, ColdSpecies, StixDielectric};
    use super::kinetic::{
        LangmuirApproximation, landau_z, landau_z_at_zero, landau_z_ode_rhs,
        landau_z_poincare_coefficients, landau_z_taylor_coefficients,
        maxwellian_longitudinal_dielectric,
    };
    use super::mhd::{FriedrichsDispersion, MhdBranches};
    use super::{square, square_root};
    use crate::symbolic::{diff, integer, is_zero, ratio};

    #[test]
    fn stix_tensor_uses_signed_cyclotron_frequency() {
        let electron = ColdSpecies::new(integer(3), integer(-2));
        assert_eq!(electron.cyclotron_poles(), Some([integer(2), integer(-2)]));
        let tensor = StixDielectric::new(&integer(5), &[electron]).unwrap();
        let [s, d, p] = tensor.stix_parameters();
        assert_eq!([s, d, p], [ratio(6, 7), ratio(-2, 35), ratio(22, 25)]);
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        assert_eq!(tensor.tensor()[0][1], ratio(2, 35) * &i);
        assert_eq!(tensor.tensor()[1][0], ratio(-2, 35) * &i);

        let ion = ColdSpecies::new(integer(3), integer(2));
        let reversed = StixDielectric::new(&integer(5), &[ion]).unwrap();
        assert_eq!(
            reversed.stix_parameters(),
            [ratio(6, 7), ratio(2, 35), ratio(22, 25)]
        );
    }

    #[test]
    fn appleton_hartree_matches_unmodified_maxwell_determinant_and_its_roots() {
        let dielectric = cold_medium(5, 3, -2);
        let [s, d, p] = dielectric.stix_parameters();
        let (sin, cos) = (ratio(4, 5), ratio(3, 5));
        let dispersion = dielectric.appleton_hartree(&cos);
        let n_squared = Expr::symbol("N");
        let xx = s.clone() - &n_squared * square(&cos);
        let yy = s - &n_squared;
        let zz = p - &n_squared * square(&sin);
        let xz = &n_squared * sin * cos;
        // After a unitary rephasing in y, the off-diagonal entries are real and symmetric.
        let determinant = zz * (xx * &yy - square(&d)) - yy * square(&xz);
        assert!(is_zero(&(dispersion.determinant(&n_squared) - determinant)).unwrap());

        let ColdRoots::Quadratic { plus, minus } = dispersion.finite_roots().unwrap() else {
            panic!("oblique example has two quadratic roots");
        };
        assert!(is_zero(&dispersion.determinant(&plus)).unwrap());
        assert!(is_zero(&dispersion.determinant(&minus)).unwrap());
    }

    #[test]
    fn polarized_branches_solve_parallel_and_perpendicular_determinants() {
        let dielectric = cold_medium(5, 3, -2);
        for (mode, cos_theta, expected_n_squared) in [
            (ColdMode::RightHand, integer(1), ratio(4, 5)),
            (ColdMode::LeftHand, integer(1), ratio(32, 35)),
            (ColdMode::Ordinary, integer(0), ratio(22, 25)),
            (ColdMode::Extraordinary, integer(0), ratio(64, 75)),
        ] {
            let root = dielectric.mode(mode).n_squared().unwrap();
            assert_eq!(root, expected_n_squared, "{mode:?}");
            assert!(
                dielectric
                    .appleton_hartree(&cos_theta)
                    .determinant(&root)
                    .is_zero()
            );
        }
        let longitudinal_degeneracy = cold_medium(3, 9, 1);
        let angle_domain = DomainCondition::NonZero(Expr::symbol("q"));
        let parallel = longitudinal_degeneracy
            .appleton_hartree(&integer(1).with_domain_condition(angle_domain.clone()));
        assert_eq!(
            parallel.finite_roots().unwrap(),
            ColdRoots::Constant(integer(0).with_domain_condition(angle_domain))
        );
        assert_eq!(
            longitudinal_degeneracy
                .mode(ColdMode::RightHand)
                .n_squared()
                .unwrap(),
            ratio(1, 4)
        );
        assert_eq!(
            longitudinal_degeneracy
                .mode(ColdMode::LeftHand)
                .n_squared()
                .unwrap(),
            ratio(-1, 2)
        );
    }

    #[test]
    fn cutoffs_and_resonance_degree_drop_are_distinct() {
        let cutoff = cold_medium(3, 12, 1);
        let x_mode = cutoff.mode(ColdMode::Extraordinary);
        let (numerator, denominator) = x_mode.boundary_factors();
        assert!(numerator.is_zero());
        assert!(!denominator.is_zero());
        assert!(x_mode.n_squared().unwrap().is_zero());

        let resonance = cold_medium(3, 8, 1);
        let x_mode = resonance.mode(ColdMode::Extraordinary);
        let (numerator, denominator) = x_mode.boundary_factors();
        assert_eq!(numerator, &ratio(-1, 9));
        assert!(denominator.is_zero());
        assert!(x_mode.n_squared().is_err());
        let dispersion = resonance.appleton_hartree(&integer(0));
        let [a, b, _] = dispersion.coefficients();
        assert!(a.is_zero());
        assert_eq!(b, &ratio(-1, 9));
        assert_eq!(
            dispersion.finite_roots().unwrap(),
            ColdRoots::Linear(ratio(1, 9))
        );

        let degenerate = cold_medium(3, 9, 0).mode(ColdMode::Extraordinary);
        assert!(degenerate.boundary_factors().0.is_zero());
        assert!(degenerate.boundary_factors().1.is_zero());
        assert!(degenerate.n_squared().is_err());
    }

    #[test]
    fn dielectric_does_not_convert_cyclotron_poles_to_roots() {
        let species = [ColdSpecies::new(integer(3), integer(-2))];
        assert_eq!(
            StixDielectric::new(&integer(0), &species),
            Err(ColdFrequencyError::ZeroFrequency)
        );
        for pole in [integer(2), integer(-2)] {
            assert_eq!(
                StixDielectric::new(&pole, &species),
                Err(ColdFrequencyError::CyclotronPole { species_index: 0 }),
            );
        }
        let omega = Expr::symbol("w");
        let dispersion = StixDielectric::new(&omega, &species)
            .unwrap()
            .appleton_hartree(&integer(1));
        let [a, _, _] = dispersion.coefficients();
        for denominator in [omega.clone(), &omega - 2, &omega + 2] {
            assert!(
                a.domain_conditions()
                    .contains(&DomainCondition::NonZero(denominator))
            );
        }
        let ColdRoots::Quadratic { plus, .. } = dispersion.finite_roots().unwrap() else {
            panic!("the symbolic leading coefficient is not identically zero");
        };
        for denominator in [omega.clone(), &omega - 2, &omega + 2, 2 * a] {
            for guard in DomainCondition::canonical_nonzero(&denominator) {
                assert!(plus.domain_conditions().contains(&guard));
            }
        }

        let absent = ColdSpecies::new(integer(0), integer(-2));
        assert_eq!(absent.cyclotron_poles(), None);
        assert_eq!(
            StixDielectric::new(&integer(2), &[absent])
                .unwrap()
                .stix_parameters(),
            [integer(1), integer(0), integer(1)]
        );
    }

    #[test]
    fn friedrichs_polynomial_and_branches_follow_the_linearized_mhd_matrix() {
        let u = Expr::symbol("u");
        let dispersion =
            FriedrichsDispersion::new(&integer(3), &integer(4), &integer(1), &integer(4));
        // For k=(4,0,3) the xz block of the squared-frequency matrix is [[116,12],[12,9]].
        let determinant = (&u - 36) * ((&u - 116) * (&u - 9) - 144);
        assert!(is_zero(&(dispersion.polynomial(&u) - determinant)).unwrap());
        let branches = dispersion.branches().unwrap();
        assert_eq!(branches.alfven_squared, integer(36));
        for root in [
            &branches.alfven_squared,
            &branches.fast_squared,
            &branches.slow_squared,
        ] {
            assert!(is_zero(&dispersion.polynomial(root)).unwrap(), "{root:?}");
        }
    }

    #[test]
    fn friedrichs_keeps_physical_multiplicities_and_zero_frequencies() {
        for (k_parallel, k_perpendicular, [alfven, fast, slow]) in
            [(3, 0, [36, 36, 9]), (0, 4, [0, 80, 0]), (0, 0, [0, 0, 0])]
        {
            assert_eq!(
                FriedrichsDispersion::new(
                    &integer(k_parallel),
                    &integer(k_perpendicular),
                    &integer(1),
                    &integer(4)
                )
                .branches()
                .unwrap(),
                MhdBranches {
                    alfven_squared: integer(alfven),
                    fast_squared: integer(fast),
                    slow_squared: integer(slow)
                },
            );
        }
    }

    #[test]
    fn landau_erfc_representation_selects_the_correct_contour_sign() {
        let z = Expr::symbol("z");
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let root_pi = square_root(Expr::exact_constant(ExactConstant::Pi)).unwrap();
        let expected_exponential = Expr::apply("exp", [-z.pow_i64(2).unwrap()]);
        let expected_erfc = Expr::apply("Erfc", [-&i * &z]);
        assert_eq!(landau_z_at_zero(), i * root_pi);
        assert_eq!(
            landau_z(&z),
            landau_z_at_zero() * expected_exponential * expected_erfc
        );
    }

    #[test]
    fn landau_taylor_series_solves_the_initial_value_ode_through_its_retained_order() {
        let z = Expr::symbol("z");
        let terms = landau_z_taylor_coefficients(6);
        let c0 = landau_z_at_zero();
        assert_eq!(
            terms,
            [
                c0.clone(),
                integer(-2),
                -&c0,
                ratio(4, 3),
                ratio(1, 2) * c0,
                ratio(-8, 15)
            ]
        );
        let series = Expr::add(
            terms
                .iter()
                .enumerate()
                .map(|(n, coefficient)| coefficient * z.pow_i64(n as i64).unwrap()),
        );
        let derivative = diff(&series, &Symbol::new("z")).unwrap();
        let residual = derivative - landau_z_ode_rhs(&z, &series);
        let leading_error =
            2 * (&terms[4] * z.pow_i64(5).unwrap() + &terms[5] * z.pow_i64(6).unwrap());
        assert!(is_zero(&(residual - leading_error)).unwrap());
    }

    #[test]
    fn landau_poincare_series_cancels_the_ode_in_inverse_powers() {
        let t = Expr::symbol("t");
        let terms = landau_z_poincare_coefficients(4);
        assert_eq!(
            terms,
            [integer(-1), ratio(-1, 2), ratio(-3, 4), ratio(-15, 8)]
        );
        let series = Expr::add(
            terms
                .iter()
                .enumerate()
                .map(|(n, coefficient)| coefficient * t.pow_i64(2 * n as i64 + 1).unwrap()),
        );
        // Setting t = 1/z in the ODE and multiplying by t gives -t³ dZ/dt + 2Z + 2t = 0.
        let derivative = diff(&series, &Symbol::new("t")).unwrap();
        let residual = -t.pow_i64(3).unwrap() * derivative + 2 * series + 2 * &t;
        assert!(is_zero(&(residual - ratio(105, 8) * t.pow_i64(9).unwrap())).unwrap());
    }

    #[test]
    fn langmuir_result_retains_the_thermal_exponent_shift_and_leading_prefactor() {
        let result = LangmuirApproximation::weakly_damped(&integer(2), &ratio(1, 5)).unwrap();
        let root = square_root(ratio(1, 8) * Expr::exact_constant(ExactConstant::Pi)).unwrap();
        assert_eq!(result.real_frequency_squared, ratio(112, 25));
        assert_eq!(
            result.damping_rate,
            -250 * root * Expr::apply("exp", [integer(-14)])
        );
        assert!(LangmuirApproximation::weakly_damped(&integer(2), &integer(0)).is_err());
        assert!(maxwellian_longitudinal_dielectric(&integer(1), &integer(0)).is_err());
    }

    fn cold_medium(
        omega: i64,
        plasma_frequency_squared: i64,
        cyclotron_frequency: i64,
    ) -> StixDielectric {
        StixDielectric::new(
            &integer(omega),
            &[ColdSpecies::new(
                integer(plasma_frequency_squared),
                integer(cyclotron_frequency),
            )],
        )
        .unwrap()
    }
}
