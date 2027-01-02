//! Conservative, nonspinning two-body dynamics in general relativity.
//!
//! We use `c = 1`, keep `G` in the definitions of reduced variables, and write
//! `M = m1 + m2`, `mu = m1*m2/M`, `nu = mu/M`, `j = |J|/(G*M*mu)`.
//! The coefficients are exact; a PN or PM truncation is not an all-orders
//! prediction. Radiation reaction, dynamical tides, and spins are not included.

mod pn;
mod scattering;

use num_rational::BigRational;
use symrs_core::{Expr, ExprError};

pub use pn::{
    EobPotentials, TwoPnTerms, adm_hamiltonian_2pn, circular_binding_energy_2pn,
    circular_periastron_advance_2pn, eob_binding_energy_per_mu, eob_potentials_2pn,
    eob_real_energy_per_m, periastron_advance_2pn,
};
pub use scattering::{
    PointMassScattering, QuadrupolarTidalScattering, ScatteringError, ScatteringKinematics,
};

fn sqrt_exact(radicand: Expr) -> Result<Expr, ExprError> {
    Expr::pow_rational(radicand, BigRational::new(1.into(), 2.into()))
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use num_rational::BigRational;
    use symrs::{diff, pi};
    use symrs_core::{Expr, int, rat, sym};

    use super::*;

    type TestResult = Result<(), Box<dyn Error>>;

    #[test]
    fn adm_probe_matches_isotropic_schwarzschild_at_nonzero_radial_momentum() -> TestResult {
        let t = sym("t");
        let u = &t * rat(2, 5)?;
        let p_sq = &t * rat(7, 9)?;
        let p_r_sq = &t * rat(1, 4)?;
        let conformal = 1 + &u * rat(1, 2)?;
        let lapse = (1 - &u * rat(1, 2)?).div(&conformal)?;
        let exact = lapse * sqrt_exact(1 + p_sq.div(&conformal.pow_i64(4)?)?)? - 1;
        let adm = adm_hamiltonian_2pn(&int(0), &u, &p_sq, &p_r_sq)?.through_2pn();
        assert_series_eq(&adm, &exact, "t", 3)
    }

    #[test]
    fn adm_circular_invariants_follow_from_the_canonical_hamiltonian() -> TestResult {
        let u = sym("u");
        let q = sym("p_sq");
        let w = sym("p_r_sq");
        let nu = rat(1, 4)?;
        let h = adm_hamiltonian_2pn(&nu, &u, &q, &w)?.through_2pn();
        let h_u = diff(&h, "u")?;
        let h_q = diff(&h, "p_sq")?;
        let h_w = diff(&h, "p_r_sq")?;
        // At fixed j and p_r=0, q=j²u². Solve H_u+2 L H_q=0 order by order
        // in u, where L=j²u=1+O(u). The Newtonian stationarity condition is L−1.
        let at_circular = |expr: &Expr, l: &Expr| {
            symrs_core::substitute(
                expr,
                &[(q.clone(), &u * l), (w.clone(), int(0))]
                    .into_iter()
                    .collect(),
            )
        };
        let mut l = int(1);
        for (n, factorial) in [(1, 1), (2, 2)] {
            let residual = at_circular(&(&h_u + 2 * &l * &h_q), &l)?;
            let coefficient = repeated_derivative_at_zero(&residual, "u", n)? * rat(1, factorial)?;
            l -= coefficient * u.pow_i64(n as i64)?;
        }
        let energy = at_circular(&h, &l)?;
        let h_q_circ = at_circular(&h_q, &l)?;
        let omega_sq_over_u_cubed = 4 * &l * &h_q_circ * &h_q_circ;
        let x =
            &u * Expr::pow_rational(omega_sq_over_u_cubed, BigRational::new(1.into(), 3.into()))?;
        assert_series_eq(
            &energy,
            &circular_binding_energy_2pn(&nu, &x)?.through_2pn(),
            "u",
            3,
        )?;

        // The epicyclic frequency uses H_rr H_{p_r p_r}; use u H_{uu}|_j
        // to keep the circular Hessian regular at u=0.
        let h_uu = diff(&h_u, "u")?;
        let h_uq = diff(&h_q, "u")?;
        let h_qq = diff(&h_q, "p_sq")?;
        let radial_hessian = at_circular(&(&u * (h_uu + 4 * &l * h_uq + 4 * &l * &l * h_qq)), &l)?
            + 2 * &l * &h_q_circ;
        let momentum_hessian = &h_q_circ + at_circular(&h_w, &l)?;
        let k =
            sqrt_exact((2 * l * &h_q_circ * &h_q_circ).div(&(radial_hessian * momentum_hessian))?)?;
        assert_series_eq(
            &k,
            &circular_periastron_advance_2pn(&nu, &x)?.through_2pn(),
            "u",
            2,
        )
    }

    #[test]
    fn eob_circular_invariants_follow_from_the_metric_and_real_clock() -> TestResult {
        let u = sym("u");
        for nu in [int(0), rat(2, 9)?, rat(1, 4)?] {
            let metric = eob_potentials_2pn(&nu, &u);
            let a = metric.a();
            let a_prime = diff(a, "u")?;
            let a_double_prime = diff(&a_prime, "u")?;
            // Fixed-j stationarity of V = A(1 + j²u²), keeping L = j²u regular at 0.
            let l = (-&a_prime).div(&(2 * a + &u * &a_prime))?;
            let eff = metric.effective_hamiltonian(&int(0), &(&u * &l))?;
            let energy_factor = eob_real_energy_per_m(&nu, &eff)?;
            let energy = eob_binding_energy_per_mu(&nu, &eff)?;
            let omega_sq_over_u_cubed = (-&a_prime).div(&(2 * energy_factor.pow_i64(2)?))?;
            let x = &u
                * Expr::pow_rational(omega_sq_over_u_cubed, BigRational::new(1.into(), 3.into()))?;
            // The radial Hessian gives K^-2 = V''/(2 D j²); the common real-clock
            // multiplier cancels in the ratio of the two frequencies.
            let inv_k_sq =
                (a + 2 * &u * &a_prime + (&u * a_double_prime * (1 + &u * &l)).div(&(2 * &l))?)
                    .div(metric.d())?;
            let k = Expr::pow_rational(inv_k_sq, BigRational::new((-1).into(), 2.into()))?;
            assert_series_eq(
                &energy,
                &circular_binding_energy_2pn(&nu, &x)?.through_2pn(),
                "u",
                3,
            )?;
            assert_series_eq(
                &k,
                &circular_periastron_advance_2pn(&nu, &x)?.through_2pn(),
                "u",
                2,
            )?;
        }
        Ok(())
    }

    #[test]
    fn eob_radial_action_matches_eccentric_periastron_at_fixed_real_energy() -> TestResult {
        let nu = sym("nu");
        let u = sym("u");
        let energy = sym("energy");
        let j = sym("j");
        let metric = eob_potentials_2pn(&nu, &u);
        let a3 = repeated_derivative_at_zero(metric.a(), "u", 3)? * rat(1, 6)?;
        let d2 = repeated_derivative_at_zero(metric.d(), "u", 2)? * rat(1, 2)?;
        let q = j.pow_i64(-2)?;
        let q_sq = &q * &q;
        // Expand p_r = sqrt(D)/A sqrt(h_eff² - A(1+j²u²)) with u=t/z, j_phys=j/sqrt(t),
        // e_phys=t*energy, h_eff=1+e_phys+nu*e_phys²/2. Of the Newtonian turning-point
        // contour's two Laurent residues, only the one at r=0 depends on j.
        // After stripping the factor i*j/z, the Newtonian radicand is S=1-2qz-2Eqz².
        // The t and t² corrections have singular parts -2/z and a3*q/z, respectively.
        // Use second Taylor coefficients of S^(1/2), S^(-1/2), S^(-3/2).
        let sqrt_s_z2 = -&energy * &q - &q_sq * rat(1, 2)?;
        let inv_sqrt_s_z2 = &energy * &q + &q_sq * rat(3, 2)?;
        let inv_s_pow3_z2 = 3 * &energy * &q + &q_sq * rat(15, 2)?;
        let residue_pn1 = -3 * &j * &q;
        let residue_pn2 = &j
            * ((4 + d2 * rat(1, 2)?) * sqrt_s_z2 - 2 * inv_sqrt_s_z2 + a3 * q_sq * rat(1, 2)?
                - inv_s_pow3_z2 * rat(1, 2)?);
        let k = periastron_advance_2pn(&nu, &energy, &j)?;
        for (derived, direct) in [(residue_pn1, k.one_pn), (residue_pn2, k.two_pn)] {
            let delta = symrs_core::expand(&(diff(&derived, "j")? - direct))?;
            assert!(delta.is_zero(), "unexpected residual: {delta}");
        }
        Ok(())
    }

    #[test]
    fn probe_pm_angle_matches_schwarzschild_orbit_perturbation() -> TestResult {
        let gamma = rat(5, 4)?;
        let b = int(8);
        let kin = ScatteringKinematics::new(&gamma, &int(0))?;
        let terms = kin.point_mass_at_b(&b)?;
        // With z=b/r one has z''+z = (GM/b)(1/s + 3 z²), r=∞ at φ=0,
        // s=gamma²-1. From z0=sin φ, z1=C(1−cos φ)+(cos 2φ−cos φ)/2,
        // C=1/s+3/2. At φ=π, z1'=0 and z2=6∫sin²(φ) z1(φ) dφ.
        let c = (gamma.pow_i64(2)? - 1).pow_i64(-1)? + rat(3, 2)?;
        let one_pm = (2 * &c + 1).div(&b)?;
        let two_pm = (6 * pi() * (c * rat(1, 2)? - rat(1, 8)?)).div(&b.pow_i64(2)?)?;
        assert_eq!(terms.one_pm, one_pm);
        assert_eq!(terms.two_pm, two_pm);
        assert_eq!(kin.eob_mass_shell_correction_2pm(&rat(1, 8)?)?, int(0));
        assert_eq!(
            kin.eob_point_mass_2pm_at_j(&kin.angular_momentum(&b)?)?,
            two_pm
        );
        Ok(())
    }

    #[test]
    fn equal_mass_energy_factor_enters_at_j_and_at_b_differently() -> TestResult {
        let gamma = rat(17, 8)?;
        let probe = ScatteringKinematics::new(&gamma, &int(0))?;
        let equal = ScatteringKinematics::new(&gamma, &rat(1, 4)?)?;
        let gamma_cm = rat(5, 4)?;
        let j = int(24);
        let b = int(16);
        assert_eq!(equal.cm_momentum_per_mu()?, rat(3, 2)?);
        assert_eq!(equal.angular_momentum(&b)?, j);
        assert_eq!(equal.impact_parameter_over_gm(&j)?, b);
        let probe_j = probe.point_mass_at_j(&j)?;
        let equal_j = equal.point_mass_at_j(&j)?;
        let probe_b = probe.point_mass_at_b(&b)?;
        let equal_b = equal.point_mass_at_b(&b)?;
        assert_eq!(equal_j, equal_b);
        assert_eq!(equal_j.one_pm, probe_j.one_pm);
        assert_eq!(equal_j.two_pm * &gamma_cm, probe_j.two_pm);
        assert_eq!(equal_b.one_pm, probe_b.one_pm * &gamma_cm);
        assert_eq!(equal_b.two_pm, probe_b.two_pm * &gamma_cm);
        assert_eq!(
            equal.eob_mass_shell_correction_2pm(&rat(1, 8)?)?,
            rat(4143, 40960)?
        );
        assert_eq!(equal.eob_point_mass_2pm_at_j(&j)?, equal_b.two_pm);
        Ok(())
    }

    #[test]
    fn energy_gauge_radial_action_matches_westpfahl_for_symbolic_kinematics() -> TestResult {
        let gamma = sym("gamma");
        let nu = sym("nu");
        let u = sym("u");
        let j = sym("j");
        let kin = ScatteringKinematics::new(&gamma, &nu)?;
        let probe = ScatteringKinematics::new(&gamma, &int(0))?;
        let mass_shell_term = kin.eob_mass_shell_correction_2pm(&u)?;
        let q2 = rat(1, 2)? * repeated_derivative_at_zero(&mass_shell_term, "u", 2)?;
        let radial_action_shift = (rat(-1, 2)? * pi() * q2).div(&j)?;
        let angle_from_action =
            probe.point_mass_at_j(&j)?.two_pm - diff(&radial_action_shift, "j")?;
        let eob_angle = kin.eob_point_mass_2pm_at_j(&j)?;
        let westpfahl = kin.point_mass_at_j(&j)?.two_pm;
        for residual in [angle_from_action - &eob_angle, eob_angle - westpfahl] {
            let residual = symrs_core::expand(&residual)?;
            assert!(
                residual.is_zero(),
                "unexpected angular residual: {residual}"
            );
        }
        Ok(())
    }

    #[test]
    fn tides_match_integrated_boosted_electric_tensor_and_weyl_invariant() -> TestResult {
        let gamma = rat(17, 8)?;
        let kin = ScatteringKinematics::new(&gamma, &rat(1, 4)?)?;
        let b = int(4);
        let effects = kin.quadrupolar_tides_at_b(&b, &int(2), &int(3))?;
        let p = rat(15, 8)?;
        let s = &p * &p;
        // In the boosted tetrad the electric diagonal numerators are 1−2y²,
        // y²−2−3s, and 1+y²+3s, and E_xy has numerator −3 gamma y. Integrate their
        // squares using I_n=∫(1+y²)^(-n)dy, I_n/I_(n−1)=(2n−3)/(2n−2).
        let i3 = rat(3, 8)? * pi();
        let i4 = &i3 * rat(5, 6)?;
        let i5 = &i4 * rat(7, 8)?;
        let constant = 1 + (-2 - 3 * &s).pow_i64(2)? + (1 + 3 * &s).pow_i64(2)?;
        let quadratic = 18 * gamma.pow_i64(2)? - 6;
        let quartic_moment = &i3 - 2 * &i4 + &i5;
        let electric_integral =
            (constant * &i5 + quadratic * (i4 - i5) + 6 * quartic_moment).div(&p)?;
        let magnetic_integral = &electric_integral - (6 * i3).div(&p)?;
        // Here j=6; 2 and 3 are the weighted electric and magnetic responses.
        let action_derivative = rat(5, 6)? * b.pow_i64(-5)?;
        assert_eq!(
            effects.electric,
            &action_derivative * rat(1, 2)? * electric_integral
        );
        assert_eq!(effects.magnetic, 2 * action_derivative * magnetic_integral);
        Ok(())
    }

    #[test]
    fn known_nonphysical_scattering_inputs_are_rejected() -> TestResult {
        let gamma = rat(5, 4)?;
        assert_eq!(
            ScatteringKinematics::new(&int(1), &int(0)),
            Err(ScatteringError::RelativeLorentzFactor)
        );
        assert_eq!(
            ScatteringKinematics::new(&gamma, &rat(1, 3)?),
            Err(ScatteringError::SymmetricMassRatio)
        );
        let kin = ScatteringKinematics::new(&gamma, &int(0))?;
        assert_eq!(
            kin.point_mass_at_b(&int(0)),
            Err(ScatteringError::ImpactParameter)
        );
        assert_eq!(
            kin.point_mass_at_j(&int(-1)),
            Err(ScatteringError::AngularMomentum)
        );
        Ok(())
    }

    fn assert_series_eq(lhs: &Expr, rhs: &Expr, name: &str, order: usize) -> TestResult {
        for n in 0..=order {
            let difference = repeated_derivative_at_zero(&(lhs - rhs), name, n)?;
            assert!(
                difference.is_zero(),
                "nonzero order-{n} derivative: {difference}"
            );
        }
        Ok(())
    }

    fn repeated_derivative_at_zero(
        expr: &Expr,
        name: &str,
        order: usize,
    ) -> Result<Expr, Box<dyn Error>> {
        let mut derivative = expr.clone();
        for _ in 0..order {
            derivative = diff(&derivative, name)?;
        }
        Ok(symrs_core::substitute(
            &derivative,
            &[(sym(name), int(0))].into_iter().collect(),
        )?)
    }
}
