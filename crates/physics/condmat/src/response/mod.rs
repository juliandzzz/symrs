//! Clean-band Kubo and nonlinear optical response, without broadening or a model of scattering.

pub mod optics;

use symrs::math::DifferentiationError;
use symrs::{Expr, ExprError, Symbol, differentiate};

/// Quantized TKNN Hall conductivity C e²/h for a 2D gapped occupied bundle.
pub fn tknn_conductivity(
    chern: i64,
    electron_charge: &Expr,
    planck: &Expr,
) -> Result<Expr, ExprError> {
    (chern * electron_charge * electron_charge).div(planck)
}

/// Contribution m ≠ n to Ωⁿ_ab for A = i⟨u|du⟩, using ∂H/∂k (not divided by ℏ).
/// Arguments are real/imaginary parts of ⟨n|∂ₐH|m⟩ and ⟨m|∂ᵦH|n⟩, and Eₘ−Eₙ.
/// Sum over m, then integrate the occupied curvature with the TKNN normalization.
pub fn kubo_curvature(
    dh_a: &[Expr; 2],
    dh_b: &[Expr; 2],
    energy_gap: &Expr,
) -> Result<Expr, ExprError> {
    (-2 * (&dh_a[0] * &dh_b[1] + &dh_a[1] * &dh_b[0])).div(&(energy_gap * energy_gap))
}

/// Fermi-sea integrand of D_ab = Σ_n ∫ [dk] f_n ∂ₐ Ωⁿ_b. In 2D b is the normal direction.
pub fn berry_dipole_density(
    curvature: &Expr,
    occupation: &Expr,
    coordinate: &Symbol,
) -> Result<Expr, DifferentiationError> {
    Ok(occupation * differentiate(curvature, coordinate)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use optics::OpticalTransition;
    use symrs::simplification::trigsimp;
    use symrs::{ExprError, cos, expand, rat, sin, sym};

    #[test]
    fn shift_and_injection_do_not_see_band_rephasings() -> Result<(), ExprError> {
        let t = OpticalTransition::from_local_data(
            [2.into(), 1.into()],
            [3.into(), (-4).into()],
            5.into(),
        );
        let other = OpticalTransition::from_local_data(
            [(-1).into(), 2.into()],
            [0.into(), 0.into()],
            5.into(),
        );
        let v = sym("velocity");
        assert_eq!(t.shift_weight(), 36.into());
        assert_eq!(t.shift_vector()?, rat(36, 5)?);
        assert_eq!(t.injection_kernel(&other, &v), [0.into(), 5 * &v]);
        assert_eq!(t.mixed_shift(&other)?, 1.into());
        assert_eq!(t.mixed_shift(&t)?, t.shift_weight());
        // A nonconstant U(1) gauge: local phase (3+4i)/5, arbitrary derivative q.
        let q = sym("q");
        let rotated = |a: Expr, b: Expr| -> Result<[Expr; 2], ExprError> {
            Ok([
                (3 * &a - 4 * &b).div(&5.into())?,
                (4 * a + 3 * b).div(&5.into())?,
            ])
        };
        let gauged = OpticalTransition::from_local_data(
            rotated(2.into(), 1.into())?,
            rotated(3 - &q, 2 * &q - 4)?,
            5 + &q,
        );
        let gauged_other = OpticalTransition::from_local_data(
            rotated((-1).into(), 2.into())?,
            rotated(-2 * &q, -&q)?,
            5 + &q,
        );
        assert_eq!(expand(&gauged.shift_vector()?)?, t.shift_vector()?);
        assert_eq!(
            gauged.injection_kernel(&gauged_other, &v),
            t.injection_kernel(&other, &v)
        );
        assert_eq!(
            expand(&gauged.mixed_shift(&gauged_other)?)?,
            t.mixed_shift(&other)?
        );
        Ok(())
    }

    #[test]
    fn transition_from_real_eigenstates_has_no_shift() -> Result<(), optics::OpticalError> {
        let k = sym("k");
        let axis = Symbol::new("k");
        let g = [[cos(&k), 0.into()], [sin(&k), 0.into()]];
        let e = [[-sin(&k), 0.into()], [cos(&k), 0.into()]];
        let pair = OpticalTransition::from_eigenstates(&e, &g, &axis, &axis)?;
        assert!(trigsimp(&pair.shift_weight()).is_zero());
        let dark = OpticalTransition::from_local_data(
            [0.into(), 0.into()],
            [1.into(), 0.into()],
            2.into(),
        );
        assert!(dark.shift_vector().is_err());
        assert!(dark.shift_weight().is_zero());
        Ok(())
    }

    #[test]
    fn hall_and_dipole_signs_follow_the_same_connection_convention()
    -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(tknn_conductivity(-2, &3.into(), &4.into())?, rat(-9, 2)?);
        assert_eq!(
            kubo_curvature(&[1.into(), 0.into()], &[0.into(), 1.into()], &2.into())?,
            rat(-1, 2)?
        );
        assert!(kubo_curvature(&[1.into(), 0.into()], &[0.into(), 1.into()], &0.into()).is_err());
        let k = sym("k");
        let f = sym("f");
        assert_eq!(
            berry_dipole_density(&(&k * &k), &f, &Symbol::new("k"))?,
            2 * k * f
        );
        Ok(())
    }

    #[test]
    fn affine_resonance_samples_the_kernel_with_inverse_absolute_slope() {
        use symrs::math::{DefiniteIntegralBound::Finite, definite_integral_with_bounds};
        use symrs::{Assumptions, DomainCondition};
        let coordinate = Symbol::new("k");
        let k = sym("k").with_domain_condition(DomainCondition::predicate("real", [sym("k")]));
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let half = rat(1, 2).unwrap();
        for (dispersion, photon, expected) in [
            (k.clone(), half.clone(), half.clone()),
            (&one - 2 * &k, Expr::integer(0), rat(1, 4).unwrap()),
        ] {
            let integrand = optics::resonant_integrand(&k, &one, &dispersion, &photon);
            let result = definite_integral_with_bounds(
                &integrand,
                &coordinate,
                Finite(&zero),
                Finite(&one),
                &Assumptions::new(),
            )
            .unwrap();
            assert_eq!(result, expected);
        }
    }
}
