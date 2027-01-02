//! Friedmann and gauge-invariant scalar perturbation equations in conformal time η.
//! Metric convention: `a²[−(1+2A)dη² + 2∂ᵢB dη dxⁱ
//! + ((1−2ψ)γᵢⱼ+2∇ᵢ∇ⱼE)dxⁱdxʲ]`. A prime denotes d/dη.

use symrs_core::{ExactConstant, Expr, ExprError, int, rat};

use crate::SecondOrderOde;

/// Homogeneous geometry; ℋ=a′/a and K is the spatial sectional curvature
/// before multiplication of the spatial metric by a².
#[derive(Debug, Clone)]
pub struct FlrwBackground {
    pub scale_factor: Expr,
    pub conformal_hubble: Expr,
    pub curvature: Expr,
    pub cosmological_constant: Expr,
    pub newton: Expr,
}

/// Scalar metric perturbations and the derivatives entering the Bardeen invariants.
#[derive(Debug, Clone)]
pub struct ScalarMetric {
    pub lapse: Expr,
    pub curvature: Expr,
    pub shift: Expr,
    pub shift_prime: Expr,
    pub spatial_shear_prime: Expr,
    pub spatial_shear_second: Expr,
}

/// First order in Hubble-flow parameters ε₁=−Ḣ/H² and ε₂=d ln ε₁/d ln a
/// for canonical single-field inflation with unit sound speed.
#[derive(Debug, Clone)]
pub struct SlowRollSpectrum {
    pub scalar_tilt_minus_one: Expr,
    pub tensor_tilt: Expr,
    pub tensor_to_scalar: Expr,
}

impl FlrwBackground {
    /// Hamiltonian and acceleration residuals (both vanish on a solution).
    /// Density and pressure exclude the explicit cosmological constant.
    pub fn friedmann(
        &self,
        density: &Expr,
        pressure: &Expr,
        hubble_prime: &Expr,
    ) -> Result<[Expr; 2], ExprError> {
        let third_a2 = rat(1, 3)? * &self.scale_factor * &self.scale_factor;
        let matter = 4 * Expr::exact_constant(ExactConstant::Pi) * &self.newton * &third_a2;
        let vacuum = &self.cosmological_constant * third_a2;
        Ok([
            &self.conformal_hubble * &self.conformal_hubble + &self.curvature
                - 2 * &matter * density
                - &vacuum,
            hubble_prime + matter * (density + 3 * pressure) - vacuum,
        ])
    }
}

impl ScalarMetric {
    /// Returns `[Φ, Ψ]`, i.e. lapse and curvature in longitudinal gauge.
    pub fn bardeen(&self, conformal_hubble: &Expr) -> [Expr; 2] {
        let correction = conformal_hubble * (&self.shift - &self.spatial_shear_prime);
        [
            &self.lapse + &correction + &self.shift_prime - &self.spatial_shear_second,
            &self.curvature - correction,
        ]
    }

    /// Curvature ψ on the uniform-field (single-clock comoving) slice.
    pub fn comoving_curvature(
        &self,
        conformal_hubble: &Expr,
        field_perturbation: &Expr,
        field_prime: &Expr,
    ) -> Result<Expr, ExprError> {
        Ok(&self.curvature + (conformal_hubble * field_perturbation).div(field_prime)?)
    }
}

/// Gauge-invariant potential equation on a flat background for one adiabatic
/// perfect fluid with no anisotropic stress (Φ=Ψ). Here cₐ²=p′/ρ′.
pub fn flat_fluid_potential(
    k_squared: &Expr,
    adiabatic_sound_speed_squared: &Expr,
    conformal_hubble: &Expr,
    hubble_prime: &Expr,
) -> SecondOrderOde {
    let h = conformal_hubble;
    SecondOrderOde {
        second: int(1),
        first: 3 * (1 + adiabatic_sound_speed_squared) * h,
        value: adiabatic_sound_speed_squared * k_squared
            + 2 * hubble_prime
            + (1 + 3 * adiabatic_sound_speed_squared) * h * h,
    }
}

/// Mukhanov–Sasaki operator for v=zℛ: `v″+(cₛ² k²−z″/z)v=0` (flat FLRW).
/// For a canonical inflaton z=a φ′/ℋ and cₛ²=1.
pub fn mukhanov_sasaki(
    k: &Expr,
    sound_speed_squared: &Expr,
    z: &Expr,
    z_second: &Expr,
) -> Result<SecondOrderOde, ExprError> {
    Ok(SecondOrderOde {
        second: int(1),
        first: int(0),
        value: sound_speed_squared * k * k - z_second.div(z)?,
    })
}

pub fn slow_roll_spectrum(epsilon_one: &Expr, epsilon_two: &Expr) -> SlowRollSpectrum {
    SlowRollSpectrum {
        scalar_tilt_minus_one: -2 * epsilon_one - epsilon_two,
        tensor_tilt: -2 * epsilon_one,
        tensor_to_scalar: 16 * epsilon_one,
    }
}
