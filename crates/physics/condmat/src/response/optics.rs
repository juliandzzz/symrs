//! Length-gauge response kernels for nondegenerate bands (real momentum coordinates).

use symrs::math::DifferentiationError;
use symrs::{Expr, ExprError, Symbol, differentiate};
use thiserror::Error;

/// Local data for the `n → m` transition in polarization b and response direction a.
#[derive(Debug, Clone)]
pub struct OpticalTransition {
    dipole: [Expr; 2],
    gradient: [Expr; 2],
    connection_difference: Expr,
}

#[derive(Debug, Error)]
pub enum OpticalError {
    #[error("initial and final eigenstates must have the same nonzero dimension")]
    StateDimension,
    #[error(transparent)]
    Derivative(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl OpticalTransition {
    /// `dipole` and `gradient` are real/imaginary parts of rᵇ_mn and ∂ₐrᵇ_mn;
    /// `connection_difference` is Aᵃ_m − Aᵃ_n with A = i⟨u|∂u⟩.
    pub fn from_local_data(
        dipole: [Expr; 2],
        gradient: [Expr; 2],
        connection_difference: Expr,
    ) -> Self {
        Self {
            dipole,
            gradient,
            connection_difference,
        }
    }

    /// Forms rᵇ_mn = i⟨u_m|∂ᵦu_n⟩ and its derivative from smooth orthonormal
    /// eigenstate columns. Each component is specified by real and imaginary expressions.
    /// The caller supplies isolated bands; a degenerate multiplet has a non-Abelian connection.
    pub fn from_eigenstates(
        final_state: &[[Expr; 2]],
        initial_state: &[[Expr; 2]],
        response: &Symbol,
        polarization: &Symbol,
    ) -> Result<Self, OpticalError> {
        if final_state.len() != initial_state.len() || final_state.is_empty() {
            return Err(OpticalError::StateDimension);
        }
        let [re, im] = connection_overlap(final_state, initial_state, polarization)?;
        let dipole = [-im, re];
        let gradient = [
            differentiate(&dipole[0], response)?,
            differentiate(&dipole[1], response)?,
        ];
        let m = connection_overlap(final_state, final_state, response)?;
        let n = connection_overlap(initial_state, initial_state, response)?;
        Ok(Self::from_local_data(dipole, gradient, &n[1] - &m[1]))
    }

    /// Linearly polarized shift-current kernel |rᵇ_mn|²Rᵃᵇ_mn, regular at a dipole zero.
    pub fn shift_weight(&self) -> Expr {
        &self.connection_difference * self.intensity()
            - imaginary_inner(&self.dipole, &self.gradient)
    }

    /// Gauge-invariant displacement Rᵃᵇ_mn = Aᵃ_m − Aᵃ_n − ∂ₐ arg rᵇ_mn.
    pub fn shift_vector(&self) -> Result<Expr, ExprError> {
        self.shift_weight().div(&self.intensity())
    }

    /// Mixed-polarization shift kernel −Im[(rᵇ)*Dₐrᶜ + (rᶜ)*Dₐrᵇ]/2,
    /// where Dₐr = ∂ₐr − i(Aᵃ_m−Aᵃ_n)r. Both transitions must describe the
    /// same band pair and response direction in the same gauge.
    pub fn mixed_shift(&self, other: &Self) -> Result<Expr, ExprError> {
        let weight = real_inner(&self.dipole, &other.dipole)
            * (&self.connection_difference + &other.connection_difference)
            - imaginary_inner(&self.dipole, &other.gradient)
            - imaginary_inner(&other.dipole, &self.gradient);
        weight.div(&2.into())
    }

    /// Real (linear) and imaginary (circular) parts of Δvᵃ (rᵇ_mn)* rᶜ_mn.
    /// `other` denotes the same band pair in polarization c and the same eigenstate gauge.
    pub fn injection_kernel(&self, other: &Self, velocity_difference: &Expr) -> [Expr; 2] {
        [
            velocity_difference * real_inner(&self.dipole, &other.dipole),
            velocity_difference * imaginary_inner(&self.dipole, &other.dipole),
        ]
    }

    fn intensity(&self) -> Expr {
        real_inner(&self.dipole, &self.dipole)
    }
}

/// Multiplies a shift or injection kernel by `(f_n − f_m) δ(E_m − E_n − ℏω)`.
/// Integration measure and electromagnetic prefactors depend on the response convention.
pub fn resonant_integrand(
    kernel: &Expr,
    occupation_difference: &Expr,
    transition_energy: &Expr,
    photon_energy: &Expr,
) -> Expr {
    kernel * occupation_difference * Expr::apply("DiracDelta", [transition_energy - photon_energy])
}

fn connection_overlap(
    bra: &[[Expr; 2]],
    ket: &[[Expr; 2]],
    coordinate: &Symbol,
) -> Result<[Expr; 2], DifferentiationError> {
    let mut real = Vec::with_capacity(bra.len());
    let mut imaginary = Vec::with_capacity(bra.len());
    for ([a, b], [c, d]) in bra.iter().zip(ket) {
        let dc = differentiate(c, coordinate)?;
        let dd = differentiate(d, coordinate)?;
        real.push(a * &dc + b * &dd);
        imaginary.push(a * dd - b * dc);
    }
    Ok([Expr::add(real), Expr::add(imaginary)])
}

fn real_inner([a, b]: &[Expr; 2], [c, d]: &[Expr; 2]) -> Expr {
    a * c + b * d
}

fn imaginary_inner([a, b]: &[Expr; 2], [c, d]: &[Expr; 2]) -> Expr {
    a * d - b * c
}
