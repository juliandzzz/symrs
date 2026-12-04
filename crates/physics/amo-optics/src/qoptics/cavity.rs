//! Exact driven, damped cavity Wigner generators and input–output optics.
//!
//! The thermal dissipator contributes `κ/2 [∂x(xW) + ∂p(pW)]` in drift
//! and `κ(2n̄+1)/4 (∂x² + ∂p²)W` in diffusion. The Kerr generator uses
//! the Weyl symbol of `a†² a²`, namely `s² − 2s + 1/2` for `s = (x²+p²)/2`.

use num_rational::BigRational;
use num_traits::Signed;
use symrs_core::{ExactConstant, Expr, ExprError};
use thiserror::Error;

use super::moyal::{MoyalError, PhasePlane, PhaseSpaceOperator};

/// Single mode in a frame rotating at the drive frequency. Quadratures are
/// dimensionless, `a = (x + i p)/√2`, and `ℏ = 1`.
#[derive(Clone, Debug)]
pub struct DrivenCavity {
    detuning: Expr,
    loss_rate: Expr,
    occupation: Expr,
    drive: [Expr; 2],
}

/// Components of the matrix Wigner function `W = w₀ I + wx σx + wy σy + wz σz`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum PauliComponent {
    Identity,
    X,
    Y,
    Z,
}

/// The exact Jaynes–Cummings evolution as a coupled system of four PDEs.
#[derive(Clone, Debug)]
pub struct JaynesCummingsWigner {
    generators: [[PhaseSpaceOperator; 4]; 4],
}

/// Invalid cavity parameters or unavailable symbolic operations.
#[derive(Debug, Error)]
pub enum CavityError {
    #[error("{0} must be nonnegative")]
    NegativeParameter(&'static str),
    #[error("cavity parameters must be independent of position and momentum: {0}")]
    PhaseDependentParameter(Expr),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Moyal(#[from] MoyalError),
}

impl DrivenCavity {
    /// Uses `Δ a†a + i(ε a† − ε* a)` with `drive = [Re ε, Im ε]` and the
    /// thermal Lindblad jump rates `κ (n̄+1)` and `κ n̄`. All parameters must
    /// represent real numbers; symbolic `κ` and `n̄` are assumed nonnegative.
    pub fn new(
        detuning: Expr,
        loss_rate: Expr,
        occupation: Expr,
        drive: [Expr; 2],
    ) -> Result<Self, CavityError> {
        require_nonnegative("loss rate", &loss_rate)?;
        require_nonnegative("thermal occupation", &occupation)?;
        Ok(Self {
            detuning,
            loss_rate,
            occupation,
            drive,
        })
    }

    /// Detuning, loss rate, thermal occupation, and the two drive quadratures.
    #[must_use]
    pub fn parameters(&self) -> (&Expr, &Expr, &Expr, &[Expr; 2]) {
        (
            &self.detuning,
            &self.loss_rate,
            &self.occupation,
            &self.drive,
        )
    }

    /// Exact Wigner generator for an added Kerr Hamiltonian `K/2 a†² a²`.
    /// The nonzero `K` case has third-order derivatives; it is not a Fokker–Planck equation.
    pub fn kerr_wigner(
        &self,
        plane: &PhasePlane,
        kerr: &Expr,
    ) -> Result<PhaseSpaceOperator, CavityError> {
        self.require_phase_independent(plane, [kerr])?;
        let [x, p] = plane.coordinates();
        let radius = scale(Expr::add([square(&x)?, square(&p)?]), 1, 2)?;
        let number = Expr::add([radius.clone(), Expr::rational(-1, 2)?]);
        let kerr_weyl = Expr::add([
            square(&radius)?,
            scale(radius, -2, 1)?,
            Expr::rational(1, 2)?,
        ]);
        let [re, im] = &self.drive;
        let hamiltonian = Expr::add([
            Expr::mul([self.detuning.clone(), number]),
            Expr::mul([scale(kerr.clone(), 1, 2)?, kerr_weyl]),
            Expr::mul([
                sqrt_two()?,
                Expr::add([
                    Expr::mul([re.clone(), p]),
                    scale(Expr::mul([im.clone(), x]), -1, 1)?,
                ]),
            ]),
        ]);
        let mut generator = plane.hamiltonian_flow(&hamiltonian, &Expr::integer(1))?;
        self.add_thermal_loss(&mut generator, plane)?;
        Ok(generator)
    }

    /// Second-order truncated-Wigner Fokker–Planck generator. This drops the
    /// Kerr third derivatives and is exact when `K = 0`.
    pub fn kerr_fokker_planck(
        &self,
        plane: &PhasePlane,
        kerr: &Expr,
    ) -> Result<PhaseSpaceOperator, CavityError> {
        Ok(self.kerr_wigner(plane, kerr)?.truncated(2))
    }

    /// Adds `Δₐ σz/2 + g(a σ₊ + a† σ₋)` to the linear driven cavity
    /// Hamiltonian. This generator is matrix-valued; the atomic degrees of
    /// freedom are not eliminated. Only the cavity is coupled to a reservoir.
    pub fn jaynes_cummings(
        &self,
        plane: &PhasePlane,
        atomic_detuning: &Expr,
        coupling: &Expr,
    ) -> Result<JaynesCummingsWigner, CavityError> {
        use PauliComponent::{Identity, X, Y, Z};

        self.require_phase_independent(plane, [atomic_detuning, coupling])?;
        let linear = self.kerr_wigner(plane, &Expr::integer(0))?;
        let [x, p] = plane.coordinates();
        let gradient_scale = scale(Expr::mul([sqrt_two()?, coupling.clone()]), 1, 2)?;
        let mut generators = std::array::from_fn(|output| {
            std::array::from_fn(|input| {
                if output == input {
                    linear.clone()
                } else {
                    PhaseSpaceOperator::zero(plane)
                }
            })
        });

        // The symmetrized derivative of the linear Weyl symbol couples each
        // in-plane Pauli component to the identity, via {σi, σj} = 2δij I.
        for (component, order) in [(X, [0, 1]), (Y, [1, 0])] {
            for (output, input) in [(component, Identity), (Identity, component)] {
                generators[output as usize][input as usize].add_term(order, gradient_scale.clone());
            }
        }

        // The pointwise commutator is twice the cross product with the atomic field.
        for (output, input, coefficient) in [
            (Y, X, atomic_detuning.clone()),
            (Z, Y, scale(Expr::mul([gradient_scale.clone(), x]), 2, 1)?),
            (Z, X, scale(Expr::mul([gradient_scale, p]), 2, 1)?),
        ] {
            generators[output as usize][input as usize].add_term([0, 0], coefficient.clone());
            generators[input as usize][output as usize]
                .add_term([0, 0], scale(coefficient, -1, 1)?);
        }
        Ok(JaynesCummingsWigner { generators })
    }

    /// Linear cavity response `1/[κ/2 + i(Δ − ω)]` for the Fourier
    /// convention `a(t) ∝ e^(−iωt)`.
    pub fn susceptibility(&self, frequency: &Expr) -> Result<Expr, CavityError> {
        let detuning = Expr::add([self.detuning.clone(), scale(frequency.clone(), -1, 1)?]);
        let linewidth = scale(self.loss_rate.clone(), 1, 2)?;
        let dispersive = Expr::mul([Expr::exact_constant(ExactConstant::ImaginaryUnit), detuning]);
        Ok(Expr::pow(Expr::add([linewidth, dispersive]), -1)?)
    }

    /// Same-port amplitude `a_out/a_in = 1 − κ_ext χ(ω)`, using the
    /// boundary condition `a_out = a_in − √κ_ext a`. The total loss includes `κ_ext`.
    pub fn reflection(&self, frequency: &Expr, external_loss: &Expr) -> Result<Expr, CavityError> {
        require_nonnegative("external loss rate", external_loss)?;
        let response = Expr::mul([self.susceptibility(frequency)?, external_loss.clone()]);
        Ok(Expr::add([Expr::integer(1), scale(response, -1, 1)?]))
    }

    fn add_thermal_loss(
        &self,
        generator: &mut PhaseSpaceOperator,
        plane: &PhasePlane,
    ) -> Result<(), ExprError> {
        let [x, p] = plane.coordinates();
        let half_loss = scale(self.loss_rate.clone(), 1, 2)?;
        let diffusion = scale(
            Expr::mul([
                self.loss_rate.clone(),
                Expr::add([scale(self.occupation.clone(), 2, 1)?, Expr::integer(1)]),
            ]),
            1,
            4,
        )?;
        for (order, coefficient) in [
            ([0, 0], self.loss_rate.clone()),
            ([1, 0], Expr::mul([half_loss.clone(), x])),
            ([0, 1], Expr::mul([half_loss, p])),
            ([2, 0], diffusion.clone()),
            ([0, 2], diffusion),
        ] {
            generator.add_term(order, coefficient);
        }
        Ok(())
    }

    fn require_phase_independent<'a>(
        &'a self,
        plane: &PhasePlane,
        extra: impl IntoIterator<Item = &'a Expr>,
    ) -> Result<(), CavityError> {
        for parameter in [&self.detuning, &self.loss_rate, &self.occupation]
            .into_iter()
            .chain(&self.drive)
            .chain(extra)
        {
            if plane.depends_on_coordinates(parameter) {
                return Err(CavityError::PhaseDependentParameter(parameter.clone()));
            }
        }
        Ok(())
    }
}

impl JaynesCummingsWigner {
    /// Returns the contribution of the `input` component to `∂ₜ output`.
    pub fn generator(&self, output: PauliComponent, input: PauliComponent) -> &PhaseSpaceOperator {
        &self.generators[output as usize][input as usize]
    }

    /// Applies the coupled generator to `[w₀, wx, wy, wz]`, returning time
    /// derivatives in the same order. Expressions must support symbolic differentiation.
    pub fn apply(&self, components: &[Expr; 4]) -> Result<[Expr; 4], MoyalError> {
        let apply_row = |row: &[PhaseSpaceOperator; 4]| {
            row.iter()
                .zip(components)
                .map(|(operator, source)| operator.apply(source))
                .collect::<Result<Vec<_>, _>>()
                .map(Expr::add)
        };
        let [identity, x, y, z] = &self.generators;
        Ok([
            apply_row(identity)?,
            apply_row(x)?,
            apply_row(y)?,
            apply_row(z)?,
        ])
    }
}

/// Coincidence probability `(1 − |⟨u|v⟩|²)/2` for normalized single photons
/// entering opposite ports of a lossless, balanced beam splitter. Pass the
/// overlap as `[real, imaginary]`; zero and unit overlap give `1/2` and `0`.
pub fn hong_ou_mandel_coincidence(overlap: [&Expr; 2]) -> Result<Expr, ExprError> {
    let [re, im] = overlap;
    let indistinguishability = Expr::add([square(re)?, square(im)?]);
    scale(
        Expr::add([Expr::integer(1), scale(indistinguishability, -1, 1)?]),
        1,
        2,
    )
}

fn require_nonnegative(parameter: &'static str, expr: &Expr) -> Result<(), CavityError> {
    if expr.as_rational().is_some_and(Signed::is_negative) {
        return Err(CavityError::NegativeParameter(parameter));
    }
    Ok(())
}

fn scale(value: Expr, numerator: i64, denominator: i64) -> Result<Expr, ExprError> {
    Ok(Expr::mul([Expr::rational(numerator, denominator)?, value]))
}

fn square(value: &Expr) -> Result<Expr, ExprError> {
    Expr::pow(value.clone(), 2)
}

fn sqrt_two() -> Result<Expr, ExprError> {
    Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 2.into()))
}

#[cfg(test)]
mod tests;
