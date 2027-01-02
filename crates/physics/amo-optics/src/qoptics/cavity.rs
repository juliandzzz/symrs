//! Exact driven, damped cavity Wigner generators and input–output optics.
//!
//! The thermal dissipator contributes `κ/2 [∂x(xW) + ∂p(pW)]` in drift
//! and `κ(2n̄+1)/4 (∂x² + ∂p²)W` in diffusion. The Kerr generator uses
//! the Weyl symbol of `a†² a²`, namely `s² − 2s + 1/2` for `s = (x²+p²)/2`.

use num_rational::BigRational;
use num_traits::Signed;
use symrs::math::{Assumptions, Predicate, PredicateDecision, complex_im, exact_equal, trigsimp};
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprError};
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
    #[error("dressed excitation manifolds require a lossless, undriven cavity")]
    NonconservativeCavity,
    #[error("a dressed excitation manifold requires excitation >= 1")]
    EmptyExcitation,
    #[error("detuning, coupling, and time must be real")]
    NonrealDressedParameter,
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

    /// Exact resonant dressed energies and survival probability from `|e, n−1⟩`.
    ///
    /// The atomic detuning equals the cavity detuning. For total excitation
    /// `n >= 1`, the rotating-frame midpoint is `(n − 1/2) Δ` and the energies
    /// are ordered from lower to upper. The survival probability is
    /// `cos²(g √n t)`. Undecidable realness of detuning, coupling, or time is
    /// retained as an explicit domain condition on the relevant results.
    ///
    /// # Errors
    /// Returns an error unless loss and both drives are provably zero, the
    /// excitation is nonzero, and the inputs are not known to be nonreal.
    pub fn jaynes_cummings_dressed(
        &self,
        coupling: &Expr,
        time: &Expr,
        excitation: u32,
        assumptions: &Assumptions,
    ) -> Result<([Expr; 2], Expr), CavityError> {
        if excitation == 0 {
            return Err(CavityError::EmptyExcitation);
        }
        let zero = Expr::integer(0);
        if [&self.loss_rate, &self.drive[0], &self.drive[1]]
            .into_iter()
            .any(|value| exact_equal(value, &zero) != PredicateDecision::True)
        {
            return Err(CavityError::NonconservativeCavity);
        }
        let detuning = real_dressed_parameter(&self.detuning, assumptions)?;
        let coupling = real_dressed_parameter(coupling, assumptions)?;
        let time = real_dressed_parameter(time, assumptions)?;
        let n_root = Expr::pow_rational(
            Expr::integer(excitation),
            BigRational::new(1.into(), 2.into()),
        )?;
        let magnitude = match coupling.as_rational() {
            Some(value) => Expr::from_normalized_rational(value.abs()),
            None => Expr::apply("abs", [coupling.clone()]),
        };
        let splitting = n_root.clone() * magnitude;
        let midpoint = scale(detuning.clone(), 2 * i64::from(excitation) - 1, 2)?;
        let probability = square(&trigsimp(&symrs::cos(n_root * &coupling * time)))?;
        let conditions = [
            &detuning,
            &self.loss_rate,
            &self.drive[0],
            &self.drive[1],
            &coupling,
        ];
        let on_domain = |value: Expr| {
            value.with_conditions(
                conditions
                    .iter()
                    .flat_map(|value| value.domain_conditions().iter().cloned()),
            )
        };
        Ok((
            [
                on_domain(&midpoint - &splitting),
                on_domain(&midpoint + &splitting),
            ],
            on_domain(probability),
        ))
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

fn real_dressed_parameter(value: &Expr, assumptions: &Assumptions) -> Result<Expr, CavityError> {
    let imaginary = complex_im(value, Some(assumptions));
    match assumptions.decide(&Predicate::equal(imaginary.clone(), Expr::integer(0))) {
        PredicateDecision::True => Ok(value.clone()),
        PredicateDecision::False => Err(CavityError::NonrealDressedParameter),
        PredicateDecision::Unknown => {
            Ok(value.with_domain_condition(DomainCondition::predicate("real.zero", [imaginary])))
        }
    }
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
mod tests {
    use symrs_core::{expand, int, rat};

    use crate::qoptics::states::SingleModeState;

    use super::*;

    #[test]
    fn kerr_wigner_keeps_quantum_term_and_truncation_removes_it() -> Result<(), CavityError> {
        let plane = PhasePlane::new("x", "p")?;
        let [x, p] = plane.coordinates();
        let cavity = DrivenCavity::new(int(0), int(4), rat(1, 2)?, [int(0), int(0)])?;
        let exact = cavity.kerr_wigner(&plane, &int(2))?;
        let approximate = cavity.kerr_fokker_planck(&plane, &int(2))?;
        assert_eq!(exact.order(), 3);
        assert_eq!(approximate.order(), 2);
        let terms = exact.terms().collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!(
            terms.get(&[0, 3]).copied(),
            Some(&Expr::mul([rat(-1, 4)?, x.clone()]))
        );
        assert_eq!(
            terms.get(&[3, 0]).copied(),
            Some(&Expr::mul([rat(1, 4)?, p.clone()]))
        );
        assert_eq!(terms.get(&[2, 0]).copied(), Some(&int(2)));
        assert_eq!(terms.get(&[0, 0]).copied(), Some(&int(4)));
        let w = Expr::pow(p, 3)?;
        let expected = Expr::mul([rat(-3, 2)?, x]);
        assert_eq!(
            expand(&Expr::add([
                exact.apply(&w)?,
                scale(approximate.apply(&w)?, -1, 1)?
            ]))?,
            expected
        );
        Ok(())
    }

    #[test]
    fn loss_only_leaves_vacuum_wigner_stationary() -> Result<(), CavityError> {
        let plane = PhasePlane::new("x", "p")?;
        let [x, p] = plane.coordinates();
        let cavity = DrivenCavity::new(int(0), int(1), int(0), [int(0), int(0)])?;
        let vacuum = SingleModeState::fock(0).wigner(&x, &p)?;
        assert!(expand(&cavity.kerr_wigner(&plane, &int(0))?.apply(&vacuum)?)?.is_zero());
        Ok(())
    }

    #[test]
    fn jaynes_cummings_has_atomic_precession_and_wigner_transport() -> Result<(), CavityError> {
        use PauliComponent::{Identity, X, Y, Z};
        let plane = PhasePlane::new("x", "p")?;
        let [x, p] = plane.coordinates();
        let cavity = DrivenCavity::new(int(0), int(0), int(0), [int(0), int(0)])?;
        let jc = cavity.jaynes_cummings(&plane, &int(3), &int(1))?;
        assert_eq!(jc.generator(X, Y).apply(&int(1))?, int(-3));
        assert_eq!(jc.generator(Y, X).apply(&int(1))?, int(3));
        assert_eq!(
            jc.generator(Z, Y).apply(&int(1))?,
            Expr::mul([sqrt_two()?, x.clone()])
        );
        assert_eq!(
            jc.generator(Identity, X).apply(&p)?,
            scale(sqrt_two()?, 1, 2)?
        );
        assert_eq!(
            jc.generator(Y, Identity).apply(&x)?,
            scale(sqrt_two()?, 1, 2)?
        );
        assert_eq!(jc.generator(X, Identity).apply(&x)?, int(0));
        assert_eq!(
            jc.apply(&[int(0), int(1), int(0), int(0)])?,
            [int(0), int(0), int(3), Expr::mul([sqrt_two()?, p])],
        );
        Ok(())
    }

    #[test]
    fn resonant_dressed_states_and_survival_are_exact() -> Result<(), CavityError> {
        let time = Expr::symbol("t");
        let facts = Assumptions::new();
        let cavity = DrivenCavity::new(0.into(), 0.into(), 0.into(), [0.into(), 0.into()])?;
        let (energies, survival) = cavity.jaynes_cummings_dressed(&1.into(), &time, 1, &facts)?;
        assert_eq!(energies, [(-1).into(), 1.into()]);
        assert_eq!(survival.without_conditions(), square(&symrs::cos(&time))?);
        assert!(!survival.domain_conditions().is_empty());
        let positive_time = facts
            .clone()
            .with_assumption(Predicate::positive(time.clone()), true)
            .unwrap();
        let imaginary_coupling = Expr::exact_constant(ExactConstant::ImaginaryUnit) * &time;
        assert!(matches!(
            cavity.jaynes_cummings_dressed(&imaginary_coupling, &time, 1, &positive_time),
            Err(CavityError::NonrealDressedParameter)
        ));
        let cavity = DrivenCavity::new(2.into(), 0.into(), 1.into(), [0.into(), 0.into()])?;
        let (energies, survival) =
            cavity.jaynes_cummings_dressed(&(-3).into(), &0.into(), 4, &facts)?;
        assert_eq!(energies, [1.into(), 13.into()]);
        assert_eq!(survival, 1.into());
        assert_eq!(
            cavity
                .jaynes_cummings_dressed(&0.into(), &time, 1, &facts)?
                .1
                .without_conditions(),
            1.into()
        );
        assert!(matches!(
            cavity.jaynes_cummings_dressed(&1.into(), &time, 0, &facts),
            Err(CavityError::EmptyExcitation)
        ));
        let damped = DrivenCavity::new(0.into(), 1.into(), 0.into(), [0.into(), 0.into()])?;
        assert!(matches!(
            damped.jaynes_cummings_dressed(&1.into(), &time, 1, &facts),
            Err(CavityError::NonconservativeCavity)
        ));
        Ok(())
    }

    #[test]
    fn resonant_reflection_and_hom_dip_have_exact_limits() -> Result<(), CavityError> {
        let cavity = DrivenCavity::new(int(1), int(2), int(0), [int(0), int(0)])?;
        assert_eq!(cavity.susceptibility(&int(1))?, int(1));
        assert_eq!(cavity.reflection(&int(1), &int(2))?, int(-1));
        assert_eq!(hong_ou_mandel_coincidence([&int(0), &int(0)])?, rat(1, 2)?);
        assert_eq!(
            hong_ou_mandel_coincidence([&rat(3, 5)?, &rat(4, 5)?])?,
            int(0)
        );
        Ok(())
    }
}
