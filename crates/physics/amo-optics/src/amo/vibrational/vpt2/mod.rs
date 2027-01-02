//! VPT2 for mass-weighted normal coordinates with `ℏ = 1`.

mod ladder;

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::simplify_elementary;
use symrs_core::{Expr, WorkGuard};

use super::domain::{real, require_positive_rational, sign};
use super::{Result, VibrationalError};
use ladder::{Monomial, State, accumulated_transitions, factorial_ratio};

/// An independent entry of the symmetric cubic or quartic derivative tensor.
/// The indices may be unordered. Supply each multiset once; the conversion
/// to a potential monomial divides by the factorial of each index multiplicity.
#[derive(Clone, Debug)]
pub struct ForceConstant {
    pub modes: Vec<usize>,
    pub derivative: Expr,
}

/// Bounds the sizes of the normal-mode problem and the total ladder work.
#[derive(Clone, Copy, Debug)]
pub struct Vpt2Limits {
    max_modes: usize,
    max_force_constants: usize,
    max_ladder_steps: usize,
}

impl Default for Vpt2Limits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl Vpt2Limits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_modes: usize::MAX,
            max_force_constants: usize::MAX,
            max_ladder_steps: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_modes(mut self, count: usize) -> Self {
        self.max_modes = count;
        self
    }

    #[must_use]
    pub const fn with_max_force_constants(mut self, count: usize) -> Self {
        self.max_force_constants = count;
        self
    }

    #[must_use]
    pub const fn with_max_ladder_steps(mut self, count: usize) -> Self {
        self.max_ladder_steps = count;
        self
    }
}

/// Selects which cubic contributions enter the second-order energy.
#[derive(Clone, Debug)]
pub enum ResonanceTreatment {
    /// Keep every nonzero denominator; reject a coupled exact degeneracy.
    RejectExact,
    /// Omit cubic-connected pairs with `|Eₙ⁽⁰⁾−Eₘ⁽⁰⁾| ≤ max_detuning`.
    ///
    /// The omitted pair and squared coupling are returned, not silently
    /// set to zero. The result is a deperturbed diagonal, not an eigenvalue
    /// of the omitted polyad. No quartic polyad mixing is included.
    Deperturb { max_detuning: BigRational },
}

/// A cubic Fermi pair discovered by the energy or finite-difference stencil.
#[derive(Clone, Debug)]
pub struct FermiResonance {
    /// Occupations in input mode order, with the two states lexicographically ordered.
    pub states: [Vec<u16>; 2],
    pub absolute_detuning: BigRational,
    /// `|⟨m|V₃|n⟩|²` in the normalized harmonic basis. For a symbolic force
    /// field the pair may decouple at parameter values making this zero.
    pub coupling_squared: Expr,
}

/// Direct anharmonic energy corrections for a specified occupation state.
#[derive(Clone, Debug)]
pub struct Vpt2Energy {
    pub cubic_second_order: Expr,
    pub quartic_first_order: Expr,
    pub resonances: Vec<FermiResonance>,
}

/// Coefficients in `E = constant + Σωᵢ(nᵢ+½) + Σᵢ≤ⱼ χᵢⱼ(nᵢ+½)(nⱼ+½)`.
#[derive(Clone, Debug)]
pub struct AnharmonicConstants {
    /// Upper triangle as `(i, j) -> χᵢⱼ`; cross terms are included once.
    pub chi: BTreeMap<(usize, usize), Expr>,
    pub ground_correction: Expr,
    pub resonances: Vec<FermiResonance>,
}

/// A real semidiagonal or full cubic/quartic force field on harmonic normal modes.
#[derive(Clone, Debug)]
pub struct Vpt2 {
    frequencies: Vec<BigRational>,
    cubic: Vec<Monomial>,
    quartic: Vec<Monomial>,
    limits: Vpt2Limits,
}

impl Vpt2 {
    /// Frequencies must be positive exact rationals so every resonance comparison
    /// is decidable; force derivatives may be real symbolic expressions.
    pub fn new(
        mut frequencies: Vec<BigRational>,
        constants: &[ForceConstant],
        limits: Vpt2Limits,
    ) -> Result<Self> {
        if frequencies.is_empty() {
            return Err(VibrationalError::InvalidInput(
                "at least one harmonic frequency required",
            ));
        }
        if frequencies.len() > limits.max_modes || constants.len() > limits.max_force_constants {
            return Err(VibrationalError::Limit("VPT2 input size"));
        }
        for w in &mut frequencies {
            require_positive_rational(w, "positive rational harmonic frequencies required")?;
            *w = BigRational::new(w.numer().clone(), w.denom().clone());
        }
        let mut cubic = Vec::new();
        let mut quartic = Vec::new();
        let mut seen = BTreeSet::new();
        for constant in constants {
            let mut indices = constant.modes.clone();
            indices.sort_unstable();
            if !matches!(indices.len(), 3 | 4) || indices.iter().any(|&i| i >= frequencies.len()) {
                return Err(VibrationalError::InvalidInput(
                    "force constant requires three or four valid mode indices",
                ));
            }
            let term = Monomial::new(
                &indices,
                real(&constant.derivative, "real force derivative required")?,
                &frequencies,
            );
            let destination = if indices.len() == 3 {
                &mut cubic
            } else {
                &mut quartic
            };
            if !seen.insert(indices) {
                return Err(VibrationalError::InvalidInput(
                    "duplicate symmetric force constant",
                ));
            }
            destination.push(term);
        }
        Ok(Self {
            frequencies,
            cubic,
            quartic,
            limits,
        })
    }

    /// Evaluates first-order quartic and second-order cubic energy corrections.
    pub fn energy(
        &self,
        occupations: &[u16],
        treatment: &ResonanceTreatment,
    ) -> Result<Vpt2Energy> {
        if occupations.len() != self.frequencies.len() {
            return Err(VibrationalError::InvalidInput(
                "state occupations must match the harmonic modes",
            ));
        }
        let tolerance = validated_tolerance(treatment)?;
        self.evaluate_state(
            occupations,
            tolerance.as_ref(),
            &mut WorkGuard::with_limit(Some(self.limits.max_ladder_steps)),
        )
    }

    /// Extracts the exact quadratic occupation coefficients by differences at
    /// the vacuum, fundamentals, first overtones, and two-mode combinations.
    pub fn constants(&self, treatment: &ResonanceTreatment) -> Result<AnharmonicConstants> {
        let modes = self.frequencies.len();
        let tolerance = validated_tolerance(treatment)?;
        let mut budget = WorkGuard::with_limit(Some(self.limits.max_ladder_steps));
        let mut resonances = BTreeMap::new();
        let mut evaluate = |state: &[u16]| -> Result<Expr> {
            let result = self.evaluate_state(state, tolerance.as_ref(), &mut budget)?;
            for pair in result.resonances {
                resonances.insert(pair.states.clone(), pair);
            }
            Ok(result.cubic_second_order + result.quartic_first_order)
        };
        let mut state = vec![0; modes];
        let ground_correction = evaluate(&state)?;
        let mut fundamentals = Vec::with_capacity(modes);
        for i in 0..modes {
            state[i] = 1;
            fundamentals.push(evaluate(&state)?);
            state[i] = 0;
        }
        let mut chi = BTreeMap::new();
        for i in 0..modes {
            state[i] = 2;
            let second_difference = evaluate(&state)? - &fundamentals[i] * 2 + &ground_correction;
            chi.insert(
                (i, i),
                simplify_elementary(&(second_difference * Expr::rational(1, 2)?))?,
            );
            state[i] = 1;
            for j in i + 1..modes {
                state[j] = 1;
                let mixed_difference =
                    evaluate(&state)? - &fundamentals[i] - &fundamentals[j] + &ground_correction;
                chi.insert((i, j), simplify_elementary(&mixed_difference)?);
                state[j] = 0;
            }
            state[i] = 0;
        }
        Ok(AnharmonicConstants {
            chi,
            ground_correction,
            resonances: resonances.into_values().collect(),
        })
    }

    fn evaluate_state(
        &self,
        state: &[u16],
        tolerance: Option<&BigRational>,
        budget: &mut WorkGuard,
    ) -> Result<Vpt2Energy> {
        budget.tick().map_err(VibrationalError::ladder_work)?;
        let quartic = accumulated_transitions(&self.quartic, state, true, budget)?;
        let quartic_first_order = quartic
            .get(state)
            .cloned()
            .unwrap_or_else(|| Expr::integer(0));
        let mut cubic_second_order = Expr::integer(0);
        let mut resonances = Vec::new();
        for (target, amplitude) in accumulated_transitions(&self.cubic, state, false, budget)? {
            let amplitude = simplify_elementary(&amplitude)?;
            if sign(&amplitude.without_conditions()) == Some(Ordering::Equal) {
                cubic_second_order +=
                    Expr::integer(0).with_conditions(amplitude.domain_conditions().iter().cloned());
                continue;
            }
            let denominator = self.detuning(state, &target);
            let coupling_squared = self.squared_coupling(state, &target, &amplitude)?;
            if tolerance.is_some_and(|tau| denominator.abs() <= *tau) {
                let mut states = [state.to_vec(), target];
                states.sort_unstable();
                resonances.push(FermiResonance {
                    states,
                    absolute_detuning: denominator.abs(),
                    coupling_squared,
                });
            } else if denominator.is_zero() {
                return Err(VibrationalError::ExactResonance(state.to_vec(), target));
            } else {
                cubic_second_order +=
                    coupling_squared * Expr::from_normalized_rational(denominator.recip());
            }
        }
        Ok(Vpt2Energy {
            cubic_second_order: simplify_elementary(&cubic_second_order)?,
            quartic_first_order: simplify_elementary(&quartic_first_order)?,
            resonances,
        })
    }

    fn detuning(&self, state: &[u16], target: &State) -> BigRational {
        state
            .iter()
            .zip(target)
            .zip(&self.frequencies)
            .map(|((&n, &m), w)| w * num_bigint::BigInt::from(i32::from(n) - i32::from(m)))
            .sum()
    }

    fn squared_coupling(&self, state: &[u16], target: &State, amplitude: &Expr) -> Result<Expr> {
        let mut weight = factorial_ratio(state, target);
        for ((&n, &m), w) in state.iter().zip(target).zip(&self.frequencies) {
            if n % 2 != m % 2 {
                weight /= w * num_bigint::BigInt::from(2);
            }
        }
        Ok(amplitude.pow_i64(2)? * Expr::from_normalized_rational(weight))
    }
}

fn validated_tolerance(treatment: &ResonanceTreatment) -> Result<Option<BigRational>> {
    match treatment {
        ResonanceTreatment::RejectExact => Ok(None),
        ResonanceTreatment::Deperturb { max_detuning }
            if max_detuning.denom().is_positive() && !max_detuning.is_negative() =>
        {
            Ok(Some(BigRational::new(
                max_detuning.numer().clone(),
                max_detuning.denom().clone(),
            )))
        }
        ResonanceTreatment::Deperturb { .. } => Err(VibrationalError::InvalidInput(
            "nonnegative Fermi detuning required",
        )),
    }
}
