//! Ma vacuum-plus-weak decoy bounds for phase-randomized coherent pulses.

use symrs_core::{DomainCondition, Expr};

use super::{
    ProtocolError, binary_entropy_on_domain, check_input, difference, one_minus, reciprocal,
    require_sign, require_unit_interval, scale, squared,
};

/// An observed nonvacuum intensity, total click gain, and QBER.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecoyPulse {
    intensity: Expr,
    gain: Expr,
    qber: Expr,
    requirements: Vec<DomainCondition>,
}

/// Exact vacuum-plus-weak single-photon estimates and GLLP rate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VacuumWeakDecoy {
    single_photon_yield_lower: Expr,
    signal_single_photon_gain_lower: Expr,
    single_photon_error_upper: Expr,
    key_rate: Expr,
}

impl DecoyPulse {
    /// Creates an observation for a strictly positive mean photon number.
    /// Gain is the click probability, and QBER is the error probability
    /// conditional on a click (zero gain contributes zero error gain).
    ///
    /// # Errors
    /// Rejects rational nonpositive intensity, rational gain or QBER outside
    /// `[0, 1]`, and oversized inputs.
    pub fn new(intensity: Expr, gain: Expr, qber: Expr) -> Result<Self, ProtocolError> {
        let mut requirements = Vec::new();
        for (value, label) in [(&intensity, "intensity"), (&gain, "gain"), (&qber, "QBER")] {
            check_input(value, label)?;
            requirements.extend(value.domain_conditions().iter().cloned());
        }
        require_sign(
            &intensity,
            true,
            ("intensity", "0 < intensity"),
            &mut requirements,
        )?;
        require_unit_interval(&gain, "gain", &mut requirements)?;
        require_unit_interval(&qber, "QBER", &mut requirements)?;
        Ok(Self {
            intensity,
            gain,
            qber,
            requirements,
        })
    }
}

impl VacuumWeakDecoy {
    /// Builds the asymptotic Ma vacuum-plus-weak estimate with `0 < ν < μ`.
    ///
    /// The two intensities are `μ` (signal) and `ν` (weak decoy), and `Y₀`
    /// is the observed vacuum click probability with vacuum error `e₀ = 1/2`.
    /// For sifting factor `q` and error-correction inefficiency `f`, the rate
    /// per emitted **signal** pulse is
    /// `q [Q₁ᴸ (1 − h₂(e₁ᵁ)) − Qμ f h₂(Eμ)]`.
    /// This assumes intensity-independent photon-number yields and that the
    /// single-photon error estimate also bounds the signal phase error.
    ///
    /// This is the finite, informative branch of the formula: it requires
    /// `0 < Y₁ᴸ ≤ 1` and `0 ≤ e₁ᵁ ≤ 1/2`, with no clipping of estimates
    /// or rate. Symbolic estimates carry these conditions as guards.
    ///
    /// # Errors
    /// Rejects oversized inputs and known domain violations: intensities
    /// out of order, `Y₀` or `q` outside `[0,1]`, `f < 1`, or lower/upper
    /// estimates outside the finite branch above.
    pub fn new(
        signal: &DecoyPulse,
        weak: &DecoyPulse,
        vacuum_yield: &Expr,
        sifting_factor: &Expr,
        error_correction: &Expr,
    ) -> Result<Self, ProtocolError> {
        let mut guards = signal.requirements.clone();
        guards.extend(weak.requirements.iter().cloned());
        for (value, label) in [
            (vacuum_yield, "vacuum yield"),
            (sifting_factor, "sifting factor"),
            (error_correction, "error-correction inefficiency"),
        ] {
            check_input(value, label)?;
            guards.extend(value.domain_conditions().iter().cloned());
        }
        let intensity_gap = difference(signal.intensity.clone(), weak.intensity.clone());
        require_sign(
            &intensity_gap,
            true,
            ("intensities", "0 < ν < μ"),
            &mut guards,
        )?;
        require_unit_interval(vacuum_yield, "vacuum yield", &mut guards)?;
        require_unit_interval(sifting_factor, "sifting factor", &mut guards)?;
        require_sign(
            &difference(error_correction.clone(), Expr::integer(1)),
            false,
            ("error-correction inefficiency", "f ≥ 1"),
            &mut guards,
        )?;

        let signal_poisson_gain = poisson_rescaled_gain(signal);
        let weak_poisson_gain = poisson_rescaled_gain(weak);
        let yield_lower = single_photon_yield_lower(
            signal,
            weak,
            vacuum_yield,
            intensity_gap,
            signal_poisson_gain,
            weak_poisson_gain.clone(),
        );
        let yield_domain = ("single-photon yield lower bound", "0 < Y₁ᴸ ≤ 1");
        require_sign(&yield_lower, true, yield_domain, &mut guards)?;
        require_sign(
            &one_minus(yield_lower.clone()),
            false,
            yield_domain,
            &mut guards,
        )?;

        let error_upper =
            single_photon_error_upper(weak, vacuum_yield, &yield_lower, weak_poisson_gain);
        let error_domain = ("single-photon error upper bound", "0 ≤ e₁ᵁ ≤ 1/2");
        require_sign(&error_upper, false, error_domain, &mut guards)?;
        require_sign(
            &difference(scale(1, 2, Expr::integer(1)), error_upper.clone()),
            false,
            error_domain,
            &mut guards,
        )?;

        let gain_lower = Expr::mul([
            signal.intensity.clone(),
            Expr::apply("exp", [scale(-1, 1, signal.intensity.clone())]),
            yield_lower.clone(),
        ]);
        let key_rate = gllp_rate(
            signal,
            sifting_factor,
            error_correction,
            &gain_lower,
            &error_upper,
        );
        Ok(Self {
            single_photon_yield_lower: yield_lower.with_conditions(guards.iter().cloned()),
            signal_single_photon_gain_lower: gain_lower.with_conditions(guards.iter().cloned()),
            single_photon_error_upper: error_upper.with_conditions(guards.iter().cloned()),
            key_rate: key_rate.with_conditions(guards),
        })
    }

    /// Lower bound on the conditional single-photon click probability `Y₁`.
    pub fn single_photon_yield_lower(&self) -> &Expr {
        &self.single_photon_yield_lower
    }

    /// Lower bound `Q₁ᴸ = μ exp(−μ) Y₁ᴸ` on the single-photon signal gain.
    pub fn signal_single_photon_gain_lower(&self) -> &Expr {
        &self.signal_single_photon_gain_lower
    }

    /// Upper bound on the single-photon QBER `e₁`.
    pub fn single_photon_error_upper(&self) -> &Expr {
        &self.single_photon_error_upper
    }

    /// Unclipped GLLP lower bound per emitted signal pulse.
    pub fn key_rate(&self) -> &Expr {
        &self.key_rate
    }
}

fn poisson_rescaled_gain(pulse: &DecoyPulse) -> Expr {
    Expr::mul([
        pulse.gain.clone(),
        Expr::apply("exp", [pulse.intensity.clone()]),
    ])
}

fn single_photon_yield_lower(
    signal: &DecoyPulse,
    weak: &DecoyPulse,
    vacuum_yield: &Expr,
    intensity_gap: Expr,
    signal_poisson_gain: Expr,
    weak_poisson_gain: Expr,
) -> Expr {
    let weak_over_signal =
        Expr::mul([weak.intensity.clone(), reciprocal(signal.intensity.clone())]);
    let ratio2 = squared(&weak_over_signal);
    let signal_term = Expr::mul([ratio2.clone(), signal_poisson_gain]);
    let vacuum_term = Expr::mul([one_minus(ratio2), vacuum_yield.clone()]);
    Expr::mul([
        signal.intensity.clone(),
        reciprocal(Expr::mul([weak.intensity.clone(), intensity_gap])),
        difference(weak_poisson_gain, Expr::add([signal_term, vacuum_term])),
    ])
}

fn single_photon_error_upper(
    weak: &DecoyPulse,
    vacuum_yield: &Expr,
    yield_lower: &Expr,
    weak_poisson_gain: Expr,
) -> Expr {
    let numerator = difference(
        Expr::mul([weak.qber.clone(), weak_poisson_gain]),
        scale(1, 2, vacuum_yield.clone()),
    );
    Expr::mul([
        numerator,
        reciprocal(Expr::mul([weak.intensity.clone(), yield_lower.clone()])),
    ])
}

fn gllp_rate(
    signal: &DecoyPulse,
    sifting_factor: &Expr,
    error_correction: &Expr,
    gain_lower: &Expr,
    error_upper: &Expr,
) -> Expr {
    let secret = Expr::mul([
        gain_lower.clone(),
        one_minus(binary_entropy_on_domain(error_upper)),
    ]);
    let leakage = Expr::mul([
        signal.gain.clone(),
        error_correction.clone(),
        binary_entropy_on_domain(&signal.qber),
    ]);
    Expr::mul([sifting_factor.clone(), difference(secret, leakage)])
}
