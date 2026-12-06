//! Exact finite Fourier perturbation methods for autonomous weak oscillators.

use std::collections::BTreeMap;

use num_traits::ToPrimitive;
use symrs_core::{DomainCondition, Expr, ExprView, Symbol};

use super::{
    AsymptoticsError, Result, at, check_order, derivative, normalize, positive_parameter, rational,
};
use crate::math::{PredicateDecision, is_exact_positive};

/// Maximum supported Lindstedt–Poincaré order, not counting the leading term.
pub const MAX_LINDSTEDT_ORDER: usize = 6;
const MAX_HARMONIC: i64 = 128;
const MAX_POWER: u32 = 32;

/// An autonomous oscillator `ü + omega0² u + eps N(u, u̇) = 0`.
/// `N` is polynomial in displacement and velocity; other symbols are parameters.
#[derive(Clone, Debug)]
pub struct WeakOscillator {
    displacement: Symbol,
    velocity: Symbol,
    omega0: Expr,
    nonlinearity: Expr,
}

impl WeakOscillator {
    /// Declares the two distinct state symbols and the unperturbed frequency.
    /// Symbolic frequencies carry an explicit positivity condition.
    pub fn new(
        displacement: Symbol,
        velocity: Symbol,
        omega0: Expr,
        nonlinearity: Expr,
    ) -> Result<Self> {
        if displacement == velocity
            || [&displacement, &velocity]
                .into_iter()
                .any(|s| omega0.contains_symbol(s))
        {
            return Err(AsymptoticsError::InvalidInput(
                "oscillator state symbols must be distinct and absent from the frequency",
            ));
        }
        if !nonlinearity.domain_conditions().is_empty() {
            return Err(AsymptoticsError::Unsupported(
                "oscillator nonlinearity has domain restrictions",
            ));
        }
        Ok(Self {
            displacement,
            velocity,
            omega0: positive_parameter(&omega0)?,
            nonlinearity,
        })
    }

    fn force(&self, u: &FourierJet, v: &FourierJet, order: usize) -> Result<FourierJet> {
        Projection {
            state: &[(&self.displacement, u), (&self.velocity, v)],
            phase: None,
            order,
        }
        .evaluate(&self.nonlinearity)
    }

    fn leading_force(&self, amplitude: &Expr) -> Result<FourierJet> {
        let u = FourierJet::term(1, amplitude.clone());
        let v = FourierJet::term(-1, -amplitude * &self.omega0);
        self.force(&u, &v, 0)
    }

    fn amplitude(&self, amplitude: &Expr, phase: &Symbol) -> Result<Expr> {
        if phase == &self.displacement
            || phase == &self.velocity
            || [&self.displacement, &self.velocity, phase]
                .into_iter()
                .any(|s| amplitude.contains_symbol(s))
            || self.omega0.contains_symbol(phase)
            || self.nonlinearity.contains_symbol(phase)
        {
            return Err(AsymptoticsError::InvalidInput(
                "phase must be fresh and amplitude independent of state and phase",
            ));
        }
        positive_parameter(amplitude)
    }
}

/// Frequency and stretched-time profile coefficients, indexed by epsilon power.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LindstedtPoincare {
    /// Coefficients of `Omega = omega0 + eps*Omega1 + ...`.
    pub frequency_coefficients: Vec<Expr>,
    /// Coefficients evaluated at the phase `theta = Omega*t`.
    pub profile_coefficients: Vec<Expr>,
}

/// Removes both fundamental resonances at each order of the periodic ansatz.
///
/// The leading profile is `amplitude*cos(phase)`. When the first sine
/// projection vanishes identically, the initial displacement is held fixed and
/// a later sine resonance prevents continuation at that fixed displacement.
/// Otherwise `amplitude` must be a certified simple zero of that projection;
/// its higher-order corrections follow from the next sine solvability condition.
/// Both branches fix the phase by imposing zero initial velocity. The expansion
/// is formal; no assertion of convergence, existence or stability is made.
pub fn lindstedt_poincare(
    oscillator: &WeakOscillator,
    phase: &Symbol,
    amplitude: &Expr,
    order: usize,
) -> Result<LindstedtPoincare> {
    check_order(order, MAX_LINDSTEDT_ORDER)?;
    let amplitude = oscillator.amplitude(amplitude, phase)?;
    let slope = sine_solvability(oscillator, &amplitude, phase)?;
    let omega0 = &oscillator.omega0;
    let omega2 = omega0 * omega0;
    let mut frequency = FourierJet::term(0, omega0.clone());
    let mut profile = FourierJet::term(1, amplitude.clone());
    for n in 1..=order + usize::from(slope.is_some()) {
        let mut residual = oscillator_residual(oscillator, &frequency, &profile, n)?;
        // The formerly free cosine mode first enters the sine projection one order later.
        if let Some(slope) = &slope
            && n > 1
        {
            let correction = -residual.coefficient(0, -1).div(slope)?;
            profile.accumulate(n - 1, 1, correction);
            residual = oscillator_residual(oscillator, &frequency, &profile, n)?;
        }
        if !residual.coefficient(0, -1).is_zero() {
            return Err(AsymptoticsError::Unverified(
                "sine resonance prevents periodic Lindstedt continuation",
            ));
        }
        if n > order {
            break;
        }
        let shift = residual.coefficient(0, 1).div(&(2 * omega0 * &amplitude))?;
        frequency.accumulate(n, 0, normalize(&shift));
        let mut correction = nonresonant_response(residual, &omega2)?;
        let (value, derivative) = correction.initial_data();
        correction.accumulate(0, 1, -value);
        correction.accumulate(0, -1, -derivative);
        profile.merge(correction, n);
    }
    let domain = omega0
        .domain_conditions()
        .iter()
        .chain(amplitude.domain_conditions());
    let carry_domain = |expr: Expr| expr.with_conditions(domain.clone().cloned());
    Ok(LindstedtPoincare {
        frequency_coefficients: (0..=order)
            .map(|n| carry_domain(frequency.coefficient(n, 0)))
            .collect(),
        profile_coefficients: (0..=order)
            .map(|n| carry_domain(profile.expression(n, phase)))
            .collect(),
    })
}

/// First-order slow flow for `theta = omega0*t + phi(T)`, `T = eps*t`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultipleScales {
    /// `dA/dT`, whose zeros are the first-order periodic amplitude conditions.
    pub amplitude_rate: Expr,
    /// `dphi/dT`.
    pub phase_rate: Expr,
    /// The periodic epsilon correction, with zero fundamental harmonics.
    pub profile_correction: Expr,
}

/// Projects the nonlinear forcing onto the two fundamental modes exactly.
pub fn multiple_scales(
    oscillator: &WeakOscillator,
    phase: &Symbol,
    amplitude: &Expr,
) -> Result<MultipleScales> {
    let amplitude = oscillator.amplitude(amplitude, phase)?;
    let omega0 = &oscillator.omega0;
    let force = oscillator.leading_force(&amplitude)?;
    let domain = omega0
        .domain_conditions()
        .iter()
        .chain(amplitude.domain_conditions());
    let carry_domain = |expr: Expr| expr.with_conditions(domain.clone().cloned());
    Ok(MultipleScales {
        amplitude_rate: carry_domain(normalize(&force.coefficient(0, -1).div(&(2 * omega0))?)),
        phase_rate: carry_domain(normalize(
            &force.coefficient(0, 1).div(&(2 * omega0 * &amplitude))?,
        )),
        profile_correction: carry_domain(
            nonresonant_response(force, &(omega0 * omega0))?.expression(0, phase),
        ),
    })
}

/// Exact mean over a full `2*pi` cycle of a finite Fourier polynomial.
/// Supports sums, products and nonnegative integer powers of sine and cosine
/// at integer multiples of `phase`, with phase-independent coefficients.
pub fn periodic_average(expr: &Expr, phase: &Symbol) -> Result<Expr> {
    if expr.domain_conditions().iter().any(|c| match c {
        DomainCondition::NonZero(argument) => argument.contains_symbol(phase),
        DomainCondition::Predicate { args, .. } => {
            args.iter().any(|arg| arg.contains_symbol(phase))
        }
    }) {
        return Err(AsymptoticsError::Unverified(
            "averaging requires a domain valid over the full phase cycle",
        ));
    }
    let mean = Projection {
        state: &[],
        phase: Some(phase),
        order: 0,
    }
    .evaluate(expr)?
    .coefficient(0, 0);
    Ok(mean.with_conditions(expr.domain_conditions().iter().cloned()))
}

fn sine_solvability(
    oscillator: &WeakOscillator,
    amplitude: &Expr,
    phase: &Symbol,
) -> Result<Option<Expr>> {
    let parameter = (0..)
        .map(|i| Symbol::new(format!("__asymptotic_amplitude_{i}")))
        .find(|s| {
            s != phase
                && s != &oscillator.displacement
                && s != &oscillator.velocity
                && !oscillator.nonlinearity.contains_symbol(s)
                && !oscillator.omega0.contains_symbol(s)
                && !amplitude.contains_symbol(s)
        })
        .expect("finite inputs leave a fresh amplitude symbol");
    let sine = oscillator
        .leading_force(&Expr::from(&parameter))?
        .coefficient(0, -1);
    if sine.is_zero() {
        return Ok(None);
    }
    let value = at(&sine, &parameter, amplitude)?;
    if !value.is_zero() {
        let condition = "leading amplitude satisfies the sine solvability condition";
        return Err(if proved_nonzero(&value) {
            AsymptoticsError::Degenerate("leading amplitude leaves a sine resonance")
        } else {
            AsymptoticsError::Unverified(condition)
        });
    }
    let slope = at(&derivative(&sine, &parameter)?, &parameter, amplitude)?;
    if slope.is_zero() {
        return Err(AsymptoticsError::Degenerate(
            "leading amplitude is a multiple root of the sine solvability condition",
        ));
    }
    if !proved_nonzero(&slope) {
        return Err(AsymptoticsError::Unverified(
            "simple root of the sine solvability condition",
        ));
    }
    Ok(Some(slope))
}

fn oscillator_residual(
    oscillator: &WeakOscillator,
    frequency: &FourierJet,
    profile: &FourierJet,
    n: usize,
) -> Result<FourierJet> {
    let velocity = frequency.mul(&profile.phase_derivative(), n)?;
    let mut residual = frequency.mul(&velocity.phase_derivative(), n)?.at_order(n);
    residual.merge(
        oscillator.force(profile, &velocity, n - 1)?.at_order(n - 1),
        0,
    );
    Ok(residual)
}

fn nonresonant_response(mut force: FourierJet, omega2: &Expr) -> Result<FourierJet> {
    force.0.retain(|&(_, mode), _| mode.abs() != 1);
    for (&(_, mode), coefficient) in &mut force.0 {
        *coefficient = normalize(&coefficient.div(&(omega2 * (mode * mode - 1)))?);
    }
    Ok(force)
}

fn proved_nonzero(value: &Expr) -> bool {
    is_exact_positive(value) == PredicateDecision::True
        || is_exact_positive(&-value) == PredicateDecision::True
}

// Sparse coefficients in (epsilon order, real harmonic): k >= 0 denotes cos(kθ),
// k < 0 denotes sin(-kθ). Convolution truncates epsilon order, never harmonics.
#[derive(Clone, Default)]
struct FourierJet(BTreeMap<(usize, i64), Expr>);

impl FourierJet {
    fn term(mode: i64, coefficient: Expr) -> Self {
        let mut value = Self::default();
        value.accumulate(0, mode, coefficient);
        value
    }

    fn accumulate(&mut self, n: usize, mode: i64, value: Expr) {
        let coefficient = self.0.entry((n, mode)).or_insert_with(|| Expr::integer(0));
        *coefficient += value;
        if coefficient.is_zero() {
            self.0.remove(&(n, mode));
        }
    }

    fn merge(&mut self, source: Self, shift: usize) {
        for ((n, mode), value) in source.0 {
            self.accumulate(n + shift, mode, value);
        }
    }

    fn coefficient(&self, n: usize, mode: i64) -> Expr {
        self.0
            .get(&(n, mode))
            .map_or_else(|| Expr::integer(0), normalize)
    }

    fn modes(&self, n: usize) -> impl Iterator<Item = (i64, &Expr)> {
        self.0
            .range((n, -MAX_HARMONIC)..=(n, MAX_HARMONIC))
            .map(|(&(_, mode), value)| (mode, value))
    }

    fn at_order(&self, n: usize) -> Self {
        Self(
            self.modes(n)
                .map(|(mode, value)| ((0, mode), value.clone()))
                .collect(),
        )
    }

    fn phase_derivative(&self) -> Self {
        Self(
            self.0
                .iter()
                .filter(|&(&(_, mode), _)| mode != 0)
                .map(|(&(n, mode), value)| ((n, -mode), value * -mode))
                .collect(),
        )
    }

    fn expression(&self, n: usize, phase: &Symbol) -> Expr {
        Expr::add(self.modes(n).map(|(mode, value)| {
            if mode == 0 {
                return value.clone();
            }
            let head = if mode < 0 { "sin" } else { "cos" };
            value * Expr::apply(head, [mode.abs() * Expr::from(phase)])
        }))
    }

    fn initial_data(&self) -> (Expr, Expr) {
        let value = Expr::add(
            self.0
                .iter()
                .filter(|&(&(_, k), _)| k >= 0)
                .map(|(_, c)| c.clone()),
        );
        let slope = Expr::add(
            self.0
                .iter()
                .filter(|&(&(_, k), _)| k < 0)
                .map(|(&(_, k), c)| -k * c),
        );
        (value, slope)
    }

    fn mul(&self, other: &Self, order: usize) -> Result<Self> {
        let mut product = Self::default();
        for (&(i, a), x) in self.0.range(..=(order, MAX_HARMONIC)) {
            for (&(j, b), y) in other.0.range(..=(order - i, MAX_HARMONIC)) {
                if a.abs() + b.abs() > MAX_HARMONIC {
                    return Err(AsymptoticsError::Unsupported(
                        "finite Fourier harmonic limit exceeded",
                    ));
                }
                let n = i + j;
                if a == 0 || b == 0 {
                    product.accumulate(n, a + b, x * y);
                    continue;
                }
                let half = rational(1, 2) * x * y;
                if a.signum() == b.signum() {
                    product.accumulate(n, (a - b).abs(), half.clone());
                    product.accumulate(n, (a + b).abs(), a.signum() * half);
                } else {
                    for k in [a.abs() + b.abs(), -a - b] {
                        if k != 0 {
                            product.accumulate(n, -k.abs(), k.signum() * &half);
                        }
                    }
                }
            }
        }
        Ok(product)
    }
}

struct Projection<'a> {
    state: &'a [(&'a Symbol, &'a FourierJet)],
    phase: Option<&'a Symbol>,
    order: usize,
}

impl Projection<'_> {
    fn evaluate(&self, expr: &Expr) -> Result<FourierJet> {
        if !self
            .state
            .iter()
            .map(|(s, _)| *s)
            .chain(self.phase)
            .any(|s| expr.contains_symbol(s))
        {
            return Ok(FourierJet::term(0, expr.clone()));
        }
        match expr.view() {
            ExprView::Symbol(symbol) => self
                .state
                .iter()
                .find(|(s, _)| *s == symbol)
                .map(|(_, jet)| (*jet).clone())
                .ok_or(AsymptoticsError::Unsupported("bare phase is not periodic")),
            ExprView::Add(terms) => {
                let mut sum = FourierJet::default();
                for term in terms {
                    sum.merge(self.evaluate(term)?, 0);
                }
                Ok(sum)
            }
            ExprView::Mul(factors) => factors
                .iter()
                .try_fold(FourierJet::term(0, Expr::integer(1)), |product, factor| {
                    product.mul(&self.evaluate(factor)?, self.order)
                }),
            ExprView::Pow { base, exponent } => {
                let power = exponent.to_u32().filter(|n| *n <= MAX_POWER).ok_or(
                    AsymptoticsError::Unsupported(
                        "Fourier expansion requires bounded nonnegative integer powers",
                    ),
                )?;
                let base = self.evaluate(base)?;
                (0..power).try_fold(FourierJet::term(0, Expr::integer(1)), |product, _| {
                    product.mul(&base, self.order)
                })
            }
            ExprView::Function {
                function,
                args: [argument],
            } if let Some(phase) = self.phase => harmonic(function.name(), argument, phase),
            _ => Err(AsymptoticsError::Unsupported(
                "input is not polynomial in the state or Fourier modes",
            )),
        }
    }
}

fn harmonic(head: &str, argument: &Expr, phase: &Symbol) -> Result<FourierJet> {
    let scalar = match argument.view() {
        ExprView::Mul([first, second]) if first.as_symbol() == Some(phase) => second.as_rational(),
        ExprView::Mul([first, second]) if second.as_symbol() == Some(phase) => first.as_rational(),
        _ => None,
    };
    let order = if argument.as_symbol() == Some(phase) {
        Some(1)
    } else {
        scalar
            .filter(|x| x.is_integer())
            .and_then(ToPrimitive::to_i64)
    }
    .filter(|k| (-MAX_HARMONIC..=MAX_HARMONIC).contains(k))
    .ok_or(AsymptoticsError::Unsupported(
        "expected a bounded integer multiple of phase",
    ))?;
    match head {
        "cos" | "Cos" => Ok(FourierJet::term(order.abs(), Expr::integer(1))),
        "sin" | "Sin" => Ok(FourierJet::term(
            -order.abs(),
            Expr::integer(order.signum()),
        )),
        _ => Err(AsymptoticsError::Unsupported(
            "expected periodic sine or cosine",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::expand;

    fn oscillator(nonlinearity: Expr) -> WeakOscillator {
        WeakOscillator::new("x".into(), "dx".into(), Expr::integer(1), nonlinearity).unwrap()
    }

    #[test]
    fn duffing_frequency_holds_initial_displacement_fixed() {
        let model = oscillator(Expr::symbol("x").pow_i64(3).unwrap());
        let phase = Symbol::new("theta");
        let result = lindstedt_poincare(&model, &phase, &Expr::integer(1), 2).unwrap();
        assert_eq!(
            result.frequency_coefficients,
            [Expr::integer(1), rational(3, 8), rational(-21, 256)]
        );
        let first = &result.profile_coefficients[1];
        assert_eq!(
            first,
            &(rational(1, 32) * Expr::apply("cos", [3 * Expr::from(&phase)])
                - rational(1, 32) * Expr::apply("cos", [Expr::from(&phase)]))
        );
    }

    #[test]
    fn van_der_pol_selects_and_corrects_the_periodic_amplitude() {
        let model = oscillator((Expr::symbol("x").pow_i64(2).unwrap() - 1) * Expr::symbol("dx"));
        let phase = Symbol::new("theta");
        let a = Expr::symbol("A");
        let slow = multiple_scales(&model, &phase, &a).unwrap();
        assert!(
            normalize(
                &expand(
                    &(slow.amplitude_rate - &a * rational(1, 2)
                        + a.pow_i64(3).unwrap() * rational(1, 8))
                )
                .unwrap()
            )
            .is_zero()
        );
        assert!(slow.phase_rate.is_zero());
        let result = lindstedt_poincare(&model, &phase, &Expr::integer(2), 2).unwrap();
        assert_eq!(
            result.frequency_coefficients,
            [Expr::integer(1), Expr::integer(0), rational(-1, 16)]
        );
        assert_eq!(
            at(&result.profile_coefficients[2], &phase, &Expr::integer(0)).unwrap(),
            rational(1, 96)
        );
    }

    #[test]
    fn damping_has_slow_decay_and_no_periodic_nonzero_amplitude() {
        let model = oscillator(2 * Expr::symbol("dx"));
        let phase = Symbol::new("theta");
        let slow = multiple_scales(&model, &phase, &Expr::integer(3)).unwrap();
        assert_eq!(slow.amplitude_rate, Expr::integer(-3));
        assert!(slow.phase_rate.is_zero());
        assert!(slow.profile_correction.is_zero());
        assert!(matches!(
            lindstedt_poincare(&model, &phase, &Expr::integer(3), 1),
            Err(AsymptoticsError::Degenerate(_))
        ));
    }

    #[test]
    fn averaging_projects_products_of_integer_harmonics() {
        let phase = Symbol::new("theta");
        let theta = Expr::from(&phase);
        let s = Expr::apply("sin", [2 * &theta]);
        let c = Expr::apply("cos", [3 * &theta]);
        assert_eq!(
            periodic_average(&(s.pow_i64(2).unwrap() * c.pow_i64(2).unwrap()), &phase).unwrap(),
            rational(1, 4)
        );
        assert!(matches!(
            periodic_average(&theta, &phase),
            Err(AsymptoticsError::Unsupported(_))
        ));
    }
}
