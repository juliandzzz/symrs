//! Exact finite canonical perturbation series in ordinary powers of a formal parameter.
//!
//! The Lie derivative acts on observables as `L_W F = {F, W}`. Normal forms
//! solve `H_n + {H_0, W_n} = K_n`, retaining exactly the certified resonant
//! modes. This is a finite-order computation, not a KAM convergence theorem.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::expr::ExactConstant;
use crate::math::{Assumptions, DifferentiationError, Predicate, PredicateDecision, differentiate};
use crate::{Expr, ExprError, Polynomial, PolynomialError, Symbol, free_symbols};

/// Bounds the formal order, sparse coefficient size, and bracket work.
#[derive(Clone, Copy, Debug)]
pub struct CanonicalLimits {
    max_order: usize,
    max_terms: usize,
    max_work: usize,
}

impl Default for CanonicalLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl CanonicalLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_order: usize::MAX,
            max_terms: usize::MAX,
            max_work: usize::MAX,
        }
    }

    /// Maximum retained perturbation order (degree minus two for Birkhoff–Gustavson).
    #[must_use]
    pub const fn with_max_order(mut self, max_order: usize) -> Self {
        self.max_order = max_order;
        self
    }

    /// Maximum sparse modal monomials in any individual coefficient.
    #[must_use]
    pub const fn with_max_terms(mut self, max_terms: usize) -> Self {
        self.max_terms = max_terms;
        self
    }

    /// Maximum coordinate-wise bracket contributions across the computation.
    #[must_use]
    pub const fn with_max_work(mut self, max_work: usize) -> Self {
        self.max_work = max_work;
        self
    }
}

/// Convention for combining successive generator coefficients.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LieTransform {
    /// The single exponential `exp(L_G)`, with `G = sum_{j>=1} eps^j W_j`.
    #[default]
    Hori,
    /// The Lie transform `T' = T L_{G'}`, with `T(0) = Id`.
    Deprit,
}

/// A chart of distinct canonical pairs `(q_i, p_i)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CanonicalChart(Vec<(Symbol, Symbol)>);

impl CanonicalChart {
    /// Creates a chart with `{q_i, p_j} = delta_ij`.
    ///
    /// # Errors
    /// Rejects empty charts and repeated coordinates.
    pub fn new(pairs: Vec<(Symbol, Symbol)>) -> Result<Self, CanonicalError> {
        validate_symbols(pairs.iter().flat_map(|(q, p)| [q, p]))?;
        Ok(Self(pairs))
    }
}

/// A complex expression given in separate real and imaginary parts.
///
/// For oscillator polynomials the names `z,w` are formal independent
/// variables, so these are the two parts of the *coefficients*, not the
/// pointwise real and imaginary parts after substituting complex values.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComplexExpression {
    pub real: Expr,
    pub imaginary: Expr,
}

impl ComplexExpression {
    /// Returns `real + i * imaginary` in the symbolic expression language.
    pub fn to_expr(&self) -> Expr {
        &self.real + Expr::exact_constant(ExactConstant::ImaginaryUnit) * &self.imaginary
    }
}

impl From<Expr> for ComplexExpression {
    fn from(real: Expr) -> Self {
        Self {
            real,
            imaginary: Expr::integer(0),
        }
    }
}

/// One coefficient of the Fourier basis `exp(i k⋅theta)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FourierTerm {
    pub wavevector: Vec<i64>,
    pub amplitude: ComplexExpression,
}

/// Exact real frequency assertions and an optional minimum `|k⋅omega|`.
///
/// Results are conditional on the supplied assumptions. The minimum, if
/// supplied, is an inclusive bound on divisors used for elimination, not a
/// tolerance for declaring a mode resonant.
#[derive(Clone, Copy, Debug, Default)]
pub struct SmallDivisorPolicy<'a> {
    pub assumptions: Option<&'a Assumptions>,
    pub minimum_abs: Option<&'a BigRational>,
}

/// The normalized Hamiltonian and the generators that produce it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CanonicalNormalForm<T> {
    /// `hamiltonian[n]` is the coefficient of `eps^n`.
    pub hamiltonian: Vec<T>,
    /// `generators[n - 1]` is `W_n`, with no resonant part.
    pub generators: Vec<T>,
    pub transform: LieTransform,
}

/// Why an exact canonical computation could not be completed.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum CanonicalError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("a canonical chart requires at least one pair of coordinates")]
    EmptyChart,
    #[error("canonical coordinates must be distinct: {0}")]
    RepeatedCoordinate(Symbol),
    #[error("expected {expected} {quantity}, got {actual}")]
    Dimension {
        quantity: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("frequency {index} must be real and independent of all phase variables: {frequency}")]
    InvalidFrequency { index: usize, frequency: Expr },
    #[error("oscillator frequency {index} is not certified nonzero: {frequency}")]
    NonEllipticFrequency { index: usize, frequency: Expr },
    #[error("oscillator perturbation at order {order} must be homogeneous of degree {degree}")]
    Inhomogeneous { order: usize, degree: usize },
    #[error("nonzero divisor {divisor} at order {order} is below the minimum for mode {weights:?}")]
    SmallDivisor {
        order: usize,
        weights: Vec<i64>,
        divisor: Expr,
    },
    #[error("cannot certify divisor {divisor} at order {order} for mode {weights:?}")]
    UndecidableDivisor {
        order: usize,
        weights: Vec<i64>,
        divisor: Expr,
    },
    #[error("the small-divisor threshold must be a nonnegative rational")]
    InvalidDivisorThreshold,
    #[error("a generated Fourier index or polynomial exponent does not fit its representation")]
    ModeOverflow,
    #[error("canonical calculation exceeded its {0} limit")]
    ResourceLimit(&'static str),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Computes `sum_i (F_q_i G_p_i - F_p_i G_q_i)` using exact differentiation.
///
/// # Errors
/// Propagates unsupported differentiation from the calculus engine.
pub fn poisson_bracket(
    left: &Expr,
    right: &Expr,
    chart: &CanonicalChart,
) -> Result<Expr, CanonicalError> {
    let terms = chart
        .0
        .iter()
        .map(|(q, p)| {
            Ok(differentiate(left, q)? * differentiate(right, p)?
                - differentiate(left, p)? * differentiate(right, q)?)
        })
        .collect::<Result<Vec<_>, CanonicalError>>()?;
    Ok(Expr::add(terms))
}

/// Applies a Hori or Deprit Lie transform exactly modulo `eps^(order+1)`.
///
/// `series[n]` is the coefficient of `eps^n`; `generators[n-1]` is `W_n`.
/// Missing coefficients are zero and higher coefficients are ignored.
/// Identities hold on the common domain of the supplied coefficients and
/// generators.
///
/// # Errors
/// Rejects work/order beyond the limits or unsupported differentiation.
pub fn canonical_lie_transform(
    series: &[Expr],
    generators: &[Expr],
    order: usize,
    chart: &CanonicalChart,
    transform: LieTransform,
    limits: CanonicalLimits,
) -> Result<Vec<Expr>, CanonicalError> {
    let mut work = Work::new(order, limits)?;
    apply_transform(
        series,
        generators,
        order,
        transform,
        &mut work,
        &|left, right, work| {
            work.charge(chart.0.len())?;
            poisson_bracket(left, right, chart)
        },
    )
}

/// Computes a Birkhoff–Gustavson normal form in diagonal oscillator coordinates.
///
/// Chart pairs are `(z,w) = ((q+i p)/sqrt(2), (q-i p)/sqrt(2))`, so
/// `{z_j,w_k} = -i delta_jk`. The algorithm constructs
/// `H_0 = sum_j omega_j z_j w_j`. Perturbation slot `n-1` contains the
/// homogeneous degree-`n+2` polynomial; additional symbols are passive
/// parameters. The result uses the same grading.
/// Frequencies must be real expressions on their stated domains.
///
/// # Errors
/// Rejects invalid dimensions, nongraded polynomials, uncertified nonzero
/// oscillator frequencies, and small or undecidable divisors.
pub fn birkhoff_gustavson_normal_form(
    chart: &CanonicalChart,
    frequencies: &[Expr],
    perturbations: &[ComplexExpression],
    policy: SmallDivisorPolicy<'_>,
    transform: LieTransform,
    limits: CanonicalLimits,
) -> Result<CanonicalNormalForm<ComplexExpression>, CanonicalError> {
    let mut work = Work::new(perturbations.len(), limits)?;
    let basis = Basis::Oscillator(chart);
    let system = HomologicalSystem::new(basis, frequencies, policy)?;
    let mut input = vec![system.unperturbed(&work)?];
    for (index, polynomial) in perturbations.iter().enumerate() {
        let mut coefficient = Modes::default();
        let order = index + 1;
        basis.ingest(polynomial, &[], Some(order), &mut coefficient, &work)?;
        input.push(coefficient);
    }
    system.normalize(input, transform, &mut work, |modes| {
        basis.oscillator_expr(modes)
    })
}

/// Computes a finite resonant normal form for `H_0 = omega⋅I`.
///
/// The canonical pairs are `(theta_j, I_j)`; angles are encoded only via the
/// integer Fourier wavevectors. Perturbation slot `n-1` is the entire finite
/// Fourier sum of order `n`, with polynomial action amplitudes. Repeated
/// modes combine exactly. The zero wavevector and other certified resonances
/// are retained. The result does not imply a convergent KAM iteration.
/// Frequencies must be real expressions on their stated domains.
///
/// # Errors
/// Rejects inconsistent dimensions, unsupported amplitude polynomials,
/// budget exhaustion, and divisors whose admissibility cannot be certified.
pub fn kam_resonant_normal_form(
    actions: &[Symbol],
    frequencies: &[Expr],
    perturbations: &[Vec<FourierTerm>],
    policy: SmallDivisorPolicy<'_>,
    transform: LieTransform,
    limits: CanonicalLimits,
) -> Result<CanonicalNormalForm<Vec<FourierTerm>>, CanonicalError> {
    let mut work = Work::new(perturbations.len(), limits)?;
    validate_symbols(actions.iter())?;
    let basis = Basis::Fourier(actions);
    let system = HomologicalSystem::new(basis, frequencies, policy)?;
    let mut input = vec![system.unperturbed(&work)?];
    for terms in perturbations {
        let mut coefficient = Modes::default();
        for term in terms {
            validate_dimension("Fourier indices", actions.len(), term.wavevector.len())?;
            basis.ingest(
                &term.amplitude,
                &term.wavevector,
                None,
                &mut coefficient,
                &work,
            )?;
        }
        input.push(coefficient);
    }
    system.normalize(input, transform, &mut work, |modes| {
        basis.fourier_expr(modes)
    })
}

fn validate_symbols<'a>(symbols: impl Iterator<Item = &'a Symbol>) -> Result<(), CanonicalError> {
    let mut seen = BTreeSet::new();
    for symbol in symbols {
        if !seen.insert(symbol) {
            return Err(CanonicalError::RepeatedCoordinate(symbol.clone()));
        }
    }
    if seen.is_empty() {
        return Err(CanonicalError::EmptyChart);
    }
    Ok(())
}

fn validate_dimension(
    quantity: &'static str,
    expected: usize,
    actual: usize,
) -> Result<(), CanonicalError> {
    if expected != actual {
        return Err(CanonicalError::Dimension {
            quantity,
            expected,
            actual,
        });
    }
    Ok(())
}

struct Work {
    steps: symrs_core::WorkGuard,
    max_terms: usize,
}

impl Work {
    fn new(order: usize, limits: CanonicalLimits) -> Result<Self, CanonicalError> {
        if order > limits.max_order || order == usize::MAX {
            return Err(CanonicalError::ResourceLimit("order"));
        }
        Ok(Self {
            steps: symrs_core::WorkGuard::with_limit(Some(limits.max_work)),
            max_terms: limits.max_terms,
        })
    }

    fn charge(&mut self, cost: usize) -> Result<(), CanonicalError> {
        self.steps
            .charge(cost)
            .map_err(|error| error.into_error(|_| CanonicalError::ResourceLimit("bracket work")))
    }
}

// The same ordinary-coefficient recurrences drive Expr observables and diagonal modes.
trait Coefficient: Clone {
    fn zero() -> Self;
    fn is_unconditional_zero(&self) -> bool;
    fn add_scaled(
        &mut self,
        other: &Self,
        factor: BigRational,
        work: &Work,
    ) -> Result<(), CanonicalError>;
}

impl Coefficient for Expr {
    fn zero() -> Self {
        Self::integer(0)
    }

    fn is_unconditional_zero(&self) -> bool {
        self.is_zero() && self.domain_conditions().is_empty()
    }

    fn add_scaled(
        &mut self,
        other: &Self,
        factor: BigRational,
        _: &Work,
    ) -> Result<(), CanonicalError> {
        *self += Expr::from_normalized_rational(factor) * other;
        Ok(())
    }
}

fn apply_transform<T: Coefficient>(
    series: &[T],
    generators: &[T],
    order: usize,
    transform: LieTransform,
    work: &mut Work,
    bracket: &impl Fn(&T, &T, &mut Work) -> Result<T, CanonicalError>,
) -> Result<Vec<T>, CanonicalError> {
    let mut row = series[..series.len().min(order + 1)].to_vec();
    row.resize_with(order + 1, T::zero);
    let mut output = match transform {
        LieTransform::Hori => row.clone(),
        LieTransform::Deprit => vec![row[0].clone()],
    };
    for level in 1..=order {
        // Hori: row is L_G^level F / level!. Deprit: row is D^level F / level!,
        // with D = d/d eps + L_(G'). In the latter case only row[0] is needed
        // from the last row, so one fewer coefficient survives at each step.
        let (offset, start, end) = match transform {
            LieTransform::Hori => (1, level, order),
            LieTransform::Deprit => (0, 0, order - level),
        };
        let mut next = vec![T::zero(); end + 1];
        for (n, out) in next.iter_mut().enumerate().skip(start) {
            if transform == LieTransform::Deprit {
                out.add_scaled(&row[n + 1], ratio(n + 1, level), work)?;
            }
            for (index, generator) in generators.iter().take(n + 1 - offset).enumerate() {
                let source = &row[n - index - offset];
                if !source.is_unconditional_zero() && !generator.is_unconditional_zero() {
                    let term = bracket(source, generator, work)?;
                    let numerator = if transform == LieTransform::Deprit {
                        index + 1
                    } else {
                        1
                    };
                    out.add_scaled(&term, ratio(numerator, level), work)?;
                }
            }
            if transform == LieTransform::Hori {
                output[n].add_scaled(out, BigRational::one(), work)?;
            }
        }
        row = next;
        if transform == LieTransform::Deprit {
            output.push(row[0].clone());
        }
    }
    Ok(output)
}

fn ratio(numerator: usize, denominator: usize) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

struct HomologicalSystem<'a> {
    basis: Basis<'a>,
    frequencies: &'a [Expr],
    policy: SmallDivisorPolicy<'a>,
}

impl<'a> HomologicalSystem<'a> {
    fn new(
        basis: Basis<'a>,
        frequencies: &'a [Expr],
        policy: SmallDivisorPolicy<'a>,
    ) -> Result<Self, CanonicalError> {
        validate_dimension("frequencies", basis.dimension(), frequencies.len())?;
        if policy
            .minimum_abs
            .is_some_and(|minimum| minimum.denom().is_zero() || minimum.is_negative())
        {
            return Err(CanonicalError::InvalidDivisorThreshold);
        }
        let coordinates: BTreeSet<_> = basis
            .variables()
            .into_iter()
            .map(|(symbol, _)| symbol)
            .collect();
        let system = Self {
            basis,
            frequencies,
            policy,
        };
        for (index, frequency) in frequencies.iter().enumerate() {
            if !crate::math::numeric_predicates::is_real_expression(frequency)
                || free_symbols(frequency)
                    .iter()
                    .any(|symbol| coordinates.contains(symbol))
            {
                return Err(CanonicalError::InvalidFrequency {
                    index,
                    frequency: frequency.clone(),
                });
            }
            if matches!(basis, Basis::Oscillator(_))
                && system.decide(Predicate::not_equal(frequency.clone(), Expr::integer(0)))
                    != PredicateDecision::True
            {
                return Err(CanonicalError::NonEllipticFrequency {
                    index,
                    frequency: frequency.clone(),
                });
            }
        }
        Ok(system)
    }

    fn normalize<T>(
        &self,
        input: Vec<Modes>,
        transform: LieTransform,
        work: &mut Work,
        render: impl Fn(&Modes) -> Result<T, CanonicalError>,
    ) -> Result<CanonicalNormalForm<T>, CanonicalError> {
        let mut hamiltonian = vec![render(&input[0])?];
        let mut generators = Vec::with_capacity(input.len() - 1);
        for order in 1..input.len() {
            let mut partial = apply_transform(
                &input,
                &generators,
                order,
                transform,
                work,
                &|left, right, work| self.basis.bracket(left, right, work),
            )?;
            let (resonant, generator) = self.split(
                partial.pop().expect("jet includes the requested order"),
                order,
                work,
            )?;
            // In either composition, adding W_n changes order n by {H_0,W_n}
            // and no lower order. The homological split gives that sum directly.
            hamiltonian.push(render(&resonant)?);
            generators.push(generator);
        }
        let generators = generators.iter().map(render).collect::<Result<_, _>>()?;
        Ok(CanonicalNormalForm {
            hamiltonian,
            generators,
            transform,
        })
    }

    fn unperturbed(&self, work: &Work) -> Result<Modes, CanonicalError> {
        let mut result = Modes::default();
        for (index, frequency) in self.frequencies.iter().enumerate() {
            let mut mode = Mode::zero(self.frequencies.len());
            mode.powers[index] = 1;
            if matches!(self.basis, Basis::Oscillator(_)) {
                mode.first[index] = 1;
            }
            result.add_term(mode, frequency.clone().into(), work)?;
        }
        Ok(result)
    }

    fn split(
        &self,
        source: Modes,
        order: usize,
        work: &Work,
    ) -> Result<(Modes, Modes), CanonicalError> {
        let mut resonant = Modes::default();
        let mut generator = Modes::default();
        let mut divisors = BTreeMap::<Vec<i64>, Option<Expr>>::new();
        for (mode, coefficient) in source.0 {
            let weights = self.basis.frequency_weights(&mode);
            let divisor = match divisors.entry(weights) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let decision = self.divisor(entry.key(), order)?;
                    entry.insert(decision)
                }
            };
            if let Some(divisor) = divisor {
                // {H_0, X} = -i*divisor*X on this monomial.
                generator.add_term(
                    mode,
                    ComplexExpression {
                        real: coefficient.imaginary.div(divisor)?,
                        imaginary: (-coefficient.real).div(divisor)?,
                    },
                    work,
                )?;
            } else {
                resonant.add_term(mode, coefficient, work)?;
            }
        }
        Ok((resonant, generator))
    }

    fn divisor(&self, weights: &[i64], order: usize) -> Result<Option<Expr>, CanonicalError> {
        let divisor = Expr::add(
            weights
                .iter()
                .zip(self.frequencies)
                .filter(|&(&weight, _)| weight != 0)
                .map(|(&weight, frequency)| Expr::integer(weight) * frequency),
        );
        let nonzero = self.decide(Predicate::not_equal(divisor.clone(), Expr::integer(0)));
        if nonzero == PredicateDecision::False {
            return Ok(None);
        }
        if let Some(minimum) = self.policy.minimum_abs.filter(|minimum| !minimum.is_zero()) {
            let bound = Expr::from_rational(minimum.clone())?;
            let positive = self.decide(Predicate::nonnegative(&divisor - &bound));
            let negative = self.decide(Predicate::nonnegative(-&divisor - &bound));
            if positive == PredicateDecision::True || negative == PredicateDecision::True {
                return Ok(Some(divisor));
            }
            if nonzero == PredicateDecision::True
                && positive == PredicateDecision::False
                && negative == PredicateDecision::False
            {
                return Err(CanonicalError::SmallDivisor {
                    order,
                    weights: weights.to_vec(),
                    divisor,
                });
            }
        } else if nonzero == PredicateDecision::True {
            return Ok(Some(divisor));
        }
        Err(CanonicalError::UndecidableDivisor {
            order,
            weights: weights.to_vec(),
            divisor,
        })
    }

    fn decide(&self, predicate: Predicate) -> PredicateDecision {
        self.policy.assumptions.map_or_else(
            || Assumptions::new().decide(&predicate),
            |assumptions| assumptions.decide(&predicate),
        )
    }
}

#[derive(Clone, Copy)]
enum Basis<'a> {
    Oscillator(&'a CanonicalChart),
    Fourier(&'a [Symbol]),
}

impl<'a> Basis<'a> {
    fn dimension(self) -> usize {
        match self {
            Self::Oscillator(chart) => chart.0.len(),
            Self::Fourier(actions) => actions.len(),
        }
    }

    fn variables(self) -> Vec<(&'a Symbol, Axis)> {
        match self {
            Self::Oscillator(chart) => chart
                .0
                .iter()
                .enumerate()
                .flat_map(|(j, (z, w))| [(z, Axis::First(j)), (w, Axis::Second(j))])
                .collect(),
            Self::Fourier(actions) => actions
                .iter()
                .enumerate()
                .map(|(j, action)| (action, Axis::Second(j)))
                .collect(),
        }
    }

    fn ingest(
        self,
        expression: &ComplexExpression,
        wavevector: &[i64],
        oscillator_order: Option<usize>,
        output: &mut Modes,
        work: &Work,
    ) -> Result<(), CanonicalError> {
        let layout: BTreeMap<_, _> = self.variables().into_iter().collect();
        let mut base_mode = Mode::zero(self.dimension());
        if let Self::Fourier(_) = self {
            base_mode.first.copy_from_slice(wavevector);
        }
        for (imaginary, part) in [(false, &expression.real), (true, &expression.imaginary)] {
            let polynomial = Polynomial::from_expr(part)?;
            let axes: Vec<_> = polynomial
                .variables()
                .iter()
                .map(|variable| (variable, layout.get(variable)))
                .collect();
            for (exponents, coefficient) in polynomial.terms() {
                let mut mode = base_mode.clone();
                let mut passive = vec![Expr::from_normalized_rational(coefficient.clone())];
                for (&exponent, &(variable, axis)) in exponents.iter().zip(&axes) {
                    match axis {
                        Some(Axis::First(j)) => mode.first[*j] = i64::from(exponent),
                        Some(Axis::Second(j)) => mode.powers[*j] = exponent,
                        None if exponent != 0 => {
                            passive.push(monomial_factor(variable, exponent.into())?)
                        }
                        None => {}
                    }
                }
                if let Some(order) = oscillator_order {
                    let degree = order + 2;
                    let actual: u128 = mode
                        .first
                        .iter()
                        .zip(&mode.powers)
                        .map(|(&a, &b)| (i128::from(a) + i128::from(b)).unsigned_abs())
                        .sum();
                    if actual != degree as u128 {
                        return Err(CanonicalError::Inhomogeneous { order, degree });
                    }
                }
                let coefficient = Expr::mul(passive);
                let contribution = if imaginary {
                    ComplexExpression {
                        real: Expr::integer(0),
                        imaginary: coefficient,
                    }
                } else {
                    coefficient.into()
                };
                output.add_term(mode, contribution, work)?;
            }
        }
        Ok(())
    }

    fn frequency_weights(self, mode: &Mode) -> Vec<i64> {
        match self {
            Self::Fourier(_) => mode.first.clone(),
            Self::Oscillator(_) => mode
                .powers
                .iter()
                .zip(&mode.first)
                .map(|(&b, &a)| i64::from(b) - a)
                .collect(),
        }
    }

    fn bracket(
        self,
        left: &Modes,
        right: &Modes,
        work: &mut Work,
    ) -> Result<Modes, CanonicalError> {
        let mut sum = Modes::default();
        for (l, a) in &left.0 {
            for (r, b) in &right.0 {
                work.charge(self.dimension())?;
                let ab = a.multiply(b);
                for j in 0..self.dimension() {
                    let cross = BigInt::from(l.first[j]) * r.powers[j]
                        - BigInt::from(r.first[j]) * l.powers[j];
                    if cross.is_zero() {
                        continue;
                    }
                    let (first_derivative, factor) = match self {
                        Self::Oscillator(_) => (Some(j), -cross),
                        Self::Fourier(_) => (None, cross),
                    };
                    let first = l
                        .first
                        .iter()
                        .zip(&r.first)
                        .enumerate()
                        .map(|(i, (&x, &y))| {
                            x.checked_add(y - i64::from(first_derivative == Some(i)))
                                .ok_or(CanonicalError::ModeOverflow)
                        })
                        .collect::<Result<_, _>>()?;
                    let powers = l
                        .powers
                        .iter()
                        .zip(&r.powers)
                        .enumerate()
                        .map(|(i, (&x, &y))| {
                            let exponent = i64::from(x) + i64::from(y) - i64::from(i == j);
                            u32::try_from(exponent).map_err(|_| CanonicalError::ModeOverflow)
                        })
                        .collect::<Result<_, _>>()?;
                    let factor = Expr::integer(factor);
                    sum.add_term(
                        Mode { first, powers },
                        ComplexExpression {
                            real: -&ab.imaginary * &factor,
                            imaginary: &ab.real * factor,
                        },
                        work,
                    )?;
                }
            }
        }
        Ok(sum)
    }

    fn oscillator_expr(self, modes: &Modes) -> Result<ComplexExpression, CanonicalError> {
        let variables = self.variables();
        let mut output = ExprParts::default();
        for (mode, coefficient) in &modes.0 {
            output.push(coefficient, mode.monomial(&variables)?);
        }
        Ok(output.sum())
    }

    fn fourier_expr(self, modes: &Modes) -> Result<Vec<FourierTerm>, CanonicalError> {
        let variables = self.variables();
        let mut groups = BTreeMap::<_, ExprParts>::new();
        for (mode, coefficient) in &modes.0 {
            groups
                .entry(&mode.first)
                .or_default()
                .push(coefficient, mode.monomial(&variables)?);
        }
        Ok(groups
            .into_iter()
            .map(|(wavevector, amplitude)| FourierTerm {
                wavevector: wavevector.clone(),
                amplitude: amplitude.sum(),
            })
            .collect())
    }
}

#[derive(Clone, Copy)]
enum Axis {
    First(usize),
    Second(usize),
}

#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
struct Mode {
    first: Vec<i64>,
    powers: Vec<u32>,
}

impl Mode {
    fn zero(dimension: usize) -> Self {
        Self {
            first: vec![0; dimension],
            powers: vec![0; dimension],
        }
    }

    fn monomial(&self, layout: &[(&Symbol, Axis)]) -> Result<Expr, ExprError> {
        let factors = layout
            .iter()
            .filter_map(|&(variable, axis)| {
                let exponent = match axis {
                    Axis::First(j) => self.first[j],
                    Axis::Second(j) => i64::from(self.powers[j]),
                };
                (exponent != 0).then(|| monomial_factor(variable, exponent))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Expr::mul(factors))
    }
}

fn monomial_factor(variable: &Symbol, exponent: i64) -> Result<Expr, ExprError> {
    Expr::pow(variable.clone().into(), exponent)
}

#[derive(Clone, Default)]
struct Modes(BTreeMap<Mode, ComplexExpression>);

impl Modes {
    fn add_term(
        &mut self,
        mode: Mode,
        contribution: ComplexExpression,
        work: &Work,
    ) -> Result<(), CanonicalError> {
        if contribution.is_unconditional_zero() {
            return Ok(());
        }
        match self.0.entry(mode) {
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                let total = entry.get_mut();
                total.real += contribution.real;
                total.imaginary += contribution.imaginary;
                if total.is_unconditional_zero() {
                    entry.remove();
                }
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(contribution);
            }
        }
        if self.0.len() > work.max_terms {
            return Err(CanonicalError::ResourceLimit("modal term count"));
        }
        Ok(())
    }
}

impl Coefficient for Modes {
    fn zero() -> Self {
        Self::default()
    }

    fn is_unconditional_zero(&self) -> bool {
        self.0.is_empty()
    }

    fn add_scaled(
        &mut self,
        other: &Self,
        factor: BigRational,
        work: &Work,
    ) -> Result<(), CanonicalError> {
        let factor = Expr::from_normalized_rational(factor);
        for (mode, coefficient) in &other.0 {
            self.add_term(
                mode.clone(),
                ComplexExpression {
                    real: &coefficient.real * &factor,
                    imaginary: &coefficient.imaginary * &factor,
                },
                work,
            )?;
        }
        Ok(())
    }
}

impl ComplexExpression {
    fn is_unconditional_zero(&self) -> bool {
        self.real.is_unconditional_zero() && self.imaginary.is_unconditional_zero()
    }

    fn multiply(&self, other: &Self) -> Self {
        Self {
            real: &self.real * &other.real - &self.imaginary * &other.imaginary,
            imaginary: &self.real * &other.imaginary + &self.imaginary * &other.real,
        }
    }
}

#[derive(Default)]
struct ExprParts {
    real: Vec<Expr>,
    imaginary: Vec<Expr>,
}

impl ExprParts {
    fn push(&mut self, coefficient: &ComplexExpression, monomial: Expr) {
        self.real.push(&coefficient.real * &monomial);
        self.imaginary.push(&coefficient.imaginary * monomial);
    }

    fn sum(self) -> ComplexExpression {
        ComplexExpression {
            real: Expr::add(self.real),
            imaginary: Expr::add(self.imaginary),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chart(q: &str, p: &str) -> CanonicalChart {
        CanonicalChart::new(vec![(Symbol::new(q), Symbol::new(p))]).unwrap()
    }

    fn power(expr: &Expr, degree: i64) -> Expr {
        expr.pow_i64(degree).unwrap()
    }

    fn fraction(numerator: i64, denominator: i64) -> Expr {
        Expr::from_normalized_rational(BigRational::new(numerator.into(), denominator.into()))
    }

    fn assert_polynomial_eq(left: &Expr, right: &Expr) {
        assert!(
            Polynomial::from_expr(&(left - right)).unwrap().is_zero(),
            "{left} != {right}"
        );
    }

    #[test]
    fn poisson_bracket_validates_coordinates_and_retains_domains() {
        let q = Expr::symbol("q");
        let p = Expr::symbol("p");
        let chart = chart("q", "p");
        let left = power(&q, 2);
        let right = power(&p, 3);
        assert_eq!(
            poisson_bracket(&left, &right, &chart).unwrap(),
            Expr::integer(6) * &q * power(&p, 2)
        );
        assert_eq!(
            poisson_bracket(&right, &left, &chart).unwrap(),
            Expr::integer(-6) * &q * power(&p, 2)
        );
        let guarded = p.div(&p).unwrap();
        let bracket = poisson_bracket(&q, &guarded, &chart).unwrap();
        assert!(bracket.is_zero());
        assert_eq!(bracket.domain_conditions(), guarded.domain_conditions());
        assert!(matches!(
            CanonicalChart::new(vec![(Symbol::new("x"), Symbol::new("x"))]),
            Err(CanonicalError::RepeatedCoordinate(_))
        ));
    }

    #[test]
    fn lie_exponential_and_deprit_time_ordering_are_distinct_and_canonical() {
        let q = Expr::symbol("q");
        let p = Expr::symbol("p");
        let chart = chart("q", "p");
        let generators = [fraction(1, 2) * power(&p, 2), fraction(1, 2) * power(&q, 2)];
        for (transform, q_cubic) in [
            (LieTransform::Hori, fraction(-1, 2)),
            (LieTransform::Deprit, fraction(-1, 3)),
        ] {
            let image = |expr: &Expr| {
                canonical_lie_transform(
                    std::slice::from_ref(expr),
                    &generators,
                    3,
                    &chart,
                    transform,
                    CanonicalLimits::default(),
                )
                .unwrap()
            };
            let new_q = image(&q);
            let new_p = image(&p);
            assert_eq!(
                new_q,
                [q.clone(), p.clone(), Expr::integer(0), q_cubic * &q]
            );
            for order in 0..=3 {
                let actual = Expr::add(
                    (0..=order)
                        .map(|j| poisson_bracket(&new_q[j], &new_p[order - j], &chart).unwrap()),
                );
                assert_polynomial_eq(&actual, &Expr::integer(u8::from(order == 0)));
            }
        }
    }

    #[test]
    fn deprit_handles_epsilon_dependent_observables_and_factorials() {
        let q = Expr::symbol("q");
        let p = Expr::symbol("p");
        let chart = chart("q", "p");
        let series = [power(&q, 2), q.clone()];
        let generator = [fraction(1, 2) * power(&p, 2)];
        for transform in [LieTransform::Hori, LieTransform::Deprit] {
            let result = canonical_lie_transform(
                &series,
                &generator,
                2,
                &chart,
                transform,
                CanonicalLimits::default(),
            )
            .unwrap();
            let expected = [
                series[0].clone(),
                Expr::integer(2) * &q * &p + &q,
                power(&p, 2) + &p,
            ];
            assert_eq!(result.len(), expected.len());
            for (actual, expected) in result.iter().zip(&expected) {
                assert_polynomial_eq(actual, expected);
            }
        }
        assert!(matches!(
            canonical_lie_transform(
                &series,
                &generator,
                2,
                &chart,
                LieTransform::Hori,
                CanonicalLimits::default().with_max_work(0)
            ),
            Err(CanonicalError::ResourceLimit("bracket work"))
        ));
    }

    #[test]
    fn birkhoff_gustavson_generates_the_quartic_action_term() {
        let z = Expr::symbol("z");
        let w = Expr::symbol("w");
        let chart = chart("z", "w");
        let cubic = power(&z, 3) + power(&w, 3);
        for transform in [LieTransform::Hori, LieTransform::Deprit] {
            let result = birkhoff_gustavson_normal_form(
                &chart,
                &[Expr::integer(2)],
                &[cubic.clone().into(), Expr::integer(0).into()],
                SmallDivisorPolicy::default(),
                transform,
                CanonicalLimits::default(),
            )
            .unwrap();
            assert_eq!(result.hamiltonian[0], (Expr::integer(2) * &z * &w).into());
            assert_eq!(result.hamiltonian[1], Expr::integer(0).into());
            assert_eq!(
                result.hamiltonian[2],
                (fraction(-3, 2) * power(&z, 2) * power(&w, 2)).into()
            );
            assert_eq!(
                result.generators[0],
                ComplexExpression {
                    real: Expr::integer(0),
                    imaginary: fraction(1, 6) * power(&z, 3) - fraction(1, 6) * power(&w, 3)
                }
            );
            assert_eq!(result.generators[1], Expr::integer(0).into());
        }
    }

    #[test]
    fn birkhoff_gustavson_retains_a_one_to_one_resonance() {
        let chart = CanonicalChart::new(vec![
            (Symbol::new("z1"), Symbol::new("w1")),
            (Symbol::new("z2"), Symbol::new("w2")),
        ])
        .unwrap();
        let resonant = power(&Expr::symbol("z1"), 2) * power(&Expr::symbol("w2"), 2);
        let perturbations = [Expr::integer(0).into(), resonant.clone().into()];
        let frequencies = [Expr::integer(3), Expr::integer(3)];
        let result = birkhoff_gustavson_normal_form(
            &chart,
            &frequencies,
            &perturbations,
            SmallDivisorPolicy::default(),
            LieTransform::Hori,
            CanonicalLimits::default(),
        )
        .unwrap();
        assert_eq!(result.hamiltonian[2], resonant.clone().into());
        assert_eq!(
            result.generators,
            [Expr::integer(0).into(), Expr::integer(0).into()]
        );
        assert!(matches!(
            birkhoff_gustavson_normal_form(
                &chart,
                &frequencies,
                &[resonant.into()],
                SmallDivisorPolicy::default(),
                LieTransform::Hori,
                CanonicalLimits::default()
            ),
            Err(CanonicalError::Inhomogeneous {
                order: 1,
                degree: 3
            })
        ));
    }

    fn real_mode(wavevector: &[i64], amplitude: Expr) -> FourierTerm {
        FourierTerm {
            wavevector: wavevector.to_vec(),
            amplitude: amplitude.into(),
        }
    }

    #[test]
    fn kam_matches_the_harmonic_mean_through_order_four() {
        let action = Expr::symbol("I1");
        let actions = [Symbol::new("I1")];
        let frequencies = [Expr::integer(1)];
        let perturbations = [
            vec![
                real_mode(&[1], action.clone()),
                real_mode(&[-1], action.clone()),
            ],
            vec![],
            vec![],
            vec![],
        ];
        let policy = SmallDivisorPolicy::default();
        for transform in [LieTransform::Hori, LieTransform::Deprit] {
            let result = kam_resonant_normal_form(
                &actions,
                &frequencies,
                &perturbations,
                policy,
                transform,
                CanonicalLimits::default(),
            )
            .unwrap();
            assert_eq!(
                result.hamiltonian,
                [
                    vec![real_mode(&[0], action.clone())],
                    vec![],
                    vec![real_mode(&[0], Expr::integer(-2) * &action)],
                    vec![],
                    vec![real_mode(&[0], Expr::integer(-2) * &action)],
                ]
            );
            assert_eq!(
                result.generators[0],
                [-1, 1].map(|index| FourierTerm {
                    wavevector: vec![index],
                    amplitude: ComplexExpression {
                        real: Expr::integer(0),
                        imaginary: Expr::integer(-index) * &action
                    }
                })
            );
            assert!(result.generators[1].is_empty());
        }
    }

    #[test]
    fn modal_arithmetic_rejects_wavevector_overflow() {
        let action = Expr::symbol("J");
        let result = kam_resonant_normal_form(
            &[Symbol::new("J")],
            &[Expr::integer(1)],
            &[
                vec![
                    real_mode(&[i64::MAX], action),
                    real_mode(&[1], Expr::integer(1)),
                ],
                vec![],
            ],
            SmallDivisorPolicy::default(),
            LieTransform::Hori,
            CanonicalLimits::default(),
        );
        assert_eq!(result, Err(CanonicalError::ModeOverflow));
    }

    #[test]
    fn kam_distinguishes_exact_resonance_small_nonzero_and_unknown() {
        let actions = [Symbol::new("I1"), Symbol::new("I2")];
        let perturbations = [vec![real_mode(&[1, -1], Expr::integer(1))]];
        let floor = BigRational::new(1.into(), 8.into());
        let policy = SmallDivisorPolicy {
            minimum_abs: Some(&floor),
            assumptions: None,
        };
        let solve = |frequencies: &[Expr]| {
            kam_resonant_normal_form(
                &actions,
                frequencies,
                &perturbations,
                policy,
                LieTransform::Hori,
                CanonicalLimits::default(),
            )
        };
        let resonance = solve(&[Expr::integer(1), Expr::integer(1)]).unwrap();
        assert_eq!(resonance.hamiltonian[1], perturbations[0]);
        assert!(resonance.generators[0].is_empty());
        assert!(matches!(
            solve(&[Expr::integer(1), fraction(15, 16)]),
            Err(CanonicalError::SmallDivisor { order: 1, .. })
        ));
        for frequency in [fraction(7, 8), fraction(9, 8)] {
            assert!(solve(&[Expr::integer(1), frequency]).unwrap().hamiltonian[1].is_empty());
        }
        assert!(matches!(
            solve(&[Expr::integer(1), Expr::symbol("omega")]),
            Err(CanonicalError::UndecidableDivisor { order: 1, .. })
        ));
        assert!(matches!(
            solve(&[Expr::integer(1)]),
            Err(CanonicalError::Dimension {
                quantity: "frequencies",
                expected: 2,
                actual: 1
            })
        ));
        assert!(matches!(
            solve(&[Expr::symbol("I1"), Expr::integer(1)]),
            Err(CanonicalError::InvalidFrequency { index: 0, .. })
        ));
    }

    #[test]
    fn kam_requires_proof_for_symbolic_division() {
        let omega = Expr::symbol("omega");
        let assumptions = Assumptions::new()
            .with_assumption(Predicate::positive(omega.clone()), true)
            .unwrap();
        let policy = SmallDivisorPolicy {
            assumptions: Some(&assumptions),
            minimum_abs: None,
        };
        let result = kam_resonant_normal_form(
            &[Symbol::new("J")],
            std::slice::from_ref(&omega),
            &[vec![real_mode(&[1], Expr::integer(2))]],
            policy,
            LieTransform::Hori,
            CanonicalLimits::default(),
        )
        .unwrap();
        let generator = &result.generators[0][0].amplitude;
        assert_eq!(generator.imaginary, Expr::integer(-2).div(&omega).unwrap());
        assert!(result.hamiltonian[1].is_empty());
    }
}
