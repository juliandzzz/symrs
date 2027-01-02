//! Exact continuous-time finite-state chains and channel-resolved stochastic thermodynamics.
//! Generators act on column observables (rows index the source state).

mod ring;

use std::collections::{BTreeMap, VecDeque};

use num_traits::Signed;
use symrs::SymbolicExprMatrix;
use symrs::math::simplify::{BridgeError, BridgeOptions, ExprFieldBridge};
use symrs::math::solving::real_algebraic::RealAlgebraicError;
use symrs::math::{REAL_POSITIVE_DOMAIN_PREDICATE, SymbolicMatrixError};
use symrs::simplification::expand_polynomial_preserving_domain;
use symrs::transform::TransformLimits;
use symrs_algebra::linear::{
    MatrixField,
    exact_field::{FieldError, UncertifiedRational},
    normal_forms::{DenseMatrix, MatrixShapeError},
};
use symrs_algebra::{RationalField, RationalFunctionError, RationalFunctionField};
use symrs_core::{DomainCondition, Expr, ExprError, ExprView};
use thiserror::Error;

pub use ring::{LargestRealRoot, MarkovRing, RingRate, RingSpectralValue};

#[derive(Debug, Error)]
pub enum MarkovError {
    #[error("a Markov chain must have at least one state")]
    EmptyChain,
    #[error("jump channel {channel} has state {state} outside 0..{states}")]
    InvalidState {
        channel: usize,
        state: usize,
        states: usize,
    },
    #[error("jump channels must join distinct states")]
    SelfJump,
    #[error("transition rates must be nonnegative")]
    NegativeRate,
    #[error("a jump channel must have a positive rate in at least one direction")]
    EmptyChannel,
    #[error("positive-rate jumps must have exactly one closed communicating class")]
    Reducible,
    #[error("expected {expected} {kind}, got {actual}")]
    WrongLength {
        kind: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error(
        "finite entropy production requires positive rates in both directions of channel {channel}"
    )]
    IrreversibleChannel { channel: usize },
    #[error("probability at state {state} must be strictly positive")]
    NonPositiveProbability { state: usize },
    #[error("probabilities must sum to one")]
    UnnormalizedProbabilities,
    #[error("an exact ring requires two or three channels with positive rates in both directions")]
    InvalidRing,
    #[error("a counting fugacity must be strictly positive")]
    NonPositiveFugacity,
    #[error("root isolation requires unguarded rational coefficients")]
    NonRationalPolynomial,
    #[error("the ring polynomial has no real root")]
    NoRealRoot,
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Polynomial(#[from] symrs_algebra::PolynomialError),
    #[error(transparent)]
    AlgebraicRoot(#[from] RealAlgebraicError),
    #[error(transparent)]
    Shape(#[from] MatrixShapeError),
    #[error(transparent)]
    Bridge(#[from] BridgeError),
    #[error(transparent)]
    RationalBalance(#[from] FieldError<UncertifiedRational>),
    #[error(transparent)]
    SymbolicBalance(#[from] FieldError<RationalFunctionError>),
}

/// An oriented transition mechanism; different channels may join the same states.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JumpChannel {
    from: usize,
    to: usize,
    forward: Expr,
    reverse: Expr,
}

impl JumpChannel {
    /// Creates a channel with rates `from → to` and `to → from`, respectively.
    /// Exact zero represents an absent jump. Every nonzero symbolic rate is
    /// guarded as strictly positive; specializing it to zero requires rebuilding the chain.
    ///
    /// # Errors
    /// Rejects self-jumps, negative rational rates, and channels with both rates zero.
    pub fn new(from: usize, to: usize, forward: Expr, reverse: Expr) -> Result<Self, MarkovError> {
        if from == to {
            return Err(MarkovError::SelfJump);
        }
        if [&forward, &reverse]
            .into_iter()
            .any(|r| r.as_rational().is_some_and(Signed::is_negative))
        {
            return Err(MarkovError::NegativeRate);
        }
        if forward.is_zero() && reverse.is_zero() {
            return Err(MarkovError::EmptyChannel);
        }
        Ok(Self {
            from,
            to,
            forward: positive_guard(forward),
            reverse: positive_guard(reverse),
        })
    }

    /// Source and destination of the forward jump.
    pub fn endpoints(&self) -> (usize, usize) {
        (self.from, self.to)
    }

    /// Forward and reverse rates, in that order.
    pub fn rates(&self) -> (&Expr, &Expr) {
        (&self.forward, &self.reverse)
    }
}

/// The single argument is the sum of the probabilities and must equal one.
pub const NORMALIZED_PROBABILITIES_DOMAIN_PREDICATE: &str =
    "symrs_statmech::markov::normalized_probabilities";

/// Exact channel-resolved detailed balance, with an explicit symbolic unknown.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DetailedBalance {
    Satisfied,
    Violated,
    Undetermined,
}

/// A channel traversal in either its declared or its reverse orientation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CycleStep {
    channel: usize,
    forward: bool,
}

impl CycleStep {
    /// Index into [`MarkovChain::channels`].
    pub fn channel(self) -> usize {
        self.channel
    }

    /// Whether this step follows the channel’s declared orientation.
    pub fn is_forward(self) -> bool {
        self.forward
    }

    fn reversed(self) -> Self {
        Self {
            forward: !self.forward,
            ..self
        }
    }
}

/// An ordered closed walk with a single non-tree channel (the chord).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FundamentalCycle {
    steps: Vec<CycleStep>,
}

impl FundamentalCycle {
    /// Ordered traversals. The first is the chord in its forward direction.
    pub fn steps(&self) -> &[CycleStep] {
        &self.steps
    }
}

/// The stationary contribution `current * affinity` of one fundamental cycle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchnakenbergTerm {
    cycle: FundamentalCycle,
    current: Expr,
    affinity: Expr,
}

impl SchnakenbergTerm {
    pub fn cycle(&self) -> &FundamentalCycle {
        &self.cycle
    }

    /// Net stationary current through the chord in its forward direction.
    pub fn current(&self) -> &Expr {
        &self.current
    }

    /// Logarithm of the product of forward/reverse rate ratios along the cycle.
    pub fn affinity(&self) -> &Expr {
        &self.affinity
    }

    /// Contribution to stationary entropy production (in units with k_B = 1).
    pub fn contribution(&self) -> Expr {
        &self.current * &self.affinity
    }
}

/// Entropy rates in units with k_B = 1; `total = system + medium =`
/// `adiabatic + nonadiabatic` on the state and rate domains.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EntropyProduction {
    total: Expr,
    system: Expr,
    medium: Expr,
    adiabatic: Expr,
    nonadiabatic: Expr,
}

impl EntropyProduction {
    /// Total irreversible production, `Σ J log(forward flux / reverse flux)`.
    pub fn total(&self) -> &Expr {
        &self.total
    }

    /// Time derivative of the Shannon entropy of the chain.
    pub fn system(&self) -> &Expr {
        &self.system
    }

    /// Entropy flow into the medium, `Σ J log(forward rate / reverse rate)`.
    pub fn medium(&self) -> &Expr {
        &self.medium
    }

    /// Housekeeping production relative to the stationary flux ratios.
    pub fn adiabatic(&self) -> &Expr {
        &self.adiabatic
    }

    /// Minus the time derivative of the relative entropy to the stationary law.
    pub fn nonadiabatic(&self) -> &Expr {
        &self.nonadiabatic
    }
}

/// A finite continuous-time chain with a unique stationary law and explicit jump channels.
#[derive(Clone, Debug)]
pub struct MarkovChain {
    states: usize,
    channels: Vec<JumpChannel>,
    rate_conditions: Vec<DomainCondition>,
    closed_class: Vec<usize>,
}

impl MarkovChain {
    /// Validates state indices and uniqueness of the closed communicating class.
    /// A single state with no channels is allowed.
    ///
    /// # Errors
    /// Rejects an empty state space, an out-of-range endpoint, or multiple closed classes.
    pub fn new(states: usize, channels: Vec<JumpChannel>) -> Result<Self, MarkovError> {
        if states == 0 {
            return Err(MarkovError::EmptyChain);
        }
        for (channel, edge) in channels.iter().enumerate() {
            for state in [edge.from, edge.to] {
                if state >= states {
                    return Err(MarkovError::InvalidState {
                        channel,
                        state,
                        states,
                    });
                }
            }
        }
        if channels.len() < states - 1 {
            return Err(MarkovError::Reducible);
        }
        let closed_class = closed_class(states, &channels).ok_or(MarkovError::Reducible)?;
        let mut rate_conditions: Vec<_> = channels
            .iter()
            .flat_map(|edge| {
                edge.forward
                    .domain_conditions()
                    .iter()
                    .chain(edge.reverse.domain_conditions())
            })
            .cloned()
            .collect();
        rate_conditions.sort_unstable();
        rate_conditions.dedup();
        Ok(Self {
            states,
            channels,
            rate_conditions,
            closed_class,
        })
    }

    /// Number of states, indexed from zero.
    pub fn states(&self) -> usize {
        self.states
    }

    /// Channels in input order. Cycle and tilt indices refer to this order.
    pub fn channels(&self) -> &[JumpChannel] {
        &self.channels
    }

    /// Original row generator `Q`, so `Q 1 = 0` and `dp/dt = p Q` for row laws.
    ///
    /// # Errors
    /// Propagates symbolic-matrix construction limits.
    pub fn generator(&self) -> Result<SymbolicExprMatrix, MarkovError> {
        self.build_generator(None, None)
    }

    /// Feynman–Kac row generator for the tilt `exp(field * additive_observable)`.
    /// `increments[ch]` gives the real forward and reverse jump increments; they
    /// need not be antisymmetric. Optional real sojourn weights, one per state,
    /// contribute `field * weight` to the diagonal. Escape rates are not tilted.
    ///
    /// # Errors
    /// Rejects incorrect weight counts and propagates symbolic-matrix construction limits.
    pub fn tilted_generator(
        &self,
        field: &Expr,
        increments: &[[Expr; 2]],
        sojourn: Option<&[Expr]>,
    ) -> Result<SymbolicExprMatrix, MarkovError> {
        check_length(
            "jump increment pairs",
            self.channels.len(),
            increments.len(),
        )?;
        if let Some(weights) = sojourn {
            check_length("sojourn weights", self.states, weights.len())?;
        }
        self.build_generator(
            Some((field, increments)),
            sojourn.map(|weights| (field, weights)),
        )
    }

    /// Unique stationary row law, in state order. Transient states have zero
    /// mass. On the closed class solve `Qᵀ π = 0` with `sum π = 1`.
    ///
    /// # Errors
    /// Propagates matrix construction, exact field and cancellation errors.
    pub fn stationary_distribution(&self) -> Result<Vec<Expr>, MarkovError> {
        let generator = self.generator()?;
        let states = &self.closed_class;
        let n = states.len();
        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        // Columns of Qᵀ sum to zero, so replace one redundant equation by normalization.
        let system = DenseMatrix::from_fn(n, n, |row, col| {
            if row == 0 {
                &one
            } else {
                generator.get(states[col], states[row]).unwrap_or(&zero)
            }
        })?;
        let entries = system.as_slice();
        let mut law = vec![self.on_chain_domain(zero.clone()); self.states];
        if let Some(rates) = entries
            .iter()
            .map(|x| x.as_rational().cloned())
            .collect::<Option<Vec<_>>>()
        {
            let solution = solve_balance(&RationalField, n, rates)?;
            for (&state, weight) in states.iter().zip(solution.as_slice()) {
                law[state] = self.on_chain_domain(Expr::from_normalized_rational(weight.clone()));
            }
        } else {
            // The closed class is irreducible on the original rate domain, so
            // elimination must not impose extra pivot guards on the law.
            let mut bridge = ExprFieldBridge::new(BridgeOptions {
                preserve_conditions: false,
                ..BridgeOptions::default()
            });
            let rates = bridge.intern_many(entries.iter().copied())?;
            let solution = solve_balance(&RationalFunctionField, n, rates)?;
            for (&state, weight) in states.iter().zip(solution.as_slice()) {
                law[state] = self.on_chain_domain(bridge.restore(weight)?);
            }
        }
        Ok(law)
    }

    fn build_generator(
        &self,
        jump_tilt: Option<(&Expr, &[[Expr; 2]])>,
        sojourn_tilt: Option<(&Expr, &[Expr])>,
    ) -> Result<SymbolicExprMatrix, MarkovError> {
        let mut entries: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for (channel, edge) in self.channels.iter().enumerate() {
            for (direction, (from, to, rate)) in [
                (edge.from, edge.to, &edge.forward),
                (edge.to, edge.from, &edge.reverse),
            ]
            .into_iter()
            .enumerate()
            {
                let tilted_rate = match jump_tilt {
                    Some((field, increments)) if !rate.is_zero() => {
                        rate * exponential(field * &increments[channel][direction])
                    }
                    _ => rate.clone(),
                };
                entries.entry((from, to)).or_default().push(tilted_rate);
                entries.entry((from, from)).or_default().push(-rate);
            }
        }
        if let Some((field, weights)) = sojourn_tilt {
            for (state, weight) in weights.iter().enumerate() {
                entries
                    .entry((state, state))
                    .or_default()
                    .push(field * weight);
            }
        }
        Ok(SymbolicExprMatrix::from_triplets(
            self.states,
            self.states,
            entries
                .into_iter()
                .map(|((row, col), terms)| (row, col, Expr::add(terms))),
        )?)
    }

    fn on_chain_domain(&self, value: Expr) -> Expr {
        value.with_conditions(self.rate_conditions.iter().cloned())
    }

    /// Tests channel-level reversibility on the full support, requiring every
    /// channel to be bidirectional and using Kolmogorov’s fundamental-cycle
    /// criterion. Opposite currents on parallel channels do not count as
    /// detailed balance, even if they cancel in the aggregate state generator.
    /// Returns `Undetermined` when bounded exact normalization cannot decide.
    pub fn detailed_balance(&self) -> DetailedBalance {
        if self.first_irreversible_channel().is_some() {
            return DetailedBalance::Violated;
        }
        let mut result = DetailedBalance::Satisfied;
        for cycle in self.cycle_basis() {
            let (forward, reverse) = self.cycle_rate_products(&cycle);
            let difference = forward - reverse;
            let exact = difference.as_rational().cloned().or_else(|| {
                expand_polynomial_preserving_domain(&difference, TransformLimits::default())
                    .ok()?
                    .as_rational()
                    .cloned()
            });
            match exact {
                Some(value) if !num_traits::Zero::is_zero(&value) => {
                    return DetailedBalance::Violated;
                }
                Some(_) => {}
                None => result = DetailedBalance::Undetermined,
            }
        }
        result
    }

    /// Deterministic cycle basis of the underlying channel multigraph. A
    /// breadth-first tree rooted at state 0 breaks ties by input channel order.
    pub fn cycle_basis(&self) -> Vec<FundamentalCycle> {
        let (parents, tree_channels) = self.spanning_tree();
        self.channels
            .iter()
            .enumerate()
            .filter(|(index, _)| !tree_channels[*index])
            .map(|(channel, edge)| {
                let mut toward_from = path_to_root(edge.to, &parents);
                let mut toward_to = path_to_root(edge.from, &parents);
                while toward_from
                    .last()
                    .zip(toward_to.last())
                    .is_some_and(|(a, b)| a == b)
                {
                    toward_from.pop();
                    toward_to.pop();
                }
                let steps = std::iter::once(CycleStep {
                    channel,
                    forward: true,
                })
                .chain(toward_from)
                .chain(toward_to.into_iter().rev().map(CycleStep::reversed))
                .collect();
                FundamentalCycle { steps }
            })
            .collect()
    }

    /// One stationary current/affinity pair per fundamental cycle. Their
    /// contributions sum to the stationary entropy production. The currents
    /// are the coefficients of the stationary flow in this oriented basis.
    ///
    /// # Errors
    /// Rejects one-way channels, for which the finite-affinity decomposition
    /// does not apply, and propagates exact expression errors.
    pub fn schnakenberg(&self) -> Result<Vec<SchnakenbergTerm>, MarkovError> {
        self.require_reversible_support()?;
        let law = self.stationary_distribution()?;
        self.cycle_basis()
            .into_iter()
            .map(|cycle| {
                let (forward, reverse) = self.cycle_rate_products(&cycle);
                let chord = &self.channels[cycle.steps[0].channel];
                let current = &law[chord.from] * &chord.forward - &law[chord.to] * &chord.reverse;
                let affinity = self.on_chain_domain(log_positive(forward.div(&reverse)?));
                Ok(SchnakenbergTerm {
                    cycle,
                    current,
                    affinity,
                })
            })
            .collect()
    }

    /// Instantaneous entropy rates for a strictly positive normalized law.
    /// A symbolic law carries positivity and normalization conditions.
    ///
    /// # Errors
    /// Rejects invalid probability counts/values, definitely unnormalized laws,
    /// and one-way channels. Propagates exact expression errors.
    pub fn entropy_production(
        &self,
        probabilities: &[Expr],
    ) -> Result<EntropyProduction, MarkovError> {
        self.require_reversible_support()?;
        let law = self.guard_probabilities(probabilities)?;
        let stationary = self.stationary_distribution()?;
        let mut total = Vec::new();
        let mut system = Vec::new();
        let mut medium = Vec::new();
        let mut adiabatic = Vec::new();
        let mut nonadiabatic = Vec::new();
        for edge in &self.channels {
            let (p, q) = (&law[edge.from], &law[edge.to]);
            let (ps, qs) = (&stationary[edge.from], &stationary[edge.to]);
            let forward = p * &edge.forward;
            let reverse = q * &edge.reverse;
            let current = &forward - &reverse;
            total.push(&current * log_positive(forward.div(&reverse)?));
            system.push(&current * log_positive(p.div(q)?));
            medium.push(&current * log_positive(edge.forward.div(&edge.reverse)?));
            adiabatic
                .push(&current * log_positive((ps * &edge.forward).div(&(qs * &edge.reverse))?));
            nonadiabatic.push(&current * log_positive((p * qs).div(&(q * ps))?));
        }
        let finish = |terms| {
            self.on_chain_domain(Expr::add(terms)).with_conditions(
                law.iter()
                    .flat_map(|p| p.domain_conditions().iter().cloned()),
            )
        };
        Ok(EntropyProduction {
            total: finish(total),
            system: finish(system),
            medium: finish(medium),
            adiabatic: finish(adiabatic),
            nonadiabatic: finish(nonadiabatic),
        })
    }

    /// Stationary entropy rates: production is entirely medium (and adiabatic).
    ///
    /// # Errors
    /// Rejects one-way channels and propagates exact expression errors.
    pub fn stationary_entropy_production(&self) -> Result<EntropyProduction, MarkovError> {
        let total = self.on_chain_domain(Expr::add(
            self.schnakenberg()?
                .iter()
                .map(SchnakenbergTerm::contribution),
        ));
        let zero = self.on_chain_domain(Expr::integer(0));
        Ok(EntropyProduction {
            total: total.clone(),
            system: zero.clone(),
            medium: total.clone(),
            adiabatic: total,
            nonadiabatic: zero,
        })
    }

    fn spanning_tree(&self) -> (Vec<Option<Parent>>, Vec<bool>) {
        let mut adjacency = vec![Vec::new(); self.states];
        for (channel, edge) in self.channels.iter().enumerate() {
            adjacency[edge.from].push((
                edge.to,
                CycleStep {
                    channel,
                    forward: true,
                },
            ));
            adjacency[edge.to].push((
                edge.from,
                CycleStep {
                    channel,
                    forward: false,
                },
            ));
        }
        let mut parents = vec![None; self.states];
        let mut tree_channels = vec![false; self.channels.len()];
        let mut pending = VecDeque::from([0]);
        while let Some(state) = pending.pop_front() {
            for &(next, outward) in &adjacency[state] {
                if next != 0 && parents[next].is_none() {
                    parents[next] = Some(Parent {
                        state,
                        step: outward.reversed(),
                    });
                    tree_channels[outward.channel] = true;
                    pending.push_back(next);
                }
            }
        }
        (parents, tree_channels)
    }

    fn cycle_rate_products(&self, cycle: &FundamentalCycle) -> (Expr, Expr) {
        let (forward, reverse): (Vec<_>, Vec<_>) = cycle
            .steps
            .iter()
            .map(|step| {
                let (forward, reverse) = self.channels[step.channel].rates();
                if step.forward {
                    (forward.clone(), reverse.clone())
                } else {
                    (reverse.clone(), forward.clone())
                }
            })
            .unzip();
        (Expr::mul(forward), Expr::mul(reverse))
    }

    fn first_irreversible_channel(&self) -> Option<usize> {
        self.channels
            .iter()
            .position(|edge| edge.forward.is_zero() || edge.reverse.is_zero())
    }

    fn require_reversible_support(&self) -> Result<(), MarkovError> {
        if let Some(channel) = self.first_irreversible_channel() {
            return Err(MarkovError::IrreversibleChannel { channel });
        }
        Ok(())
    }

    fn guard_probabilities(&self, probabilities: &[Expr]) -> Result<Vec<Expr>, MarkovError> {
        check_length("state probabilities", self.states, probabilities.len())?;
        let mut law: Vec<_> = probabilities
            .iter()
            .enumerate()
            .map(|(state, value)| {
                if value
                    .as_rational()
                    .is_some_and(|value| !value.is_positive())
                {
                    Err(MarkovError::NonPositiveProbability { state })
                } else {
                    Ok(positive_guard(value.clone()))
                }
            })
            .collect::<Result<_, _>>()?;
        let total = Expr::add(law.iter().cloned());
        match total.as_rational() {
            Some(value) if !num_traits::One::is_one(value) => {
                return Err(MarkovError::UnnormalizedProbabilities);
            }
            Some(_) => {}
            None => {
                let normalization =
                    DomainCondition::predicate(NORMALIZED_PROBABILITIES_DOMAIN_PREDICATE, [total]);
                for value in &mut law {
                    *value = value.with_domain_condition(normalization.clone());
                }
            }
        }
        Ok(law)
    }
}

fn closed_class(states: usize, channels: &[JumpChannel]) -> Option<Vec<usize>> {
    let mut outgoing = vec![Vec::new(); states];
    let mut incoming = vec![Vec::new(); states];
    for edge in channels {
        for (from, to, rate) in [
            (edge.from, edge.to, &edge.forward),
            (edge.to, edge.from, &edge.reverse),
        ] {
            if !rate.is_zero() {
                outgoing[from].push(to);
                incoming[to].push(from);
            }
        }
    }
    // The last root in a reversed DFS forest reaches all states iff a unique
    // sink component exists in the original graph. Its forward reach is that class.
    let mut seen = vec![false; states];
    let mut pending = Vec::new();
    let mut root = 0;
    for state in 0..states {
        if !seen[state] {
            mark_reachable(&incoming, state, &mut seen, &mut pending);
            root = state;
        }
    }
    seen.fill(false);
    mark_reachable(&incoming, root, &mut seen, &mut pending);
    if !seen.iter().all(|&visited| visited) {
        return None;
    }
    seen.fill(false);
    mark_reachable(&outgoing, root, &mut seen, &mut pending);
    Some(
        seen.iter()
            .enumerate()
            .filter_map(|(i, &in_class)| in_class.then_some(i))
            .collect(),
    )
}

fn mark_reachable(
    adjacency: &[Vec<usize>],
    start: usize,
    seen: &mut [bool],
    pending: &mut Vec<usize>,
) {
    pending.push(start);
    seen[start] = true;
    while let Some(state) = pending.pop() {
        for &neighbor in &adjacency[state] {
            if !seen[neighbor] {
                seen[neighbor] = true;
                pending.push(neighbor);
            }
        }
    }
}

fn solve_balance<T: Clone, C: MatrixField<T>>(
    field: &C,
    n: usize,
    entries: Vec<T>,
) -> Result<DenseMatrix<T>, MarkovError>
where
    MarkovError: From<FieldError<C::Error>>,
{
    let matrix = DenseMatrix::new(n, n, entries)?;
    let rhs = DenseMatrix::from_fn(n, 1, |i, _| if i == 0 { field.one() } else { field.zero() })?;
    field.solve(&matrix, &rhs)?.ok_or(MarkovError::Reducible)
}

fn check_length(kind: &'static str, expected: usize, actual: usize) -> Result<(), MarkovError> {
    if expected != actual {
        return Err(MarkovError::WrongLength {
            kind,
            expected,
            actual,
        });
    }
    Ok(())
}

fn positive_guard(value: Expr) -> Expr {
    if value.as_rational().is_some() {
        value
    } else {
        value.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [value.clone()],
        ))
    }
}

fn exponential(argument: Expr) -> Expr {
    let conditions = || argument.domain_conditions().iter().cloned();
    if argument.is_zero() {
        Expr::integer(1).with_conditions(conditions())
    } else if let ExprView::Function {
        function,
        args: [value],
    } = argument.view()
        && function.name() == "log"
        && value.as_rational().is_some_and(Signed::is_positive)
    {
        value.with_conditions(conditions())
    } else {
        Expr::apply("exp", [argument])
    }
}

fn log_positive(argument: Expr) -> Expr {
    if argument.as_rational().is_some_and(num_traits::One::is_one) {
        Expr::integer(0).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        Expr::apply("log", [positive_guard(argument)])
    }
}

#[derive(Clone, Copy)]
struct Parent {
    state: usize,
    step: CycleStep,
}

fn path_to_root(mut state: usize, parents: &[Option<Parent>]) -> Vec<CycleStep> {
    let mut path = Vec::new();
    while let Some(parent) = parents[state] {
        path.push(parent.step);
        state = parent.state;
    }
    path
}

#[cfg(test)]
mod tests {
    use symrs_core::Expr;

    use super::*;

    #[test]
    fn one_way_stationary_law_and_generator_are_exact() -> Result<(), MarkovError> {
        let chain = chain(3, &[(0, 1, 2, 0), (1, 2, 3, 0), (2, 0, 5, 0)])?;
        let law = chain.stationary_distribution()?;
        assert_eq!(law, [rational(15, 31), rational(10, 31), rational(6, 31)]);
        assert_stationarity(&chain, &law)?;
        assert_eq!(chain.detailed_balance(), DetailedBalance::Violated);
        assert!(matches!(
            chain.schnakenberg(),
            Err(MarkovError::IrreversibleChannel { channel: 0 })
        ));
        assert!(matches!(
            chain.entropy_production(&law),
            Err(MarkovError::IrreversibleChannel { channel: 0 })
        ));
        Ok(())
    }

    #[test]
    fn unique_closed_class_supports_exact_absorption_and_transient_states()
    -> Result<(), MarkovError> {
        let absorbing = chain(2, &[(0, 1, 1, 0)])?;
        let law = absorbing.stationary_distribution()?;
        assert_eq!(law, [int(0), int(1)]);
        assert_stationarity(&absorbing, &law)?;
        let recurrent_pair = chain(4, &[(0, 2, 1, 0), (2, 3, 5, 0), (1, 3, 2, 3)])?;
        let law = recurrent_pair.stationary_distribution()?;
        assert_eq!(law, [int(0), rational(3, 5), int(0), rational(2, 5)]);
        assert_stationarity(&recurrent_pair, &law)?;
        let rate = Expr::symbol("a");
        let channel = JumpChannel::new(0, 1, rate.clone(), int(0))?;
        let symbolic = MarkovChain::new(2, vec![channel])?;
        let law = symbolic.stationary_distribution()?;
        let positive = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [rate]);
        assert_eq!(
            law,
            [
                int(0).with_domain_condition(positive.clone()),
                int(1).with_domain_condition(positive)
            ]
        );
        Ok(())
    }

    #[test]
    fn expanded_cycle_products_are_compared_exactly_on_the_rate_domain() -> Result<(), MarkovError>
    {
        let a = Expr::symbol("a");
        let expanded = a.pow_i64(2)? + 2 * &a + 1;
        let factor = a + 1;
        let balanced = MarkovRing::new(vec![
            [factor.clone(), int(1)],
            [factor.clone(), expanded.clone()],
        ])?;
        assert_eq!(
            balanced.chain().detailed_balance(),
            DetailedBalance::Satisfied
        );
        let unequal = MarkovRing::new(vec![[factor.clone(), int(1)], [factor, expanded + 1]])?;
        assert_eq!(
            unequal.chain().detailed_balance(),
            DetailedBalance::Violated
        );
        Ok(())
    }

    #[test]
    fn exact_logarithmic_counting_field_retains_its_domain() -> Result<(), MarkovError> {
        let ring = ring(&[(3, 1); 3])?;
        let field = Expr::apply("log", [int(8)]);
        assert_spectral_value(&ring.scgf(&field)?, &rational(5, 2))?;
        let condition = DomainCondition::NonZero(Expr::symbol("a"));
        let guarded = field.with_domain_condition(condition);
        let RingSpectralValue::LargestRealRoot(root) = ring.scgf(&guarded)? else {
            unreachable!("a three-state ring returns a cubic root");
        };
        assert!(matches!(
            root.isolate(),
            Err(MarkovError::NonRationalPolynomial)
        ));
        Ok(())
    }

    #[test]
    fn symbolic_gth_satisfies_normalization_and_every_balance_equation()
    -> Result<(), Box<dyn std::error::Error>> {
        use symrs_algebra::RationalFunction;

        let ring = MarkovRing::new(vec![
            [Expr::symbol("u0"), Expr::symbol("w0")],
            [Expr::symbol("u1"), Expr::symbol("w1")],
            [Expr::symbol("u2"), Expr::symbol("w2")],
        ])?;
        let chain = ring.chain();
        let law = chain.stationary_distribution()?;
        let q = chain.generator()?;
        let normalization = Expr::add(law.iter().cloned()) - 1;
        assert!(RationalFunction::from_expr_algebraic(&normalization)?.is_zero());
        for i in 0..chain.states() {
            let terms = law
                .iter()
                .enumerate()
                .map(|(j, p)| q.entry(j, i).map(|rate| p * rate))
                .collect::<Result<Vec<_>, _>>()?;
            assert!(RationalFunction::from_expr_algebraic(&Expr::add(terms))?.is_zero());
        }
        Ok(())
    }

    #[test]
    fn boundary_validation_and_single_state() -> Result<(), MarkovError> {
        assert!(matches!(chain(0, &[]), Err(MarkovError::EmptyChain)));
        assert!(matches!(
            chain(usize::MAX, &[]),
            Err(MarkovError::Reducible)
        ));
        assert!(matches!(
            chain(2, &[(0, 2, 1, 1)]),
            Err(MarkovError::InvalidState { .. })
        ));
        assert!(matches!(
            chain(2, &[(0, 0, 1, 1)]),
            Err(MarkovError::SelfJump)
        ));
        assert!(matches!(
            chain(2, &[(0, 1, 0, 0)]),
            Err(MarkovError::EmptyChannel)
        ));
        assert!(matches!(
            chain(2, &[(0, 1, 1, -1)]),
            Err(MarkovError::NegativeRate)
        ));
        assert!(matches!(
            chain(3, &[(0, 1, 1, 0), (0, 2, 1, 0)]),
            Err(MarkovError::Reducible)
        ));
        let chain = chain(1, &[])?;
        assert!(chain.cycle_basis().is_empty());
        assert_eq!(chain.detailed_balance(), DetailedBalance::Satisfied);
        assert_eq!(chain.stationary_distribution()?, [int(1)]);
        assert_eq!(chain.stationary_entropy_production()?.total(), &int(0));
        assert!(matches!(
            chain.entropy_production(&[int(2)]),
            Err(MarkovError::UnnormalizedProbabilities)
        ));
        assert!(matches!(
            chain.entropy_production(&[int(0)]),
            Err(MarkovError::NonPositiveProbability { .. })
        ));
        Ok(())
    }

    #[test]
    fn stationary_weights_distinguish_opaque_rates_from_user_symbols() -> Result<(), MarkovError> {
        let a = Expr::apply("rate", [Expr::symbol("x")]);
        let b = Expr::symbol("__symrs_atom_0");
        let channel = JumpChannel::new(0, 1, a.clone(), b.clone())?;
        let law = MarkovChain::new(2, vec![channel])?.stationary_distribution()?;
        let sum = &a + &b;
        assert_eq!(
            law[0].without_conditions(),
            b.div(&sum)?.without_conditions()
        );
        assert_eq!(
            law[1].without_conditions(),
            a.div(&sum)?.without_conditions()
        );
        Ok(())
    }

    #[test]
    fn symbolic_rates_carry_guards_without_guessing_detailed_balance() -> Result<(), MarkovError> {
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let single = JumpChannel::new(0, 1, a.clone(), b.clone())?;
        let opposite_rates = JumpChannel::new(1, 0, b.clone(), a.clone())?;
        let balanced = MarkovChain::new(2, vec![single.clone(), opposite_rates])?;
        assert_eq!(balanced.detailed_balance(), DetailedBalance::Satisfied);
        let condition = |rate| DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [rate]);
        let law = balanced.stationary_distribution()?;
        assert!(law[0].domain_conditions().contains(&condition(a.clone())));
        assert!(law[1].domain_conditions().contains(&condition(b)));
        let other = JumpChannel::new(1, 0, a, Expr::integer(1))?;
        let chain = MarkovChain::new(2, vec![single, other])?;
        assert_eq!(chain.detailed_balance(), DetailedBalance::Undetermined);
        let p = Expr::symbol("p");
        let q = Expr::symbol("q");
        let entropy = chain.entropy_production(&[p.clone(), q.clone()])?;
        for name in [
            REAL_POSITIVE_DOMAIN_PREDICATE,
            NORMALIZED_PROBABILITIES_DOMAIN_PREDICATE,
        ] {
            assert!(entropy.total().domain_conditions().iter().any(|c| matches!(c, DomainCondition::Predicate { name: found, .. } if found.as_ref() == name)));
        }
        Ok(())
    }

    #[test]
    fn cycle_currents_reconstruct_each_stationary_channel_flow() -> Result<(), MarkovError> {
        let chain = chain(
            5,
            &[
                (0, 1, 2, 1),
                (2, 0, 5, 3),
                (2, 3, 7, 2),
                (3, 4, 3, 2),
                (1, 4, 2, 3),
                (3, 1, 4, 1),
                (0, 1, 2, 2),
                (3, 4, 1, 4),
            ],
        )?;
        let law = chain.stationary_distribution()?;
        assert_stationarity(&chain, &law)?;
        let terms = chain.schnakenberg()?;
        assert_eq!(terms.len(), chain.channels().len() + 1 - chain.states());
        let mut reconstructed = vec![int(0); chain.channels().len()];
        for term in &terms {
            let mut vertices = Vec::new();
            let mut ratio = int(1);
            for step in term.cycle().steps() {
                let channel = &chain.channels()[step.channel()];
                let (mut from, mut to) = channel.endpoints();
                let (mut forward, mut reverse) = channel.rates();
                let direction = if step.is_forward() {
                    1
                } else {
                    std::mem::swap(&mut from, &mut to);
                    std::mem::swap(&mut forward, &mut reverse);
                    -1
                };
                if let Some(&vertex) = vertices.last() {
                    assert_eq!(vertex, from);
                } else {
                    vertices.push(from);
                }
                vertices.push(to);
                ratio *= forward.div(reverse)?;
                reconstructed[step.channel()] =
                    &reconstructed[step.channel()] + direction * term.current();
            }
            assert_eq!(vertices.first(), vertices.last());
            assert_eq!(term.affinity(), &log_positive(ratio));
        }
        for (edge, current) in chain.channels().iter().zip(reconstructed) {
            let (from, to) = edge.endpoints();
            let (forward, reverse) = edge.rates();
            assert_eq!(&law[from] * forward - &law[to] * reverse, current);
        }
        Ok(())
    }

    #[test]
    fn stationary_parallel_cycle_has_positive_entropy_despite_aggregate_balance()
    -> Result<(), MarkovError> {
        let ring = ring(&[(3, 1), (2, 1)])?;
        let network = ring.chain();
        let law = network.stationary_distribution()?;
        assert_eq!(law, [rational(3, 7), rational(4, 7)]);
        let generator = network.generator()?;
        assert_eq!(
            &law[0] * generator.entry(0, 1)?,
            &law[1] * generator.entry(1, 0)?
        );
        assert_eq!(network.detailed_balance(), DetailedBalance::Violated);
        let entropy = network.stationary_entropy_production()?;
        let expected = rational(5, 7) * Expr::apply("log", [int(6)]);
        assert_eq!(entropy.total(), &expected);
        assert_eq!(entropy.medium(), &expected);
        assert_eq!(entropy.adiabatic(), &expected);
        assert_eq!(entropy.nonadiabatic(), &int(0));
        assert_eq!(entropy.system(), &int(0));
        Ok(())
    }

    #[test]
    fn relaxation_entropy_has_no_housekeeping_component() -> Result<(), MarkovError> {
        let chain = chain(2, &[(0, 1, 2, 1)])?;
        let entropy = chain.entropy_production(&[rational(1, 2), rational(1, 2)])?;
        let expected = rational(1, 2) * Expr::apply("log", [int(2)]);
        assert_eq!(entropy.total(), &expected);
        assert_eq!(entropy.medium(), &expected);
        assert_eq!(entropy.nonadiabatic(), &expected);
        assert_eq!(entropy.adiabatic(), &int(0));
        assert_eq!(entropy.system(), &int(0));
        Ok(())
    }

    #[test]
    fn general_tilt_handles_jump_and_sojourn_weights_without_tilting_escape()
    -> Result<(), MarkovError> {
        let ring = ring(&[(3, 1), (2, 1)])?;
        let chain = ring.chain();
        let z = Expr::symbol("z");
        let increments = [[int(1), int(2)], [int(-1), int(0)]];
        let sojourn = [int(0), int(5)];
        let tilted = chain.tilted_generator(&z, &increments, Some(&sojourn))?;
        assert_eq!(tilted.entry(0, 1)?, 3 * Expr::apply("exp", [z.clone()]) + 1);
        assert_eq!(
            tilted.entry(1, 0)?,
            Expr::apply("exp", [2 * &z]) + 2 * Expr::apply("exp", [-&z])
        );
        assert_eq!(tilted.entry(0, 0)?, int(-4));
        assert_eq!(tilted.entry(1, 1)?, 5 * z - 3);
        assert_eq!(
            chain.tilted_generator(&int(0), &increments, Some(&sojourn))?,
            chain.generator()?
        );
        assert!(matches!(
            chain.tilted_generator(&int(0), &[], None),
            Err(MarkovError::WrongLength { .. })
        ));
        Ok(())
    }

    #[test]
    fn tilted_ring_polynomial_matches_an_independent_determinant_and_gc_reflection()
    -> Result<(), MarkovError> {
        for ring in [ring(&[(3, 1), (2, 4)])?, ring(&[(2, 3), (5, 7), (11, 13)])?] {
            let n = ring.chain().states();
            let x = rational(2, 3);
            let reflected = ring.reflected_fugacity(&x)?;
            let coefficients = ring.characteristic_polynomial(&x)?;
            assert_eq!(coefficients, ring.characteristic_polynomial(&reflected)?);
            assert_eq!(
                ring.scgf_at_fugacity(&x)?,
                ring.scgf_at_fugacity(&reflected)?
            );
            let mut matrix = vec![vec![int(0); n]; n];
            for (index, edge) in ring.chain().channels().iter().enumerate() {
                let (from, to) = edge.endpoints();
                let (u, w) = edge.rates();
                let (u_tilted, w_tilted) = if index == 0 {
                    (u * &x, w.div(&x)?)
                } else {
                    (u.clone(), w.clone())
                };
                matrix[from][to] = &matrix[from][to] - u_tilted;
                matrix[to][from] = &matrix[to][from] - w_tilted;
                matrix[from][from] = &matrix[from][from] + u;
                matrix[to][to] = &matrix[to][to] + w;
            }
            for shifted in 0..=n {
                let z = Expr::integer(shifted);
                let eval = coefficients
                    .iter()
                    .rev()
                    .fold(int(0), |sum, term| sum * &z + term);
                let mut shifted_matrix = matrix.clone();
                for (i, row) in shifted_matrix.iter_mut().enumerate() {
                    row[i] = &row[i] + &z;
                }
                assert_eq!(determinant(&shifted_matrix), eval);
            }
        }
        Ok(())
    }

    #[test]
    fn exact_scgf_and_rate_match_uniform_ring_oracle_for_both_sizes() -> Result<(), MarkovError> {
        for n in [2, 3] {
            let ring = ring(&vec![(3, 1); n as usize])?;
            let x = Expr::pow(int(2), n)?;
            let ell = rational(5, 2);
            assert_spectral_value(&ring.scgf_at_fugacity(&x)?, &ell)?;
            let j = rational(11, 2 * n);
            let plus = ring.legendre_rate(&j)?;
            let minus = ring.legendre_rate(&(-&j))?;
            assert_spectral_value(plus.saddle_scgf(), &ell)?;
            assert_eq!(plus.saddle_scgf(), minus.saddle_scgf());
            assert_eq!(plus.fugacity_expression(&ell)?, x);
            let x_minus = ring.reflected_fugacity(&x)?;
            assert_eq!(minus.fugacity_expression(&ell)?, x_minus);
            let positive_rate = &j * Expr::apply("log", [x]) - &ell;
            assert_eq!(plus.rate_expression(&ell)?, positive_rate);
            assert_eq!(
                minus.rate_expression(&ell)?,
                -&j * Expr::apply("log", [x_minus]) - &ell
            );
            let typical = ring.legendre_rate(&rational(2, n))?;
            assert_spectral_value(typical.saddle_scgf(), &int(0))?;
            assert_eq!(typical.fugacity_expression(&int(0))?, int(1));
            assert_eq!(typical.rate_expression(&int(0))?, int(0));
            if n == 2 {
                assert_eq!(plus.closed_form()?, Some(positive_rate));
            } else {
                assert_eq!(plus.closed_form()?, None);
            }
        }
        Ok(())
    }

    fn assert_spectral_value(
        value: &RingSpectralValue,
        expected: &Expr,
    ) -> Result<(), MarkovError> {
        match value {
            RingSpectralValue::ClosedForm(expr) => assert_eq!(expr, expected),
            RingSpectralValue::LargestRealRoot(root) => {
                let isolated = root.isolate()?;
                isolated.verify_certificate()?;
                let expected = symrs::math::solving::real_algebraic::RealAlgebraic::from_rational(
                    expected.as_rational().expect("rational fixture").clone(),
                )?;
                assert!(isolated.equals(&expected)?);
            }
        }
        Ok(())
    }

    fn assert_stationarity(chain: &MarkovChain, law: &[Expr]) -> Result<(), MarkovError> {
        let q = chain.generator()?;
        assert_eq!(Expr::add(law.iter().cloned()), int(1));
        for i in 0..chain.states() {
            let row: Vec<_> = (0..chain.states())
                .map(|j| q.entry(i, j))
                .collect::<Result<_, _>>()?;
            let column: Vec<_> = (0..chain.states())
                .map(|j| q.entry(j, i))
                .collect::<Result<_, _>>()?;
            assert_eq!(Expr::add(row), int(0));
            assert_eq!(
                Expr::add(law.iter().zip(column).map(|(p, q)| p * q)),
                int(0)
            );
        }
        Ok(())
    }

    fn determinant(m: &[Vec<Expr>]) -> Expr {
        if m.len() == 2 {
            return &m[0][0] * &m[1][1] - &m[0][1] * &m[1][0];
        }
        Expr::add((0..3).map(|j| {
            let k = (j + 1) % 3;
            let l = (j + 2) % 3;
            &m[0][j] * (&m[1][k] * &m[2][l] - &m[1][l] * &m[2][k])
        }))
    }

    fn int(value: i64) -> Expr {
        Expr::integer(value)
    }

    fn rational(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).expect("nonzero fixture denominator")
    }

    fn chain(
        states: usize,
        channels: &[(usize, usize, i64, i64)],
    ) -> Result<MarkovChain, MarkovError> {
        let channels = channels
            .iter()
            .map(|&(from, to, u, w)| JumpChannel::new(from, to, int(u), int(w)))
            .collect::<Result<_, _>>()?;
        MarkovChain::new(states, channels)
    }

    fn ring(rates: &[(i64, i64)]) -> Result<MarkovRing, MarkovError> {
        MarkovRing::new(rates.iter().map(|&(u, w)| [int(u), int(w)]).collect())
    }
}
