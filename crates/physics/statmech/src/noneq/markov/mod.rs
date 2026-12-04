//! Exact continuous-time finite-state chains and channel-resolved stochastic thermodynamics.
//! Generators act on column observables (rows index the source state).

mod ring;
mod thermodynamics;

use std::collections::BTreeMap;

use num_traits::Signed;
use symrs::math::solving::real_algebraic::RealAlgebraicError;
use symrs::{REAL_POSITIVE_DOMAIN_PREDICATE, SymbolicExprMatrix, SymbolicMatrixError};
use symrs_core::{DomainCondition, Expr, ExprError};
use thiserror::Error;

pub use ring::{LargestRealRoot, MarkovRing, RingRate, RingSpectralValue};
pub use thermodynamics::{
    CycleStep, DetailedBalance, EntropyProduction, FundamentalCycle,
    NORMALIZED_PROBABILITIES_DOMAIN_PREDICATE, SchnakenbergTerm,
};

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
    #[error("positive-rate jumps must form a strongly connected graph")]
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

/// A finite irreducible continuous-time chain with an explicit channel for each mechanism.
#[derive(Clone, Debug)]
pub struct MarkovChain {
    states: usize,
    channels: Vec<JumpChannel>,
    rate_conditions: Vec<DomainCondition>,
}

impl MarkovChain {
    /// Validates state indices and irreducibility on the positive-rate support.
    /// A single state with no channels is allowed.
    ///
    /// # Errors
    /// Rejects an empty state space, an out-of-range endpoint, or a reducible graph.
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
        if channels.len() < states - 1 || !strongly_connected(states, &channels) {
            return Err(MarkovError::Reducible);
        }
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

    /// Unique stationary row law, in state order. Uses subtraction-free GTH
    /// elimination (cubic arithmetic and quadratic storage in the number of states).
    ///
    /// # Errors
    /// Propagates exact expression errors. Elimination pivots and normalization
    /// are strictly positive on the chain domain, by irreducibility.
    pub fn stationary_distribution(&self) -> Result<Vec<Expr>, MarkovError> {
        let mut rates = vec![vec![Expr::integer(0); self.states]; self.states];
        for edge in &self.channels {
            rates[edge.from][edge.to] = &rates[edge.from][edge.to] + &edge.forward;
            rates[edge.to][edge.from] = &rates[edge.to][edge.from] + &edge.reverse;
        }
        let inverse_exits = eliminate_states(&mut rates)?;
        let mut law = vec![Expr::integer(1); self.states];
        for (k, inverse) in inverse_exits.iter().enumerate().skip(1) {
            law[k] = inverse * Expr::add((0..k).map(|i| &law[i] * &rates[i][k]));
        }
        let inverse_total = Expr::add(law.iter().cloned()).pow_i64(-1)?;
        Ok(law
            .iter()
            .map(|weight| self.on_chain_domain(weight * &inverse_total))
            .collect())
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
}

fn strongly_connected(states: usize, channels: &[JumpChannel]) -> bool {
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
    [&outgoing, &incoming].into_iter().all(|adjacency| {
        let mut seen = vec![false; states];
        let mut pending = vec![0];
        seen[0] = true;
        while let Some(state) = pending.pop() {
            for &neighbor in &adjacency[state] {
                if !seen[neighbor] {
                    seen[neighbor] = true;
                    pending.push(neighbor);
                }
            }
        }
        seen.into_iter().all(|value| value)
    })
}

fn eliminate_states(rates: &mut [Vec<Expr>]) -> Result<Vec<Expr>, ExprError> {
    let mut inverse_exits = vec![Expr::integer(0); rates.len()];
    for k in (1..rates.len()).rev() {
        let pivot_inverse = Expr::add(rates[k][..k].iter().cloned()).pow_i64(-1)?;
        let (remaining, eliminated) = rates.split_at_mut(k);
        for (i, row) in remaining.iter_mut().enumerate() {
            let via_k = &row[k] * &pivot_inverse;
            for (j, (entry, redirect)) in row[..k].iter_mut().zip(&eliminated[0][..k]).enumerate() {
                if i != j {
                    *entry = &*entry + &via_k * redirect;
                }
            }
        }
        inverse_exits[k] = pivot_inverse;
    }
    Ok(inverse_exits)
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
    if argument.is_zero() {
        Expr::integer(1).with_conditions(argument.domain_conditions().iter().cloned())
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

#[cfg(test)]
mod tests;
