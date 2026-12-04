//! Fundamental cycles, balance, and finite channel-resolved entropy production.

use std::collections::VecDeque;

use num_traits::Signed;
use symrs_core::{DomainCondition, Expr};

use super::{MarkovChain, MarkovError, check_length, log_positive, positive_guard};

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

impl MarkovChain {
    /// Tests Kolmogorov’s criterion using fundamental-cycle products. In
    /// particular, opposite currents on parallel channels do not count as
    /// detailed balance, even if they cancel in the aggregate state generator.
    /// Returns `Undetermined` if a symbolic product equality is not decided by
    /// exact expression normalization.
    pub fn detailed_balance(&self) -> DetailedBalance {
        if self.first_irreversible_channel().is_some() {
            return DetailedBalance::Violated;
        }
        let mut result = DetailedBalance::Satisfied;
        for cycle in self.cycle_basis() {
            let (forward, reverse) = self.cycle_rate_products(&cycle);
            let difference = forward - reverse;
            match difference.as_rational() {
                Some(value) if !num_traits::Zero::is_zero(value) => {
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
