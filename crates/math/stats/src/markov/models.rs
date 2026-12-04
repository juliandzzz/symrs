//! Birth–death models, Poisson arrivals, and stationary queues.

use symrs::SymbolicExprMatrix;
use symrs_core::Expr;

use super::error::MarkovError;
use crate::expressions::{
    add, bounded_count, complement, div, int, mul, neg, nonnegative, one, positive, pow, sub, zero,
};

/// A pure-birth process on the nonnegative integers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PoissonProcess {
    rate: Expr,
}

impl PoissonProcess {
    /// Creates a process with a nonnegative arrival rate.
    pub fn new(rate: Expr) -> Result<Self, MarkovError> {
        Ok(Self {
            rate: nonnegative(rate, "Poisson process rate must be nonnegative")?,
        })
    }

    /// Entry of the infinite generator: jump from `i` to `i+1` at the arrival rate.
    pub fn generator_entry(&self, from: u64, to: u64) -> Expr {
        match to.checked_sub(from) {
            Some(0) => neg(self.rate.clone()),
            Some(1) => self.rate.clone(),
            _ => zero().with_conditions(self.rate.domain_conditions().iter().cloned()),
        }
    }

    /// Finite generator on `0..=last_state`, stopped at the last state.
    pub fn stopped_generator(&self, last_state: usize) -> Result<SymbolicExprMatrix, MarkovError> {
        let states =
            last_state
                .checked_add(1)
                .ok_or(symrs::SymbolicMatrixError::DimensionOverflow {
                    rows: last_state,
                    columns: last_state,
                })?;
        let entries = (0..last_state)
            .flat_map(|i| {
                [
                    (i, i, neg(self.rate.clone())),
                    (i, i + 1, self.rate.clone()),
                ]
            })
            .chain([(
                last_state,
                last_state,
                zero().with_conditions(self.rate.domain_conditions().iter().cloned()),
            )]);
        Ok(SymbolicExprMatrix::from_triplets(states, states, entries)?)
    }
}

/// A stable M/M/c queue with infinite waiting room and identical servers.
/// This includes M/M/1 when constructed with `servers = 1`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MmQueue {
    arrival: Expr,
    service: Expr,
    spare_capacity: Expr,
    utilization: Expr,
    weights: Vec<Expr>,
    waiting_weight: Expr,
    normalizer: Expr,
}

/// Stationary Little’s law quantities for an M/M/c queue.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QueueMetrics {
    /// Mean number in the system (L).
    pub mean_system_size: Expr,
    /// Mean number waiting for service (Lq).
    pub mean_queue_size: Expr,
    /// Mean total time in the system (W).
    pub mean_system_time: Expr,
    /// Mean delay before service (Wq).
    pub mean_waiting_time: Expr,
}

impl MmQueue {
    /// Constructs the stationary queue at `0 <= arrival < servers * service`.
    pub fn new(servers: u64, arrival: Expr, service: Expr) -> Result<Self, MarkovError> {
        bounded_count(servers)?;
        if servers == 0 {
            return Err(crate::ProbabilityError::InvalidParameter(
                "a queue requires at least one server",
            )
            .into());
        }
        let arrival = nonnegative(arrival, "arrival rate must be nonnegative")?;
        let service = positive(service, "service rate must be positive")?;
        let capacity = mul([int(servers), service.clone()]);
        let spare_capacity = positive(
            sub(capacity.clone(), arrival.clone()),
            "arrival rate must be less than total service capacity",
        )?;
        let utilization = div(arrival.clone(), capacity);
        let load = div(arrival.clone(), service.clone());
        let weights = offered_load_weights(servers, &load).collect::<Vec<_>>();
        let (full, available) = weights
            .split_last()
            .expect("there is a weight at state zero");
        let waiting_weight = div(full.clone(), complement(utilization.clone()))
            .with_conditions(spare_capacity.domain_conditions().iter().cloned());
        let normalizer = add(available.iter().cloned().chain([waiting_weight.clone()]));
        Ok(Self {
            arrival,
            service,
            spare_capacity,
            utilization,
            weights,
            waiting_weight,
            normalizer,
        })
    }

    /// Stationary probability of `customers` customers in the system.
    pub fn stationary_probability(&self, customers: u64) -> Result<Expr, MarkovError> {
        let servers = (self.weights.len() - 1) as u64;
        let tail_count = customers.saturating_sub(servers);
        bounded_count(tail_count)?;
        let weight = self.weights[customers.min(servers) as usize].clone();
        let tail = pow(self.utilization.clone(), tail_count);
        Ok(div(mul([weight, tail]), self.normalizer.clone()))
    }

    /// Erlang-C probability of a positive wait for an arrival.
    pub fn erlang_c(&self) -> Expr {
        div(self.waiting_weight.clone(), self.normalizer.clone())
    }

    /// Time and occupancy means; time means at zero traffic use their continuous extension.
    pub fn metrics(&self) -> QueueMetrics {
        let mean_waiting_time = div(self.erlang_c(), self.spare_capacity.clone());
        let mean_system_time = add([mean_waiting_time.clone(), div(one(), self.service.clone())]);
        QueueMetrics {
            mean_system_size: mul([self.arrival.clone(), mean_system_time.clone()]),
            mean_queue_size: mul([self.arrival.clone(), mean_waiting_time.clone()]),
            mean_system_time,
            mean_waiting_time,
        }
    }
}

/// Stationary probabilities for a finite irreducible birth–death chain.
/// `birth[i]` and `death[i]` are the rates i→i+1 and i+1→i respectively.
pub fn birth_death_stationary(birth: &[Expr], death: &[Expr]) -> Result<Vec<Expr>, MarkovError> {
    if birth.len() != death.len() {
        return Err(MarkovError::BirthDeathShape);
    }
    bounded_count(birth.len() as u64)?;
    let mut weights = vec![one()];
    for (up, down) in birth.iter().zip(death) {
        let up = positive(up.clone(), "birth rates must be positive")?;
        let down = positive(down.clone(), "death rates must be positive")?;
        weights.push(mul([
            weights.last().expect("initial weight is one").clone(),
            div(up, down),
        ]));
    }
    let total = add(weights.iter().cloned());
    Ok(weights
        .into_iter()
        .map(|weight| div(weight, total.clone()))
        .collect())
}

/// Blocking probability (Erlang B) in the corresponding loss system without a queue.
pub fn erlang_b(servers: u64, offered_load: Expr) -> Result<Expr, MarkovError> {
    bounded_count(servers)?;
    let load = nonnegative(offered_load, "offered load must be nonnegative")?;
    let mut weights = offered_load_weights(servers, &load);
    let sum = add(weights.by_ref().take(servers as usize));
    let full = weights.next().expect("the final weight is at capacity");
    Ok(div(full.clone(), add([sum, full]))
        .with_conditions(load.domain_conditions().iter().cloned()))
}

fn offered_load_weights(servers: u64, load: &Expr) -> impl Iterator<Item = Expr> + '_ {
    std::iter::once(one()).chain((1..=servers).scan(one(), move |weight, k| {
        *weight = div(mul([weight.clone(), load.clone()]), int(k));
        Some(weight.clone())
    }))
}
