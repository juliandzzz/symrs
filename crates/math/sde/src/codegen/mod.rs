//! Symbolic discretization and standalone Feynman–Kac Monte Carlo kernels.

mod discretize;
mod emit;
mod scalar;

pub use discretize::{SdeScheme, SymbolicStep};

use std::collections::BTreeSet;
use std::ops::Range;

use symrs::math::numeric::{CodegenError as ScalarCodegenError, OptimizationError};
use symrs::{Expr, ExprError, Symbol};
use thiserror::Error;

use crate::SdeError;
use scalar::{Scalar, ScalarOp};

/// Symbolic discretization, compilation, or numeric simulation error.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CodegenError {
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
    #[error(transparent)]
    Sde(#[from] SdeError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Optimization(#[from] OptimizationError),
    #[error(transparent)]
    Emission(#[from] ScalarCodegenError),
    #[error("expected {expected} Brownian increments, got {actual}")]
    NoiseCount { expected: usize, actual: usize },
    #[error("simulation coordinates and parameters must be distinct and match the model")]
    InvalidBindings,
    #[error("Milstein could not certify that diffusion columns {first} and {second} commute")]
    NonCommuting { first: usize, second: usize },
    #[error("weak Taylor order two requires one Brownian driver")]
    WeakTaylorNoise,
    #[error("unsupported scalar domain predicate: {0}")]
    UnsupportedGuard(String),
    #[error(
        "simulation requires finite inputs, an increasing time range, and positive steps and paths"
    )]
    InvalidSimulation,
    #[error("simulation encountered a scalar-domain violation or a nonfinite value")]
    InvalidPath,
}

/// A payoff in terminal state, terminal time, and parameters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TerminalPayoff {
    /// The scalar expression itself.
    Expression(Expr),
    /// `max(expression, 0)`, for example a European call.
    PositivePart(Expr),
    /// `1` where the expression is strictly positive and `0` elsewhere.
    IndicatorPositive(Expr),
}

/// Optional multiplier of the discounted payoff, e.g. an exact terminal Greek weight.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TerminalWeight {
    expression: Expr,
    initial: Vec<Symbol>,
    elapsed: Symbol,
    brownian: Vec<Symbol>,
}

impl TerminalWeight {
    /// Terminal multiplier with its original symbolic bindings.
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// Binds ordered initial-state symbols, elapsed duration, and total Brownian increments.
    /// The expression can also use terminal state, terminal time, and regular parameters.
    pub fn new(
        expression: Expr,
        initial: Vec<Symbol>,
        elapsed: Symbol,
        brownian: Vec<Symbol>,
    ) -> Self {
        Self {
            expression,
            initial,
            elapsed,
            brownian,
        }
    }
}

/// Compiled diffusion step, discount rate, terminal payoff, and optional weight.
pub struct FeynmanKacKernel {
    step: Vec<Scalar>,
    rate: Scalar,
    payoff: Scalar,
    weight: Option<Scalar>,
    drivers: usize,
    parameters: usize,
}

impl FeynmanKacKernel {
    /// Numbers of state components, Brownian drivers, and runtime parameters.
    pub fn dimensions(&self) -> (usize, usize, usize) {
        (self.step.len(), self.drivers, self.parameters)
    }

    /// Whether simulation also returns a terminally weighted payoff mean.
    pub fn has_terminal_weight(&self) -> bool {
        self.weight.is_some()
    }

    /// Compiles a model and selects the positional order of the runtime parameters.
    /// For an optional terminal weight, returns both price and the weighted expectation;
    /// a weight appropriate for the discounted problem is the caller’s responsibility.
    pub fn new(
        step: &SymbolicStep,
        parameters: &[Symbol],
        discount_rate: &Expr,
        payoff: TerminalPayoff,
        weight: Option<TerminalWeight>,
    ) -> Result<Self, CodegenError> {
        let (state_time, updates) = step.compile_updates(parameters)?;
        let drivers = step.drivers();
        let weight = weight
            .map(|weight| {
                if weight.initial.len() != updates.len() || weight.brownian.len() != drivers {
                    return Err(CodegenError::InvalidBindings);
                }
                let bindings: Vec<_> = state_time
                    .iter()
                    .chain(&weight.initial)
                    .chain([&weight.elapsed])
                    .chain(&weight.brownian)
                    .cloned()
                    .collect();
                distinct(&bindings)?;
                Scalar::compile(&weight.expression, &bindings, ScalarOp::Value)
            })
            .transpose()?;
        let (terminal, operation) = match payoff {
            TerminalPayoff::Expression(expr) => (expr, ScalarOp::Value),
            TerminalPayoff::PositivePart(expr) => (expr, ScalarOp::PositivePart),
            TerminalPayoff::IndicatorPositive(expr) => (expr, ScalarOp::IndicatorPositive),
        };
        Ok(Self {
            step: updates,
            rate: Scalar::compile(discount_rate, &state_time, ScalarOp::Value)?,
            payoff: Scalar::compile(&terminal, &state_time, operation)?,
            weight,
            drivers,
            parameters: parameters.len(),
        })
    }

    /// Runs deterministic, dependency-free simulation in Rust. The result is
    /// `(discounted payoff mean, optional discounted weighted payoff mean)`.
    /// Rates are integrated by trapezoidal quadrature; no boundary clipping is implicit.
    pub fn run(
        &self,
        initial: &[f64],
        parameters: &[f64],
        time: Range<f64>,
        steps: usize,
        paths: usize,
        seed: u64,
    ) -> Result<(f64, Option<f64>), CodegenError> {
        let dt = (time.end - time.start) / steps as f64;
        if initial.len() != self.step.len()
            || parameters.len() != self.parameters
            || !initial.iter().chain(parameters).all(|x| x.is_finite())
            || !dt.is_finite()
            || dt <= 0.0
            || paths == 0
        {
            return Err(CodegenError::InvalidSimulation);
        }
        let mut path = Path::new(self, initial, parameters, dt, seed);
        let mut mean = 0.0;
        let mut weighted_mean = 0.0;
        for i in 0..paths {
            symrs::check_cancelled()?;
            path.reset(initial, time.start)?;
            for j in 0..steps {
                symrs::check_cancelled()?;
                let next_time = if j + 1 == steps {
                    time.end
                } else {
                    time.start + dt * (j + 1) as f64
                };
                path.advance(next_time)?;
            }
            let (sample, weighted) = path.samples(time.end - time.start)?;
            let n = (i + 1) as f64;
            mean = finite(mean + (sample - mean) / n)?;
            weighted_mean = finite(weighted_mean + (weighted - weighted_mean) / n)?;
        }
        Ok((mean, self.weight.as_ref().map(|_| weighted_mean)))
    }

    /// Emits a self-contained Rust source defining `symrs_feynman_kac(initial, parameters,
    /// start, end, steps, paths, seed)` with the same sampling rules as [`Self::run`].
    pub fn emit_rust(&self) -> Result<String, CodegenError> {
        self.emit(true)
    }

    /// Emits a C99 translation unit defining `symrs_feynman_kac`. The final two
    /// arguments are output pointers (the last may be null for an unweighted kernel).
    /// The function returns zero on success and a positive status on error.
    pub fn emit_c99(&self) -> Result<String, CodegenError> {
        self.emit(false)
    }

    fn emit(&self, rust: bool) -> Result<String, CodegenError> {
        let mut evaluators = String::new();
        for (i, update) in self.step.iter().enumerate() {
            symrs::check_cancelled()?;
            update.emit(rust, &format!("sde_step_{i}"), &mut evaluators)?;
        }
        self.rate.emit(rust, "sde_rate", &mut evaluators)?;
        self.payoff.emit(rust, "sde_payoff", &mut evaluators)?;
        if let Some(weight) = &self.weight {
            weight.emit(rust, "sde_weight", &mut evaluators)?;
        }
        Ok(emit::emit(
            rust,
            self.step.len(),
            self.drivers,
            self.parameters,
            self.weight.is_some(),
            &evaluators,
        ))
    }
}

fn distinct(bindings: &[Symbol]) -> Result<(), CodegenError> {
    if bindings.iter().collect::<BTreeSet<_>>().len() != bindings.len() {
        return Err(CodegenError::InvalidBindings);
    }
    Ok(())
}

struct Path<'a> {
    kernel: &'a FeynmanKacKernel,
    values: Vec<f64>,
    next: Vec<f64>,
    weighted: Vec<f64>,
    scratch: Vec<f64>,
    prefix: usize,
    rng: u64,
    dt: f64,
    root_dt: f64,
    rate: f64,
    integral: f64,
}

impl<'a> Path<'a> {
    fn new(
        kernel: &'a FeynmanKacKernel,
        initial: &[f64],
        parameters: &[f64],
        dt: f64,
        rng: u64,
    ) -> Self {
        let prefix = initial.len() + 1 + parameters.len();
        let mut values = vec![0.0; prefix + 1 + kernel.drivers];
        values[initial.len() + 1..prefix].copy_from_slice(parameters);
        values[prefix] = dt;
        let mut weighted = Vec::new();
        if kernel.weight.is_some() {
            weighted.resize(prefix + initial.len() + 1 + kernel.drivers, 0.0);
            weighted[prefix..prefix + initial.len()].copy_from_slice(initial);
        }
        Self {
            kernel,
            values,
            next: vec![0.0; initial.len()],
            weighted,
            scratch: Vec::new(),
            prefix,
            rng,
            dt,
            root_dt: dt.sqrt(),
            rate: 0.0,
            integral: 0.0,
        }
    }

    fn reset(&mut self, initial: &[f64], start: f64) -> Result<(), CodegenError> {
        self.values[..initial.len()].copy_from_slice(initial);
        self.values[initial.len()] = start;
        self.rate = self
            .kernel
            .rate
            .evaluate(&self.values[..self.prefix], &mut self.scratch)?;
        self.integral = 0.0;
        if !self.weighted.is_empty() {
            self.weighted[self.prefix + initial.len() + 1..].fill(0.0);
        }
        Ok(())
    }

    fn advance(&mut self, next_time: f64) -> Result<(), CodegenError> {
        for (k, increment) in self.values[self.prefix + 1..].iter_mut().enumerate() {
            *increment = self.root_dt * normal(&mut self.rng);
            if !self.weighted.is_empty() {
                self.weighted[self.prefix + self.next.len() + 1 + k] += *increment;
            }
        }
        for (next, step) in self.next.iter_mut().zip(&self.kernel.step) {
            *next = step.evaluate(&self.values, &mut self.scratch)?;
        }
        self.values[..self.next.len()].copy_from_slice(&self.next);
        self.values[self.next.len()] = finite(next_time)?;
        let next_rate = self
            .kernel
            .rate
            .evaluate(&self.values[..self.prefix], &mut self.scratch)?;
        self.integral = finite(self.integral + 0.5 * self.dt * (self.rate + next_rate))?;
        self.rate = next_rate;
        Ok(())
    }

    fn samples(&mut self, elapsed: f64) -> Result<(f64, f64), CodegenError> {
        let terminal = &self.values[..self.prefix];
        let payoff = self.kernel.payoff.evaluate(terminal, &mut self.scratch)?;
        let sample = finite((-self.integral).exp() * payoff)?;
        let weighted = if let Some(weight) = &self.kernel.weight {
            self.weighted[..self.prefix].copy_from_slice(terminal);
            self.weighted[self.prefix + self.next.len()] = elapsed;
            finite(sample * weight.evaluate(&self.weighted, &mut self.scratch)?)?
        } else {
            0.0
        };
        Ok((sample, weighted))
    }
}

fn normal(state: &mut u64) -> f64 {
    let u1 = uniform(state);
    let u2 = uniform(state);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    let bits = (z ^ (z >> 31)) >> 12;
    (bits as f64 + 0.5) * (1.0 / (1_u64 << 52) as f64)
}

fn finite(value: f64) -> Result<f64, CodegenError> {
    value
        .is_finite()
        .then_some(value)
        .ok_or(CodegenError::InvalidPath)
}

#[cfg(test)]
mod tests;
