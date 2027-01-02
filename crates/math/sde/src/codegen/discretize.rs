//! Exact algebraic steps for symbolic Itô and Stratonovich models.

use std::collections::{BTreeSet, HashMap};

use symrs::rewrite::rewrite_bottom_up;
use symrs::{Expr, ExprView, RewriteRule, Symbol, substitute};

use crate::calculus::checked_simplify;
use crate::{SdeConvention, SdeSystem};

use super::CodegenError;
use super::scalar::{Scalar, ScalarOp};

/// Discretization of a diffusion over one time step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SdeScheme {
    /// Explicit Itô Euler step (strong order 1/2 under standard regularity).
    EulerMaruyama,
    /// Strong order one for commuting diffusion vector fields.
    Milstein,
    /// Predictor-corrector in the Stratonovich convention.
    StratonovichHeun,
    /// Simplified weak Itô–Taylor order two, for one Brownian driver and smooth data.
    /// Increments are Gaussian, or match their first five moments for weak use.
    WeakTaylor2,
}

/// Simultaneous next-state expressions with explicitly named time and Brownian increments.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SymbolicStep {
    coordinates: Vec<Symbol>,
    dt: Symbol,
    increments: Vec<Symbol>,
    expressions: Vec<Expr>,
}

impl SymbolicStep {
    /// Derives the next state in coordinate order. The increment symbols must be distinct
    /// and fresh with respect to the model. Milstein rejects noncommuting or unproved fields.
    pub fn new(
        system: &SdeSystem,
        scheme: SdeScheme,
        dt: Symbol,
        increments: Vec<Symbol>,
    ) -> Result<Self, CodegenError> {
        validate_increments(system, &dt, &increments)?;
        let convention = match scheme {
            SdeScheme::StratonovichHeun => SdeConvention::Stratonovich,
            _ => SdeConvention::Ito,
        };
        let model = system.in_convention(convention)?;
        let step_size = Expr::symbol(dt.name());
        let noise: Vec<_> = increments
            .iter()
            .map(|symbol| Expr::symbol(symbol.name()))
            .collect();
        let coordinates: Vec<_> = model.coordinates().cloned().collect();
        let (time, spatial) = coordinates
            .split_last()
            .expect("model has a time coordinate");
        let states: Vec<_> = spatial
            .iter()
            .map(|symbol| Expr::symbol(symbol.name()))
            .collect();
        let euler = model.discrete_displacement(&step_size, &noise);
        let values = match scheme {
            SdeScheme::EulerMaruyama => euler,
            SdeScheme::Milstein => milstein(&model, &step_size, &noise, euler)?,
            SdeScheme::StratonovichHeun => heun(&states, time, &step_size, euler)?,
            SdeScheme::WeakTaylor2 => weak_taylor(&model, &step_size, &noise, euler)?,
        };
        let expressions = values
            .into_iter()
            .zip(&states)
            .map(|(displacement, state)| checked_simplify(Expr::add([state.clone(), displacement])))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            coordinates,
            dt,
            increments,
            expressions,
        })
    }

    /// Next-state expressions evaluated simultaneously in state order.
    pub fn expressions(&self) -> &[Expr] {
        &self.expressions
    }

    pub(super) fn compile_updates(
        &self,
        parameters: &[Symbol],
    ) -> Result<(Vec<Symbol>, Vec<Scalar>), CodegenError> {
        let ambient: Vec<_> = self.coordinates.iter().chain(parameters).cloned().collect();
        let bindings: Vec<_> = ambient
            .iter()
            .chain([&self.dt])
            .chain(&self.increments)
            .cloned()
            .collect();
        super::distinct(&bindings)?;
        let updates = self
            .expressions
            .iter()
            .map(|value| Scalar::compile(value, &bindings, ScalarOp::Value))
            .collect::<Result<_, _>>()?;
        Ok((ambient, updates))
    }

    pub(super) fn drivers(&self) -> usize {
        self.increments.len()
    }
}

fn validate_increments(
    system: &SdeSystem,
    dt: &Symbol,
    noise: &[Symbol],
) -> Result<(), CodegenError> {
    let (_, expected) = system.dimensions();
    if noise.len() != expected {
        return Err(CodegenError::NoiseCount {
            expected,
            actual: noise.len(),
        });
    }
    let reserved = system.coefficient_symbols();
    let supplied: BTreeSet<_> = noise.iter().chain([dt]).collect();
    if supplied.len() != noise.len() + 1 || supplied.iter().any(|sym| reserved.contains(*sym)) {
        return Err(CodegenError::InvalidBindings);
    }
    Ok(())
}

fn milstein(
    model: &SdeSystem,
    dt: &Expr,
    noise: &[Expr],
    mut step: Vec<Expr>,
) -> Result<Vec<Expr>, CodegenError> {
    for (j, dwj) in noise.iter().enumerate() {
        for (k, dwk) in noise.iter().enumerate().skip(j) {
            symrs::check_cancelled()?;
            let dwdw = Expr::mul([dwj.clone(), dwk.clone()]);
            let left = model.driver_actions(j, k)?;
            if j == k {
                let centered = Expr::add([dwdw, neg(dt.clone())]);
                for (next, lj_bj) in step.iter_mut().zip(left) {
                    *next += Expr::mul([half(), lj_bj, centered.clone()]);
                }
            } else {
                let right = model.driver_actions(k, j)?;
                for ((next, lj_bk), lk_bj) in step.iter_mut().zip(left).zip(right) {
                    let bracket = checked_simplify(Expr::add([lj_bk.clone(), neg(lk_bj)]))?;
                    let bracket = if bracket.is_zero() {
                        bracket
                    } else {
                        checked_simplify(rewrite_bottom_up(&bracket, &HyperbolicToExponential)?)?
                    };
                    if !bracket.is_zero() {
                        return Err(CodegenError::NonCommuting {
                            first: j,
                            second: k,
                        });
                    }
                    let correction = Expr::mul([lj_bk, dwdw.clone()])
                        .with_conditions(bracket.domain_conditions().iter().cloned());
                    *next += correction;
                }
            }
        }
    }
    Ok(step)
}

struct HyperbolicToExponential;

impl RewriteRule for HyperbolicToExponential {
    fn apply(&self, node: &Expr) -> Option<Expr> {
        let ExprView::Function {
            function,
            args: [argument],
        } = node.view()
        else {
            return None;
        };
        let reflected_sign = match function.name() {
            "sinh" => -1,
            "cosh" => 1,
            _ => return None,
        };
        Some(Expr::mul([
            half(),
            Expr::add([
                Expr::apply("exp", [argument.clone()]),
                Expr::mul([
                    Expr::integer(reflected_sign),
                    Expr::apply("exp", [neg(argument.clone())]),
                ]),
            ]),
        ]))
    }
}

fn heun(
    states: &[Expr],
    time: &Symbol,
    dt: &Expr,
    euler: Vec<Expr>,
) -> Result<Vec<Expr>, CodegenError> {
    #[allow(clippy::mutable_key_type)] // Expr is immutable apart from its derived hash cache.
    let replacements: HashMap<Expr, Expr> = states
        .iter()
        .zip(&euler)
        .map(|(x, dx)| (x.clone(), Expr::add([x.clone(), dx.clone()])))
        .chain([(
            Expr::symbol(time.name()),
            Expr::add([Expr::symbol(time.name()), dt.clone()]),
        )])
        .collect();
    euler
        .into_iter()
        .map(|displacement| {
            Ok(Expr::mul([
                half(),
                Expr::add([substitute(&displacement, &replacements)?, displacement]),
            ]))
        })
        .collect()
}

fn weak_taylor(
    model: &SdeSystem,
    dt: &Expr,
    noise: &[Expr],
    step: Vec<Expr>,
) -> Result<Vec<Expr>, CodegenError> {
    let [dw] = noise else {
        return Err(CodegenError::WeakTaylorNoise);
    };
    let centered = Expr::add([Expr::mul([dw.clone(), dw.clone()]), neg(dt.clone())]);
    let mixed = Expr::mul([dt.clone(), dw.clone()]);
    let dt2 = Expr::mul([dt.clone(), dt.clone()]);
    Ok(step
        .into_iter()
        .zip(model.weak_taylor_terms()?)
        .map(|(next, (l1b, mixed_term, l0a))| {
            Expr::add([
                next,
                Expr::mul([
                    half(),
                    Expr::add([
                        Expr::mul([l1b, centered.clone()]),
                        Expr::mul([mixed_term, mixed.clone()]),
                        Expr::mul([l0a, dt2.clone()]),
                    ]),
                ]),
            ])
        })
        .collect())
}

fn neg(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

fn half() -> Expr {
    Expr::rational(1, 2).expect("nonzero constant denominator")
}
