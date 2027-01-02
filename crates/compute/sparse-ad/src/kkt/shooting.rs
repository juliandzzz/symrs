//! Direct multiple shooting with user-supplied discrete transitions.

use std::collections::BTreeSet;

use symrs_core::{Expr, Symbol};

use super::super::ad::bounded_free_symbols;
use super::{KktError, MAX_KKT_DIMENSION, NlpProblem, check_dimension, check_length, declare};

/// An interval with fresh control and next-state variables, a discrete map, and a cost.
#[derive(Clone, Debug)]
pub struct ShootingStage {
    controls: Vec<Symbol>,
    next_state: Vec<Symbol>,
    transition: Vec<Expr>,
    cost: Expr,
}

/// A direct-transcription accumulator for `xₖ₊₁ = Fₖ(xₖ, uₖ, p)`.
///
/// Variables are ordered `[x₀, u₀, x₁, u₁, x₂, …]`; the initial-state anchor
/// comes first in the equality rows, followed by the interval defects.
#[derive(Clone, Debug)]
pub struct MultipleShooting {
    parameters: BTreeSet<Symbol>,
    declared: BTreeSet<Symbol>,
    variables: Vec<Symbol>,
    state_dimension: usize,
    defects: Vec<Expr>,
    costs: Vec<Expr>,
}

impl ShootingStage {
    /// Declares a transition and cost written in the current state and these
    /// control symbols, with optional dependence on declared parameters.
    pub fn new(
        controls: Vec<Symbol>,
        next_state: Vec<Symbol>,
        transition: Vec<Expr>,
        cost: Expr,
    ) -> Self {
        Self {
            controls,
            next_state,
            transition,
            cost,
        }
    }
}

impl MultipleShooting {
    /// Anchors the initial state to values depending only on the fixed parameters.
    ///
    /// # Errors
    /// Returns an error for an empty state, mismatched lengths, duplicate
    /// declarations, nonlocal symbols, or exhausted resource bounds.
    pub fn new(
        initial_state: Vec<Symbol>,
        initial_values: Vec<Expr>,
        parameters: Vec<Symbol>,
    ) -> Result<Self, KktError> {
        let state_dimension = initial_state.len();
        if state_dimension == 0 {
            return Err(KktError::EmptyState);
        }
        check_length("initial values", state_dimension, initial_values.len())?;
        check_dimension(state_dimension, state_dimension, 0)?;
        if parameters.len() > MAX_KKT_DIMENSION {
            return Err(KktError::ResourceLimit {
                resource: "shooting parameters",
                limit: MAX_KKT_DIMENSION,
            });
        }
        let mut parameter_names = BTreeSet::new();
        declare(&mut parameter_names, &parameters)?;
        let mut declared = parameter_names.clone();
        declare(&mut declared, &initial_state)?;
        require_local("initial values", &initial_values, |symbol| {
            parameter_names.contains(symbol)
        })?;
        let defects = defects(&initial_state, initial_values).collect();
        Ok(Self {
            parameters: parameter_names,
            declared,
            variables: initial_state,
            state_dimension,
            defects,
            costs: Vec::new(),
        })
    }

    /// Adds one interval, leaving the builder unchanged if validation fails.
    ///
    /// # Errors
    /// Returns an error for dimension mismatches, reused declarations,
    /// nonlocal transition/cost expressions, or exhausted resource bounds.
    pub fn push_stage(&mut self, stage: ShootingStage) -> Result<(), KktError> {
        check_length("next state", self.state_dimension, stage.next_state.len())?;
        check_length("transition", self.state_dimension, stage.transition.len())?;
        check_dimension(
            self.variables
                .len()
                .saturating_add(stage.controls.len())
                .saturating_add(self.state_dimension),
            self.defects.len() + self.state_dimension,
            0,
        )?;
        let mut names = BTreeSet::new();
        declare(&mut names, &stage.controls)?;
        declare(&mut names, &stage.next_state)?;
        if let Some(symbol) = names.intersection(&self.declared).next() {
            return Err(KktError::DuplicateSymbol(symbol.clone()));
        }
        let local = |symbol: &Symbol| {
            self.parameters.contains(symbol)
                || self.current_state().contains(symbol)
                || stage.controls.contains(symbol)
        };
        require_local("transition", &stage.transition, local)?;
        require_local("stage cost", std::slice::from_ref(&stage.cost), local)?;

        self.defects
            .extend(defects(&stage.next_state, stage.transition));
        // Appending two trees would rebuild all prior declarations at every stage.
        self.declared.extend(names);
        self.variables.extend(stage.controls);
        self.variables.extend(stage.next_state);
        self.costs.push(stage.cost);
        Ok(())
    }

    /// Builds the NLP with a terminal cost expressed in the last state and parameters.
    ///
    /// # Errors
    /// Returns an error for nonlocal terminal symbols or exhausted symbolic bounds.
    pub fn build(self, terminal_cost: Expr) -> Result<NlpProblem, KktError> {
        require_local(
            "terminal cost",
            std::slice::from_ref(&terminal_cost),
            |symbol| self.parameters.contains(symbol) || self.current_state().contains(symbol),
        )?;
        Ok(NlpProblem {
            variables: self.variables,
            objective: Expr::add(self.costs.into_iter().chain([terminal_cost])),
            equalities: self.defects,
            inequalities: Vec::new(),
        })
    }

    fn current_state(&self) -> &[Symbol] {
        &self.variables[self.variables.len() - self.state_dimension..]
    }
}

fn require_local(
    quantity: &'static str,
    expressions: &[Expr],
    is_local: impl Fn(&Symbol) -> bool,
) -> Result<(), KktError> {
    if let Some(symbol) = bounded_free_symbols(expressions)?
        .into_iter()
        .find(|symbol| !is_local(symbol))
    {
        return Err(KktError::NonlocalSymbol { quantity, symbol });
    }
    Ok(())
}

fn defects(state: &[Symbol], mapped: Vec<Expr>) -> impl Iterator<Item = Expr> {
    state.iter().zip(mapped).map(|(symbol, value)| {
        Expr::add([
            Expr::symbol(symbol.name()),
            Expr::mul([Expr::integer(-1), value]),
        ])
    })
}
