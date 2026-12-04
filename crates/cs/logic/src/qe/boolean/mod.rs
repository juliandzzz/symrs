//! Boolean quantification as finite games and strongest shared-vocabulary interpolation.

use std::collections::{BTreeMap, BTreeSet};

use crate::{Budget, LogicError, LogicLimits};
pub use symrs::math::logic::BoolExpr;

/// A Boolean game with ordinary SymRS propositions at its leaves. Binders
/// are lexical: an inner binder may shadow an outer variable of the same name.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QbfFormula {
    Matrix(BoolExpr),
    Not(Box<Self>),
    And(Vec<Self>),
    Or(Vec<Self>),
    Exists(String, Box<Self>),
    ForAll(String, Box<Self>),
}

/// A winning strategy records one move of its player and *all* replies of the
/// opponent. Quantifier edges 0 and 1 choose false and true, respectively;
/// junction edges index the operand. Negation exchanges players without a move.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QbfStrategy {
    Leaf,
    Moves(Vec<(usize, QbfStrategy)>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QbfDecision {
    pub value: bool,
    pub strategy: QbfStrategy,
}

type Assignment = BTreeMap<String, bool>;

struct Proposition<'a> {
    expr: &'a BoolExpr,
    variables: BTreeSet<&'a str>,
    cost: usize,
}

struct Game {
    budget: Budget,
    states: usize,
    input_size: usize,
}

/// Decide a closed, not necessarily prenex QBF and exhibit a strategy for
/// the verifier (true sentence) or the falsifier (false sentence).
pub fn decide_qbf(formula: &QbfFormula, limits: &LogicLimits) -> Result<QbfDecision, LogicError> {
    let mut game = Game::new(formula, limits)?;
    game.solve(formula, &mut Assignment::new(), 1)
}

/// Check every required opponent move and terminal valuation directly; this
/// does not invoke proof search. Malformed or losing strategies return false.
pub fn verify_qbf_certificate(
    formula: &QbfFormula,
    decision: &QbfDecision,
    limits: &LogicLimits,
) -> Result<bool, LogicError> {
    let mut game = Game::new(formula, limits)?;
    game.check(
        formula,
        &decision.strategy,
        decision.value,
        &mut Assignment::new(),
        1,
    )
}

/// Construct ∃(vars(A) ∖ vars(B)).A by Shannon expansion, then independently
/// check both entailments. Returns `InvalidInput` when A does not entail B.
pub fn craig_interpolant(
    a: &BoolExpr,
    b: &BoolExpr,
    limits: &LogicLimits,
) -> Result<BoolExpr, LogicError> {
    let mut budget = Budget::new(limits);
    let a = Proposition::inspect(a, &mut budget)?;
    let b = Proposition::inspect(b, &mut budget)?;
    let expr = a.project_onto(&b, &mut budget)?;
    let i = Proposition::inspect(&expr, &mut budget)?;
    if !i.interpolates(&a, &b, &mut budget)? {
        return Err(LogicError::InvalidInput(
            "premise does not entail conclusion".into(),
        ));
    }
    Ok(expr)
}

/// Verify vocabulary containment and the two interpolant implications.
pub fn verify_interpolant(
    a: &BoolExpr,
    b: &BoolExpr,
    interpolant: &BoolExpr,
    limits: &LogicLimits,
) -> Result<bool, LogicError> {
    let mut budget = Budget::new(limits);
    let a = Proposition::inspect(a, &mut budget)?;
    let b = Proposition::inspect(b, &mut budget)?;
    let i = Proposition::inspect(interpolant, &mut budget)?;
    i.interpolates(&a, &b, &mut budget)
}

impl Game {
    fn new(formula: &QbfFormula, limits: &LogicLimits) -> Result<Self, LogicError> {
        let mut budget = Budget::new(limits);
        let mut input_size = 0;
        validate_game(
            formula,
            &mut Assignment::new(),
            &mut budget,
            &mut input_size,
            1,
        )?;
        Ok(Self {
            budget,
            input_size,
            states: 0,
        })
    }

    fn visit(&mut self, depth: usize) -> Result<(), LogicError> {
        self.budget.depth(depth)?;
        self.budget.tick()?;
        self.states += 1;
        self.budget.nodes(self.states)
    }

    fn solve(
        &mut self,
        formula: &QbfFormula,
        env: &mut Assignment,
        depth: usize,
    ) -> Result<QbfDecision, LogicError> {
        self.visit(depth)?;
        let (chooses_true, count) = match formula {
            QbfFormula::Matrix(expr) => {
                let value = self.terminal(expr, env)?;
                return Ok(QbfDecision {
                    value,
                    strategy: QbfStrategy::Leaf,
                });
            }
            QbfFormula::Not(body) => {
                let mut result = self.solve(body, env, depth + 1)?;
                result.value = !result.value;
                return Ok(result);
            }
            QbfFormula::And(parts) => (false, parts.len()),
            QbfFormula::Or(parts) => (true, parts.len()),
            QbfFormula::Exists(..) => (true, 2),
            QbfFormula::ForAll(..) => (false, 2),
        };
        let mut replies = Vec::new();
        for index in 0..count {
            let child = with_move(formula, index, env, |body, env| {
                self.solve(body, env, depth + 1)
            });
            let child = child?;
            if child.value == chooses_true {
                return Ok(QbfDecision {
                    value: chooses_true,
                    strategy: QbfStrategy::Moves(vec![(index, child.strategy)]),
                });
            }
            replies.push((index, child.strategy));
        }
        Ok(QbfDecision {
            value: !chooses_true,
            strategy: QbfStrategy::Moves(replies),
        })
    }

    fn check(
        &mut self,
        formula: &QbfFormula,
        strategy: &QbfStrategy,
        claim: bool,
        env: &mut Assignment,
        depth: usize,
    ) -> Result<bool, LogicError> {
        self.visit(depth)?;
        let (arity, all) = match formula {
            QbfFormula::Matrix(expr) => {
                return Ok(
                    matches!(strategy, QbfStrategy::Leaf) && self.terminal(expr, env)? == claim
                );
            }
            QbfFormula::Not(body) => return self.check(body, strategy, !claim, env, depth + 1),
            QbfFormula::ForAll(..) => (2, claim),
            QbfFormula::Exists(..) => (2, !claim),
            QbfFormula::And(parts) => (parts.len(), claim),
            QbfFormula::Or(parts) => (parts.len(), !claim),
        };
        let QbfStrategy::Moves(moves) = strategy else {
            return Ok(false);
        };
        if moves.len() != if all { arity } else { 1 } {
            return Ok(false);
        }
        for (i, (index, continuation)) in moves.iter().enumerate() {
            if *index >= arity || (all && i != *index) {
                return Ok(false);
            }
            if !with_move(formula, *index, env, |body, env| {
                self.check(body, continuation, claim, env, depth + 1)
            })? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn terminal(&mut self, expr: &BoolExpr, env: &Assignment) -> Result<bool, LogicError> {
        self.budget.charge(self.input_size)?;
        expr.eval(env)
            .ok_or_else(|| LogicError::InvalidInput("incomplete terminal assignment".into()))
    }
}

fn with_move<T>(
    formula: &QbfFormula,
    index: usize,
    env: &mut Assignment,
    f: impl FnOnce(&QbfFormula, &mut Assignment) -> Result<T, LogicError>,
) -> Result<T, LogicError> {
    match formula {
        QbfFormula::And(xs) | QbfFormula::Or(xs) => f(&xs[index], env),
        QbfFormula::Exists(name, body) | QbfFormula::ForAll(name, body) => {
            bind(env, name, index == 1, |env| f(body, env))
        }
        _ => Err(LogicError::InvalidInput("position has no moves".into())),
    }
}

fn bind<T>(
    env: &mut Assignment,
    name: &str,
    value: bool,
    f: impl FnOnce(&mut Assignment) -> T,
) -> T {
    let old = env.insert(name.to_owned(), value);
    let result = f(env);
    if let Some(value) = old {
        env.insert(name.to_owned(), value);
    } else {
        env.remove(name);
    }
    result
}

fn validate_game(
    formula: &QbfFormula,
    env: &mut Assignment,
    budget: &mut Budget,
    size: &mut usize,
    depth: usize,
) -> Result<(), LogicError> {
    budget.depth(depth)?;
    budget.tick()?;
    *size += 1;
    budget.nodes(*size)?;
    match formula {
        QbfFormula::Matrix(expr) => {
            let mut vars = BTreeSet::new();
            inspect_expr(expr, &mut vars, size, depth, budget)?;
            if let Some(free) = vars.into_iter().find(|var| !env.contains_key(*var)) {
                return Err(LogicError::InvalidInput(format!(
                    "free QBF variable: {free}"
                )));
            }
            Ok(())
        }
        QbfFormula::Not(child) => validate_game(child, env, budget, size, depth + 1),
        QbfFormula::And(parts) | QbfFormula::Or(parts) => parts
            .iter()
            .try_for_each(|part| validate_game(part, env, budget, size, depth + 1)),
        QbfFormula::Exists(name, child) | QbfFormula::ForAll(name, child) => {
            budget.charge(name.len())?;
            bind(env, name, false, |env| {
                validate_game(child, env, budget, size, depth + 1)
            })
        }
    }
}

impl<'a> Proposition<'a> {
    fn inspect(expr: &'a BoolExpr, budget: &mut Budget) -> Result<Self, LogicError> {
        let mut variables = BTreeSet::new();
        let mut cost = 0;
        inspect_expr(expr, &mut variables, &mut cost, 1, budget)?;
        Ok(Self {
            expr,
            variables,
            cost,
        })
    }

    fn project_onto(&self, other: &Self, budget: &mut Budget) -> Result<BoolExpr, LogicError> {
        let shared: Vec<_> = self
            .variables
            .intersection(&other.variables)
            .copied()
            .collect();
        let hidden: Vec<_> = self
            .variables
            .difference(&other.variables)
            .copied()
            .collect();
        project(self, &shared, &hidden, &mut Assignment::new(), budget, 1)
    }

    fn interpolates(&self, a: &Self, b: &Self, budget: &mut Budget) -> Result<bool, LogicError> {
        if !self.variables.is_subset(&a.variables) || !self.variables.is_subset(&b.variables) {
            return Ok(false);
        }
        let left_names: Vec<_> = a.variables.iter().copied().collect();
        let right_names: Vec<_> = b.variables.iter().copied().collect();
        Ok(
            entails(a, self, &left_names, &mut Assignment::new(), budget, 1)?
                && entails(self, b, &right_names, &mut Assignment::new(), budget, 1)?,
        )
    }

    fn eval(&self, env: &Assignment, budget: &mut Budget) -> Result<Option<bool>, LogicError> {
        budget.charge(self.cost)?;
        Ok(self.expr.eval(env))
    }
}

fn inspect_expr<'a>(
    expr: &'a BoolExpr,
    variables: &mut BTreeSet<&'a str>,
    size: &mut usize,
    depth: usize,
    budget: &mut Budget,
) -> Result<(), LogicError> {
    budget.depth(depth)?;
    budget.tick()?;
    *size += 1;
    budget.nodes(*size)?;
    match expr {
        BoolExpr::True | BoolExpr::False => {}
        BoolExpr::Var(name) => {
            budget.charge(name.len())?;
            variables.insert(name);
        }
        BoolExpr::Not(child) => inspect_expr(child, variables, size, depth + 1, budget)?,
        BoolExpr::And(parts) | BoolExpr::Or(parts) | BoolExpr::Xor(parts) => {
            for part in parts {
                inspect_expr(part, variables, size, depth + 1, budget)?;
            }
        }
        BoolExpr::Implies(a, b) | BoolExpr::Equivalent(a, b) => {
            inspect_expr(a, variables, size, depth + 1, budget)?;
            inspect_expr(b, variables, size, depth + 1, budget)?;
        }
    }
    Ok(())
}

fn project(
    a: &Proposition,
    shared: &[&str],
    hidden: &[&str],
    env: &mut Assignment,
    budget: &mut Budget,
    depth: usize,
) -> Result<BoolExpr, LogicError> {
    budget.depth(depth)?;
    if let Some(value) = a.eval(env, budget)? {
        return Ok(if value {
            BoolExpr::True
        } else {
            BoolExpr::False
        });
    }
    let Some((&name, rest)) = shared.split_first() else {
        return Ok(if extension(a, hidden, env, budget, depth)? {
            BoolExpr::True
        } else {
            BoolExpr::False
        });
    };
    let lo = bind(env, name, false, |env| {
        project(a, rest, hidden, env, budget, depth + 1)
    })?;
    let hi = bind(env, name, true, |env| {
        project(a, rest, hidden, env, budget, depth + 1)
    })?;
    // Each child is already within the size/depth ceilings. Check the newly
    // combined subtree here, before it can feed a larger allocation.
    let result = shannon(name, lo, hi);
    Proposition::inspect(&result, budget)?;
    Ok(result)
}

fn extension(
    a: &Proposition,
    names: &[&str],
    env: &mut Assignment,
    budget: &mut Budget,
    depth: usize,
) -> Result<bool, LogicError> {
    budget.depth(depth)?;
    if let Some(value) = a.eval(env, budget)? {
        return Ok(value);
    }
    let Some((&name, rest)) = names.split_first() else {
        return Err(LogicError::CertificateFailure(
            "incomplete projection assignment",
        ));
    };
    for value in [false, true] {
        if bind(env, name, value, |env| {
            extension(a, rest, env, budget, depth + 1)
        })? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn shannon(name: &str, lo: BoolExpr, hi: BoolExpr) -> BoolExpr {
    use BoolExpr::{False, True};
    let x = || BoolExpr::var(name);
    match (lo, hi) {
        (l, h) if l == h => l,
        (False, True) => x(),
        (True, False) => !x(),
        (False, h) => BoolExpr::and([x(), h]),
        (l, False) => BoolExpr::and([!x(), l]),
        (True, h) => BoolExpr::or([!x(), h]),
        (l, True) => BoolExpr::or([x(), l]),
        (l, h) => BoolExpr::or([BoolExpr::and([!x(), l]), BoolExpr::and([x(), h])]),
    }
}

fn entails(
    a: &Proposition,
    b: &Proposition,
    names: &[&str],
    env: &mut Assignment,
    budget: &mut Budget,
    depth: usize,
) -> Result<bool, LogicError> {
    budget.depth(depth)?;
    let left = a.eval(env, budget)?;
    if left == Some(false) {
        return Ok(true);
    }
    let right = b.eval(env, budget)?;
    if right == Some(true) {
        return Ok(true);
    }
    if left == Some(true) && right == Some(false) {
        return Ok(false);
    }
    let Some((&name, rest)) = names.split_first() else {
        return Err(LogicError::CertificateFailure(
            "incomplete implication assignment",
        ));
    };
    for value in [false, true] {
        if !bind(env, name, value, |env| {
            entails(a, b, rest, env, budget, depth + 1)
        })? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests;
