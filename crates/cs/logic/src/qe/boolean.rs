//! Boolean quantification as finite games and strongest shared-vocabulary interpolation.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

use super::circuit::{Circuit, Probe, Var};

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
/// Search may share equivalent subgames. The returned strategy is fully
/// expanded, and both its size and its replay cost must fit `limits`.
pub fn decide_qbf(formula: &QbfFormula, limits: &LogicLimits) -> Result<QbfDecision, LogicError> {
    let mut game = Game::new(formula, limits)?;
    let mut position = Position::compile(formula, &mut BTreeMap::new(), 0, &game.budget)?;
    let proof = position.solve(0, &mut Vec::new(), &mut game)?;
    game.states = 0;
    Ok(QbfDecision {
        value: proof.value,
        strategy: proof.play.expand(&mut game, 1)?,
    })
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

// One position comprises a maximal quantifier prefix and its continuation.
// Lexical levels are dense slots: sibling scopes may safely reuse them.
struct Position {
    // True means the verifier chooses (exists); false means the falsifier does.
    prefix: Vec<bool>,
    body: Body,
    inputs: Vec<Var>,
    memo: Vec<Memo>,
}

enum Body {
    Matrix(Circuit),
    Not(Box<Position>),
    Junction(bool, Vec<Position>),
}

impl Position {
    fn compile<'a>(
        mut formula: &'a QbfFormula,
        scope: &mut BTreeMap<&'a str, Var>,
        mut level: Var,
        budget: &Budget,
    ) -> Result<Self, LogicError> {
        use QbfFormula::*;
        let mut prefix = Vec::new();
        let mut shadowed = Vec::new();
        while let Exists(name, child) | ForAll(name, child) = formula {
            prefix.push(matches!(formula, Exists(..)));
            shadowed.push((name.as_str(), scope.insert(name, level)));
            level = level
                .checked_add(1)
                .ok_or(LogicError::LimitExceeded("QBF binders"))?;
            formula = child;
        }
        let body = match formula {
            Matrix(expr) => Body::Matrix(Circuit::compile(expr, scope, budget)?),
            Not(child) => Body::Not(Box::new(Self::compile(child, scope, level, budget)?)),
            And(parts) | Or(parts) => Body::Junction(
                matches!(formula, Or(_)),
                parts
                    .iter()
                    .map(|p| Self::compile(p, scope, level, budget))
                    .collect::<Result<_, _>>()?,
            ),
            _ => unreachable!("consumed the quantifier prefix"),
        };
        for (name, old) in shadowed.into_iter().rev() {
            if let Some(slot) = old {
                scope.insert(name, slot);
            } else {
                scope.remove(name);
            }
        }
        let mut inputs: Vec<_> = match &body {
            Body::Matrix(circuit) => circuit.inputs().collect(),
            Body::Not(child) => child.free(level).to_vec(),
            Body::Junction(_, parts) => parts.iter().flat_map(|p| p.free(level)).copied().collect(),
        };
        inputs.sort_unstable();
        inputs.dedup();
        let memo = (0..=prefix.len()).map(|_| Memo::default()).collect();
        Ok(Self {
            prefix,
            body,
            inputs,
            memo,
        })
    }

    fn free(&self, level: Var) -> &[Var] {
        &self.inputs[..self.inputs.partition_point(|&id| id < level)]
    }

    fn solve(
        &mut self,
        offset: usize,
        env: &mut Vec<Option<bool>>,
        game: &mut Game,
    ) -> Result<Proof, LogicError> {
        game.visit(env.len() + 1)?;
        let level = env.len() as Var;
        let free = self.free(level);
        game.budget.charge(free.len())?;
        // With no projected-away slots this assignment can only occur once.
        let key = (free.len() < env.len()).then(|| project_values(free, env));
        if let Some(hit) = self.memo[offset].lookup(key.as_deref(), env) {
            return Ok(hit);
        }
        let proof = self.search(offset, env, game)?;
        self.memo[offset].remember(key, env, &proof);
        Ok(proof)
    }

    fn search(
        &mut self,
        offset: usize,
        env: &mut Vec<Option<bool>>,
        game: &mut Game,
    ) -> Result<Proof, LogicError> {
        let id = env.len() as Var;
        let probe = match &mut self.body {
            Body::Matrix(circuit) => circuit.probe(env, id, &mut game.budget)?,
            Body::Not(child) if offset == self.prefix.len() => {
                let child = child.solve(0, env, game)?;
                return Ok(Proof {
                    value: !child.value,
                    play: Rc::new(Play::Not(child.play)),
                    support: child.support,
                });
            }
            Body::Junction(chooses, parts) if offset == self.prefix.len() => {
                return junction(*chooses, parts, env, game);
            }
            _ if self.inputs.binary_search(&id).is_err() => Probe::Irrelevant,
            _ => Probe::Split,
        };
        if let Probe::Fixed(value, support) = probe {
            return Proof::constant(value, support, &self.prefix[offset..], &mut game.budget);
        }
        let chooses = self.prefix[offset];
        let preferred = match probe {
            Probe::Pure(v) | Probe::Unit(v) => v == chooses,
            _ => false,
        };
        // A universal can immediately falsify a mandatory literal. An
        // existential propagates it and only needs its opposite for replay.
        let forced = matches!(probe, Probe::Unit(_));
        let mut first = if forced && !chooses {
            Proof::constant(
                false,
                self.free(id).to_vec(),
                &self.prefix[offset + 1..],
                &mut game.budget,
            )?
        } else {
            self.branch(offset, preferred, env, game)?
        };
        let independent = first.discharge(id);
        if first.value == chooses {
            return Ok(first.choice(usize::from(preferred)));
        }
        // Backjump across any move absent from the certificate reason. A
        // locally pure literal also lets the opponent reuse the harder win,
        // but the polarity itself may depend on the entire free context.
        let second = if independent {
            first.play.clone()
        } else if matches!(probe, Probe::Pure(_) | Probe::Irrelevant) {
            first.support = self.free(id).to_vec();
            first.play.clone()
        } else if forced {
            first.support = self.free(id).to_vec();
            Proof::constant(
                false,
                Vec::new(),
                &self.prefix[offset + 1..],
                &mut game.budget,
            )?
            .play
        } else {
            let mut other = self.branch(offset, !preferred, env, game)?;
            other.discharge(id);
            if other.value == chooses {
                return Ok(other.choice(usize::from(!preferred)));
            }
            first.support.extend(other.support);
            first.support.sort_unstable();
            first.support.dedup();
            other.play
        };
        first.play = Play::both(preferred, first.play, second);
        Ok(first)
    }

    fn branch(
        &mut self,
        offset: usize,
        value: bool,
        env: &mut Vec<Option<bool>>,
        game: &mut Game,
    ) -> Result<Proof, LogicError> {
        env.push(Some(value));
        let result = self.solve(offset + 1, env, game);
        env.pop();
        result
    }
}

fn junction(
    chooses: bool,
    parts: &mut [Position],
    env: &mut Vec<Option<bool>>,
    game: &mut Game,
) -> Result<Proof, LogicError> {
    let mut replies = Vec::new();
    let mut support = Vec::new();
    for (index, part) in parts.iter_mut().enumerate() {
        let child = part.solve(0, env, game)?;
        if child.value == chooses {
            return Ok(child.choice(index));
        }
        replies.push((index, child.play));
        support.extend(child.support);
    }
    support.sort_unstable();
    support.dedup();
    Ok(Proof {
        value: !chooses,
        play: Rc::new(Play::Moves(replies)),
        support,
    })
}

// Besides exact projected states, keep the most recent generalized cube
// (or conflict) at each depth. Its strategy wins for every extension.
#[derive(Default)]
struct Memo {
    exact: HashMap<Vec<bool>, Proof>,
    learned: Option<(Vec<bool>, Proof)>,
}

impl Memo {
    fn lookup(&self, key: Option<&[bool]>, env: &[Option<bool>]) -> Option<Proof> {
        if let Some((values, proof)) = &self.learned
            && proof
                .support
                .iter()
                .zip(values)
                .all(|(&id, &value)| env[id as usize] == Some(value))
        {
            return Some(proof.clone());
        }
        self.exact.get(key?).cloned()
    }

    fn remember(&mut self, key: Option<Vec<bool>>, env: &[Option<bool>], proof: &Proof) {
        if proof.support.len() < env.len() {
            self.learned = Some((project_values(&proof.support, env), proof.clone()));
        }
        if let Some(key) = key {
            self.exact.insert(key, proof.clone());
        }
    }
}

fn project_values(ids: &[Var], env: &[Option<bool>]) -> Vec<bool> {
    ids.iter()
        .map(|&id| env[id as usize].expect("free variables are bound by the caller"))
        .collect()
}

#[derive(Clone)]
struct Proof {
    value: bool,
    play: Rc<Play>,
    support: Vec<Var>,
}

impl Proof {
    fn constant(
        value: bool,
        support: Vec<Var>,
        suffix: &[bool],
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        budget.charge(suffix.len())?;
        let mut play = Rc::new(Play::Leaf);
        for &chooses in suffix.iter().rev() {
            play = if value == chooses {
                Rc::new(Play::Moves(vec![(0, play)]))
            } else {
                Play::both(false, play.clone(), play)
            };
        }
        Ok(Self {
            value,
            play,
            support,
        })
    }

    // Support is sorted and this is the innermost binder. Return whether
    // the same proof already covers both values, before dropping the binder.
    fn discharge(&mut self, id: Var) -> bool {
        if self.support.last() == Some(&id) {
            self.support.pop();
            false
        } else {
            true
        }
    }

    fn choice(mut self, index: usize) -> Self {
        self.play = Rc::new(Play::Moves(vec![(index, self.play)]));
        self
    }
}

enum Play {
    Leaf,
    Not(Rc<Self>),
    Moves(Vec<(usize, Rc<Self>)>),
}

impl Play {
    fn both(high_first: bool, first: Rc<Self>, second: Rc<Self>) -> Rc<Self> {
        let (low, high) = if high_first {
            (second, first)
        } else {
            (first, second)
        };
        Rc::new(Self::Moves(vec![(0, low), (1, high)]))
    }

    // Account for the expanded certificate, including transparent negations
    // and terminal replay cost, before returning an independently checkable tree.
    fn expand(&self, game: &mut Game, depth: usize) -> Result<QbfStrategy, LogicError> {
        game.visit(depth)?;
        match self {
            Self::Leaf => {
                game.budget.charge(game.input_size)?;
                Ok(QbfStrategy::Leaf)
            }
            Self::Not(child) => child.expand(game, depth + 1),
            Self::Moves(moves) => Ok(QbfStrategy::Moves(
                moves
                    .iter()
                    .map(|(index, child)| Ok((*index, child.expand(game, depth + 1)?)))
                    .collect::<Result<_, LogicError>>()?,
            )),
        }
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
mod tests {
    use super::*;
    use symrs::math::logic::{entails as sat_entails, is_equivalent};

    #[test]
    fn existential_strategy_responds_to_the_universal_move() {
        let formula = QbfFormula::ForAll(
            "x".into(),
            Box::new(QbfFormula::Exists(
                "y".into(),
                Box::new(QbfFormula::Matrix(
                    BoolExpr::var("x").equivalent(BoolExpr::var("y")),
                )),
            )),
        );
        let l = LogicLimits::default();
        let mut decision = decide_qbf(&formula, &l).unwrap();
        assert!(decision.value && verify_qbf_certificate(&formula, &decision, &l).unwrap());
        let QbfStrategy::Moves(branches) = &mut decision.strategy else {
            panic!("expected universal replies")
        };
        branches.swap(0, 1);
        assert!(!verify_qbf_certificate(&formula, &decision, &l).unwrap());
        let QbfStrategy::Moves(branches) = &mut decision.strategy else {
            unreachable!()
        };
        branches.swap(0, 1);
        let QbfStrategy::Moves(choices) = &mut branches[0].1 else {
            unreachable!()
        };
        choices[0].0 = 1;
        assert!(!verify_qbf_certificate(&formula, &decision, &l).unwrap());
    }

    #[test]
    fn false_games_nested_shadowing_and_free_input() {
        use QbfFormula::*;
        let x = || Matrix(BoolExpr::var("x"));
        let formula = ForAll(
            "x".into(),
            Box::new(And(vec![Exists("x".into(), Box::new(x())), x()])),
        );
        let l = LogicLimits::default();
        let decision = decide_qbf(&formula, &l).unwrap();
        assert!(!decision.value && verify_qbf_certificate(&formula, &decision, &l).unwrap());
        let not = Not(Box::new(formula));
        let proof = decide_qbf(&not, &l).unwrap();
        assert!(proof.value && verify_qbf_certificate(&not, &proof, &l).unwrap());
        let open = Or(vec![Matrix(BoolExpr::True), x()]);
        assert!(matches!(
            decide_qbf(&open, &l),
            Err(LogicError::InvalidInput(_))
        ));
        for (f, v) in [(And(vec![]), true), (Or(vec![]), false)] {
            let p = decide_qbf(&f, &l).unwrap();
            assert_eq!(p.value, v);
            assert!(verify_qbf_certificate(&f, &p, &l).unwrap());
        }
    }

    #[test]
    fn projection_is_strongest_and_verified_with_independent_cdcl() {
        let (a, b, p, q) = (
            BoolExpr::var("a"),
            BoolExpr::var("b"),
            BoolExpr::var("p"),
            BoolExpr::var("q"),
        );
        let xor = BoolExpr::xor([p.clone(), q.clone()]);
        let premise = BoolExpr::and([a.clone(), a.equivalent(xor.clone())]);
        let conclusion = BoolExpr::or([b, xor.clone()]);
        let l = LogicLimits::default();
        let i = craig_interpolant(&premise, &conclusion, &l).unwrap();
        assert!(sat_entails(&premise, &i) && sat_entails(&i, &conclusion));
        assert!(is_equivalent(&i, &xor));
        assert!(!verify_interpolant(&premise, &conclusion, &premise, &l).unwrap());
        assert!(!verify_interpolant(&premise, &conclusion, &p, &l).unwrap());
    }

    #[test]
    fn no_shared_variables_and_resource_exhaustion_are_distinct() {
        let l = LogicLimits::default();
        let p = BoolExpr::var("p");
        let q = BoolExpr::var("q");
        assert_eq!(
            craig_interpolant(&BoolExpr::and([p.clone(), !p.clone()]), &q, &l).unwrap(),
            BoolExpr::False
        );
        assert_eq!(
            craig_interpolant(&p, &BoolExpr::or([q.clone(), !q.clone()]), &l).unwrap(),
            BoolExpr::True
        );
        assert!(matches!(
            craig_interpolant(&p, &q, &l),
            Err(LogicError::InvalidInput(_))
        ));
        let tiny = LogicLimits { max_steps: 1, ..l };
        assert!(matches!(
            craig_interpolant(&p, &p, &tiny),
            Err(LogicError::LimitExceeded(_))
        ));
    }

    fn truth_table(mask: u8, x: &str, y: &str) -> BoolExpr {
        BoolExpr::or((0..4).filter(|row| (mask >> row) & 1 == 1).map(|row| {
            let literal = |name, bit| {
                if bit {
                    BoolExpr::var(name)
                } else {
                    !BoolExpr::var(name)
                }
            };
            BoolExpr::and([literal(x, row & 2 != 0), literal(y, row & 1 != 0)])
        }))
    }

    #[test]
    fn alternating_game_certificates_agree_with_every_binary_truth_table() {
        fn quantify(existential: bool, name: &str, body: QbfFormula) -> QbfFormula {
            if existential {
                QbfFormula::Exists(name.into(), Box::new(body))
            } else {
                QbfFormula::ForAll(name.into(), Box::new(body))
            }
        }
        let l = LogicLimits::default();
        for mask in 0..16 {
            for qx in [true, false] {
                for qy in [true, false] {
                    let inner =
                        |x| (0..2).any(|y| (mask & (1u8 << (2 * x + y)) != 0u8) == qy) == qy;
                    let truth = (0..2).any(|x| inner(x) == qx) == qx;
                    let sentence = quantify(
                        qx,
                        "x",
                        quantify(qy, "y", QbfFormula::Matrix(truth_table(mask, "x", "y"))),
                    );
                    let result = decide_qbf(&sentence, &l).unwrap();
                    assert_eq!(result.value, truth);
                    assert!(verify_qbf_certificate(&sentence, &result, &l).unwrap());
                }
            }
        }
    }

    #[test]
    fn quantified_cnf_certificates_cover_every_three_bit_truth_table() {
        let limits = LogicLimits::default();
        let names = ["x", "y", "z"];
        for table in 0..256_u32 {
            // Exclude precisely the rows where the truth table is zero.
            let matrix = BoolExpr::and((0..8).filter(|row| table & (1 << row) == 0).map(|row| {
                BoolExpr::or(names.iter().enumerate().map(|(i, name)| {
                    let bit = BoolExpr::var(*name);
                    if row & (1 << i) == 0 { bit } else { !bit }
                }))
            }));
            for prefix in 0..8 {
                let mut formula = QbfFormula::Matrix(matrix.clone());
                let mut expected = table;
                for (i, &name) in names.iter().enumerate().rev() {
                    let high = expected >> (1 << i);
                    if prefix & (1 << i) == 0 {
                        expected &= high;
                        formula = QbfFormula::ForAll(name.into(), Box::new(formula));
                    } else {
                        expected |= high;
                        formula = QbfFormula::Exists(name.into(), Box::new(formula));
                    }
                }
                let result = decide_qbf(&formula, &limits).unwrap();
                assert_eq!(result.value, expected & 1 != 0, "{formula:?}");
                assert!(
                    verify_qbf_certificate(&formula, &result, &limits).unwrap(),
                    "{formula:?}"
                );
            }
        }
    }

    #[test]
    fn projected_subgames_respect_shadowing_and_negated_parity() {
        use QbfFormula::*;
        let x = BoolExpr::var("x");
        let y = BoolExpr::var("y");
        let z = BoolExpr::var("z");
        let parity = BoolExpr::xor([x.clone(), z.clone(), BoolExpr::True]);
        let mut game = And(vec![
            Exists(
                "x".into(),
                Box::new(Matrix(x.clone().equivalent(y.clone()))),
            ),
            Not(Box::new(ForAll(
                "y".into(),
                Box::new(Matrix(y.equivalent(parity))),
            ))),
            Or(vec![Matrix(x.clone().implies(z)), Matrix(x)]),
        ]);
        for name in ["z", "y", "x"] {
            game = ForAll(name.into(), Box::new(game));
        }
        let limits = LogicLimits::default();
        let result = decide_qbf(&game, &limits).unwrap();
        assert!(result.value && verify_qbf_certificate(&game, &result, &limits).unwrap());
    }

    #[test]
    fn shared_suffixes_still_obey_expanded_certificate_limits() {
        let mut game = QbfFormula::Matrix(BoolExpr::True);
        for i in 0..32 {
            game = QbfFormula::ForAll(i.to_string(), Box::new(game));
        }
        let limits = LogicLimits::default().with_max_nodes(64);
        assert!(matches!(
            decide_qbf(&game, &limits),
            Err(LogicError::LimitExceeded("structure size"))
        ));
    }

    #[test]
    fn all_two_by_two_projections_agree_with_cdcl() {
        let l = LogicLimits::default();
        for left in 0..16 {
            let a = truth_table(left, "common", "hidden_a");
            for right in 0..16 {
                let b = truth_table(right, "common", "hidden_b");
                if sat_entails(&a, &b) {
                    let i = craig_interpolant(&a, &b, &l).unwrap();
                    assert!(sat_entails(&a, &i) && sat_entails(&i, &b));
                    assert!(i.free_vars().iter().all(|v| v == "common"));
                } else {
                    assert!(matches!(
                        craig_interpolant(&a, &b, &l),
                        Err(LogicError::InvalidInput(_))
                    ));
                }
            }
        }
    }
}
