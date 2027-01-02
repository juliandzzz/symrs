//! Deterministic SAT and model enumeration for propositional expressions.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Not;

use super::expr::{BoolExpr, TseitinCnf};

/// Finds one satisfying total assignment of the original variables, or `None`
/// if the expression is unsatisfiable. A true constant has an empty model.
pub fn satisfiable(expr: &BoolExpr) -> Option<BTreeMap<String, bool>> {
    let cnf = expr.to_tseitin_cnf();
    let mut solver = Solver::new(&cnf);
    solver.solve(true).then(|| solver.model(&cnf))
}

/// Returns at most `limit` distinct satisfying total assignments, in
/// deterministic solver order. Auxiliary variables never appear in the result.
/// A zero limit returns no models, even for the true constant.
pub fn all_models(expr: &BoolExpr, limit: usize) -> Vec<BTreeMap<String, bool>> {
    if limit == 0 {
        return Vec::new();
    }
    let cnf = expr.to_tseitin_cnf();
    let original_count = cnf.original_variables().len();
    let mut solver = Solver::new(&cnf);
    let mut models = Vec::new();
    while solver.solve(false) {
        models.push(solver.model(&cnf));
        if original_count == 0 || models.len() == limit {
            break;
        }
        solver.block_model(original_count);
    }
    models
}

/// Tests whether every assignment satisfies the expression.
pub fn is_tautology(expr: &BoolExpr) -> bool {
    is_contradiction(&expr.clone().negated())
}

/// Tests whether no assignment satisfies the expression.
pub fn is_contradiction(expr: &BoolExpr) -> bool {
    !Solver::new(&expr.to_tseitin_cnf()).solve(true)
}

/// Tests whether the expressions agree on every assignment of their combined
/// set of variables.
pub fn is_equivalent(left: &BoolExpr, right: &BoolExpr) -> bool {
    is_contradiction(&BoolExpr::xor([left.clone(), right.clone()]))
}

/// Tests whether every assignment satisfying `premise` also satisfies
/// `conclusion`. An unsatisfiable premise entails every conclusion.
pub fn entails(premise: &BoolExpr, conclusion: &BoolExpr) -> bool {
    is_contradiction(&BoolExpr::and([
        premise.clone(),
        conclusion.clone().negated(),
    ]))
}

/// Persistent CDCL SAT solver over a single Tseitin encoding.
///
/// Encodes the base propositional formula once and accepts incremental
/// blocking clauses between calls to [`Self::solve`] without discarding
/// learned clauses or VSIDS activity.
pub struct IncrementalSat {
    cnf: TseitinCnf,
    variables: HashMap<String, usize>,
    solver: Solver,
    has_model: bool,
    unsat: bool,
}

impl IncrementalSat {
    /// Builds an incremental solver from one Tseitin encoding of `expr`.
    #[must_use]
    pub fn new(expr: &BoolExpr) -> Self {
        let cnf = expr.to_tseitin_cnf();
        let variables = cnf
            .original_variables()
            .map(|(name, id)| (name.to_owned(), id - 1))
            .collect();
        let solver = Solver::new(&cnf);
        Self {
            cnf,
            variables,
            solver,
            has_model: false,
            unsat: false,
        }
    }

    /// Finds the next satisfying assignment under all accumulated clauses.
    pub fn solve(&mut self) -> Option<BTreeMap<String, bool>> {
        if self.unsat {
            self.has_model = false;
            return None;
        }
        if self.solver.solve(false) {
            self.has_model = true;
            Some(self.solver.model(&self.cnf))
        } else {
            self.has_model = false;
            if !crate::is_cancelled() {
                self.unsat = true;
            }
            None
        }
    }

    /// Blocks the last model's polarity on the named original variables.
    ///
    /// Deduplicates variable names. If no known original variables remain,
    /// the clause is empty and marks the solver unsatisfiable.
    pub fn block<S: AsRef<str>>(&mut self, names: impl IntoIterator<Item = S>) {
        if self.unsat || !self.has_model {
            return;
        }
        let mut seen = BTreeSet::new();
        let mut clause = Vec::new();
        for name in names {
            if let Some(&variable) = self.variables.get(name.as_ref())
                && seen.insert(variable)
            {
                clause.push(Literal::new(variable, !self.solver.model_value(variable)));
            }
        }
        if clause.is_empty() {
            self.unsat = true;
            self.has_model = false;
        } else {
            self.solver.add_clause(clause);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Literal(usize);

#[derive(Clone, Copy, Default)]
struct Assignment {
    value: Option<bool>,
    level: usize,
    reason: Option<usize>,
}

struct Solver {
    clauses: Vec<Vec<Literal>>,
    watches: Vec<Vec<usize>>,
    units: Vec<(Literal, usize)>,
    assignments: Vec<Assignment>,
    trail: Vec<Literal>,
    decision_starts: Vec<usize>,
    propagated: usize,
    phases: Vec<bool>,
    activity: Vec<f64>,
    activity_bump: f64,
}

impl Solver {
    fn new(cnf: &TseitinCnf) -> Self {
        let count = cnf.variable_count();
        let mut solver = Self {
            clauses: Vec::with_capacity(cnf.clauses().len()),
            watches: vec![Vec::new(); 2 * count],
            units: Vec::new(),
            assignments: vec![Assignment::default(); count],
            trail: Vec::with_capacity(count),
            decision_starts: Vec::new(),
            propagated: 0,
            phases: vec![false; count],
            activity: vec![0.0; count],
            activity_bump: 1.0,
        };
        for clause in cnf.clauses() {
            let literals: Vec<_> = clause.iter().copied().map(Literal::from_dimacs).collect();
            for &literal in &literals {
                solver.activity[literal.variable()] += 1.0;
            }
            solver.add_clause(literals);
        }
        solver
    }

    fn solve(&mut self, eliminate_pure: bool) -> bool {
        self.assignments.fill(Assignment::default());
        self.trail.clear();
        self.propagated = 0;
        self.decision_starts.clear();

        for index in 0..self.units.len() {
            let (literal, reason) = self.units[index];
            match literal.value(&self.assignments) {
                Some(false) => return false,
                Some(true) => {}
                None => self.assign(literal, Some(reason)),
            }
        }
        if eliminate_pure {
            if self.propagate().is_some() {
                return false;
            }
            // Pure choices preserve satisfiability, not the set of all models.
            self.assign_pure_literals();
        }

        loop {
            if crate::is_cancelled() {
                return false;
            }
            if let Some(conflict) = self.propagate() {
                if self.decision_starts.is_empty() {
                    return false;
                }
                let (learned, level) = self.analyze(conflict);
                let asserting = learned[0];
                self.backjump(level);
                let reason = self.add_clause(learned);
                self.assign(asserting, Some(reason));
            } else if let Some(literal) = self.branch() {
                self.decision_starts.push(self.trail.len());
                self.assign(literal, None);
            } else {
                return true;
            }
        }
    }

    fn model(&self, cnf: &TseitinCnf) -> BTreeMap<String, bool> {
        cnf.original_variables()
            .map(|(name, id)| (name.to_owned(), self.model_value(id - 1)))
            .collect()
    }

    fn block_model(&mut self, original_count: usize) {
        let block = (0..original_count)
            .map(|variable| Literal::new(variable, !self.model_value(variable)))
            .collect();
        self.add_clause(block);
    }

    fn model_value(&self, variable: usize) -> bool {
        self.assignments[variable]
            .value
            .expect("a complete SAT model")
    }

    fn add_clause(&mut self, literals: Vec<Literal>) -> usize {
        let index = self.clauses.len();
        match literals.as_slice() {
            [unit] => self.units.push((*unit, index)),
            [first, second, ..] => {
                self.watches[first.0].push(index);
                self.watches[second.0].push(index);
            }
            [] => unreachable!("encoding, learning and model blocking produce nonempty clauses"),
        }
        self.clauses.push(literals);
        index
    }

    fn assign(&mut self, literal: Literal, reason: Option<usize>) {
        let variable = literal.variable();
        debug_assert!(self.assignments[variable].value.is_none());
        self.assignments[variable] = Assignment {
            value: Some(literal.is_positive()),
            level: self.decision_starts.len(),
            reason,
        };
        self.phases[variable] = literal.is_positive();
        self.trail.push(literal);
    }

    fn propagate(&mut self) -> Option<usize> {
        while self.propagated < self.trail.len() {
            let falsified = !self.trail[self.propagated];
            self.propagated += 1;
            let mut slot = 0;
            while slot < self.watches[falsified.0].len() {
                let index = self.watches[falsified.0][slot];
                let clause = &mut self.clauses[index];
                if clause[0] == falsified {
                    clause.swap(0, 1);
                }
                let other = clause[0];
                let value = other.value(&self.assignments);
                if value == Some(true) {
                    slot += 1;
                    continue;
                }
                if let Some(replacement) = clause[2..]
                    .iter()
                    .position(|lit| lit.value(&self.assignments) != Some(false))
                {
                    clause.swap(1, replacement + 2);
                    self.watches[falsified.0].swap_remove(slot);
                    self.watches[clause[1].0].push(index);
                    continue;
                }
                if value == Some(false) {
                    return Some(index);
                }
                self.assign(other, Some(index));
                slot += 1;
            }
        }
        None
    }

    fn analyze(&mut self, conflict: usize) -> (Vec<Literal>, usize) {
        let current = self.decision_starts.len();
        let mut seen = vec![false; self.assignments.len()];
        let mut learned = Vec::new();
        let mut pending = 0;
        let mut reason = conflict;
        let mut reverse_trail = self.trail.iter().rev();
        // Resolve current-level literals in reverse implication order until
        // exactly one (the first UIP) remains in the learned clause.
        let asserting = loop {
            for &literal in &self.clauses[reason] {
                let variable = literal.variable();
                let level = self.assignments[variable].level;
                if level == 0 || seen[variable] {
                    continue;
                }
                seen[variable] = true;
                self.activity[variable] += self.activity_bump;
                if level == current {
                    pending += 1;
                } else {
                    learned.push(literal);
                }
            }
            let &pivot = reverse_trail
                .by_ref()
                .find(|lit| seen[lit.variable()])
                .expect("a current-level literal in the conflict cut");
            pending -= 1;
            if pending == 0 {
                break !pivot;
            }
            reason = self.assignments[pivot.variable()]
                .reason
                .expect("a non-UIP implication reason");
        };
        learned.push(asserting);
        let last = learned.len() - 1;
        learned.swap(0, last);

        self.activity_bump *= 1.05;
        if self.activity_bump > 1e100 {
            self.activity_bump *= 1e-100;
            for activity in &mut self.activity {
                *activity *= 1e-100;
            }
        }

        let mut backjump = 0;
        if let Some((index, level)) = learned
            .iter()
            .enumerate()
            .skip(1)
            .map(|(index, lit)| (index, self.assignments[lit.variable()].level))
            .max_by_key(|&(_, level)| level)
        {
            learned.swap(1, index);
            backjump = level;
        }
        (learned, backjump)
    }

    fn backjump(&mut self, level: usize) {
        let start = self.decision_starts[level];
        for literal in self.trail.drain(start..) {
            self.assignments[literal.variable()] = Assignment::default();
        }
        self.decision_starts.truncate(level);
        self.propagated = start;
    }

    fn branch(&self) -> Option<Literal> {
        self.assignments
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, assignment)| assignment.value.is_none())
            .max_by(|&(a, _), &(b, _)| self.activity[a].total_cmp(&self.activity[b]))
            .map(|(variable, _)| Literal::new(variable, self.phases[variable]))
    }

    fn assign_pure_literals(&mut self) {
        let mut polarities = vec![0_u8; self.assignments.len()];
        for clause in &self.clauses {
            if clause
                .iter()
                .any(|lit| lit.value(&self.assignments) == Some(true))
            {
                continue;
            }
            for &literal in clause {
                let variable = literal.variable();
                if self.assignments[variable].value.is_none() {
                    polarities[variable] |= 1 << u8::from(literal.is_positive());
                }
            }
        }
        for (variable, polarity) in polarities.into_iter().enumerate() {
            match polarity {
                1 => self.assign(Literal::new(variable, false), None),
                2 => self.assign(Literal::new(variable, true), None),
                _ => {}
            }
        }
    }
}

impl Literal {
    fn from_dimacs(literal: isize) -> Self {
        Self::new(literal.unsigned_abs() - 1, literal.is_positive())
    }

    fn new(variable: usize, positive: bool) -> Self {
        Self(variable * 2 + usize::from(!positive))
    }

    fn variable(self) -> usize {
        self.0 / 2
    }

    fn is_positive(self) -> bool {
        self.0 & 1 == 0
    }

    fn value(self, assignments: &[Assignment]) -> Option<bool> {
        assignments[self.variable()]
            .value
            .map(|value| value == self.is_positive())
    }
}

impl Not for Literal {
    type Output = Self;

    fn not(self) -> Self {
        Self(self.0 ^ 1)
    }
}
