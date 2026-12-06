//! Partial correctness of structured polynomial programs over the reals.

use std::collections::BTreeMap;

use symrs::{Polynomial, Symbol};
use thiserror::Error;

use crate::polynomial::{ExpansionError, PolynomialLimits, Work};
use crate::smt::{Formula, Model, SmtLimits, SmtResult, SmtUnknown, solve};

/// Assignments in a sequence execute in program order. While annotations are
/// assertions at the loop head, not assumptions about the transition.
#[derive(Clone, Debug)]
pub enum Stmt {
    Skip,
    Assign(Symbol, Polynomial),
    Seq(Vec<Self>),
    If {
        cond: Formula,
        then_branch: Box<Self>,
        else_branch: Box<Self>,
    },
    While {
        cond: Formula,
        invariant: Formula,
        body: Box<Self>,
    },
    Assert(Formula),
}

#[derive(Clone, Copy, Debug)]
pub struct VcLimits {
    max_visits: usize,
    polynomial: PolynomialLimits,
}

impl VcLimits {
    pub const fn new(max_visits: usize, polynomial: PolynomialLimits) -> Self {
        Self {
            max_visits,
            polynomial,
        }
    }
}

impl Default for VcLimits {
    fn default() -> Self {
        Self::new(200_000, PolynomialLimits::default())
    }
}

#[derive(Debug, Error)]
pub enum VcError {
    #[error("VC generation exceeds its syntax visit or nesting limit")]
    SyntaxLimit,
    #[error(transparent)]
    Expansion(#[from] ExpansionError),
}

/// A loop ID identifies one syntactic cutpoint within this VC generation run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VcKind {
    Entry,
    LoopInitialization,
    LoopPreservation(usize),
    LoopExit(usize),
}

#[derive(Debug)]
pub struct VerificationCondition {
    kind: VcKind,
    formula: Formula,
}

impl VerificationCondition {
    pub fn kind(&self) -> VcKind {
        self.kind
    }

    /// The universally quantified implication, represented with free variables.
    pub fn formula(&self) -> &Formula {
        &self.formula
    }
}

#[derive(Debug)]
pub enum VcOutcome {
    Valid,
    /// A counterexample to this obligation, not necessarily a reachable state.
    Counterexample(Model),
    Unknown(SmtUnknown),
}

#[derive(Debug)]
pub struct VerificationReport {
    obligations: Vec<(VerificationCondition, VcOutcome)>,
}

impl VerificationReport {
    pub fn is_verified(&self) -> bool {
        self.obligations
            .iter()
            .all(|(_, outcome)| matches!(outcome, VcOutcome::Valid))
    }

    pub fn obligations(
        &self,
    ) -> impl ExactSizeIterator<Item = (&VerificationCondition, &VcOutcome)> {
        self.obligations.iter().map(|(vc, outcome)| (vc, outcome))
    }
}

impl Stmt {
    /// Computes the liberal weakest precondition, using loop invariants as cutpoints.
    pub fn weakest_precondition(&self, post: &Formula) -> Result<Formula, VcError> {
        self.weakest_precondition_with_limits(post, VcLimits::default())
    }

    /// Computes the weakest precondition with explicit syntax and polynomial limits.
    pub fn weakest_precondition_with_limits(
        &self,
        post: &Formula,
        limits: VcLimits,
    ) -> Result<Formula, VcError> {
        let mut generation = Generation::new(limits);
        let post = generation.copy(post)?;
        generation.wp(self, post, 0, false)
    }

    /// Generates the entry, preservation, and exit obligations of the annotated triple.
    pub fn generate_vcs(
        &self,
        pre: &Formula,
        post: &Formula,
    ) -> Result<Vec<VerificationCondition>, VcError> {
        self.generate_vcs_with_limits(pre, post, VcLimits::default())
    }

    /// Generates the triple’s obligations with explicit syntax and polynomial limits.
    pub fn generate_vcs_with_limits(
        &self,
        pre: &Formula,
        post: &Formula,
        limits: VcLimits,
    ) -> Result<Vec<VerificationCondition>, VcError> {
        let mut generation = Generation::new(limits);
        let post = generation.copy(post)?;
        let entry = generation.wp(self, post, 0, true)?;
        let pre = generation.copy(pre)?;
        let kind = if matches!(self, Self::While { .. }) {
            VcKind::LoopInitialization
        } else {
            VcKind::Entry
        };
        generation.finish(kind, pre.implies(entry))
    }

    /// Discharges the triple’s obligations by searching for exact countermodels.
    pub fn verify(&self, pre: &Formula, post: &Formula) -> Result<VerificationReport, VcError> {
        self.verify_with_limits(pre, post, VcLimits::default(), SmtLimits::default())
    }

    /// Verifies the triple with separate limits for VC generation and SMT solving.
    pub fn verify_with_limits(
        &self,
        pre: &Formula,
        post: &Formula,
        vc_limits: VcLimits,
        smt_limits: SmtLimits,
    ) -> Result<VerificationReport, VcError> {
        let obligations = self
            .generate_vcs_with_limits(pre, post, vc_limits)?
            .into_iter()
            .map(|vc| {
                let outcome = match solve(&!vc.formula.clone(), smt_limits) {
                    SmtResult::Unsat => VcOutcome::Valid,
                    SmtResult::Sat(model) => VcOutcome::Counterexample(model),
                    SmtResult::Unknown(reason) => VcOutcome::Unknown(reason),
                };
                (vc, outcome)
            })
            .collect();
        Ok(VerificationReport { obligations })
    }
}

/// Computes the liberal weakest precondition for loop-free code (assertions
/// must hold). For annotated loops this returns the relative precondition
/// using the supplied invariant as a cutpoint; use `generate_vcs` to check
/// the accompanying preservation and exit conditions.
pub fn weakest_precondition(
    statement: &Stmt,
    post: &Formula,
    limits: VcLimits,
) -> Result<Formula, VcError> {
    statement.weakest_precondition_with_limits(post, limits)
}

/// Generates the entry, preservation, and exit obligations of the annotated
/// triple. For a loop in a larger statement its initialization is represented
/// compositionally in the enclosing entry or preservation implication.
pub fn generate_vcs(
    pre: &Formula,
    statement: &Stmt,
    post: &Formula,
    limits: VcLimits,
) -> Result<Vec<VerificationCondition>, VcError> {
    statement.generate_vcs_with_limits(pre, post, limits)
}

/// Discharges every generated condition by searching for an exact countermodel.
pub fn verify_hoare_triple(
    pre: &Formula,
    statement: &Stmt,
    post: &Formula,
    vc_limits: VcLimits,
    smt_limits: SmtLimits,
) -> Result<VerificationReport, VcError> {
    statement.verify_with_limits(pre, post, vc_limits, smt_limits)
}

struct Generation {
    remaining: usize,
    work: Work,
    next_loop: usize,
    obligations: Vec<VerificationCondition>,
}

impl Generation {
    fn new(limits: VcLimits) -> Self {
        Self {
            remaining: limits.max_visits,
            work: Work::new(limits.polynomial),
            next_loop: 0,
            obligations: Vec::new(),
        }
    }

    fn finish(
        mut self,
        kind: VcKind,
        entry: Formula,
    ) -> Result<Vec<VerificationCondition>, VcError> {
        self.push(kind, entry)?;
        self.obligations.rotate_right(1);
        Ok(self.obligations)
    }

    fn wp(
        &mut self,
        statement: &Stmt,
        post: Formula,
        depth: usize,
        emit_vcs: bool,
    ) -> Result<Formula, VcError> {
        self.visit(depth)?;
        let formula = match statement {
            Stmt::Skip => post,
            Stmt::Assign(variable, value) => {
                self.work.validate(value)?;
                let map = BTreeMap::from([(variable.clone(), value.clone())]);
                self.substitute(post, &map, 0)?
            }
            Stmt::Assert(assertion) => all(self.copy(assertion)?, post),
            Stmt::Seq(stmts) => {
                let mut next = post;
                for stmt in stmts.iter().rev() {
                    next = self.wp(stmt, next, depth + 1, emit_vcs)?;
                }
                next
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let condition = self.copy(cond)?;
                let alternative = self.copy(&post)?;
                let yes = self.wp(then_branch, post, depth + 1, emit_vcs)?;
                let no = self.wp(else_branch, alternative, depth + 1, emit_vcs)?;
                all(condition.clone().implies(yes), (!condition).implies(no))
            }
            Stmt::While {
                cond,
                invariant,
                body,
            } => {
                let head = self.copy(invariant)?;
                if emit_vcs {
                    let id = self.next_loop;
                    self.next_loop += 1;
                    let condition = self.copy(cond)?;
                    let body_post = self.copy(&head)?;
                    let preserved = self.wp(body, body_post, depth + 1, true)?;
                    self.push(
                        VcKind::LoopPreservation(id),
                        all(head.clone(), condition.clone()).implies(preserved),
                    )?;
                    self.push(
                        VcKind::LoopExit(id),
                        all(head.clone(), !condition).implies(post),
                    )?;
                }
                head
            }
        };
        self.scan(&formula, 0)?;
        Ok(formula)
    }

    fn copy(&mut self, formula: &Formula) -> Result<Formula, VcError> {
        self.scan(formula, 0)?;
        Ok(formula.clone())
    }

    fn push(&mut self, kind: VcKind, formula: Formula) -> Result<(), VcError> {
        self.scan(&formula, 0)?;
        self.obligations
            .push(VerificationCondition { kind, formula });
        Ok(())
    }

    fn scan(&mut self, formula: &Formula, depth: usize) -> Result<(), VcError> {
        self.visit(depth)?;
        match formula {
            Formula::Not(child) => self.scan(child, depth + 1)?,
            Formula::And(children) | Formula::Or(children) => {
                for child in children {
                    self.scan(child, depth + 1)?;
                }
            }
            Formula::Iff(a, b) | Formula::Implies(a, b) => {
                self.scan(a, depth + 1)?;
                self.scan(b, depth + 1)?;
            }
            Formula::Atom(p, _) => self.work.validate(p)?,
            Formula::True | Formula::False | Formula::Prop(_) => {}
        }
        Ok(())
    }

    fn substitute(
        &mut self,
        formula: Formula,
        map: &BTreeMap<Symbol, Polynomial>,
        depth: usize,
    ) -> Result<Formula, VcError> {
        self.visit(depth)?;
        Ok(match formula {
            Formula::Atom(p, relation) => Formula::atom(self.work.compose(&p, map)?, relation),
            Formula::Not(child) => !self.substitute(*child, map, depth + 1)?,
            Formula::And(children) => Formula::And(self.substitute_all(children, map, depth)?),
            Formula::Or(children) => Formula::Or(self.substitute_all(children, map, depth)?),
            Formula::Implies(a, b) => self
                .substitute(*a, map, depth + 1)?
                .implies(self.substitute(*b, map, depth + 1)?),
            Formula::Iff(a, b) => Formula::Iff(
                Box::new(self.substitute(*a, map, depth + 1)?),
                Box::new(self.substitute(*b, map, depth + 1)?),
            ),
            other => other,
        })
    }

    fn substitute_all(
        &mut self,
        formulas: Vec<Formula>,
        map: &BTreeMap<Symbol, Polynomial>,
        depth: usize,
    ) -> Result<Vec<Formula>, VcError> {
        formulas
            .into_iter()
            .map(|child| self.substitute(child, map, depth + 1))
            .collect()
    }

    fn visit(&mut self, depth: usize) -> Result<(), VcError> {
        if depth > 128 {
            return Err(VcError::SyntaxLimit);
        }
        self.remaining = self.remaining.checked_sub(1).ok_or(VcError::SyntaxLimit)?;
        Ok(())
    }
}

fn all(a: Formula, b: Formula) -> Formula {
    match (a, b) {
        (Formula::True, other) | (other, Formula::True) => other,
        (Formula::False, _) | (_, Formula::False) => Formula::False,
        (a, b) => Formula::And(vec![a, b]),
    }
}

#[cfg(test)]
mod tests {
    use symrs::Expr;

    use super::*;
    use crate::invariant::InvariantMode;
    use crate::smt::RelationOp;
    use crate::test_support::{ideal, n, names, p, pow, sub, v};
    use crate::transition::Transition;

    #[test]
    fn synthesized_invariant_discharges_triple_and_refutes_buggy_postcondition() {
        let [a, s] = names(["a", "s"]);
        let initial_conditions = [p(v("a")), p(sub(v("s"), n(1)))];
        let update_a = p(Expr::add([v("a"), n(1)]));
        let update_s = p(Expr::add([v("s"), Expr::mul([n(2), v("a")]), n(3)]));
        let initial = ideal(&[a.clone(), s.clone()], initial_conditions.clone());
        let transition = Transition::new(
            [a.clone(), s.clone()],
            [(a.clone(), update_a.clone()), (s.clone(), update_s.clone())],
        )
        .unwrap();
        let synthesized = transition
            .synthesize_invariants(&initial, 2, InvariantMode::Fixed)
            .unwrap();
        assert!(!synthesized.is_empty());
        let stmt = Stmt::While {
            cond: Formula::atom(p(sub(v("a"), n(2))), RelationOp::Lt),
            invariant: equations(synthesized),
            body: Box::new(Stmt::Seq(vec![
                Stmt::Assign(s, update_s),
                Stmt::Assign(a, update_a),
            ])),
        };
        let pre = equations(initial_conditions);
        let square = pow(Expr::add([v("a"), n(1)]), 2);
        let post = Formula::atom(p(sub(v("s"), square.clone())), RelationOp::Eq);
        let limits = VcLimits::default();
        let smt = SmtLimits::default();
        let report = stmt.verify(&pre, &post).unwrap();
        assert!(report.is_verified(), "{report:?}");
        assert_eq!(
            report
                .obligations()
                .map(|(vc, _)| vc.kind())
                .collect::<Vec<_>>(),
            [
                VcKind::LoopInitialization,
                VcKind::LoopPreservation(0),
                VcKind::LoopExit(0)
            ]
        );
        let buggy = Formula::atom(p(sub(v("s"), Expr::add([square, n(1)]))), RelationOp::Eq);
        let report = stmt.verify_with_limits(&pre, &buggy, limits, smt).unwrap();
        let (exit, result) = report
            .obligations()
            .find(|(vc, _)| vc.kind() == VcKind::LoopExit(0))
            .unwrap();
        let VcOutcome::Counterexample(model) = result else {
            panic!("{report:?}");
        };
        assert!(model.satisfies(&!exit.formula().clone(), smt).unwrap());
    }

    #[test]
    fn conditionals_assertions_and_sequential_substitution_use_the_correct_state() {
        let [x, y] = names(["x", "y"]);
        let cond = Formula::Prop("step".into());
        let post = Formula::atom(p(sub(v("y"), n(2))), RelationOp::Eq);
        let stmt = Stmt::If {
            cond,
            then_branch: Box::new(Stmt::Seq(vec![
                Stmt::Assign(x, p(n(2))),
                Stmt::Assign(y.clone(), p(v("x"))),
                Stmt::Assert(post.clone()),
            ])),
            else_branch: Box::new(Stmt::Assign(y, p(n(2)))),
        };
        let wp = stmt.weakest_precondition(&post).unwrap();
        assert!(matches!(
            solve(&!wp, SmtLimits::default()),
            SmtResult::Unsat
        ));
        assert!(matches!(
            stmt.weakest_precondition_with_limits(
                &post,
                VcLimits::new(1, PolynomialLimits::default())
            ),
            Err(VcError::SyntaxLimit)
        ));
        let vcs = stmt.generate_vcs(&Formula::True, &post).unwrap();
        assert_eq!(vcs.len(), 1);
        assert_eq!(vcs[0].kind(), VcKind::Entry);
        assert!(matches!(
            solve(&!vcs[0].formula().clone(), SmtLimits::default()),
            SmtResult::Unsat
        ));
        let rejected_assertion = Stmt::Assert(Formula::False);
        let report = verify_hoare_triple(
            &Formula::True,
            &rejected_assertion,
            &Formula::True,
            VcLimits::default(),
            SmtLimits::default(),
        )
        .unwrap();
        assert!(matches!(
            report.obligations().next().unwrap().1,
            VcOutcome::Counterexample(_)
        ));
    }

    fn equations(polynomials: impl IntoIterator<Item = Polynomial>) -> Formula {
        Formula::And(
            polynomials
                .into_iter()
                .map(|p| Formula::atom(p, RelationOp::Eq))
                .collect(),
        )
    }
}
