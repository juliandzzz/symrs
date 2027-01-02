//! Ordered, branch-aware Piecewise values over the supported exact predicates.
//!
//! Unknown conditions are retained as explicit path constraints; they never
//! select a later branch. The polynomial equation adapter consumes those paths
//! and returns rational roots only when branch conditions are consistent.

use std::collections::TryReserveError;

use thiserror::Error;

use crate::math::assumptions::{Assumptions, Predicate};
use crate::math::numeric_predicates::PredicateDecision;
use crate::math::polynomial_solver::{PolynomialSolveError, solve_polynomial_system};
use crate::{Cancelled, Expr, Polynomial, PolynomialError, Symbol};

/// One ordered expression and the predicate that selects it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PiecewiseBranch {
    /// Value returned when the condition is the first true condition.
    pub value: Expr,
    /// The predicate tested for this branch.
    pub condition: Predicate,
}

/// An ordered Piecewise expression with an optional final default value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Piecewise {
    branches: Vec<PiecewiseBranch>,
    default: Option<Expr>,
}

/// A predicate test along an ordered Piecewise execution path.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BranchCondition {
    /// The predicate whose truth value constrains this path.
    pub predicate: Predicate,
    /// Whether this path requires the predicate to hold.
    pub matches: bool,
}

/// A result for an unresolved Piecewise path.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UnresolvedBranchResult {
    /// This branch produces a defined expression on the retained path.
    Defined(Expr),
    /// No branch matches on this retained path and no default was supplied.
    Undefined,
}

/// One possible outcome retained because at least one condition is unknown.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UnresolvedPiecewiseBranch {
    /// The selected source branch; None denotes the default or uncovered path.
    pub branch_index: Option<usize>,
    /// Ordered predicate tests required for this outcome.
    pub path_conditions: Vec<BranchCondition>,
    /// The defined or undefined outcome on that path.
    pub result: UnresolvedBranchResult,
}

/// The conservative result of evaluating an ordered Piecewise expression.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PiecewiseEvaluation {
    /// A branch is uniquely selected under the supplied facts.
    Selected {
        /// The selected branch, or None for the default.
        branch_index: Option<usize>,
        /// The selected expression, retaining its domain restrictions.
        value: Expr,
        /// Known tests and their expected truth values, retained for consumers.
        path_conditions: Vec<BranchCondition>,
    },
    /// A predicate remains unresolved.
    Conditional {
        /// All consistent outcomes, including uncovered paths.
        branches: Vec<UnresolvedPiecewiseBranch>,
    },
    /// Every branch condition is known false and no default exists.
    Undefined {
        /// The tests establishing that the expression has no defined branch.
        path_conditions: Vec<BranchCondition>,
    },
}

/// Errors while constructing a Piecewise value.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum PiecewiseError {
    /// Storage for the result could not be allocated.
    #[error(transparent)]
    Allocation(#[from] TryReserveError),
    /// An active cancellation scope interrupted the operation.
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
}

/// Whether an equation root is established or remains branch-conditional.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EquationRootCertainty {
    /// The root and every path test were decided under the supplied facts.
    Certain,
    /// The root satisfies the polynomial, but one or more path tests are unknown.
    Conditional,
}

/// One rational root of a piecewise polynomial equation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PiecewiseEquationRoot {
    /// The exact rational value assigned to the declared variable.
    pub value: Expr,
    /// The source branch; None denotes the default branch.
    pub branch_index: Option<usize>,
    /// The Piecewise path the root must satisfy.
    pub path_conditions: Vec<BranchCondition>,
    /// Whether the retained path was fully decided.
    pub certainty: EquationRootCertainty,
}

/// Errors from solving a one-variable piecewise polynomial equation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum PiecewiseEquationError {
    /// A branch value is outside the unguarded exact polynomial fragment.
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    /// The existing exact solver rejected a non-zero-dimensional or over-limit equation.
    #[error(transparent)]
    Solver(#[from] PolynomialSolveError),
    /// Storage for the result could not be allocated.
    #[error(transparent)]
    Allocation(#[from] TryReserveError),
    /// An active cancellation scope interrupted the operation.
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    /// The existing solver returned a tuple with an unexpected coordinate count.
    #[error("piecewise equation solver returned an invalid root tuple")]
    InvalidRootTuple,
}

impl Piecewise {
    /// Builds an ordered Piecewise value from (value, condition) pairs.
    ///
    /// # Errors
    /// Returns an error on cancellation or if branch storage cannot be allocated.
    pub fn new(
        branches: impl IntoIterator<Item = (Expr, Predicate)>,
        default: Option<Expr>,
    ) -> Result<Self, PiecewiseError> {
        crate::check_cancelled()?;
        let branches = branches.into_iter();
        let mut stored = Vec::new();
        stored.try_reserve(branches.size_hint().0)?;
        for (value, condition) in branches {
            crate::check_cancelled()?;
            stored.try_reserve(1)?;
            stored.push(PiecewiseBranch { value, condition });
        }
        Ok(Self {
            branches: stored,
            default,
        })
    }

    /// Returns the ordered conditional branches.
    #[must_use]
    pub fn branches(&self) -> &[PiecewiseBranch] {
        &self.branches
    }

    /// Returns the optional final default expression.
    #[must_use]
    pub fn default(&self) -> Option<&Expr> {
        self.default.as_ref()
    }

    /// Simplifies values under their effective first-match paths. A forced
    /// branch becomes the default; earlier unknown guards stay in source order.
    /// Cancellation leaves the original expression unchanged.
    #[must_use]
    pub fn refine(&self, assumptions: &Assumptions) -> Self {
        let mut remaining = assumptions.clone();
        let mut branches = Vec::<PiecewiseBranch>::new();
        let mut default = self.default.as_ref();
        let mut last_mergeable = false;
        let mut dropped_domains = Vec::new();

        for branch in &self.branches {
            if crate::check_cancelled().is_err() {
                return self.clone();
            }
            let guard = &branch.condition;
            let decision = split_guard(&mut remaining, guard);
            match decision {
                Guard::Skip | Guard::Take => {
                    // A contradiction may rule out one side of a test even
                    // though its operands are only conditionally defined.
                    if !assumptions.domains_proved(guard) {
                        dropped_domains.extend(guard_domains(guard));
                    }
                    if matches!(decision, Guard::Take) {
                        default = Some(&branch.value);
                        break;
                    }
                }
                Guard::Split(selected) => {
                    let value = selected
                        .refine(&branch.value)
                        .with_conditions(dropped_domains.iter().cloned());
                    // Any must not demand a later operand on an earlier match.
                    let mergeable = assumptions.domains_proved(guard);
                    if mergeable
                        && last_mergeable
                        && let Some(previous) = branches.last_mut()
                        && previous.value == value
                    {
                        previous.extend_guard(guard);
                    } else {
                        branches.push(PiecewiseBranch {
                            value,
                            condition: guard.clone(),
                        });
                    }
                    last_mergeable = mergeable;
                }
                Guard::Impossible => {
                    default = None;
                    break;
                }
            }
        }
        let default = default.map(|value| remaining.refine(value).with_conditions(dropped_domains));
        if crate::check_cancelled().is_err() {
            return self.clone();
        }
        if last_mergeable && branches.last().map(|branch| &branch.value) == default.as_ref() {
            branches.pop();
        }
        Self { branches, default }
    }

    /// Evaluates in source order, preserving original indices and operand
    /// domains. Unresolved guards retain every consistent continuation.
    #[must_use]
    pub fn evaluate(&self, assumptions: &Assumptions) -> PiecewiseEvaluation {
        let mut outcomes = self.outcomes(assumptions);
        let Some(first) = outcomes.next() else {
            return PiecewiseEvaluation::Conditional {
                branches: Vec::new(),
            };
        };
        if let Some(second) = outcomes.next() {
            return PiecewiseEvaluation::Conditional {
                branches: [first, second].into_iter().chain(outcomes).collect(),
            };
        }
        let UnresolvedPiecewiseBranch {
            branch_index,
            path_conditions,
            result,
        } = first;
        match result {
            UnresolvedBranchResult::Defined(value) => PiecewiseEvaluation::Selected {
                branch_index,
                value,
                path_conditions,
            },
            UnresolvedBranchResult::Undefined => PiecewiseEvaluation::Undefined { path_conditions },
        }
    }

    fn outcomes(
        &self,
        assumptions: &Assumptions,
    ) -> impl Iterator<Item = UnresolvedPiecewiseBranch> {
        let mut remaining = assumptions.clone();
        let mut branches = self.branches.iter().enumerate();
        let mut finished = false;
        std::iter::from_fn(move || {
            if finished {
                return None;
            }
            for (index, branch) in branches.by_ref() {
                match split_guard(&mut remaining, &branch.condition) {
                    Guard::Skip => continue,
                    Guard::Take => finished = true,
                    Guard::Split(_) => {}
                    Guard::Impossible => {
                        finished = true;
                        return None;
                    }
                }
                return Some(self.outcome(Some(index), Some(&branch.value)));
            }
            finished = true;
            Some(self.outcome(None, self.default.as_ref()))
        })
    }

    fn outcome(
        &self,
        branch_index: Option<usize>,
        value: Option<&Expr>,
    ) -> UnresolvedPiecewiseBranch {
        let count = branch_index.map_or(self.branches.len(), |index| index + 1);
        let prefix = &self.branches[..count];
        let path_conditions = prefix
            .iter()
            .enumerate()
            .map(|(index, branch)| BranchCondition {
                predicate: branch.condition.clone(),
                matches: Some(index) == branch_index,
            })
            .collect();
        let result = match value {
            Some(expr) => UnresolvedBranchResult::Defined(
                expr.with_conditions(
                    prefix
                        .iter()
                        .flat_map(|branch| guard_domains(&branch.condition)),
                ),
            ),
            None => UnresolvedBranchResult::Undefined,
        };
        UnresolvedPiecewiseBranch {
            branch_index,
            path_conditions,
            result,
        }
    }
}

/// Solves each defined branch of a univariate polynomial Piecewise equation.
///
/// The existing rational polynomial solver supplies candidate roots. Each root
/// is checked against the ordered path by adding an exact variable equality to
/// a copy of the assumption environment. Inconsistent roots are discarded;
/// unknown path tests produce Conditional results rather than being accepted as
/// unconditional roots. Outcomes are solved in source order.
///
/// # Errors
/// Returns an error on cancellation, allocation failure, a guarded or
/// non-polynomial value, a solver failure, or an invalid solver tuple.
pub fn solve_piecewise_polynomial_equation(
    piecewise: &Piecewise,
    variable: &Symbol,
    assumptions: &Assumptions,
) -> Result<Vec<PiecewiseEquationRoot>, PiecewiseEquationError> {
    let mut roots = Vec::new();
    crate::check_cancelled()?;
    for branch in piecewise.outcomes(assumptions) {
        crate::check_cancelled()?;
        if let UnresolvedBranchResult::Defined(value) = branch.result {
            solve_one_branch(
                &value,
                branch.branch_index,
                &branch.path_conditions,
                variable,
                assumptions,
                &mut roots,
            )?;
        }
    }
    Ok(roots)
}

impl PiecewiseBranch {
    fn extend_guard(&mut self, next: &Predicate) {
        match &mut self.condition {
            Predicate::Any(guards) => guards.push(next.clone()),
            first => *first = Predicate::Any(vec![first.clone(), next.clone()]),
        }
    }
}

fn guard_domains(guard: &Predicate) -> impl Iterator<Item = crate::DomainCondition> {
    guard
        .operands()
        .into_iter()
        .flat_map(|operand| operand.domain_conditions().iter().cloned())
}

enum Guard {
    Skip,
    Take,
    Split(Assumptions),
    Impossible,
}

// Keep the false continuation in place; only a genuine fork needs two environments.
fn split_guard(remaining: &mut Assumptions, condition: &Predicate) -> Guard {
    match remaining.decide(condition) {
        PredicateDecision::True => Guard::Take,
        PredicateDecision::False => Guard::Skip,
        PredicateDecision::Unknown => {
            let selected = remaining.with_assumption(condition.clone(), true);
            let fallthrough = remaining.assume(condition.clone(), false);
            match (selected, fallthrough) {
                (Ok(selected), Ok(())) => Guard::Split(selected),
                (Err(_), Ok(())) => Guard::Skip,
                (Ok(selected), Err(_)) => {
                    *remaining = selected;
                    Guard::Take
                }
                (Err(_), Err(_)) => Guard::Impossible,
            }
        }
    }
}

fn solve_one_branch(
    expression: &Expr,
    branch_index: Option<usize>,
    path_conditions: &[BranchCondition],
    variable: &Symbol,
    assumptions: &Assumptions,
    roots: &mut Vec<PiecewiseEquationRoot>,
) -> Result<(), PiecewiseEquationError> {
    let polynomial = Polynomial::from_expr(expression)?;
    let solution_set = solve_polynomial_system(
        std::slice::from_ref(&polynomial),
        std::slice::from_ref(variable),
    )?;
    for solution in solution_set.solutions() {
        crate::check_cancelled()?;
        let [rational] = solution.as_slice() else {
            return Err(PiecewiseEquationError::InvalidRootTuple);
        };
        let value = Expr::rational(rational.numer().clone(), rational.denom().clone())
            .expect("a normalized rational has a nonzero denominator");
        let variable_expression = Expr::symbol(variable.name());
        let Ok(root_assumptions) =
            assumptions.with_assumption(Predicate::equal(variable_expression, value.clone()), true)
        else {
            continue;
        };

        let mut compatible = true;
        let mut unresolved = false;
        for condition in path_conditions {
            crate::check_cancelled()?;
            match root_assumptions.decide(&condition.predicate) {
                PredicateDecision::True if condition.matches => {}
                PredicateDecision::False if !condition.matches => {}
                PredicateDecision::True | PredicateDecision::False => {
                    compatible = false;
                    break;
                }
                PredicateDecision::Unknown => unresolved = true,
            }
        }
        if compatible {
            roots.try_reserve(1)?;
            roots.push(PiecewiseEquationRoot {
                value,
                branch_index,
                path_conditions: path_conditions.to_vec(),
                certainty: if unresolved {
                    EquationRootCertainty::Conditional
                } else {
                    EquationRootCertainty::Certain
                },
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DomainCondition, ExprError, substitute};
    use std::collections::HashMap;

    fn assumptions_with_unrelated_positive_facts(count: usize) -> Assumptions {
        let mut assumptions = Assumptions::new();
        for index in 0..count {
            assumptions
                .assume(Predicate::positive(Expr::symbol(format!("u{index}"))), true)
                .expect("consistent positive facts");
        }
        assumptions
    }

    fn four_branch_equation(roots: [i64; 4]) -> Piecewise {
        let x = Expr::symbol("x");
        let value = |root: i64| Expr::add([x.clone(), Expr::integer(-root)]);
        Piecewise::new(
            [
                (value(roots[0]), Predicate::positive(Expr::symbol("p"))),
                (value(roots[1]), Predicate::positive(Expr::symbol("q"))),
                (value(roots[2]), Predicate::positive(Expr::symbol("r"))),
            ],
            Some(value(roots[3])),
        )
        .expect("linear branches")
    }

    #[test]
    fn equation_solver_returns_every_source_path_with_many_facts() {
        let assumptions = assumptions_with_unrelated_positive_facts(256);
        for roots in [[1, 2, 3, 4], [1; 4]] {
            let equation = four_branch_equation(roots);
            let solved =
                solve_piecewise_polynomial_equation(&equation, &Symbol::new("x"), &assumptions)
                    .expect("linear equations");
            assert_eq!(solved.len(), roots.len());
            for (index, (root, expected)) in solved.iter().zip(roots).enumerate() {
                assert_eq!(root.branch_index, (index < 3).then_some(index));
                assert_eq!(root.value, Expr::integer(expected));
                assert_eq!(root.certainty, EquationRootCertainty::Conditional);
            }
        }
    }

    #[test]
    fn many_independent_guards_keep_all_branches_and_fallthrough() {
        for count in [16, 160, 320] {
            let assumptions = assumptions_with_unrelated_positive_facts(count);
            let branches = (0..count).map(|i| {
                (
                    Expr::integer(i),
                    Predicate::positive(Expr::symbol(format!("p{i}"))),
                )
            });
            let source = Piecewise::new(branches, Some(Expr::integer(-1))).unwrap();
            assert_eq!(source.branches().len(), count);
            assert_eq!(source.refine(&assumptions), source);
            let PiecewiseEvaluation::Conditional { branches } = source.evaluate(&assumptions)
            else {
                panic!("expected alternatives");
            };
            assert_eq!(branches.len(), count + 1);
            for (index, branch) in branches[..count].iter().enumerate() {
                assert_eq!(branch.branch_index, Some(index));
                assert_eq!(
                    branch.result,
                    UnresolvedBranchResult::Defined(Expr::integer(index))
                );
                assert_eq!(branch.path_conditions.len(), index + 1);
                assert!(branch.path_conditions[index].matches);
            }
            assert_eq!(branches[count].branch_index, None);
            assert_eq!(
                branches[count].result,
                UnresolvedBranchResult::Defined(Expr::integer(-1))
            );
            assert_eq!(branches[count].path_conditions.len(), count);
            assert!(
                branches[count]
                    .path_conditions
                    .iter()
                    .all(|test| !test.matches)
            );
        }
    }

    #[test]
    fn refine_uses_positive_and_complement_paths_without_changing_source_indices() {
        let x = Expr::symbol("x");
        let positive = Predicate::positive(x.clone());
        let assumptions = Assumptions::new()
            .with_assumption(Predicate::Real(x.clone()), true)
            .unwrap();
        let source = Piecewise::new(
            [
                (crate::abs(&x), positive.clone()),
                (Expr::integer(9), positive.clone()),
                (crate::abs(&x), positive.complement()),
                (Expr::integer(10), Predicate::positive(Expr::symbol("y"))),
            ],
            Some(Expr::integer(11)),
        )
        .unwrap();
        let refined = source.refine(&assumptions);
        assert_eq!(
            refined,
            Piecewise::new([(x.clone(), positive)], Some(-&x)).unwrap()
        );
        let PiecewiseEvaluation::Conditional { branches } = source.evaluate(&assumptions) else {
            panic!("expected both signs");
        };
        assert_eq!(branches.len(), 2);
        assert_eq!(branches[1].branch_index, Some(2));
    }

    #[test]
    fn merge_refined_neighbors_in_order_and_use_their_joint_complement() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let guards = vec![
            Predicate::positive(x.clone()),
            Predicate::positive(y.clone()),
            Predicate::positive(Expr::symbol("z")),
        ];
        let assumptions = Assumptions::new()
            .with_assumption(Predicate::Real(x.clone()), true)
            .unwrap()
            .with_assumption(Predicate::Real(y.clone()), true)
            .unwrap();
        let source = Piecewise::new(
            [
                (crate::abs(&x), guards[0].clone()),
                (x.clone(), guards[1].clone()),
                (x.clone(), guards[2].clone()),
            ],
            Some(crate::abs(&x) + crate::abs(&y)),
        )
        .unwrap();
        let refined = source.refine(&assumptions);
        assert_eq!(
            refined,
            Piecewise::new([(x.clone(), Predicate::Any(guards))], Some(-&x - &y)).unwrap()
        );
        assert_eq!(refined.refine(&assumptions), refined);
    }

    #[test]
    fn unproved_later_domain_never_restricts_an_earlier_match() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let first = Predicate::positive(x);
        let guarded = Expr::symbol("z").with_domain_condition(DomainCondition::NonZero(y));
        let source = Piecewise::new(
            [
                (Expr::integer(1), first.clone()),
                (Expr::integer(1), Predicate::positive(guarded)),
            ],
            None,
        )
        .unwrap();
        let refined = source.refine(&Assumptions::new());
        assert_eq!(refined, source);
        let selected = Assumptions::new().with_assumption(first, true).unwrap();
        assert!(
            matches!(refined.evaluate(&selected), PiecewiseEvaluation::Selected { branch_index: Some(0), value, .. } if value.domain_conditions().is_empty())
        );
    }

    #[test]
    fn removing_an_impossible_guard_preserves_its_domain_on_fallthrough() {
        let domain = DomainCondition::NonZero(Expr::symbol("y"));
        let guarded = Expr::integer(-1).with_domain_condition(domain.clone());
        let source = Piecewise::new(
            [(Expr::integer(9), Predicate::positive(guarded))],
            Some(Expr::integer(3)),
        )
        .unwrap();
        let refined = source.refine(&Assumptions::new());
        assert!(refined.branches().is_empty());
        assert_eq!(
            refined.default(),
            Some(&Expr::integer(3).with_domain_condition(domain))
        );
    }

    #[test]
    fn an_exhaustive_run_of_equal_values_reduces_to_the_default() {
        let p = Predicate::positive(Expr::symbol("x"));
        let source = Piecewise::new(
            [
                (Expr::integer(1), p.clone()),
                (Expr::integer(1), p.complement()),
            ],
            None,
        )
        .unwrap();
        let refined = source.refine(&Assumptions::new());
        assert!(refined.branches().is_empty());
        assert_eq!(refined.default(), Some(&Expr::integer(1)));
    }

    #[test]
    fn cancellation_does_not_publish_partial_results() {
        let source = four_branch_equation([1; 4]);
        let token = crate::CancellationToken::new();
        token.cancel();
        crate::with_cancellation(&token, || {
            assert!(matches!(
                Piecewise::new(
                    [(Expr::integer(1), Predicate::positive(Expr::symbol("x")))],
                    None
                ),
                Err(PiecewiseError::Cancelled(_))
            ));
            assert_eq!(source.refine(&Assumptions::new()), source);
            assert!(matches!(
                solve_piecewise_polynomial_equation(
                    &source,
                    &Symbol::new("x"),
                    &Assumptions::new()
                ),
                Err(PiecewiseEquationError::Cancelled(_))
            ));
        });
    }

    #[test]
    fn first_true_branch_wins_and_default_covers_the_remaining_path() {
        let piecewise = Piecewise::new(
            [
                (Expr::integer(11), Predicate::positive(Expr::integer(2))),
                (Expr::integer(22), Predicate::positive(Expr::integer(1))),
            ],
            Some(Expr::integer(33)),
        )
        .expect("piecewise expression");
        let result = piecewise.evaluate(&Assumptions::new());
        assert!(matches!(
            result,
            PiecewiseEvaluation::Selected {
                branch_index: Some(0),
                value,
                ..
            } if value == Expr::integer(11)
        ));

        let negative_only = Piecewise::new(
            [(Expr::integer(4), Predicate::negative(Expr::integer(1)))],
            Some(Expr::integer(7)),
        )
        .expect("piecewise expression");
        assert!(matches!(
            negative_only.evaluate(&Assumptions::new()),
            PiecewiseEvaluation::Selected {
                branch_index: None,
                value,
                ..
            } if value == Expr::integer(7)
        ));
    }

    #[test]
    fn unknown_branch_preserves_order_and_explicit_coverage() {
        let x = Expr::symbol("x");
        let condition = Predicate::positive(x);
        let with_default = Piecewise::new(
            [(Expr::integer(1), condition.clone())],
            Some(Expr::integer(0)),
        )
        .expect("piecewise expression");
        let PiecewiseEvaluation::Conditional { branches } =
            with_default.evaluate(&Assumptions::new())
        else {
            panic!("unknown condition should remain conditional");
        };
        assert_eq!(branches.len(), 2);
        assert_eq!(branches[0].branch_index, Some(0));
        assert_eq!(
            branches[0].path_conditions,
            [BranchCondition {
                predicate: condition.clone(),
                matches: true,
            }]
        );
        assert_eq!(branches[1].branch_index, None);
        assert_eq!(
            branches[1].path_conditions,
            [BranchCondition {
                predicate: condition.clone(),
                matches: false,
            }]
        );
        assert!(matches!(
            branches[1].result,
            UnresolvedBranchResult::Defined(_)
        ));

        let without_default =
            Piecewise::new([(Expr::integer(1), condition)], None).expect("piecewise expression");
        let PiecewiseEvaluation::Conditional { branches } =
            without_default.evaluate(&Assumptions::new())
        else {
            panic!("unknown condition should remain conditional");
        };
        assert_eq!(branches.len(), 2);
        assert_eq!(branches[1].result, UnresolvedBranchResult::Undefined);
    }

    #[test]
    fn repeated_unknown_condition_never_emits_a_contradictory_path() {
        let p = Predicate::positive(Expr::symbol("x"));
        let piecewise = Piecewise::new(
            [
                (Expr::integer(10), p.clone()),
                (Expr::integer(20), p.clone()),
            ],
            Some(Expr::integer(30)),
        )
        .expect("piecewise expression");

        assert_eq!(
            piecewise.evaluate(&Assumptions::new()),
            PiecewiseEvaluation::Conditional {
                branches: vec![
                    UnresolvedPiecewiseBranch {
                        branch_index: Some(0),
                        path_conditions: vec![BranchCondition {
                            predicate: p.clone(),
                            matches: true,
                        }],
                        result: UnresolvedBranchResult::Defined(Expr::integer(10)),
                    },
                    UnresolvedPiecewiseBranch {
                        branch_index: None,
                        path_conditions: vec![
                            BranchCondition {
                                predicate: p.clone(),
                                matches: false,
                            },
                            BranchCondition {
                                predicate: p,
                                matches: false,
                            },
                        ],
                        result: UnresolvedBranchResult::Defined(Expr::integer(30)),
                    },
                ],
            }
        );
    }

    #[test]
    fn repeated_unknown_condition_is_unreachable_without_a_default() {
        let p = Predicate::positive(Expr::symbol("x"));
        let piecewise = Piecewise::new(
            [
                (Expr::integer(10), p.clone()),
                (Expr::integer(20), p.clone()),
            ],
            None,
        )
        .expect("piecewise expression");
        let PiecewiseEvaluation::Conditional { branches } = piecewise.evaluate(&Assumptions::new())
        else {
            panic!("the first unknown test should retain a conditional result");
        };

        assert_eq!(
            branches,
            vec![
                UnresolvedPiecewiseBranch {
                    branch_index: Some(0),
                    path_conditions: vec![BranchCondition {
                        predicate: p.clone(),
                        matches: true,
                    }],
                    result: UnresolvedBranchResult::Defined(Expr::integer(10)),
                },
                UnresolvedPiecewiseBranch {
                    branch_index: None,
                    path_conditions: vec![
                        BranchCondition {
                            predicate: p.clone(),
                            matches: false,
                        },
                        BranchCondition {
                            predicate: p,
                            matches: false,
                        },
                    ],
                    result: UnresolvedBranchResult::Undefined,
                },
            ]
        );
        assert!(!branches.iter().any(|branch| branch.branch_index == Some(1)));
    }

    #[test]
    fn distinct_unknown_conditions_keep_both_ordered_alternatives() {
        let p = Predicate::positive(Expr::symbol("x"));
        let q = Predicate::positive(Expr::symbol("y"));
        let piecewise = Piecewise::new(
            [
                (Expr::integer(10), p.clone()),
                (Expr::integer(20), q.clone()),
            ],
            Some(Expr::integer(30)),
        )
        .expect("piecewise expression");

        assert_eq!(
            piecewise.evaluate(&Assumptions::new()),
            PiecewiseEvaluation::Conditional {
                branches: vec![
                    UnresolvedPiecewiseBranch {
                        branch_index: Some(0),
                        path_conditions: vec![BranchCondition {
                            predicate: p.clone(),
                            matches: true,
                        }],
                        result: UnresolvedBranchResult::Defined(Expr::integer(10)),
                    },
                    UnresolvedPiecewiseBranch {
                        branch_index: Some(1),
                        path_conditions: vec![
                            BranchCondition {
                                predicate: p.clone(),
                                matches: false,
                            },
                            BranchCondition {
                                predicate: q.clone(),
                                matches: true,
                            },
                        ],
                        result: UnresolvedBranchResult::Defined(Expr::integer(20)),
                    },
                    UnresolvedPiecewiseBranch {
                        branch_index: None,
                        path_conditions: vec![
                            BranchCondition {
                                predicate: p,
                                matches: false,
                            },
                            BranchCondition {
                                predicate: q,
                                matches: false,
                            },
                        ],
                        result: UnresolvedBranchResult::Defined(Expr::integer(30)),
                    },
                ],
            }
        );
    }

    #[test]
    fn refined_false_path_selects_a_known_true_continuation() {
        let x = Expr::symbol("x");
        let positive = Predicate::positive(x.clone());
        let nonpositive = Predicate::nonpositive(x);
        let piecewise = Piecewise::new(
            [
                (Expr::integer(10), positive.clone()),
                (Expr::integer(20), nonpositive.clone()),
                (Expr::integer(30), nonpositive.clone()),
            ],
            Some(Expr::integer(40)),
        )
        .expect("piecewise expression");

        // The overall result remains conditional because positive(x) may hold;
        // on its false continuation, nonpositive(x) is known true and selected.
        assert_eq!(
            piecewise.evaluate(&Assumptions::new()),
            PiecewiseEvaluation::Conditional {
                branches: vec![
                    UnresolvedPiecewiseBranch {
                        branch_index: Some(0),
                        path_conditions: vec![BranchCondition {
                            predicate: positive.clone(),
                            matches: true,
                        }],
                        result: UnresolvedBranchResult::Defined(Expr::integer(10)),
                    },
                    UnresolvedPiecewiseBranch {
                        branch_index: Some(1),
                        path_conditions: vec![
                            BranchCondition {
                                predicate: positive,
                                matches: false,
                            },
                            BranchCondition {
                                predicate: nonpositive,
                                matches: true,
                            },
                        ],
                        result: UnresolvedBranchResult::Defined(Expr::integer(20)),
                    },
                ],
            }
        );

        let known_false = Assumptions::new()
            .with_assumption(Predicate::positive(Expr::symbol("x")), false)
            .expect("refined false path");
        assert_eq!(
            piecewise.evaluate(&known_false),
            PiecewiseEvaluation::Selected {
                branch_index: Some(1),
                value: Expr::integer(20),
                path_conditions: vec![
                    BranchCondition {
                        predicate: Predicate::positive(Expr::symbol("x")),
                        matches: false,
                    },
                    BranchCondition {
                        predicate: Predicate::nonpositive(Expr::symbol("x")),
                        matches: true,
                    },
                ],
            }
        );
    }

    #[test]
    fn selected_guarded_division_keeps_domain_for_safe_substitution() {
        let x = Expr::symbol("x");
        let inverse = Expr::pow(x.clone(), -1).expect("symbolic inverse");
        let piecewise = Piecewise::new(
            [(inverse, Predicate::positive(x.clone()))],
            Some(Expr::integer(0)),
        )
        .expect("piecewise expression");
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(Predicate::positive(x.clone()), true)
            .expect("positive assumption");
        let PiecewiseEvaluation::Selected { value, .. } = piecewise.evaluate(&assumptions) else {
            panic!("assumption should select the first branch");
        };
        assert!(
            value
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x.clone()))
        );
        assert_eq!(
            substitute(&value, &HashMap::from([(x, Expr::integer(0))])),
            Err(ExprError::UndefinedZeroPower)
        );
    }

    #[test]
    fn equation_solver_consumes_piecewise_paths_and_filters_rational_roots() {
        let x = Expr::symbol("x");
        let x_symbol = Symbol::new("x");
        let piecewise = Piecewise::new(
            [(
                Expr::add([x.clone(), Expr::integer(-1)]),
                Predicate::positive(x.clone()),
            )],
            Some(Expr::add([x, Expr::integer(1)])),
        )
        .expect("piecewise expression");
        let roots = solve_piecewise_polynomial_equation(&piecewise, &x_symbol, &Assumptions::new())
            .expect("zero-dimensional rational branch equations");
        assert_eq!(roots.len(), 2);
        assert_eq!(roots[0].branch_index, Some(0));
        assert_eq!(roots[0].value, Expr::integer(1));
        assert_eq!(roots[0].certainty, EquationRootCertainty::Certain);
        assert_eq!(roots[1].branch_index, None);
        assert_eq!(roots[1].value, Expr::integer(-1));
        assert_eq!(roots[1].certainty, EquationRootCertainty::Certain);
    }

    #[test]
    fn equation_solver_uses_assumptions_to_select_piecewise_branches() {
        let x = Expr::symbol("x");
        let x_symbol = Symbol::new("x");
        let piecewise = Piecewise::new(
            [(
                Expr::add([x.clone(), Expr::integer(-1)]),
                Predicate::positive(x.clone()),
            )],
            Some(Expr::add([x, Expr::integer(1)])),
        )
        .expect("piecewise expression");
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(Predicate::positive(Expr::symbol("x")), true)
            .expect("positive assumption");

        let roots = solve_piecewise_polynomial_equation(&piecewise, &x_symbol, &assumptions)
            .expect("assumption-selected branch");
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0].branch_index, Some(0));
        assert_eq!(roots[0].value, Expr::integer(1));
        assert_eq!(roots[0].certainty, EquationRootCertainty::Certain);
    }
}
