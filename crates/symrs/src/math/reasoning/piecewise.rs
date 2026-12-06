//! Ordered, branch-aware Piecewise values over the supported exact predicates.
//!
//! Unknown conditions are retained as explicit path constraints; they never
//! select a later branch. The polynomial equation adapter consumes those paths
//! and returns rational roots only when branch conditions are consistent.

use thiserror::Error;

use crate::{Expr, Polynomial, PolynomialError, Symbol};

use crate::math::assumptions::{AssumptionError, Assumptions, Predicate};
use crate::math::numeric_predicates::PredicateDecision;
use crate::math::polynomial_solver::{PolynomialSolveError, solve_polynomial_system};

/// Maximum number of ordered branches in a Piecewise value.
pub const MAX_PIECEWISE_BRANCHES: usize = 128;

/// Maximum number of rational roots returned across all piecewise branches.
pub const MAX_PIECEWISE_EQUATION_ROOTS: usize = 10_000;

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
    /// Multiple possible paths remain because a predicate is unknown. If the
    /// bounded assumptions API cannot refine a path, later outcomes may not be
    /// present; evaluation stops rather than emitting an inconsistent path.
    Conditional {
        /// Explored later branch/default outcomes, including uncovered paths.
        /// This list may be incomplete if a bounded path refinement stops evaluation.
        branches: Vec<UnresolvedPiecewiseBranch>,
    },
    /// Every branch condition is known false and no default exists.
    Undefined {
        /// The tests establishing that the expression has no defined branch.
        path_conditions: Vec<BranchCondition>,
    },
}

/// A resource-limit failure while constructing a Piecewise value.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum PiecewiseError {
    /// The ordered branch count exceeds the fixed bound.
    #[error("Piecewise branch count exceeds the {limit} branch limit")]
    ResourceLimit {
        /// Maximum branch count accepted by this module.
        limit: usize,
    },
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
    /// Adding a candidate root exceeded the assumption bound.
    #[error(transparent)]
    Assumptions(#[from] AssumptionError),
    /// Bounded path refinement stopped before all piecewise outcomes were explored.
    #[error("piecewise equation evaluation was truncated at branch {branch_index}: {source}")]
    EvaluationTruncated {
        /// Zero-based branch whose path refinement could not be represented.
        branch_index: usize,
        /// The assumption refinement error that stopped branch exploration.
        #[source]
        source: AssumptionError,
    },
    /// The existing solver returned a tuple with an unexpected coordinate count.
    #[error("piecewise equation solver returned an invalid root tuple")]
    InvalidRootTuple,
    /// The aggregate root count exceeded the fixed Piecewise result bound.
    #[error("piecewise equation root count exceeds the {limit} root limit")]
    ResourceLimit {
        /// Maximum aggregate root count returned by this function.
        limit: usize,
    },
}

impl Piecewise {
    /// Builds an ordered Piecewise value from (value, condition) pairs.
    ///
    /// # Errors
    /// Returns PiecewiseError::ResourceLimit if the branch count exceeds the
    /// fixed maximum.
    pub fn new(
        branches: impl IntoIterator<Item = (Expr, Predicate)>,
        default: Option<Expr>,
    ) -> Result<Self, PiecewiseError> {
        let mut stored = Vec::new();
        for (value, condition) in branches {
            if stored.len() == MAX_PIECEWISE_BRANCHES {
                return Err(PiecewiseError::ResourceLimit {
                    limit: MAX_PIECEWISE_BRANCHES,
                });
            }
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

    /// Evaluates branch conditions without treating Unknown as false.
    ///
    /// The first known true condition is selected only if every preceding
    /// condition is known false. Otherwise possible later outcomes are returned
    /// as typed unresolved branches with their ordered path tests. If bounded
    /// assumption refinement cannot express a path fact, evaluation stops and
    /// the unresolved outcomes may be an incomplete prefix. Branch values retain
    /// their own Expr domains; domains required to evaluate path predicates are
    /// also attached to each returned branch value.
    #[must_use]
    pub fn evaluate(&self, assumptions: &Assumptions) -> PiecewiseEvaluation {
        self.evaluate_with_completion(assumptions).evaluation
    }

    fn evaluate_with_completion(&self, assumptions: &Assumptions) -> PiecewiseEvaluationOutcome {
        let mut path_assumptions = assumptions.clone();
        let mut path_conditions = Vec::new();
        let mut unresolved = false;
        let mut possible = Vec::new();

        for (index, branch) in self.branches.iter().enumerate() {
            match path_assumptions.decide(&branch.condition) {
                PredicateDecision::True => {
                    let mut selected_path = path_conditions;
                    selected_path.push(BranchCondition {
                        predicate: branch.condition.clone(),
                        matches: true,
                    });
                    let value = preserve_path_domains(&branch.value, &selected_path);
                    if unresolved {
                        possible.push(UnresolvedPiecewiseBranch {
                            branch_index: Some(index),
                            path_conditions: selected_path,
                            result: UnresolvedBranchResult::Defined(value),
                        });
                        return PiecewiseEvaluationOutcome::complete(
                            PiecewiseEvaluation::Conditional { branches: possible },
                        );
                    }
                    return PiecewiseEvaluationOutcome::complete(PiecewiseEvaluation::Selected {
                        branch_index: Some(index),
                        value,
                        path_conditions: selected_path,
                    });
                }
                PredicateDecision::False => path_conditions.push(BranchCondition {
                    predicate: branch.condition.clone(),
                    matches: false,
                }),
                PredicateDecision::Unknown => {
                    let mut selected_path = path_conditions.clone();
                    selected_path.push(BranchCondition {
                        predicate: branch.condition.clone(),
                        matches: true,
                    });

                    let true_path_assumptions =
                        match path_assumptions.with_assumption(branch.condition.clone(), true) {
                            Ok(refined) => Some(refined),
                            Err(AssumptionError::Contradiction { .. }) => None,
                            Err(source) => {
                                return PiecewiseEvaluationOutcome::truncated(
                                    PiecewiseEvaluation::Conditional { branches: possible },
                                    index,
                                    source,
                                );
                            }
                        };
                    if let Some(true_path_assumptions) = true_path_assumptions
                        && path_is_consistent(&true_path_assumptions, &selected_path)
                    {
                        unresolved = true;
                        let value = preserve_path_domains(&branch.value, &selected_path);
                        possible.push(UnresolvedPiecewiseBranch {
                            branch_index: Some(index),
                            path_conditions: selected_path,
                            result: UnresolvedBranchResult::Defined(value),
                        });
                    }

                    let mut continuation_path = path_conditions.clone();
                    continuation_path.push(BranchCondition {
                        predicate: branch.condition.clone(),
                        matches: false,
                    });
                    path_assumptions = match path_assumptions
                        .with_assumption(branch.condition.clone(), false)
                    {
                        Ok(refined) if path_is_consistent(&refined, &continuation_path) => refined,
                        Err(AssumptionError::Contradiction { .. }) => {
                            return PiecewiseEvaluationOutcome::complete(
                                PiecewiseEvaluation::Conditional { branches: possible },
                            );
                        }
                        Err(source) => {
                            return PiecewiseEvaluationOutcome::truncated(
                                PiecewiseEvaluation::Conditional { branches: possible },
                                index,
                                source,
                            );
                        }
                        Ok(_) => {
                            return PiecewiseEvaluationOutcome::complete(
                                PiecewiseEvaluation::Conditional { branches: possible },
                            );
                        }
                    };
                    path_conditions.push(BranchCondition {
                        predicate: branch.condition.clone(),
                        matches: false,
                    });
                }
            }
        }

        let evaluation = match &self.default {
            Some(default) if unresolved => {
                let value = preserve_path_domains(default, &path_conditions);
                possible.push(UnresolvedPiecewiseBranch {
                    branch_index: None,
                    path_conditions,
                    result: UnresolvedBranchResult::Defined(value),
                });
                PiecewiseEvaluation::Conditional { branches: possible }
            }
            Some(default) => PiecewiseEvaluation::Selected {
                branch_index: None,
                value: preserve_path_domains(default, &path_conditions),
                path_conditions,
            },
            None if unresolved => {
                possible.push(UnresolvedPiecewiseBranch {
                    branch_index: None,
                    path_conditions,
                    result: UnresolvedBranchResult::Undefined,
                });
                PiecewiseEvaluation::Conditional { branches: possible }
            }
            None => PiecewiseEvaluation::Undefined { path_conditions },
        };
        PiecewiseEvaluationOutcome::complete(evaluation)
    }
}

/// Solves each defined branch of a univariate polynomial Piecewise equation.
///
/// The existing rational polynomial solver supplies candidate roots. Each root
/// is checked against the ordered path by adding an exact variable equality to
/// a copy of the assumption environment. Inconsistent roots are discarded;
/// unknown path tests produce Conditional results rather than being accepted as
/// unconditional roots. A successful result includes every branch; bounded path
/// refinement exhaustion is returned as a typed error, never as partial roots.
///
/// # Errors
/// Returns Polynomial when a branch value has domain restrictions or is not a
/// polynomial, Solver when an equation is not zero-dimensional or exhausts an
/// existing solver limit, Assumptions if a root check exceeds the fact cap, or
/// EvaluationTruncated if bounded path refinement prevents complete branch
/// exploration, InvalidRootTuple if an existing solver invariant is violated,
/// and ResourceLimit if the aggregate result exceeds
/// MAX_PIECEWISE_EQUATION_ROOTS.
pub fn solve_piecewise_polynomial_equation(
    piecewise: &Piecewise,
    variable: &Symbol,
    assumptions: &Assumptions,
) -> Result<Vec<PiecewiseEquationRoot>, PiecewiseEquationError> {
    let mut roots = Vec::new();
    let PiecewiseEvaluationOutcome {
        evaluation,
        truncation,
    } = piecewise.evaluate_with_completion(assumptions);
    if let Some(truncation) = truncation {
        return Err(PiecewiseEquationError::EvaluationTruncated {
            branch_index: truncation.branch_index,
            source: truncation.source,
        });
    }

    match evaluation {
        PiecewiseEvaluation::Selected {
            branch_index,
            value,
            path_conditions,
        } => solve_one_branch(
            &value,
            branch_index,
            &path_conditions,
            variable,
            assumptions,
            &mut roots,
        )?,
        PiecewiseEvaluation::Conditional { branches } => {
            for branch in branches {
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
        }
        PiecewiseEvaluation::Undefined { .. } => {}
    }
    Ok(roots)
}

struct PiecewiseEvaluationOutcome {
    evaluation: PiecewiseEvaluation,
    truncation: Option<EvaluationTruncation>,
}

struct EvaluationTruncation {
    branch_index: usize,
    source: AssumptionError,
}

impl PiecewiseEvaluationOutcome {
    fn complete(evaluation: PiecewiseEvaluation) -> Self {
        Self {
            evaluation,
            truncation: None,
        }
    }

    fn truncated(
        evaluation: PiecewiseEvaluation,
        branch_index: usize,
        source: AssumptionError,
    ) -> Self {
        Self {
            evaluation,
            truncation: Some(EvaluationTruncation {
                branch_index,
                source,
            }),
        }
    }
}

fn path_is_consistent(assumptions: &Assumptions, path: &[BranchCondition]) -> bool {
    path.iter()
        .all(|condition| match assumptions.decide(&condition.predicate) {
            PredicateDecision::True => condition.matches,
            PredicateDecision::False => !condition.matches,
            PredicateDecision::Unknown => true,
        })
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
        let [rational] = solution.as_slice() else {
            return Err(PiecewiseEquationError::InvalidRootTuple);
        };
        let value = Expr::rational(rational.numer().clone(), rational.denom().clone())
            .expect("a normalized rational has a nonzero denominator");
        let variable_expression = Expr::symbol(variable.name());
        let mut root_assumptions = assumptions.clone();
        match root_assumptions.assume(Predicate::equal(variable_expression, value.clone()), true) {
            Ok(()) => {}
            Err(AssumptionError::Contradiction { .. }) => continue,
            Err(error) => return Err(error.into()),
        }

        let mut compatible = true;
        let mut unresolved = false;
        for condition in path_conditions {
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
            if roots.len() == MAX_PIECEWISE_EQUATION_ROOTS {
                return Err(PiecewiseEquationError::ResourceLimit {
                    limit: MAX_PIECEWISE_EQUATION_ROOTS,
                });
            }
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

fn preserve_path_domains(expression: &Expr, path: &[BranchCondition]) -> Expr {
    let mut value = expression.clone();
    for condition in path {
        for operand in condition.predicate.operands() {
            for domain_condition in operand.domain_conditions() {
                value = value.with_domain_condition(domain_condition.clone());
            }
        }
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::assumptions::MAX_ASSUMPTION_FACTS;
    use crate::{DomainCondition, ExprError, substitute};
    use std::collections::HashMap;

    fn assumptions_with_unrelated_positive_facts(count: usize) -> Assumptions {
        let mut assumptions = Assumptions::new();
        for index in 0..count {
            assumptions = assumptions
                .with_assumption(Predicate::positive(Expr::symbol(format!("u{index}"))), true)
                .expect("unrelated positive facts remain consistent");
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
        .expect("four bounded outcomes")
    }

    #[test]
    fn equation_solver_errors_on_truncation_at_the_assumption_limit_boundary() {
        let piecewise = four_branch_equation([1, 2, 3, 4]);
        let variable = Symbol::new("x");
        let expected = [
            Expr::integer(1),
            Expr::integer(2),
            Expr::integer(3),
            Expr::integer(4),
        ];

        let empty_roots =
            solve_piecewise_polynomial_equation(&piecewise, &variable, &Assumptions::new())
                .expect("empty assumptions complete all branches");
        assert_eq!(
            empty_roots
                .iter()
                .map(|root| root.value.clone())
                .collect::<Vec<_>>(),
            expected
        );

        let roots_at_125 = solve_piecewise_polynomial_equation(
            &piecewise,
            &variable,
            &assumptions_with_unrelated_positive_facts(125),
        )
        .expect("125 facts leave enough room to complete refinement");
        assert_eq!(
            roots_at_125
                .iter()
                .map(|root| root.value.clone())
                .collect::<Vec<_>>(),
            expected
        );

        assert_eq!(
            solve_piecewise_polynomial_equation(
                &piecewise,
                &variable,
                &assumptions_with_unrelated_positive_facts(126),
            ),
            Err(PiecewiseEquationError::EvaluationTruncated {
                branch_index: 2,
                source: AssumptionError::ResourceLimit {
                    limit: MAX_ASSUMPTION_FACTS,
                },
            })
        );
    }

    #[test]
    fn solver_errors_on_truncation_even_when_prefix_covers_all_root_values() {
        let piecewise = four_branch_equation([1, 1, 1, 1]);
        let assumptions = assumptions_with_unrelated_positive_facts(126);
        let expected_value = Expr::add([Expr::symbol("x"), Expr::integer(-1)]);
        let PiecewiseEvaluation::Conditional { branches } = piecewise.evaluate(&assumptions) else {
            panic!("bounded path refinement should expose the legacy prefix");
        };
        assert_eq!(branches.len(), 2);
        assert!(branches.iter().all(|branch| matches!(
            &branch.result,
            UnresolvedBranchResult::Defined(value) if value == &expected_value
        )));
        assert!(
            piecewise
                .branches()
                .iter()
                .all(|branch| branch.value == expected_value)
        );
        assert_eq!(piecewise.default(), Some(&expected_value));

        assert!(matches!(
            solve_piecewise_polynomial_equation(&piecewise, &Symbol::new("x"), &assumptions),
            Err(PiecewiseEquationError::EvaluationTruncated { .. })
        ));
    }

    #[test]
    fn direct_evaluate_keeps_conditional_prefix_when_path_refinement_truncates() {
        let piecewise = four_branch_equation([1, 2, 3, 4]);
        let assumptions = assumptions_with_unrelated_positive_facts(126);
        let p = Predicate::positive(Expr::symbol("p"));
        let q = Predicate::positive(Expr::symbol("q"));
        let value_1 = Expr::add([Expr::symbol("x"), Expr::integer(-1)]);
        let value_2 = Expr::add([Expr::symbol("x"), Expr::integer(-2)]);

        assert_eq!(
            piecewise.evaluate(&assumptions),
            PiecewiseEvaluation::Conditional {
                branches: vec![
                    UnresolvedPiecewiseBranch {
                        branch_index: Some(0),
                        path_conditions: vec![BranchCondition {
                            predicate: p.clone(),
                            matches: true,
                        }],
                        result: UnresolvedBranchResult::Defined(value_1),
                    },
                    UnresolvedPiecewiseBranch {
                        branch_index: Some(1),
                        path_conditions: vec![
                            BranchCondition {
                                predicate: p,
                                matches: false,
                            },
                            BranchCondition {
                                predicate: q,
                                matches: true,
                            },
                        ],
                        result: UnresolvedBranchResult::Defined(value_2),
                    },
                ],
            }
        );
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
        .expect("bounded branches");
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
        .expect("bounded branches");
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
        .expect("bounded branches");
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
            Piecewise::new([(Expr::integer(1), condition)], None).expect("bounded branches");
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
        .expect("bounded branches");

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
        .expect("bounded branches");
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
        .expect("bounded branches");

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
        .expect("bounded branches");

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
        .expect("bounded branches");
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
        .expect("bounded branches");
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
        .expect("bounded branches");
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

    #[test]
    fn branch_limit_rejects_the_first_over_limit_item() {
        let x = Expr::symbol("x");
        let branches = (0..=MAX_PIECEWISE_BRANCHES)
            .map(|_| (Expr::integer(0), Predicate::positive(x.clone())));
        assert_eq!(
            Piecewise::new(branches, None),
            Err(PiecewiseError::ResourceLimit {
                limit: MAX_PIECEWISE_BRANCHES,
            })
        );
    }
}
