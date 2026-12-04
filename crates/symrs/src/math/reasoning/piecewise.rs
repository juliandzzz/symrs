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
#[path = "piecewise_tests.rs"]
mod tests;
