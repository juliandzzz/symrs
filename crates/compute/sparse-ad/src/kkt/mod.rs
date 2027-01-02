//! Exact smooth nonlinear-program optimality equations in primal/dual order.

use std::collections::BTreeSet;

use symrs_core::{Expr, Symbol};
use thiserror::Error;

use super::ad::{
    SparseAdError, SparseMatrix, bounded_free_symbols, sparse_gradient, sparse_hessian,
    sparse_jacobian,
};

mod shooting;
pub use shooting::{MultipleShooting, ShootingStage};

/// Maximum number of decision and multiplier symbols in one KKT system.
pub const MAX_KKT_DIMENSION: usize = 4_096;

/// Elimination may fill every position, including retained pivot rows.
pub(crate) const MAX_KKT_FILL: usize = MAX_KKT_DIMENSION * MAX_KKT_DIMENSION;

/// Validation or symbolic construction failure.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum KktError {
    #[error("{resource} exceeds limit {limit}")]
    ResourceLimit {
        resource: &'static str,
        limit: usize,
    },
    #[error("{quantity} has length {actual}; expected {expected}")]
    Shape {
        quantity: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("duplicate symbol {0:?} in primal, multiplier, or shooting declarations")]
    DuplicateSymbol(Symbol),
    #[error("multiplier {0:?} already occurs in the objective or constraints")]
    MultiplierInProblem(Symbol),
    #[error("{quantity} depends on symbol {symbol:?} outside its stage")]
    NonlocalSymbol {
        quantity: &'static str,
        symbol: Symbol,
    },
    #[error("a shooting state must contain at least one component")]
    EmptyState,
    #[error(transparent)]
    Differentiation(#[from] SparseAdError),
}

/// A minimization problem with equalities `h(x) = 0` and inequalities `g(x) <= 0`.
/// Symbols outside the declared decision variables are fixed parameters.
#[derive(Clone, Debug)]
pub struct NlpProblem {
    variables: Vec<Symbol>,
    objective: Expr,
    equalities: Vec<Expr>,
    inequalities: Vec<Expr>,
}

/// The KKT equations plus the inequality feasibility requirements.
///
/// The residual alone is not a certificate: a solution must also satisfy
/// `inequalities() <= 0` and `inequality_multipliers() >= 0` componentwise.
#[derive(Clone, Debug)]
pub struct KktSystem {
    variables: Vec<Symbol>,
    primal_count: usize,
    equality_count: usize,
    lagrangian: Expr,
    residual: Vec<Expr>,
    inequalities: Vec<Expr>,
}

impl NlpProblem {
    /// Declares decision variables and constraint expressions in caller order.
    ///
    /// # Errors
    /// Returns an error for duplicate decision symbols or an oversized KKT dimension.
    pub fn new(
        variables: Vec<Symbol>,
        objective: Expr,
        equalities: Vec<Expr>,
        inequalities: Vec<Expr>,
    ) -> Result<Self, KktError> {
        check_dimension(variables.len(), equalities.len(), inequalities.len())?;
        declare(&mut BTreeSet::new(), &variables)?;
        Ok(Self {
            variables,
            objective,
            equalities,
            inequalities,
        })
    }

    /// Returns the ordered decision variables.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Returns the objective to minimize.
    pub fn objective(&self) -> &Expr {
        &self.objective
    }

    /// Returns the equality expressions constrained to zero.
    pub fn equalities(&self) -> &[Expr] {
        &self.equalities
    }

    /// Returns the inequality expressions constrained to be nonpositive.
    pub fn inequalities(&self) -> &[Expr] {
        &self.inequalities
    }

    /// Forms `L = f + λᵀh + μᵀg` and `F = [∇ₓ L, h, μ ⊙ g]` exactly.
    ///
    /// # Errors
    /// Returns an error for a wrong multiplier count, duplicate or captured
    /// multiplier symbols, or a sparse differentiation failure.
    pub fn kkt(
        &self,
        equality_multipliers: &[Symbol],
        inequality_multipliers: &[Symbol],
    ) -> Result<KktSystem, KktError> {
        check_length(
            "equality multipliers",
            self.equalities.len(),
            equality_multipliers.len(),
        )?;
        check_length(
            "inequality multipliers",
            self.inequalities.len(),
            inequality_multipliers.len(),
        )?;
        let mut declared: BTreeSet<_> = self.variables.iter().cloned().collect();
        declare(&mut declared, equality_multipliers)?;
        declare(&mut declared, inequality_multipliers)?;

        let multipliers: Vec<_> = equality_multipliers
            .iter()
            .chain(inequality_multipliers)
            .collect();
        let constraints = self.equalities.iter().chain(&self.inequalities);
        if !multipliers.is_empty() {
            let sources: Vec<_> = std::iter::once(&self.objective)
                .chain(constraints.clone())
                .cloned()
                .collect();
            let symbols = bounded_free_symbols(&sources)?;
            if let Some(&symbol) = multipliers.iter().find(|symbol| symbols.contains(**symbol)) {
                return Err(KktError::MultiplierInProblem(symbol.clone()));
            }
        }
        let weighted_constraints: Vec<_> = multipliers
            .iter()
            .zip(constraints)
            .map(|(dual, constraint)| Expr::mul([Expr::symbol(dual.name()), constraint.clone()]))
            .collect();
        let lagrangian = std::iter::once(&self.objective)
            .chain(&weighted_constraints)
            .sum();
        let residual = sparse_gradient(&lagrangian, &self.variables)?
            .into_iter()
            .chain(self.equalities.iter().cloned())
            .chain(weighted_constraints.into_iter().skip(self.equalities.len()))
            .collect();
        let variables = self
            .variables
            .iter()
            .cloned()
            .chain(multipliers.into_iter().cloned())
            .collect();
        Ok(KktSystem {
            variables,
            primal_count: self.variables.len(),
            equality_count: self.equalities.len(),
            lagrangian,
            residual,
            inequalities: self.inequalities.clone(),
        })
    }
}

impl KktSystem {
    /// Returns unknowns in saddle-point column order `[x, λ, μ]`.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Returns the exact Lagrangian.
    pub fn lagrangian(&self) -> &Expr {
        &self.lagrangian
    }

    /// Returns rows in order `[stationarity, equality, complementarity]`.
    pub fn residual(&self) -> &[Expr] {
        &self.residual
    }

    /// Returns the separate primal feasibility block `g(x) <= 0`.
    pub fn inequalities(&self) -> &[Expr] {
        &self.inequalities
    }

    /// Returns the multiplier symbols subject to dual feasibility `μ >= 0`.
    pub fn inequality_multipliers(&self) -> &[Symbol] {
        &self.variables[self.primal_count + self.equality_count..]
    }

    /// Differentiates the ordered residual with respect to the ordered unknowns.
    ///
    /// # Errors
    /// Returns a sparse AD error for unsupported expressions or exhausted bounds.
    pub fn jacobian(&self) -> Result<SparseMatrix, SparseAdError> {
        sparse_jacobian(&self.residual, &self.variables)
    }

    /// Differentiates `[h, g]` with respect to the primal variables only.
    ///
    /// # Errors
    /// Returns a sparse AD error for unsupported expressions or exhausted bounds.
    pub fn constraint_jacobian(&self) -> Result<SparseMatrix, SparseAdError> {
        let equalities = &self.residual[self.primal_count..self.primal_count + self.equality_count];
        let constraints: Vec<_> = equalities
            .iter()
            .chain(&self.inequalities)
            .cloned()
            .collect();
        sparse_jacobian(&constraints, &self.variables[..self.primal_count])
    }

    /// Returns the full symmetric Lagrangian Hessian with respect to `x` only.
    ///
    /// # Errors
    /// Returns a sparse AD error for unsupported expressions or exhausted bounds.
    pub fn lagrangian_hessian(&self) -> Result<SparseMatrix, SparseAdError> {
        sparse_hessian(&self.lagrangian, &self.variables[..self.primal_count])
    }
}

fn check_dimension(primal: usize, equalities: usize, inequalities: usize) -> Result<(), KktError> {
    if primal
        .saturating_add(equalities)
        .saturating_add(inequalities)
        > MAX_KKT_DIMENSION
    {
        return Err(KktError::ResourceLimit {
            resource: "KKT dimension",
            limit: MAX_KKT_DIMENSION,
        });
    }
    Ok(())
}

fn check_length(quantity: &'static str, expected: usize, actual: usize) -> Result<(), KktError> {
    if actual != expected {
        return Err(KktError::Shape {
            quantity,
            expected,
            actual,
        });
    }
    Ok(())
}

fn declare(names: &mut BTreeSet<Symbol>, new: &[Symbol]) -> Result<(), KktError> {
    for symbol in new {
        if !names.insert(symbol.clone()) {
            return Err(KktError::DuplicateSymbol(symbol.clone()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use symrs_core::{DomainCondition, Expr, Symbol};

    use super::{KktError, MAX_KKT_DIMENSION, MultipleShooting, NlpProblem, ShootingStage};

    #[test]
    fn kkt_retains_sign_requirements_and_residual_order() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let lambda = Expr::symbol("lambda");
        let mu = Expr::symbol("mu");
        let h = Expr::add([x.clone(), y.clone(), Expr::integer(-3)]);
        let g = Expr::add([Expr::pow(x.clone(), 2).unwrap(), scale(-1, y.clone())]);
        let objective = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            scale(3, Expr::pow(y.clone(), 2).unwrap()),
        ]);
        let problem = NlpProblem::new(
            symbols(["x", "y"]),
            objective.clone(),
            vec![h.clone()],
            vec![g.clone()],
        )
        .unwrap();
        let kkt = problem.kkt(&symbols(["lambda"]), &symbols(["mu"])).unwrap();
        let complementarity = Expr::mul([mu.clone(), g.clone()]);
        assert_eq!(
            kkt.lagrangian(),
            &Expr::add([
                objective,
                Expr::mul([lambda.clone(), h.clone()]),
                complementarity.clone()
            ])
        );
        assert_eq!(kkt.variables(), &symbols(["x", "y", "lambda", "mu"]));
        assert_eq!(kkt.inequalities(), &[g]);
        assert_eq!(kkt.inequality_multipliers(), &symbols(["mu"]));
        assert_eq!(
            kkt.residual(),
            &[
                Expr::add([
                    scale(2, x.clone()),
                    lambda.clone(),
                    scale(2, Expr::mul([mu.clone(), x]))
                ]),
                Expr::add([scale(6, y), lambda, scale(-1, mu)]),
                h,
                complementarity,
            ]
        );
        let jacobian = kkt.jacobian().unwrap();
        assert_eq!(jacobian.pattern().row_offsets(), &[0, 3, 6, 8, 11]);
        assert_eq!(
            jacobian.pattern().column_indices(),
            &[0, 2, 3, 1, 2, 3, 0, 1, 0, 1, 3]
        );
        let hessian = kkt.lagrangian_hessian().unwrap();
        assert_eq!(hessian.pattern().row_offsets(), &[0, 1, 2]);
        assert_eq!(hessian.pattern().column_indices(), &[0, 1]);
    }

    #[test]
    fn rejects_capture_in_objective_root_guard_and_bad_multiplier_shapes() {
        let guard = DomainCondition::NonZero(Expr::symbol("lambda"));
        let objective =
            Expr::add([Expr::symbol("x"), Expr::integer(2)]).with_domain_condition(guard);
        let problem =
            NlpProblem::new(symbols(["x"]), objective, vec![Expr::symbol("x")], vec![]).unwrap();
        assert!(matches!(
            problem.kkt(&[], &[]),
            Err(KktError::Shape {
                quantity: "equality multipliers",
                ..
            })
        ));
        assert!(matches!(
            problem.kkt(&symbols(["x"]), &[]),
            Err(KktError::DuplicateSymbol(_))
        ));
        assert!(matches!(
            problem.kkt(&symbols(["lambda"]), &[]),
            Err(KktError::MultiplierInProblem(_))
        ));
        let large = vec![Symbol::new("x"); MAX_KKT_DIMENSION + 1];
        assert!(matches!(
            NlpProblem::new(large, Expr::integer(0), vec![], vec![]),
            Err(KktError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn invalid_shooting_stage_leaves_the_previous_state_available() {
        let mut shooting =
            MultipleShooting::new(symbols(["x0"]), vec![Expr::symbol("p")], symbols(["p"]))
                .unwrap();
        let stage = ShootingStage::new(
            symbols(["u0"]),
            symbols(["x1"]),
            vec![Expr::symbol("x1")],
            Expr::integer(0),
        );
        assert!(matches!(
            shooting.push_stage(stage),
            Err(KktError::NonlocalSymbol {
                quantity: "transition",
                ..
            })
        ));
        let duplicate = ShootingStage::new(
            symbols(["p"]),
            symbols(["x1"]),
            vec![Expr::symbol("x0")],
            Expr::integer(0),
        );
        assert!(matches!(
            shooting.push_stage(duplicate),
            Err(KktError::DuplicateSymbol(_))
        ));
        let wrong_dimension = ShootingStage::new(
            symbols(["u0"]),
            vec![],
            vec![Expr::symbol("x0")],
            Expr::integer(0),
        );
        assert!(matches!(
            shooting.push_stage(wrong_dimension),
            Err(KktError::Shape {
                quantity: "next state",
                ..
            })
        ));
        let x0 = Expr::symbol("x0");
        let u0 = Expr::symbol("u0");
        let x1 = Expr::symbol("x1");
        let transition = Expr::add([x0, u0.clone(), Expr::symbol("p")]);
        shooting
            .push_stage(ShootingStage::new(
                symbols(["u0"]),
                symbols(["x1"]),
                vec![transition.clone()],
                u0.clone(),
            ))
            .unwrap();
        let guard = DomainCondition::NonZero(u0.clone());
        assert!(matches!(
            shooting.clone().build(x1.with_domain_condition(guard)),
            Err(KktError::NonlocalSymbol {
                quantity: "terminal cost",
                ..
            })
        ));
        let problem = shooting.build(x1.clone()).unwrap();
        assert_eq!(problem.variables(), &symbols(["x0", "u0", "x1"]));
        assert_eq!(problem.objective(), &Expr::add([u0, x1.clone()]));
        assert_eq!(
            problem.equalities(),
            &[
                Expr::add([Expr::symbol("x0"), scale(-1, Expr::symbol("p"))]),
                Expr::add([x1, scale(-1, transition)]),
            ]
        );
    }

    fn symbols<const N: usize>(names: [&str; N]) -> Vec<Symbol> {
        names.into_iter().map(Symbol::new).collect()
    }

    fn scale(coefficient: i64, value: Expr) -> Expr {
        Expr::mul([Expr::integer(coefficient), value])
    }
}
