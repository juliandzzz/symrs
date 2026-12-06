//! Conflict-driven search in exact real fibers, with projection on demand.

use std::collections::{BTreeSet, HashMap, HashSet};

use symrs::math::RealAlgebraic;
use symrs::math::real_geometry::formula::PolyConstraint;
use symrs::math::real_geometry::{CadLimits, GeometryError, GeometryResource};
use symrs::math::solving::real_algebraic::RealAlgebraicLimits;
use symrs::{Polynomial, Symbol};
use symrs_algebra::elimination::EliminationLimits;

use self::cover::{Cell, Cover};

mod cover;
mod fiber;
mod projection;

/// Bounds for one NLSAT theory check. Exact-operation bounds also apply to
/// validation of its model; an exhausted bound never establishes UNSAT.
#[derive(Clone, Copy, Debug)]
pub struct NlsatLimits {
    max_variables: usize,
    max_cells: usize,
    max_steps: usize,
    elimination: EliminationLimits,
    algebraic: RealAlgebraicLimits,
}

impl NlsatLimits {
    pub fn new(max_variables: usize, max_cells: usize, max_steps: usize) -> Self {
        Self {
            max_variables,
            max_cells,
            max_steps,
            ..Self::default()
        }
    }

    #[must_use]
    pub const fn with_max_variables(mut self, value: usize) -> Self {
        self.max_variables = value;
        self
    }

    #[must_use]
    pub const fn with_max_cells(mut self, value: usize) -> Self {
        self.max_cells = value;
        self
    }

    #[must_use]
    pub const fn with_max_steps(mut self, value: usize) -> Self {
        self.max_steps = value;
        self
    }

    #[must_use]
    pub const fn with_elimination_limits(mut self, value: EliminationLimits) -> Self {
        self.elimination = value;
        self
    }

    #[must_use]
    pub const fn with_real_algebraic_limits(mut self, value: RealAlgebraicLimits) -> Self {
        self.algebraic = value;
        self
    }

    fn geometry(self) -> CadLimits {
        CadLimits::default()
            .with_max_variables(self.max_variables)
            .with_max_cells(self.max_cells)
            .with_max_steps(self.max_steps)
            .with_elimination_limits(self.elimination)
            .with_real_algebraic_limits(self.algebraic)
    }
}

impl Default for NlsatLimits {
    fn default() -> Self {
        Self {
            max_variables: 12,
            max_cells: 20_000,
            max_steps: 1_000_000,
            elimination: EliminationLimits::default(),
            algebraic: RealAlgebraicLimits::default(),
        }
    }
}

/// A learned theory clause: the conjunction of these signed atoms is
/// contradictory, so their disjunctive negation blocks the Boolean trail.
#[derive(Clone, Debug)]
pub struct NlsatConflict {
    constraints: Vec<PolyConstraint>,
    learned_cells: usize,
    skipped_stages: usize,
}

impl NlsatConflict {
    pub fn constraints(&self) -> &[PolyConstraint] {
        &self.constraints
    }

    /// Number of exact forbidden sections or sectors learned in this check.
    pub fn learned_cells(&self) -> usize {
        self.learned_cells
    }

    /// Number of variable stages skipped when a conflict did not depend on them.
    pub fn skipped_stages(&self) -> usize {
        self.skipped_stages
    }
}

pub(super) enum TheoryResult {
    Sat(Vec<(Symbol, RealAlgebraic)>),
    Unsat(BTreeSet<usize>, NlsatConflict),
}

pub(super) fn solve(
    constraints: Vec<PolyConstraint>,
    limits: NlsatLimits,
) -> Result<TheoryResult, GeometryError> {
    let variables: Vec<_> = constraints
        .iter()
        .flat_map(|constraint| constraint.polynomial().variables())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if variables.len() > limits.max_variables {
        return Err(exceeded(GeometryResource::Variables, limits.max_variables));
    }
    let mut stages = vec![Vec::new(); variables.len()];
    for (index, constraint) in constraints.iter().enumerate() {
        let polynomial = constraint.polynomial();
        let highest = polynomial
            .variables()
            .last()
            .expect("SMT folds constant atoms");
        let level = variables
            .binary_search(highest)
            .expect("stage for each variable");
        stages[level].push(index);
    }
    let mut search = Search {
        constraints: &constraints,
        variables: &variables,
        stages,
        limits,
        candidates: 0,
        steps_left: limits.max_steps,
        learned_cells: 0,
        skipped_stages: 0,
    };
    let mut prefix = Vec::with_capacity(variables.len());
    match search.visit(&mut prefix)? {
        Some(conflict) => {
            let explanation = NlsatConflict {
                constraints: conflict
                    .reasons
                    .iter()
                    .map(|&i| constraints[i].clone())
                    .collect(),
                learned_cells: search.learned_cells,
                skipped_stages: search.skipped_stages,
            };
            Ok(TheoryResult::Unsat(conflict.reasons, explanation))
        }
        None => {
            if search.violation(0..constraints.len(), &prefix)?.is_some() {
                return Err(GeometryError::Invariant("invalid NLSAT model"));
            }
            Ok(TheoryResult::Sat(prefix))
        }
    }
}

/// Support sufficient to transport a fiber conflict in the lower variables;
/// reasons are the original signed atoms used in its proof.
#[derive(Default)]
struct Conflict {
    support: Vec<Polynomial>,
    reasons: BTreeSet<usize>,
}

struct Search<'a> {
    constraints: &'a [PolyConstraint],
    variables: &'a [Symbol],
    stages: Vec<Vec<usize>>,
    limits: NlsatLimits,
    candidates: usize,
    steps_left: usize,
    learned_cells: usize,
    skipped_stages: usize,
}

impl Search<'_> {
    /// Success retains all the coordinates; failure retains only the prefix
    /// and returns the support for the covering just proved.
    fn visit(
        &mut self,
        prefix: &mut Vec<(Symbol, RealAlgebraic)>,
    ) -> Result<Option<Conflict>, GeometryError> {
        let level = prefix.len();
        let Some(variable) = self.variables.get(level) else {
            return Ok(None);
        };
        let mut cover = Cover::new();
        let mut roots = HashMap::new();
        let mut proof = Conflict::default();
        let mut seen = HashSet::new();
        while let Some(sample) = cover.sample(self.limits)? {
            if self.candidates == self.limits.max_cells {
                return Err(exceeded(GeometryResource::Cells, self.limits.max_cells));
            }
            self.candidates += 1;
            prefix.push((variable.clone(), sample));
            let local = self.stages[level].clone();
            let conflict = if let Some(index) = self.violation(local, prefix)? {
                Conflict {
                    support: vec![self.constraints[index].polynomial().clone()],
                    reasons: BTreeSet::from([index]),
                }
            } else if let Some(conflict) = self.visit(prefix)? {
                conflict
            } else {
                return Ok(None);
            };
            let (_, sample) = prefix.pop().expect("current stage assignment");
            if !conflict.support.iter().any(|p| depends_on(p, variable)) {
                self.skipped_stages += 1;
                return Ok(Some(conflict));
            }
            let cell = self.explain(&conflict, variable, prefix, &sample, &mut roots)?;
            cover.ban(cell, self.limits.algebraic)?;
            self.learned_cells += 1;
            proof.reasons.extend(conflict.reasons);
            proof.support.extend(
                conflict
                    .support
                    .into_iter()
                    .filter(|p| seen.insert(p.clone())),
            );
        }
        // Only polynomials from the actual covering are projected. Their
        // simultaneous root order transports all the learned cells together.
        if prefix.is_empty() {
            proof.support.clear();
        } else {
            self.charge(proof.support.len().saturating_pow(2))?;
            proof.support = projection::project(&proof.support, variable, prefix, self.limits)?;
        }
        Ok(Some(proof))
    }

    fn violation(
        &mut self,
        indices: impl IntoIterator<Item = usize>,
        assignment: &[(Symbol, RealAlgebraic)],
    ) -> Result<Option<usize>, GeometryError> {
        for index in indices {
            self.charge(1)?;
            let atom = &self.constraints[index];
            if !atom.holds(fiber::sign(atom.polynomial(), assignment, self.limits)?) {
                return Ok(Some(index));
            }
        }
        Ok(None)
    }

    fn explain(
        &mut self,
        conflict: &Conflict,
        variable: &Symbol,
        prefix: &[(Symbol, RealAlgebraic)],
        sample: &RealAlgebraic,
        cache: &mut HashMap<Polynomial, Vec<RealAlgebraic>>,
    ) -> Result<Cell, GeometryError> {
        self.charge(conflict.support.len())?;
        let active = conflict.support.iter().filter(|p| depends_on(p, variable));
        for polynomial in active.clone() {
            if !cache.contains_key(polynomial) {
                cache.insert(
                    polynomial.clone(),
                    fiber::roots(polynomial, variable, prefix, self.limits)?,
                );
            }
        }
        Cell::around(
            sample,
            active.map(|p| cache[p].as_slice()),
            self.limits.algebraic,
        )
    }

    fn charge(&mut self, cost: usize) -> Result<(), GeometryError> {
        self.steps_left = self
            .steps_left
            .checked_sub(cost)
            .ok_or_else(|| exceeded(GeometryResource::Steps, self.limits.max_steps))?;
        Ok(())
    }
}

fn depends_on(polynomial: &Polynomial, variable: &Symbol) -> bool {
    polynomial
        .variables()
        .binary_search(variable)
        .is_ok_and(|index| polynomial.terms().any(|(powers, _)| powers[index] > 0))
}

fn exceeded(resource: GeometryResource, limit: usize) -> GeometryError {
    GeometryError::ResourceLimit {
        resource,
        limit: limit as u64,
    }
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use symrs::math::RealAlgebraic;
    use symrs::math::real_geometry::{CadLimits, GeometryError, GeometryResource};
    use symrs::{Expr, Symbol};

    use crate::smt::{Formula, Model, RelationOp};
    use crate::test_support::{n, pow, sub, v};
    use crate::{
        NlsatLimits, NlsatResult, NlsatSolver, SmtBackend, SmtLimits, SmtSolver, SmtUnknown,
    };

    #[test]
    fn three_variable_nested_radicals_have_an_exact_model() {
        let (a, b, c) = (v("a"), v("b"), v("c"));
        let formulas = [
            Formula::expr_eq(&pow(a.clone(), 2), &n(2)).unwrap(),
            Formula::expr_gt(&a, &n(0)).unwrap(),
            Formula::expr_eq(&pow(b.clone(), 2), &a).unwrap(),
            Formula::expr_gt(&b, &n(0)).unwrap(),
            Formula::expr_eq(&c, &Expr::mul([a, b])).unwrap(),
        ];
        let NlsatResult::Sat(model) = NlsatSolver::default().solve_all(&formulas).unwrap() else {
            panic!("expected a witness for nested positive radicals");
        };
        check_exact(&model, &formulas, &["a", "b", "c"]);
        let b = model.real(&Symbol::new("b")).unwrap();
        assert!(!b.equals(&rational(1)).unwrap());
        assert!(
            b.multiply(b)
                .unwrap()
                .equals(model.real(&Symbol::new("a")).unwrap())
                .unwrap()
        );
    }

    #[test]
    fn three_variable_conflict_tracks_degree_drop_and_nullification() {
        let (a, b, c) = (v("a"), v("b"), v("c"));
        let formulas = [
            Formula::expr_eq(&a, &n(0)).unwrap(),
            Formula::expr_eq(&b, &n(2)).unwrap(),
            Formula::expr_ne(&Expr::mul([a.clone(), pow(c, 2)]), &n(0)).unwrap(),
        ];
        let NlsatResult::Unsat(clauses) = NlsatSolver::default().solve_all(&formulas).unwrap()
        else {
            panic!("a nullified polynomial cannot be nonzero");
        };
        assert_eq!(clauses.len(), 1);
        assert_eq!(clauses[0].constraints().len(), 2);
        assert!(clauses[0].skipped_stages() >= 1);
    }

    #[test]
    fn four_variable_common_root_section_is_not_lost_by_projection() {
        let (a, b, c, d) = (v("a"), v("b"), v("c"), v("d"));
        let equations = [
            Formula::expr_eq(&b, &n(2)).unwrap(),
            Formula::expr_eq(&c, &n(3)).unwrap(),
            Formula::expr_eq(&Expr::mul([d.clone(), sub(d.clone(), n(1))]), &n(0)).unwrap(),
            Formula::expr_eq(&Expr::mul([d.clone(), sub(d.clone(), a)]), &n(0)).unwrap(),
            Formula::expr_gt(&d, &n(0)).unwrap(),
        ];
        let guard = Formula::Prop("common-root".into());
        let impossible = Formula::expr_lt(&pow(d, 2), &n(0)).unwrap();
        let formula =
            guard.clone().implies(Formula::and_all(equations.clone())) & (guard | impossible);
        let limits = SmtLimits::default()
            .with_max_formula_nodes(100)
            .with_max_theory_checks(30)
            .with_cad_limits(CadLimits::default().with_max_cells(0));
        let result = SmtSolver::new(limits)
            .with_backend(SmtBackend::Nlsat)
            .solve(&formula)
            .unwrap();
        let model = result
            .model()
            .expect("only the common nonzero root satisfies the guard");
        check_exact(model, &equations, &["a", "b", "c", "d"]);
        assert!(model.satisfies(&formula, SmtLimits::default()).unwrap());
        assert_eq!(model.proposition("common-root"), Some(true));
        assert!(
            model
                .real(&Symbol::new("a"))
                .unwrap()
                .equals(&rational(1))
                .unwrap()
        );
        assert!(SmtSolver::new(limits).solve(&formula).is_err());
    }

    #[test]
    fn four_variable_conflict_backjumps_over_two_irrelevant_stages() {
        let (a, b, c, d) = (v("a"), v("b"), v("c"), v("d"));
        let positive = Expr::add([pow(a, 2), pow(d, 2), n(1)]);
        let formulas = [
            Formula::expr_eq(&b, &n(0)).unwrap(),
            Formula::expr_eq(&c, &n(0)).unwrap(),
            Formula::expr_le(&positive, &n(0)).unwrap(),
        ];
        let NlsatResult::Unsat(clauses) = NlsatSolver::default().solve_all(&formulas).unwrap()
        else {
            panic!("a sum of squares plus one is strictly positive");
        };
        assert_eq!(clauses.len(), 1);
        let conflict = &clauses[0];
        assert_eq!(conflict.constraints().len(), 1);
        assert_eq!(
            conflict.constraints()[0].clone().into_parts().1,
            RelationOp::Le
        );
        assert_eq!(conflict.skipped_stages(), 2);
        assert_eq!(conflict.learned_cells(), 2);
    }

    #[test]
    fn exhausted_real_search_budget_does_not_report_unsat() {
        let formula = Formula::expr_eq(&pow(v("x"), 2), &n(2)).unwrap();
        let limits = SmtLimits::default().with_nlsat_limits(
            NlsatLimits::default()
                .with_max_variables(4)
                .with_max_cells(0)
                .with_max_steps(100),
        );
        assert!(matches!(
            NlsatSolver::new(limits).solve(&formula),
            Err(SmtUnknown::Theory(GeometryError::ResourceLimit {
                resource: GeometryResource::Cells,
                limit: 0
            }))
        ));
    }

    fn check_exact(model: &Model, formulas: &[Formula], variables: &[&str]) {
        for variable in variables {
            model
                .real(&Symbol::new(variable))
                .unwrap()
                .verify_certificate()
                .unwrap();
        }
        for formula in formulas {
            assert!(model.satisfies(formula, SmtLimits::default()).unwrap());
        }
    }

    fn rational(number: i64) -> RealAlgebraic {
        RealAlgebraic::from_rational(BigRational::from_integer(number.into())).unwrap()
    }
}
