//! Conflict-driven search in exact real fibers, with projection on demand.

use std::collections::{BTreeSet, HashMap, HashSet};

use symrs::math::RealAlgebraic;
use symrs::math::real_geometry::formula::PolyConstraint;
use symrs::math::real_geometry::{
    CadLimits, GeometryError, GeometryResource, choose_variable_order,
};
use symrs::math::solving::real_algebraic::RealAlgebraicLimits;
use symrs::{Polynomial, Symbol};
use symrs_algebra::elimination::EliminationLimits;

use symrs::math::real_geometry::calc::cover::{Cell, Cover};

pub(crate) mod fiber;
pub(crate) mod projection;
mod support;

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
    /// Removes work budgets; representational limits and cancellation still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_variables: usize::MAX,
            max_cells: usize::MAX,
            max_steps: usize::MAX,
            elimination: EliminationLimits::unbounded(),
            algebraic: RealAlgebraicLimits::unbounded(),
        }
    }

    #[must_use]
    pub const fn new(max_variables: usize, max_cells: usize, max_steps: usize) -> Self {
        Self {
            max_variables,
            max_cells,
            max_steps,
            ..Self::unbounded()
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

    const fn geometry(self) -> CadLimits {
        CadLimits::unbounded()
            .with_max_variables(self.max_variables)
            .with_max_cells(self.max_cells)
            .with_max_steps(self.max_steps)
            .with_elimination_limits(self.elimination)
            .with_real_algebraic_limits(self.algebraic)
    }
}

impl Default for NlsatLimits {
    fn default() -> Self {
        Self::unbounded()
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

/// Reuse algebraic data across Boolean trails of one query, never across
/// different limits. Signed reasons and search budgets are trail-local.
pub(super) struct Solver {
    limits: NlsatLimits,
    projection: projection::Cache,
    fibers: fiber::Cache,
    primitive: HashMap<Polynomial, Polynomial>,
}

impl Solver {
    pub(super) fn new(limits: NlsatLimits) -> Self {
        Self {
            limits,
            projection: projection::Cache::default(),
            fibers: fiber::Cache::default(),
            primitive: HashMap::new(),
        }
    }

    fn canonical(&mut self, polynomial: Polynomial) -> Polynomial {
        if let Some(p) = self.primitive.get(&polynomial) {
            return p.clone();
        }
        let normalized = support::primitive(polynomial.clone(), self.limits);
        if self.primitive.len() < self.limits.max_cells {
            self.primitive.insert(polynomial, normalized.clone());
        }
        normalized
    }

    pub(super) fn solve(
        &mut self,
        constraints: Vec<PolyConstraint>,
    ) -> Result<TheoryResult, GeometryError> {
        symrs_core::check_cancelled()?;
        let limits = self.limits;
        let mut variables: Vec<_> = constraints
            .iter()
            .flat_map(|constraint| constraint.polynomial().variables())
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if variables.len() > limits.max_variables {
            return Err(exceeded(GeometryResource::Variables, limits.max_variables));
        }
        order_coupled_variables(&mut variables, &constraints)?;
        let mut stages = vec![Vec::new(); variables.len()];
        for (index, constraint) in constraints.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let symbols = constraint.polynomial().variables();
            let level = variables
                .iter()
                .rposition(|symbol| symbols.binary_search(symbol).is_ok())
                .expect("SMT folds constant atoms");
            stages[level].push(index);
        }
        for stage in &mut stages {
            symrs_core::check_cancelled()?;
            stage.sort_by_key(|&i| {
                let p = constraints[i].polynomial();
                (
                    p.variables().len(),
                    !is_linear_equation(&constraints[i]),
                    p.term_count(),
                )
            });
        }
        let mut search = Search {
            constraints: &constraints,
            variables: &variables,
            stages,
            solver: self,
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
                prefix.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                Ok(TheoryResult::Sat(prefix))
            }
        }
    }
}

fn is_linear_equation(atom: &PolyConstraint) -> bool {
    use std::cmp::Ordering;
    let p = atom.polynomial();
    p.variables().len() == 1
        && p.terms().all(|(powers, _)| powers[0] <= 1)
        && !atom.holds(Ordering::Less)
        && !atom.holds(Ordering::Greater)
        && atom.holds(Ordering::Equal)
}

/// Brown ranks the variables participating in projection. Leave disjoint
/// univariate problems in their own slots; they cannot lower a resultant degree.
fn order_coupled_variables(
    variables: &mut [Symbol],
    constraints: &[PolyConstraint],
) -> Result<(), GeometryError> {
    let mut coupled = BTreeSet::<&Symbol>::new();
    let mut local = BTreeSet::new();
    let mut fixed = BTreeSet::new();
    let mut nonlinear = BTreeSet::new();
    for constraint in constraints {
        symrs_core::check_cancelled()?;
        let polynomial = constraint.polynomial();
        let symbols = polynomial.variables();
        for (axis, symbol) in symbols.iter().enumerate() {
            if polynomial.terms().any(|(powers, _)| powers[axis] > 1) {
                nonlinear.insert(symbol);
            }
        }
        if let [symbol] = symbols {
            local.insert(symbol);
            if is_linear_equation(constraint) {
                fixed.insert(symbol);
            }
        } else {
            coupled.extend(symbols);
        }
    }
    if coupled.len() < 2 {
        return Ok(());
    }
    let polynomials: Vec<_> = constraints.iter().map(|c| c.polynomial().clone()).collect();
    let block: Vec<_> = coupled.iter().copied().cloned().collect();
    let mut order = choose_variable_order(&polynomials, &block);
    // Fixed sections substitute directly. Otherwise project linear axes first:
    // a local bound does not justify eliminating a quadratic before a linear.
    order.sort_by_key(|v| {
        (
            !fixed.contains(v),
            !nonlinear.contains(v),
            !local.contains(v),
        )
    });
    for (variable, new) in variables
        .iter_mut()
        .filter(|v| coupled.contains(&**v))
        .zip(order)
    {
        *variable = new;
    }
    Ok(())
}

/// Support sufficient to transport a fiber conflict in the lower variables;
/// reasons are the original signed atoms used in its proof.
#[derive(Default)]
struct Conflict {
    support: Vec<Polynomial>,
    reasons: BTreeSet<usize>,
}

/// One surviving search fiber per variable in the current prefix.
struct Stage {
    cover: Cover<Conflict>,
    roots: HashMap<Polynomial, fiber::Roots>,
    fixed: Option<usize>,
}

struct Search<'a> {
    constraints: &'a [PolyConstraint],
    variables: &'a [Symbol],
    stages: Vec<Vec<usize>>,
    solver: &'a mut Solver,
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
        let mut stages = Vec::<Stage>::new();
        loop {
            symrs_core::check_cancelled()?;
            let level = prefix.len();
            let Some(variable) = self.variables.get(level) else {
                return Ok(None);
            };
            if stages.len() == level {
                stages.push(Stage {
                    cover: Cover::new(),
                    roots: HashMap::new(),
                    fixed: self.stages[level]
                        .first()
                        .copied()
                        .filter(|&i| is_linear_equation(&self.constraints[i])),
                });
            }
            let stage = &stages[level];
            let sample = if let Some(i) = stage.fixed {
                let polynomial = self
                    .solver
                    .canonical(self.constraints[i].polynomial().clone());
                let points =
                    self.solver
                        .fibers
                        .roots(&polynomial, variable, prefix, self.limits)?;
                let [point] = points.as_ref() else {
                    return Err(GeometryError::Invariant("linear section"));
                };
                Some(point.clone())
            } else {
                stage.cover.sample(self.limits.algebraic)?
            };
            let mut conflict = if let Some(sample) = sample {
                if self.candidates == self.limits.max_cells {
                    return Err(exceeded(GeometryResource::Cells, self.limits.max_cells));
                }
                self.candidates += 1;
                prefix.push((variable.clone(), sample));
                let local = self.stages[level].clone();
                let Some(index) = self.violation(local, prefix)? else {
                    continue;
                };
                Conflict {
                    support: vec![
                        self.solver
                            .canonical(self.constraints[index].polynomial().clone()),
                    ],
                    reasons: BTreeSet::from([index]),
                }
            } else {
                let stage = stages.pop().expect("exhausted variable stage");
                self.project_cover(stage.cover, variable, prefix)?
            };

            // Backjump until a lower fiber can exclude a cell and retry.
            loop {
                symrs_core::check_cancelled()?;
                let Some((variable, sample)) = prefix.pop() else {
                    return Ok(Some(conflict));
                };
                let stage = stages.last_mut().expect("assigned variable stage");
                if !conflict.support.iter().any(|p| depends_on(p, &variable)) {
                    self.skipped_stages += 1;
                } else if let Some(index) = stage.fixed {
                    conflict = self.project_fixed(conflict, index, &variable, sample)?;
                } else {
                    let cell =
                        self.explain(&conflict, &variable, prefix, &sample, &mut stage.roots)?;
                    stage.cover.ban(cell, conflict, self.limits.algebraic)?;
                    self.learned_cells += 1;
                    break;
                }
                stages.pop();
            }
        }
    }

    fn project_cover(
        &mut self,
        cover: Cover<Conflict>,
        variable: &Symbol,
        prefix: &[(Symbol, RealAlgebraic)],
    ) -> Result<Conflict, GeometryError> {
        let mut proof = Conflict::default();
        let mut seen = HashSet::new();
        for conflict in cover.into_minimal_cover()? {
            symrs_core::check_cancelled()?;
            proof.reasons.extend(conflict.reasons);
            if !prefix.is_empty() {
                proof.support.extend(
                    conflict
                        .support
                        .into_iter()
                        .filter(|p| seen.insert(p.clone())),
                );
            }
        }
        if !prefix.is_empty() {
            self.charge(proof.support.len().saturating_pow(2))?;
            let lower =
                self.solver
                    .projection
                    .project(&proof.support, variable, prefix, self.limits)?;
            seen.clear();
            proof.support = lower
                .into_iter()
                .map(|p| self.solver.canonical(p))
                .filter(|p| seen.insert(p.clone()))
                .collect();
        }
        Ok(proof)
    }

    /// The signed linear equality excludes the entire complement of this
    /// section. Its unique rational root is independent of the lower cell,
    /// so substitution transports the proof without pairwise resultants.
    fn project_fixed(
        &mut self,
        mut conflict: Conflict,
        index: usize,
        variable: &Symbol,
        sample: RealAlgebraic,
    ) -> Result<Conflict, GeometryError> {
        self.charge(conflict.support.len())?;
        self.learned_cells += 1;
        conflict.reasons.insert(index);
        let assignment = [(variable.clone(), sample)];
        let mut seen = HashSet::new();
        let mut lower = Vec::new();
        for p in &conflict.support {
            let p = fiber::specialize_rationals(p, &assignment, self.limits)?;
            if !p.variables().is_empty() {
                let p = self.solver.canonical(p);
                if seen.insert(p.clone()) {
                    lower.push(p);
                }
            }
        }
        conflict.support = lower;
        Ok(conflict)
    }

    fn violation(
        &mut self,
        indices: impl IntoIterator<Item = usize>,
        assignment: &[(Symbol, RealAlgebraic)],
    ) -> Result<Option<usize>, GeometryError> {
        for index in indices {
            self.charge(1)?;
            let atom = &self.constraints[index];
            if !self.solver.fibers.holds(atom, assignment, self.limits)? {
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
        cache: &mut HashMap<Polynomial, fiber::Roots>,
    ) -> Result<Cell, GeometryError> {
        self.charge(conflict.support.len())?;
        let active = conflict.support.iter().filter(|p| depends_on(p, variable));
        for polynomial in active.clone() {
            symrs_core::check_cancelled()?;
            if !cache.contains_key(polynomial) {
                cache.insert(
                    polynomial.clone(),
                    self.solver
                        .fibers
                        .roots(polynomial, variable, prefix, self.limits)?,
                );
            }
        }
        Cell::around(
            sample,
            active.map(|p| cache[p].as_ref()),
            self.limits.algebraic,
        )
    }

    fn charge(&mut self, cost: usize) -> Result<(), GeometryError> {
        symrs_core::check_cancelled()?;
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
    fn default_and_explicit_nlsat_limits_reach_every_geometry_kernel() {
        use symrs::math::solving::real_algebraic::RealAlgebraicLimits;
        use symrs_algebra::elimination::EliminationLimits;

        const UNBOUNDED: NlsatLimits = NlsatLimits::unbounded();
        const CUSTOM: NlsatLimits = NlsatLimits::new(1, 2, 3)
            .with_max_variables(0)
            .with_max_cells(usize::MAX)
            .with_max_steps(0)
            .with_elimination_limits(EliminationLimits::unbounded().with_max_input_terms(0))
            .with_real_algebraic_limits(RealAlgebraicLimits::unbounded().with_max_degree(0));

        assert_eq!(NlsatLimits::default().geometry(), CadLimits::unbounded());
        assert_eq!(UNBOUNDED.geometry(), CadLimits::unbounded());
        assert_eq!(CUSTOM.geometry().max_variables(), 0);
        assert_eq!(CUSTOM.geometry().max_cells(), usize::MAX);
        assert_eq!(CUSTOM.geometry().max_steps(), 0);
        assert_eq!(CUSTOM.geometry().elimination_limits().max_input_terms, 0);
        assert_eq!(CUSTOM.geometry().real_algebraic_limits().max_degree, 0);
    }

    #[test]
    fn independent_fibers_exceed_old_variable_limit_and_respect_custom_limit() {
        let formulas: Vec<_> = (0..32)
            .map(|i| Formula::expr_eq(&v(&format!("x{i}")), &n(i)).unwrap())
            .collect();
        let small = SmtLimits::unbounded()
            .with_nlsat_limits(NlsatLimits::unbounded().with_max_variables(12));
        assert!(matches!(
            NlsatSolver::new(small).solve_all(&formulas),
            Err(SmtUnknown::Theory(GeometryError::ResourceLimit {
                resource: GeometryResource::Variables,
                limit: 12
            }))
        ));
        for limits in [SmtLimits::default(), SmtLimits::unbounded()] {
            let NlsatResult::Sat(model) = NlsatSolver::new(limits).solve_all(&formulas).unwrap()
            else {
                panic!("independent linear equations must be satisfiable");
            };
            assert_eq!(model.real_assignments().len(), formulas.len());
            for formula in &formulas {
                assert!(model.satisfies(formula, limits).unwrap());
            }
        }
    }

    #[test]
    fn product_guarded_squares_project_under_default_limits() {
        let [x, y, t, r] = ["x", "y", "t", "r"].map(v);
        let g = Expr::mul([r.clone(), sub(n(1), r)]);
        let product = Expr::mul([t.clone(), g.clone()]);
        let target = Expr::add([
            Expr::mul([pow(t.clone(), 2), x.clone()]),
            Expr::mul([pow(Expr::add([n(1), t]), 2), y.clone()]),
            Expr::mul([n(2), product.clone()]),
        ]);
        let domain = Formula::expr_ge(&x, &n(0)).unwrap()
            & Formula::expr_ge(&y, &n(0)).unwrap()
            & Formula::expr_ge(&product, &n(0)).unwrap();
        let solver = SmtSolver::default().with_backend(SmtBackend::Nlsat);
        let violation = Formula::expr_lt(&target, &n(0)).unwrap() & domain.clone();
        assert!(solver.solve(&violation).unwrap().is_unsat());

        // The product guard alone permits g < 0 at t = y = 0.
        let boundary = Formula::expr_le(&target, &n(0)).unwrap()
            & domain
            & Formula::expr_lt(&g, &n(0)).unwrap();
        let result = solver.solve(&boundary).unwrap();
        let model = result.model().expect("feasible boundary with negative g");
        check_exact(model, &[boundary], &["x", "y", "t", "r"]);
    }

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
    fn degree_drop_preserves_the_only_feasible_section_and_its_conflict() {
        let [a, b, c] = [v("a"), v("b"), v("c")];
        let tangent = Expr::add([
            Expr::mul([a.clone(), pow(c.clone(), 3)]),
            pow(sub(c.clone(), b.clone()), 2),
        ]);
        let mut formulas = vec![
            Formula::expr_eq(&a, &n(0)).unwrap(),
            Formula::expr_eq(&b, &n(1)).unwrap(),
            Formula::expr_le(&tangent, &n(0)).unwrap(),
        ];
        let solver = NlsatSolver::default();
        let NlsatResult::Sat(model) = solver.solve_all(&formulas).unwrap() else {
            panic!("the double root c = b must remain feasible");
        };
        check_exact(&model, &formulas, &["a", "b", "c"]);
        assert!(
            model
                .real(&Symbol::new("c"))
                .unwrap()
                .equals(&rational(1))
                .unwrap()
        );
        formulas.push(Formula::expr_ne(&c, &b).unwrap());
        let NlsatResult::Unsat(cores) = solver.solve_all(&formulas).unwrap() else {
            panic!("excluding the double root must close the covering");
        };
        assert_eq!(cores.len(), 1);
        assert_eq!(cores[0].constraints().len(), 3);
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

    #[test]
    fn scaling_multi_conflict_disjunction() {
        for count in [2, 3] {
            for (degree, shift) in [(2, 0), (4, 1)] {
                let xs: Vec<_> = (0..count).map(|i| v(&format!("x{i}"))).collect();
                let y = v("y");
                let fixed = xs.iter().map(|x| Formula::expr_eq(x, &n(1)).unwrap());
                let mut formulas: Vec<_> = fixed.collect();
                let sum = Expr::add(xs.into_iter().chain([n(1 - count)]));
                formulas.push(Formula::expr_eq(&pow(y.clone(), degree), &sum).unwrap());
                let lhs = if shift == 1 { Expr::add([sum, y]) } else { y };
                let alternatives = |start| {
                    Formula::or_all(
                        (start..8).map(|i| Formula::expr_eq(&lhs, &n(i + shift)).unwrap()),
                    )
                };
                formulas.push(alternatives(2));
                let solver = NlsatSolver::default();
                let NlsatResult::Unsat(cores) = solver.solve_all(&formulas).unwrap() else {
                    panic!("the only roots are ±1");
                };
                assert_eq!(cores.len(), 6);
                *formulas.last_mut().unwrap() = alternatives(1);
                let NlsatResult::Sat(model) = solver.solve_all(&formulas).unwrap() else {
                    panic!("y = 1 is a witness");
                };
                assert!(
                    model
                        .real(&Symbol::new("y"))
                        .unwrap()
                        .equals(&rational(1))
                        .unwrap()
                );
                for formula in &formulas {
                    assert!(model.satisfies(formula, SmtLimits::default()).unwrap());
                }
            }
        }
    }

    #[test]
    fn trails_share_projection_and_roots_but_not_reasons_or_coordinates() {
        use super::{Solver, TheoryResult};
        use symrs::math::real_geometry::formula::{PolyConstraint, RealFormula};
        let mut solver = Solver::new(NlsatLimits::default());
        for (x, k, sat) in [(1, 4, false), (1, 5, false), (4, 7, true), (1, 3, true)] {
            let sum = Expr::add([v("x"), v("y")]);
            let equations = [
                (v("x"), n(x)),
                (v("y"), n(1)),
                (pow(v("z"), 2), sub(sum.clone(), n(1))),
                (Expr::add([v("z"), sum]), n(k)),
            ]
            .map(|(a, b)| PolyConstraint::between_expr(&a, &b, RelationOp::Eq).unwrap());
            let before = (solver.projection.hits, solver.fibers.hits);
            let result = solver.solve(equations.to_vec()).unwrap();
            if k == 5 {
                assert!(solver.projection.hits > before.0);
                assert!(solver.fibers.hits > before.1);
            }
            let fresh = Solver::new(NlsatLimits::default())
                .solve(equations.to_vec())
                .unwrap();
            assert_eq!(matches!(fresh, TheoryResult::Sat(_)), sat);
            match result {
                TheoryResult::Sat(model) => {
                    assert!(sat);
                    for equation in equations {
                        assert!(
                            RealFormula::Atom(equation)
                                .evaluate(&model, CadLimits::default())
                                .unwrap()
                        );
                    }
                }
                TheoryResult::Unsat(_, conflict) => {
                    assert!(!sat);
                    assert!(
                        conflict
                            .constraints()
                            .iter()
                            .all(|atom| equations.contains(atom))
                    );
                }
            }
        }
    }

    #[test]
    fn fixed_linear_sections_do_not_visit_excluded_sectors() {
        let formulas = [
            Formula::expr_eq(&Expr::mul([n(2), v("x")]), &n(3)).unwrap(),
            Formula::expr_eq(&v("y"), &n(2)).unwrap(),
            Formula::expr_eq(&Expr::mul([v("x"), v("y")]), &n(3)).unwrap(),
        ];
        let limits =
            SmtLimits::default().with_nlsat_limits(NlsatLimits::default().with_max_cells(2));
        let NlsatResult::Sat(model) = NlsatSolver::new(limits).solve_all(&formulas).unwrap() else {
            panic!("one rational sample per variable is sufficient");
        };
        check_exact(&model, &formulas, &["x", "y"]);
    }
}
