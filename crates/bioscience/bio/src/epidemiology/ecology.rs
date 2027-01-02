//! Exact algebra of abstract ecological fields and finite weighted populations.

use std::collections::BTreeSet;

use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::{DomainCondition, Expr, RationalFunction, Symbol, SymbolicExprMatrix, differentiate};
use symrs_control::{ControlError, MAX_CONTROL_ORDER};

use super::dynamics::{
    at, domain, independent_of, inverse_on_domain, relation, subtract, symbol, validate_states,
};
use super::{DynamicsError, Equilibrium, InteriorEquilibriumFamily};

/// Generalized Lotka–Volterra field `xᵢ′ = xᵢ(rᵢ + (Ax)ᵢ)`.
#[derive(Clone, Debug)]
pub struct LotkaVolterra {
    states: Vec<Symbol>,
    growth: Vec<Expr>,
    interactions: SymbolicExprMatrix,
    field: Vec<Expr>,
}

/// Reproduction-mediated continuous-time replicator–mutator dynamics.
#[derive(Clone, Debug)]
pub struct ReplicatorMutator {
    field: Vec<Expr>,
    admissibility: RealFormula,
}

/// Price decomposition of the change in a finite weighted trait mean.
#[derive(Clone, Debug)]
pub struct PriceDecomposition {
    change: Expr,
    between: Expr,
    within: Expr,
    admissibility: RealFormula,
}

/// One-dimensional adaptive dynamics derivatives of an ecological invasion function.
#[derive(Clone, Debug)]
pub struct AdaptiveDerivatives {
    gradient: Expr,
    convergence_slope: Expr,
    invasion_curvature: Expr,
    admissibility: RealFormula,
}

impl LotkaVolterra {
    /// Build the exact field in the supplied state order; parameters must not contain state symbols.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions, excessive order, and dependent parameter expressions.
    pub fn new(
        states: &[Symbol],
        growth: &[Expr],
        interactions: SymbolicExprMatrix,
    ) -> Result<Self, DynamicsError> {
        validate_states(states)?;
        let n = states.len();
        if growth.len() != n || interactions.shape() != (n, n) {
            return Err(DynamicsError::Shape("Lotka–Volterra coefficients"));
        }
        if n > MAX_CONTROL_ORDER {
            return Err(ControlError::ResourceLimit {
                resource: "order",
                limit: MAX_CONTROL_ORDER,
            }
            .into());
        }
        independent_of(states, growth)?;
        let guards = interactions.domain_conditions();
        independent_of(
            states,
            &[Expr::integer(0).with_conditions(guards.iter().cloned())],
        )?;
        for (_, _, value) in interactions.iter_stored() {
            independent_of(states, std::slice::from_ref(value))?;
        }
        let x: Vec<_> = states.iter().map(symbol).collect();
        let ax = interactions.mul(&column(&x)?)?;
        let field = (0..n)
            .map(|i| -> Result<_, DynamicsError> {
                let per_capita = Expr::add([growth[i].clone(), ax.entry(i, 0)?]);
                Ok(Expr::mul([x[i].clone(), per_capita]).with_conditions(guards.iter().cloned()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            states: states.to_vec(),
            growth: growth.to_vec(),
            interactions,
            field,
        })
    }

    /// The right-hand side in the supplied state order.
    pub fn field(&self) -> &[Expr] {
        &self.field
    }

    /// Solve `Ax = −r` and certify the strict positivity of all coordinates.
    /// The result provides the exact Jacobian and its Routh stability region.
    ///
    /// # Errors
    /// A generically singular interaction matrix has no unique field solve.
    pub fn interior_equilibrium(&self) -> Result<Equilibrium, DynamicsError> {
        let minus_growth = self
            .growth
            .iter()
            .map(|value| Expr::mul([Expr::integer(-1), value.clone()]))
            .collect::<Vec<_>>();
        let solution = inverse_on_domain(&self.interactions)?.mul(&column(&minus_growth)?)?;
        let point = (0..solution.rows())
            .map(|i| {
                solution
                    .entry(i, 0)
                    .map(|v| v.with_conditions(solution.domain_conditions().iter().cloned()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let positive = RealFormula::and_all(
            point
                .iter()
                .map(|v| relation(v, RelationOp::Gt))
                .collect::<Result<Vec<_>, _>>()?,
        );
        Equilibrium::at(&self.field, &self.states, point, positive)
    }
    /// Solve `A x = -r` over the rational-function field, retaining every free
    /// coordinate when the interaction matrix is singular but the system is
    /// consistent. The returned [`InteriorEquilibriumFamily`] lists the free state
    /// coordinates through `parameters()`; positivity and the vanishing field are
    /// certified in `feasibility()`.
    ///
    /// # Errors
    /// Returns [`DynamicsError::InconsistentEquilibrium`] when no interior solution exists.
    pub fn interior_equilibrium_family(&self) -> Result<InteriorEquilibriumFamily, DynamicsError> {
        let minus_growth = self
            .growth
            .iter()
            .map(|value| Expr::mul([Expr::integer(-1), value.clone()]))
            .collect::<Vec<_>>();
        let InteriorSolution {
            point,
            parameters,
            conditions,
        } = solve_interior_system(&self.interactions, &minus_growth, &self.states)?;
        let point = point
            .into_iter()
            .map(|value| value.with_conditions(conditions.iter().cloned()))
            .collect::<Vec<_>>();
        let positive = RealFormula::and_all(
            point
                .iter()
                .map(|value| relation(value, RelationOp::Gt))
                .collect::<Result<Vec<_>, _>>()?,
        );
        InteriorEquilibriumFamily::at(&self.field, &self.states, parameters, point, positive)
    }
}

impl ReplicatorMutator {
    /// With row convention `Q[parent, offspring]`, constructs
    /// `xᵢ′ = Σⱼ xⱼ fⱼ Qⱼᵢ − xᵢ Σⱼ xⱼ fⱼ`. The reported admissibility region
    /// requires a simplex state, nonnegative reproduction weights and a row-stochastic `Q`.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions or unsupported exact domains.
    pub fn new(
        frequency: &[Expr],
        fitness: &[Expr],
        mutation: &SymbolicExprMatrix,
    ) -> Result<Self, DynamicsError> {
        let n = frequency.len();
        if n == 0 || fitness.len() != n || mutation.shape() != (n, n) {
            return Err(DynamicsError::Shape("replicator–mutator field"));
        }
        let mut conditions = vec![
            relation(
                &subtract(Expr::add(frequency.iter().cloned()), Expr::integer(1)),
                RelationOp::Eq,
            )?,
            domain(mutation.domain_conditions())?,
        ];
        for value in frequency.iter().chain(fitness) {
            conditions.push(relation(value, RelationOp::Ge)?);
        }
        let ones = column(&vec![Expr::integer(1); n])?;
        let row_sums = mutation.mul(&ones)?;
        for i in 0..n {
            conditions.push(relation(
                &subtract(row_sums.entry(i, 0)?, Expr::integer(1)),
                RelationOp::Eq,
            )?);
        }
        for (_, _, entry) in mutation.iter_stored() {
            conditions.push(relation(entry, RelationOp::Ge)?);
        }
        let weighted = products(frequency, fitness);
        let mean = Expr::add(weighted.iter().cloned());
        let offspring = mutation.transpose()?.mul(&column(&weighted)?)?;
        let field = frequency
            .iter()
            .enumerate()
            .map(|(i, x)| -> Result<_, DynamicsError> {
                Ok(
                    subtract(offspring.entry(i, 0)?, Expr::mul([x.clone(), mean.clone()]))
                        .with_conditions(offspring.domain_conditions().iter().cloned()),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            field,
            admissibility: RealFormula::and_all(conditions),
        })
    }

    /// The exact frequency derivatives, in the supplied order.
    pub fn field(&self) -> &[Expr] {
        &self.field
    }

    /// Conditions under which the field has the stated population interpretation.
    pub fn admissibility(&self) -> &RealFormula {
        &self.admissibility
    }
}

impl PriceDecomposition {
    /// Compare ancestral and descendant trait means. Entries are ancestral group
    /// weights, nonnegative relative contributions of those groups to descendants,
    /// ancestral traits, and mean traits of each group’s descendants, respectively.
    /// Zero-weight groups are allowed, but both total weights must be positive.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions, an identically zero total, or unsupported domains.
    pub fn new(
        weights: &[Expr],
        contribution: &[Expr],
        ancestral: &[Expr],
        descendant: &[Expr],
    ) -> Result<Self, DynamicsError> {
        let n = weights.len();
        if n == 0 || contribution.len() != n || ancestral.len() != n || descendant.len() != n {
            return Err(DynamicsError::Shape("Price partition"));
        }
        let mut conditions = Vec::new();
        for value in weights.iter().chain(contribution) {
            conditions.push(relation(value, RelationOp::Ge)?);
        }
        let descendant_weights = products(weights, contribution);
        let total = Expr::add(weights.iter().cloned());
        let descendant_total = Expr::add(descendant_weights.iter().cloned());
        conditions.push(relation(&total, RelationOp::Gt)?);
        conditions.push(relation(&descendant_total, RelationOp::Gt)?);
        let ancestral_mean = weighted_mean(weights, ancestral, &total)?;
        let descendant_mean = weighted_mean(&descendant_weights, descendant, &descendant_total)?;
        let reweighted = weighted_mean(&descendant_weights, ancestral, &descendant_total)?;
        let shifts: Vec<_> = descendant
            .iter()
            .cloned()
            .zip(ancestral.iter().cloned())
            .map(|(d, a)| subtract(d, a))
            .collect();
        let change = subtract(descendant_mean, ancestral_mean.clone());
        let between = subtract(reweighted, ancestral_mean);
        let within = weighted_mean(&descendant_weights, &shifts, &descendant_total)?;
        for value in [&change, &between, &within] {
            conditions.push(domain(value.domain_conditions())?);
        }
        Ok(Self {
            change,
            between,
            within,
            admissibility: RealFormula::and_all(conditions),
        })
    }

    /// Descendant mean minus ancestral mean.
    pub fn change(&self) -> &Expr {
        &self.change
    }

    /// Covariance of the ancestral trait and group contribution divided by mean contribution.
    pub fn between(&self) -> &Expr {
        &self.between
    }

    /// Descendant-weighted mean change within groups.
    pub fn within(&self) -> &Expr {
        &self.within
    }

    /// Conditions for both weight distributions and trait expressions to be defined.
    pub fn admissibility(&self) -> &RealFormula {
        &self.admissibility
    }
}

impl AdaptiveDerivatives {
    /// Differentiate the supplied rational ecological invasion function **before**
    /// imposing candidate = resident. Requires identically zero invasion on the diagonal.
    ///
    /// # Errors
    /// Rejects repeated coordinates, a nonzero diagonal, or unsupported exact operations.
    pub fn new(
        invasion: &Expr,
        resident: &Symbol,
        candidate: &Symbol,
    ) -> Result<Self, DynamicsError> {
        validate_states(&[resident.clone(), candidate.clone()])?;
        let diagonal = |expr: &Expr| at(expr, std::slice::from_ref(candidate), &[symbol(resident)]);
        let value = diagonal(invasion)?;
        if !RationalFunction::from_expr_algebraic(&value)?.is_zero() {
            return Err(DynamicsError::NonzeroInvasionDiagonal);
        }
        let partial = differentiate(invasion, candidate)?;
        let gradient = diagonal(&partial)?;
        let convergence_slope = differentiate(&gradient, resident)?;
        let invasion_curvature = diagonal(&differentiate(&partial, candidate)?)?;
        let guards = [&value, &gradient, &convergence_slope, &invasion_curvature]
            .into_iter()
            .map(|term| domain(term.domain_conditions()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            gradient,
            convergence_slope,
            invasion_curvature,
            admissibility: RealFormula::and_all(guards),
        })
    }

    /// Partial candidate derivative on the diagonal.
    pub fn gradient(&self) -> &Expr {
        &self.gradient
    }

    /// Total resident derivative of the diagonal gradient, including mixed partials.
    pub fn convergence_slope(&self) -> &Expr {
        &self.convergence_slope
    }

    /// Second pure candidate derivative on the diagonal.
    pub fn invasion_curvature(&self) -> &Expr {
        &self.invasion_curvature
    }

    /// Singular interior points with negative invasion curvature. This is a sufficient
    /// condition for a strict local evolutionarily stable strategy (ESS) in the
    /// supplied ecological invasion function; zero curvature is inconclusive.
    ///
    /// # Errors
    /// Propagates unsupported rational-domain operations.
    pub fn local_noninvasion_region(&self) -> Result<RealFormula, DynamicsError> {
        Ok(self.singular_region()? & relation(&self.invasion_curvature, RelationOp::Lt)?)
    }

    /// Singular interior points with a negative slope of the scalar trait gradient:
    /// sufficient for attraction in the local trait-gradient dynamics. Zero slope
    /// is inconclusive. The caller supplies any ecological trait-domain restrictions.
    ///
    /// # Errors
    /// Propagates unsupported rational-domain operations.
    pub fn convergence_stability_region(&self) -> Result<RealFormula, DynamicsError> {
        Ok(self.singular_region()? & relation(&self.convergence_slope, RelationOp::Lt)?)
    }

    /// Singular interior points satisfying both sufficient conditions: attraction
    /// in the local trait-gradient dynamics and a strict local maximum of invasion fitness.
    ///
    /// # Errors
    /// Propagates unsupported rational-domain operations.
    pub fn attracting_noninvasion_region(&self) -> Result<RealFormula, DynamicsError> {
        Ok(self.convergence_stability_region()?
            & relation(&self.invasion_curvature, RelationOp::Lt)?)
    }

    fn singular_region(&self) -> Result<RealFormula, DynamicsError> {
        Ok(self.admissibility.clone() & relation(&self.gradient, RelationOp::Eq)?)
    }
}

/// The exact solution set of `interactions * x = rhs`.
struct InteriorSolution {
    point: Vec<Expr>,
    parameters: Vec<Symbol>,
    conditions: Vec<DomainCondition>,
}

/// Solves `interactions * x = rhs` by reducing `[A | rhs]`; free state columns
/// parameterize the solution set, and a pivot in the augmented column means no solution.
fn solve_interior_system(
    interactions: &SymbolicExprMatrix,
    rhs: &[Expr],
    states: &[Symbol],
) -> Result<InteriorSolution, DynamicsError> {
    let n = rhs.len();
    let mut rows = Vec::with_capacity(n);
    for (row, constant) in rhs.iter().enumerate() {
        let mut entries = (0..n)
            .map(|column| interactions.entry(row, column))
            .collect::<Result<Vec<_>, _>>()?;
        entries.push(constant.clone());
        rows.push(entries);
    }
    let reduced = SymbolicExprMatrix::from_rows(rows)?.rref()?;
    if reduced.pivot_columns().contains(&n) {
        return Err(DynamicsError::InconsistentEquilibrium);
    }
    let matrix = reduced.matrix();
    let pivot_columns = reduced.pivot_columns();
    let pivots = pivot_columns.iter().copied().collect::<BTreeSet<_>>();
    let free = (0..n)
        .filter(|column| !pivots.contains(column))
        .collect::<Vec<_>>();
    let mut point = vec![Expr::integer(0); n];
    for &column in &free {
        point[column] = symbol(&states[column]);
    }
    for (row, &column) in pivot_columns.iter().enumerate() {
        let mut value = matrix.entry(row, n)?;
        for &free_column in &free {
            value -= matrix.entry(row, free_column)? * symbol(&states[free_column]);
        }
        point[column] = value;
    }
    let parameters = free.iter().map(|&column| states[column].clone()).collect();
    Ok(InteriorSolution {
        point,
        parameters,
        conditions: matrix.domain_conditions().to_vec(),
    })
}

fn products(left: &[Expr], right: &[Expr]) -> Vec<Expr> {
    left.iter()
        .zip(right)
        .map(|(a, b)| Expr::mul([a.clone(), b.clone()]))
        .collect()
}

fn weighted_mean(weights: &[Expr], values: &[Expr], total: &Expr) -> Result<Expr, DynamicsError> {
    Ok(Expr::mul([
        Expr::add(products(weights, values)),
        Expr::pow(total.clone(), -1)?,
    ]))
}

fn column(values: &[Expr]) -> Result<SymbolicExprMatrix, DynamicsError> {
    Ok(SymbolicExprMatrix::from_triplets(
        values.len(),
        1,
        values.iter().cloned().enumerate().map(|(i, v)| (i, 0, v)),
    )?)
}
