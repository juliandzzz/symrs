use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use symrs::real_geometry::{
    CadLimits,
    formula::{RealFormula, RelationOp},
};
use symrs::{
    Expr, ExprExt, RationalFunction, RealAlgebraic, RealAlgebraicLimits, Symbol,
    SymbolicExprMatrix, UniPolynomial, count_real_roots_in_open_interval, differentiate,
    real_roots,
};
use symrs_control::{ControlError, MAX_CONTROL_ORDER};

use super::dynamics::{
    at, autonomous, domain, equilibrium_conditions, independent_of, inverse_on_domain, jacobian_at,
    relation, subtract, symbol, validate_point, validate_states,
};
use super::{DynamicsError, Equilibrium};

/// An autonomous field with a distinguished block `infected′ = new_infections − net_transitions`.
/// Net transitions are positive for net removal, not net addition.
#[derive(Clone, Debug)]
pub struct CompartmentalModel {
    states: Vec<Symbol>,
    field: Vec<Expr>,
    infected_start: usize,
    new_infections: Vec<Expr>,
    net_transitions: Vec<Expr>,
    nonnegative_constraints: Vec<Expr>,
}

/// A disease-free equilibrium candidate and its next-generation construction.
#[derive(Clone, Debug)]
pub struct DiseaseFreeLinearization {
    equilibrium: Equilibrium,
    infection: SymbolicExprMatrix,
    transition: SymbolicExprMatrix,
    next_generation: SymbolicExprMatrix,
    admissibility: RealFormula,
}

/// A certified algebraic Perron root and its algebraic multiplicity in `det(λI − K)`.
#[derive(Clone, Debug)]
pub struct PerronRoot {
    value: RealAlgebraic,
    multiplicity: usize,
}

/// Sufficient conditions for a local backward transcritical branch at an admissible DFE.
#[derive(Clone, Debug)]
pub struct BackwardBifurcation {
    crossing: Expr,
    curvature: Expr,
    region: RealFormula,
}

impl BackwardBifurcation {
    /// The coefficient `wᵀ (dJ/dμ) v`, using the full derivative along the DFE family.
    pub fn crossing(&self) -> &Expr {
        &self.crossing
    }

    /// The coefficient `½ wᵀ D²f[v,v]` in the center equation.
    pub fn curvature(&self) -> &Expr {
        &self.curvature
    }

    /// Conditions for a simple zero eigenvalue at `R₀ = 1`, strict stability of all
    /// other modes, and an unstable positive endemic branch on the side `μ < μ₀`.
    /// This is a local certificate, not a proof of bistability or a global fold.
    pub fn region(&self) -> &RealFormula {
        &self.region
    }
}

impl CompartmentalModel {
    /// Orders uninfected coordinates before infected coordinates, preserving each slice order.
    /// The uninfected block can be empty, but the infected block must be nonempty.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions, duplicate states and orders above the control limit.
    pub fn new(
        uninfected: &[Symbol],
        infected: &[Symbol],
        uninfected_field: &[Expr],
        new_infections: &[Expr],
        net_transitions: &[Expr],
    ) -> Result<Self, DynamicsError> {
        if uninfected.len() != uninfected_field.len()
            || infected.is_empty()
            || infected.len() != new_infections.len()
            || infected.len() != net_transitions.len()
        {
            return Err(DynamicsError::Shape("compartmental field"));
        }
        let states = [uninfected, infected].concat();
        validate_states(&states)?;
        if states.len() > MAX_CONTROL_ORDER {
            return Err(ControlError::ResourceLimit {
                resource: "order",
                limit: MAX_CONTROL_ORDER,
            }
            .into());
        }
        let field = uninfected_field
            .iter()
            .cloned()
            .chain(
                new_infections
                    .iter()
                    .cloned()
                    .zip(net_transitions.iter().cloned())
                    .map(|(f, v)| subtract(f, v)),
            )
            .collect();
        Ok(Self {
            states,
            field,
            infected_start: uninfected.len(),
            new_infections: new_infections.to_vec(),
            nonnegative_constraints: Vec::new(),
            net_transitions: net_transitions.to_vec(),
        })
    }

    /// Add model-specific nonnegativity conditions, such as a compartment eliminated
    /// through a conservation law. These constrain equilibrium and bifurcation
    /// certificates; they do not modify the vector field.
    pub fn with_nonnegative_constraints(
        mut self,
        conditions: impl IntoIterator<Item = Expr>,
    ) -> Self {
        self.nonnegative_constraints.extend(conditions);
        self
    }

    /// State coordinates in the same order as the field and its Jacobians.
    pub fn states(&self) -> &[Symbol] {
        &self.states
    }

    /// Right-hand side of the full autonomous state equation.
    pub fn field(&self) -> &[Expr] {
        &self.field
    }

    /// Differentiate the two infected fields first, then evaluate at `(uninfected_point, 0)`.
    /// Returns `F`, `V`, and `K = F V⁻¹` with a separate exact admissibility region.
    ///
    /// # Errors
    /// Rejects a malformed point, unsupported field operations, or a generically singular `V`.
    pub fn disease_free(
        &self,
        uninfected_point: &[Expr],
    ) -> Result<DiseaseFreeLinearization, DynamicsError> {
        if uninfected_point.len() != self.infected_start {
            return Err(DynamicsError::Shape("disease-free point"));
        }
        let mut point = uninfected_point.to_vec();
        point.resize(self.states.len(), Expr::integer(0));
        let region = self.constraint_region(&point, RelationOp::Ge)?;
        let equilibrium = Equilibrium::at(&self.field, &self.states, point, region)?;
        let infected = &self.states[self.infected_start..];
        let infection = jacobian_at(
            &self.new_infections,
            infected,
            &self.states,
            equilibrium.point(),
        )?;
        let transition = jacobian_at(
            &self.net_transitions,
            infected,
            &self.states,
            equilibrium.point(),
        )?;
        let inverse = inverse_on_domain(&transition)?;
        let next_generation = infection.mul(&inverse)?;
        let admissibility =
            self.next_generation_conditions(&equilibrium, &infection, &transition, &inverse)?;
        Ok(DiseaseFreeLinearization {
            equilibrium,
            infection,
            transition,
            next_generation,
            admissibility,
        })
    }

    /// Test a supplied endemic equilibrium candidate: all coordinates nonnegative,
    /// at least one infected coordinate strictly positive, and the full field zero.
    /// The model’s additional feasibility constraints also apply.
    ///
    /// # Errors
    /// Rejects a malformed point or unsupported exact field or domain operations.
    pub fn endemic(&self, point: &[Expr]) -> Result<Equilibrium, DynamicsError> {
        validate_point(&self.states, point)?;
        Equilibrium::at(
            &self.field,
            &self.states,
            point.to_vec(),
            self.endemic_constraints_at(point)?,
        )
    }

    /// The exact endemic equilibrium locus in the original state and parameter variables.
    /// It encodes the rational field equations, their definedness, nonnegative coordinates,
    /// a strictly positive infected total, and the model’s additional feasibility constraints.
    /// This represents all endemic equilibria as a semialgebraic set; it does not enumerate
    /// them, express them in radicals, or certify their stability.
    ///
    /// # Errors
    /// Propagates unsupported rational-field expressions or domain guards.
    pub fn endemic_locus(&self) -> Result<RealFormula, DynamicsError> {
        let coordinates: Vec<_> = self.states.iter().map(symbol).collect();
        Ok(equilibrium_conditions(&self.field, &coordinates)?
            & self.endemic_constraints_at(&coordinates)?)
    }

    /// Sufficient certificate of subthreshold bistability at two supplied points.
    /// Both equilibria must be strictly Hurwitz, and the DFE must be NGM-admissible.
    /// For an admissible DFE its infected block is Hurwitz exactly when `R₀ < 1`.
    /// This does not infer a local branch or exclude other equilibria.
    ///
    /// # Errors
    /// Propagates malformed input and exact field, matrix, and Routh failures.
    pub fn subthreshold_coexistence_region(
        &self,
        uninfected_point: &[Expr],
        endemic_point: &[Expr],
    ) -> Result<RealFormula, DynamicsError> {
        let dfe = self.disease_free(uninfected_point)?;
        Ok(dfe.admissibility.clone()
            & dfe.equilibrium.strict_stability_region()?
            & self.endemic(endemic_point)?.strict_stability_region()?)
    }

    /// Certify a backward transcritical branch for a supplied persistent DFE family and
    /// candidate right/left zero eigenvectors, normalized by `left·right = 1`.
    /// The DFE path contains only the uninfected coordinates. The entrywise positive
    /// infected part of the right eigenvector orients the endemically feasible branch.
    /// For feasibility the uninfected DFE coordinates and any additional model
    /// constraints must be strictly positive at the critical point.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions, coordinate dependencies, a nonpersistent DFE
    /// family, and unsupported exact field, matrix or control operations.
    pub fn backward_bifurcation(
        &self,
        uninfected_path: &[Expr],
        parameter: &Symbol,
        critical: &Expr,
        right: &[Expr],
        left: &[Expr],
    ) -> Result<BackwardBifurcation, DynamicsError> {
        let states = self.states();
        let n = states.len();
        let start = self.infected_start;
        if uninfected_path.len() != start || right.len() != n || left.len() != n {
            return Err(DynamicsError::Shape("backward bifurcation data"));
        }
        if states.contains(parameter) {
            return Err(DynamicsError::CoordinateDependency(parameter.clone()));
        }
        independent_of(states, uninfected_path)?;
        independent_of(states, right)?;
        independent_of(states, left)?;
        independent_of(states, std::slice::from_ref(critical))?;
        independent_of(
            std::slice::from_ref(parameter),
            std::slice::from_ref(critical),
        )?;
        let critical_value = |value: &Expr| {
            at(
                value,
                std::slice::from_ref(parameter),
                std::slice::from_ref(critical),
            )
        };
        let specialize = |values: &[Expr]| {
            values
                .iter()
                .map(critical_value)
                .collect::<Result<Vec<_>, _>>()
        };
        let mut path = uninfected_path.to_vec();
        path.resize(n, Expr::integer(0));
        for component in self.field() {
            let residual = at(component, states, &path)?;
            if !RationalFunction::from_expr_algebraic(&residual)?.is_zero() {
                return Err(DynamicsError::NonpersistentEquilibrium);
            }
        }
        let critical_model = self.specialize(parameter, critical)?;
        let critical_dfe = critical_model.disease_free(&specialize(uninfected_path)?)?;
        let right = specialize(right)?;
        let left = specialize(left)?;
        let point = critical_dfe.equilibrium().point();
        let directions = point[..start]
            .iter()
            .chain(&right[start..])
            .map(|value| relation(value, RelationOp::Gt))
            .collect::<Result<Vec<_>, _>>()?;
        let linear = critical_dfe.equilibrium().jacobian();
        let path_linear = jacobian_at(self.field(), states, states, &path)?;
        let crossing = critical_value(&differentiate(
            &contract(&path_linear, &left, &right),
            parameter,
        )?)?;
        let curvature =
            quadratic_coefficient(critical_model.field(), states, point, &left, &right)?;
        let region = RealFormula::and_all(
            [
                critical_dfe.admissibility().clone(),
                critical_model.constraint_region(point, RelationOp::Gt)?,
                simple_center_region(linear, &left, &right)?,
                relation(&crossing, RelationOp::Gt)?,
                relation(&curvature, RelationOp::Gt)?,
            ]
            .into_iter()
            .chain(directions),
        );
        Ok(BackwardBifurcation {
            crossing,
            curvature,
            region,
        })
    }

    fn constraint_region(
        &self,
        point: &[Expr],
        op: RelationOp,
    ) -> Result<RealFormula, DynamicsError> {
        let tests = self
            .nonnegative_constraints
            .iter()
            .map(|term| relation(&at(term, &self.states, point)?, op))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(RealFormula::and_all(tests))
    }

    fn specialize(&self, parameter: &Symbol, value: &Expr) -> Result<Self, DynamicsError> {
        let specialize = |field: &[Expr]| {
            field
                .iter()
                .map(|term| {
                    at(
                        term,
                        std::slice::from_ref(parameter),
                        std::slice::from_ref(value),
                    )
                })
                .collect::<Result<Vec<_>, _>>()
        };
        Ok(Self::new(
            &self.states[..self.infected_start],
            &self.states[self.infected_start..],
            &specialize(&self.field[..self.infected_start])?,
            &specialize(&self.new_infections)?,
            &specialize(&self.net_transitions)?,
        )?
        .with_nonnegative_constraints(specialize(&self.nonnegative_constraints)?))
    }

    fn endemic_constraints_at(&self, point: &[Expr]) -> Result<RealFormula, DynamicsError> {
        let infected_total = Expr::add(point[self.infected_start..].iter().cloned());
        Ok(relation(&infected_total, RelationOp::Gt)?
            & self.constraint_region(point, RelationOp::Ge)?)
    }

    fn next_generation_conditions(
        &self,
        dfe: &Equilibrium,
        infection: &SymbolicExprMatrix,
        transition: &SymbolicExprMatrix,
        inverse: &SymbolicExprMatrix,
    ) -> Result<RealFormula, DynamicsError> {
        let mut terms = vec![dfe.feasibility().clone()];
        for field in self.new_infections.iter().chain(&self.net_transitions) {
            terms.push(relation(
                &at(field, &self.states, dfe.point())?,
                RelationOp::Eq,
            )?);
        }
        for (row, column, entry) in dfe.jacobian().iter_stored() {
            if row >= self.infected_start && column < self.infected_start {
                terms.push(relation(entry, RelationOp::Eq)?);
            }
        }
        for matrix in [infection, transition, inverse] {
            terms.push(domain(matrix.domain_conditions())?);
        }
        for (_, _, entry) in infection.iter_stored().chain(inverse.iter_stored()) {
            terms.push(relation(entry, RelationOp::Ge)?);
        }
        for (i, j, entry) in transition.iter_stored() {
            if i != j {
                terms.push(relation(entry, RelationOp::Le)?);
            }
        }
        Ok(RealFormula::and_all(terms))
    }
}

impl DiseaseFreeLinearization {
    /// Candidate equilibrium and full state Jacobian, not just the infected block.
    pub fn equilibrium(&self) -> &Equilibrium {
        &self.equilibrium
    }

    /// `F`: derivatives of appearance of new infections with respect to infected coordinates.
    pub fn infection_jacobian(&self) -> &SymbolicExprMatrix {
        &self.infection
    }

    /// `V`: derivatives of net transitions with respect to infected coordinates.
    pub fn transition_jacobian(&self) -> &SymbolicExprMatrix {
        &self.transition
    }

    /// `K = F V⁻¹`, on the matrix domain. See [`Self::admissibility`] for threshold use.
    pub fn next_generation_matrix(&self) -> &SymbolicExprMatrix {
        &self.next_generation
    }

    /// Domain of the next-generation threshold theorem: a feasible DFE, split fields
    /// vanishing there, no linear uninfected-to-infected forcing, `F ≥ 0`, and `V`
    /// a nonsingular M-matrix (`V` off-diagonal entries nonpositive and `V⁻¹ ≥ 0`).
    pub fn admissibility(&self) -> &RealFormula {
        &self.admissibility
    }

    /// Exact `det(λI − K)` over the rational function field in the parameters.
    ///
    /// # Errors
    /// The spectral coordinate must be fresh. Matrix or control limits may be exceeded.
    pub fn characteristic_polynomial(&self, variable: &Symbol) -> Result<Expr, DynamicsError> {
        if self.admissibility.free_variables().contains(variable) {
            return Err(DynamicsError::CoordinateDependency(variable.clone()));
        }
        Ok(autonomous(&self.next_generation)?.characteristic_polynomial(variable)?)
    }

    /// Symbolic root certificate: an admissible sample, a nonnegative real root of
    /// `det(λI − K)`, and no strictly greater real root. This remains valid for
    /// reducible matrices and multiple roots; no radical or uniqueness of eigenvectors is assumed.
    ///
    /// # Errors
    /// Propagates characteristic-polynomial construction or rational-expression errors.
    pub fn perron_root_relation(&self, variable: &Symbol) -> Result<RealFormula, DynamicsError> {
        let characteristic = self.characteristic_polynomial(variable)?;
        let root = symbol(variable);
        let base = self.admissibility.clone()
            & relation(&root, RelationOp::Ge)?
            & relation(&characteristic, RelationOp::Eq)?;
        if self.next_generation.rows() == 1 {
            return Ok(base);
        }
        let mut occupied = self.spectral_symbols();
        occupied.insert(variable.clone());
        let larger = fresh_spectral_symbol(&occupied);
        let trial = symbol(&larger);
        let trial_polynomial = characteristic.subs([(root.clone(), trial.clone())])?;
        let larger_root = relation(&subtract(trial, root), RelationOp::Gt)?
            & relation(&trial_polynomial, RelationOp::Eq)?;
        Ok(base & !RealFormula::exists(larger, larger_root))
    }

    /// Isolate the Perron root at a complete rational parameter sample, counting its
    /// algebraic multiplicity in the original characteristic polynomial.
    ///
    /// # Errors
    /// Rejects samples outside the admissible region and propagates exact isolation limits.
    pub fn reproduction_number_at(
        &self,
        sample: &BTreeMap<Symbol, BigRational>,
    ) -> Result<PerronRoot, DynamicsError> {
        let variable = fresh_spectral_symbol(&self.spectral_symbols());
        let algebraic_sample = sample
            .iter()
            .map(|(key, value)| Ok((key.clone(), RealAlgebraic::from_rational(value.clone())?)))
            .collect::<Result<Vec<_>, DynamicsError>>()?;
        if !self
            .admissibility
            .evaluate(&algebraic_sample, CadLimits::default())?
        {
            return Err(DynamicsError::InvalidNextGenerationPoint);
        }
        let characteristic = self.characteristic_polynomial(&variable)?.subs(
            sample
                .iter()
                .filter(|(key, _)| **key != variable)
                .map(|(key, value)| (symbol(key), Expr::from_normalized_rational(value.clone()))),
        )?;
        let polynomial = RationalFunction::from_expr_algebraic(&characteristic)?;
        isolate_perron_root(&polynomial, &variable, self.next_generation.rows())
    }

    fn spectral_symbols(&self) -> BTreeSet<Symbol> {
        let mut occupied = self.admissibility.free_variables();
        occupied.extend(
            self.next_generation
                .iter_stored()
                .flat_map(|(_, _, value)| value.free_symbols_iter().cloned()),
        );
        occupied.extend(symrs::free_symbols(&Expr::integer(0).with_conditions(
            self.next_generation.domain_conditions().iter().cloned(),
        )));
        occupied
    }
}

impl PerronRoot {
    /// The exact real algebraic value, with its certified rational isolating interval.
    pub fn value(&self) -> &RealAlgebraic {
        &self.value
    }

    /// Algebraic multiplicity, not the eigenspace dimension.
    pub fn multiplicity(&self) -> usize {
        self.multiplicity
    }
}

fn isolate_perron_root(
    polynomial: &RationalFunction,
    variable: &Symbol,
    order: usize,
) -> Result<PerronRoot, DynamicsError> {
    let polynomial = polynomial.to_polynomial()?;
    let roots = real_roots(&polynomial)?;
    let mut roots = roots.into_iter();
    let mut value = roots.next().ok_or(DynamicsError::MissingPerronRoot)?;
    for root in roots {
        if root.compare(&value)? == Ordering::Greater {
            value = root;
        }
    }
    let mut factor = UniPolynomial::from_polynomial(&polynomial, variable, order)
        .map_err(DynamicsError::Univariate)?;
    let mut multiplicity = 1;
    let interval = value.isolating_interval();
    loop {
        factor = factor.gcd(&factor.derivative());
        if count_real_roots_in_open_interval(
            &factor.to_polynomial(variable),
            interval.lower(),
            interval.upper(),
            RealAlgebraicLimits::default(),
        )? == 0
        {
            break;
        }
        multiplicity += 1;
    }
    Ok(PerronRoot {
        value,
        multiplicity,
    })
}

fn fresh_spectral_symbol(occupied: &BTreeSet<Symbol>) -> Symbol {
    (0..=occupied.len())
        .map(|i| Symbol::new(format!("__ngm_root_{i}")))
        .find(|candidate| !occupied.contains(candidate))
        .expect("not all names can be occupied")
}

fn simple_center_region(
    linear: &SymbolicExprMatrix,
    left: &[Expr],
    right: &[Expr],
) -> Result<RealFormula, DynamicsError> {
    let n = linear.rows();
    let right_column =
        SymbolicExprMatrix::from_rows(right.iter().cloned().map(|value| vec![value]).collect())?;
    let left_row = SymbolicExprMatrix::from_rows(vec![left.to_vec()])?;
    let shift = SymbolicExprMatrix::from_triplets(
        n,
        n,
        right.iter().enumerate().flat_map(|(i, v)| {
            left.iter()
                .enumerate()
                .map(move |(j, w)| (i, j, Expr::mul([Expr::integer(-1), v.clone(), w.clone()])))
        }),
    )?;
    // On the normalized kernel constraints, the rank-one shift changes only 0 to -1.
    let rest = autonomous(&linear.add(&shift)?)?
        .routh()?
        .stability_region()?;
    let j_right = linear.mul(&right_column)?;
    let left_j = left_row.mul(linear)?;
    let normalization = relation(
        &subtract(dot(left, right), Expr::integer(1)),
        RelationOp::Eq,
    )?;
    let kernels = [j_right, left_j]
        .iter()
        .flat_map(|m| m.iter_stored())
        .map(|(_, _, v)| relation(v, RelationOp::Eq))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(RealFormula::and_all(
        [rest, normalization].into_iter().chain(kernels),
    ))
}

fn contract(matrix: &SymbolicExprMatrix, left: &[Expr], right: &[Expr]) -> Expr {
    Expr::add(
        matrix
            .iter_stored()
            .map(|(i, j, value)| Expr::mul([left[i].clone(), value.clone(), right[j].clone()])),
    )
    .with_conditions(matrix.domain_conditions().iter().cloned())
}

fn quadratic_coefficient(
    field: &[Expr],
    states: &[Symbol],
    point: &[Expr],
    left: &[Expr],
    right: &[Expr],
) -> Result<Expr, DynamicsError> {
    let hessian_direction = field
        .iter()
        .map(|component| {
            let first = directional_derivative(component, states, right)?;
            at(
                &directional_derivative(&first, states, right)?,
                states,
                point,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::mul([
        Expr::rational(1, 2)?,
        dot(left, &hessian_direction),
    ]))
}

fn directional_derivative(
    expr: &Expr,
    states: &[Symbol],
    direction: &[Expr],
) -> Result<Expr, DynamicsError> {
    let gradient = states
        .iter()
        .map(|state| differentiate(expr, state))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(dot(&gradient, direction))
}

fn dot(left: &[Expr], right: &[Expr]) -> Expr {
    Expr::add(
        left.iter()
            .zip(right)
            .map(|(x, y)| Expr::mul([x.clone(), y.clone()])),
    )
}
