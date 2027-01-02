//! First-order scalar equations `a(x,u) · ∇u = b(x,u)` on a local characteristic chart.
//!
//! The characteristic field is `(ẋ, u̇) = (a, b)`. Choosing any noncharacteristic
//! coordinate `t` as the clock gives an ODE for the remaining coordinates and
//! the field. Its inverse flow gives first integrals equal to their coordinate
//! on `t = 0`. Solutions are local to the common smooth chart of the data,
//! coefficients and primitives; no continuation through a singularity is implied.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use symrs_core::{check_cancelled, traversal::substitute_symbols};

use crate::math::{cert, differentiate_with_symbolic_functions as derivative};
use crate::{DomainCondition, Expr, ExprView, Symbol};

use super::analysis::{PdeAnalysisError, elementary_normal_form, neg, normal_form, zero};

/// Coefficients and characteristic ODEs in the supplied coordinate order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuasilinearPde {
    independent: Vec<Symbol>,
    dependent: Symbol,
    velocity: BTreeMap<Symbol, Expr>,
    conditions: Vec<DomainCondition>,
}

/// Certified inverse characteristic flow to the initial hyperplane.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CharacteristicFoot {
    positions: Vec<Expr>,
    value: Expr,
}

/// A graph solution or a local implicit graph, certified by exact differentiation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CharacteristicSolution {
    /// An explicit value for the dependent field.
    Explicit(Expr),
    /// A relation equal to zero. A `NonZero` guard on its field derivative
    /// selects the transverse part on which it defines a local graph.
    Implicit(Expr),
}

impl QuasilinearPde {
    /// Constructs `sum_i coefficients[i] * u_{x_i} = source`. All coefficients
    /// and the source may depend on the independent symbols and the field.
    ///
    /// # Errors
    /// Rejects empty, repeated or overlapping coordinates and mismatched lengths.
    pub fn new(
        independent: impl Into<Vec<Symbol>>,
        dependent: Symbol,
        coefficients: impl Into<Vec<Expr>>,
        source: Expr,
    ) -> Result<Self, PdeAnalysisError> {
        check_cancelled()?;
        let independent = independent.into();
        let coefficients = coefficients.into();
        if independent.is_empty() || independent.len() != coefficients.len() {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        let mut velocity = BTreeMap::new();
        velocity.insert(dependent.clone(), source);
        for (coordinate, speed) in independent.iter().zip(coefficients) {
            check_cancelled()?;
            if velocity.insert(coordinate.clone(), speed).is_some() {
                return Err(PdeAnalysisError::InvalidCoordinates);
            }
        }
        let conditions = velocity
            .values()
            .flat_map(Expr::domain_conditions)
            .cloned()
            .collect();
        Ok(Self {
            independent,
            dependent,
            velocity,
            conditions,
        })
    }

    /// The ODE `dx_i/ds = a_i` for each axis, followed by `du/ds = b`.
    pub fn equations(&self) -> impl Iterator<Item = (&Symbol, &Expr)> {
        self.independent
            .iter()
            .chain([&self.dependent])
            .map(|z| (z, &self.velocity[z]))
    }

    /// Computes `a · ∇_x I + b I_u`. Zero certifies a first integral.
    ///
    /// # Errors
    /// Propagates cancellation and failures in differentiation or normalization.
    pub fn invariant_residual(&self, invariant: &Expr) -> Result<Expr, PdeAnalysisError> {
        residual(self.directional_derivative(invariant)?)
    }

    /// Computes `a(x,v) · ∇v - b(x,v)` for a candidate graph `u = v(x)`.
    ///
    /// # Errors
    /// Rejects a candidate containing the dependent symbol, including in its guards.
    pub fn explicit_residual(&self, candidate: &Expr) -> Result<Expr, PdeAnalysisError> {
        if candidate.contains_symbol(&self.dependent) {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        let difference = Expr::add([
            self.directional_derivative(candidate)?,
            neg(self.velocity[&self.dependent].clone()),
        ]);
        residual(replace(
            &difference,
            &HashMap::from([(self.dependent.clone(), candidate.clone())]),
        )?)
    }

    /// Computes and verifies the foot of the characteristic on `time = 0`.
    /// The normalized ODEs may be triangular in any permutation of the other
    /// axes and the field. Each scalar equation may be affine or of the form
    /// `z′ = p z + q z²`, with coefficients integrable along earlier flows.
    ///
    /// # Errors
    /// Rejects a characteristic initial surface, unresolved coupled systems,
    /// uncertified quadratures and any nonzero differential or trace residual.
    pub fn curves(&self, time: &Symbol) -> Result<CharacteristicFoot, PdeAnalysisError> {
        let inverse_speed = self.clock(time)?;
        let states: Vec<_> = self
            .equations()
            .filter(|(z, _)| *z != time)
            .map(|(z, speed)| {
                (
                    z,
                    Expr::mul([speed.clone(), inverse_speed.clone()]).without_conditions(),
                )
            })
            .collect();
        let mut foot = triangular_flow(&states, time)?;
        self.certify(time, &inverse_speed, &mut foot)?;
        Ok(foot)
    }

    /// Solves from `u|_{time=0} = profile` for a differentiable profile of the
    /// other coordinates. Non-affine implicit equations retain the graph guard.
    ///
    /// # Errors
    /// In addition to [`Self::curves`] errors, rejects a profile depending on
    /// the clock or field, or a degenerate graph.
    pub fn solve(
        &self,
        time: &Symbol,
        profile: &Expr,
    ) -> Result<CharacteristicSolution, PdeAnalysisError> {
        self.validate_profile(time, profile)?;
        self.graph(time, profile, self.curves(time)?)
    }

    /// Uses supplied first integrals for a flow not obtained by triangular
    /// quadrature. Supply positions in independent order omitting `time`, then
    /// the invariant equal to `u` initially. All are checked before use.
    ///
    /// # Errors
    /// Rejects dimension mismatches, non-invariants and wrong initial traces,
    /// as well as invalid profiles and singular charts.
    pub fn solve_with_invariants(
        &self,
        time: &Symbol,
        profile: &Expr,
        positions: Vec<Expr>,
        value: Expr,
    ) -> Result<CharacteristicSolution, PdeAnalysisError> {
        self.validate_profile(time, profile)?;
        let inverse_speed = self.clock(time)?;
        if positions.len() != self.independent.len() - 1 {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        let mut foot = CharacteristicFoot { positions, value };
        self.certify(time, &inverse_speed, &mut foot)?;
        self.graph(time, profile, foot)
    }

    fn directional_derivative(&self, expression: &Expr) -> Result<Expr, PdeAnalysisError> {
        check_cancelled()?;
        let mut terms = Vec::new();
        let mut seen = BTreeSet::new();
        for axis in expression.free_symbols_iter() {
            check_cancelled()?;
            if let Some(speed) = self.velocity.get(axis)
                && !zero(speed)
                && seen.insert(axis)
            {
                terms.push(Expr::mul([speed.clone(), derivative(expression, axis)?]));
            }
        }
        Ok(Expr::add(terms).with_conditions(
            self.conditions
                .iter()
                .chain(expression.domain_conditions())
                .cloned(),
        ))
    }

    fn clock(&self, time: &Symbol) -> Result<Expr, PdeAnalysisError> {
        check_cancelled()?;
        if !self.independent.contains(time) {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        let speed = &self.velocity[time];
        let initial = replace(speed, &HashMap::from([(time.clone(), Expr::integer(0))]))?;
        if zero(&initial) || zero(&residual(initial)?) {
            return Err(PdeAnalysisError::Unsupported(
                "characteristic initial hyperplane",
            ));
        }
        Ok(Expr::pow(speed.clone(), -1)?)
    }

    fn validate_profile(&self, time: &Symbol, profile: &Expr) -> Result<(), PdeAnalysisError> {
        check_cancelled()?;
        if profile.contains_symbol(time) || profile.contains_symbol(&self.dependent) {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        Ok(())
    }

    fn certify(
        &self,
        time: &Symbol,
        inverse_speed: &Expr,
        foot: &mut CharacteristicFoot,
    ) -> Result<(), PdeAnalysisError> {
        let origin = HashMap::from([(time.clone(), Expr::integer(0))]);
        let mut initial_guards = Vec::new();
        let mut pullback = HashMap::new();
        let axes = self
            .independent
            .iter()
            .filter(|x| *x != time)
            .chain([&self.dependent]);
        for (axis, invariant) in axes.zip(foot.positions.iter_mut().chain([&mut foot.value])) {
            let tangent = self.invariant_residual(invariant)?;
            require_zero(&tangent, "characteristic invariant")?;
            *invariant = invariant.with_conditions(
                tangent
                    .domain_conditions()
                    .iter()
                    .chain(inverse_speed.domain_conditions())
                    .cloned(),
            );
            let trace = residual(Expr::add([
                replace(invariant, &origin)?,
                neg(Expr::symbol(axis.name())),
            ]))?;
            require_zero(&trace, "characteristic initial data")?;
            initial_guards.extend_from_slice(trace.domain_conditions());
            pullback.insert(axis.clone(), invariant.without_conditions());
        }
        // The domain on the initial surface is tested at the foot, not at x.
        let guards = replace(&Expr::integer(0).with_conditions(initial_guards), &pullback)?;
        check_domain(&guards)?;
        foot.value = foot
            .value
            .with_conditions(guards.domain_conditions().iter().cloned());
        Ok(())
    }

    fn graph(
        &self,
        time: &Symbol,
        profile: &Expr,
        foot: CharacteristicFoot,
    ) -> Result<CharacteristicSolution, PdeAnalysisError> {
        let positions = self
            .independent
            .iter()
            .filter(|x| *x != time)
            .cloned()
            .zip(foot.positions)
            .collect();
        let shifted = replace(profile, &positions)?;
        // D(value − profile(positions)) = D(value) − Σ profile_i D(position_i).
        // Each derivative on the right was certified zero, even for an opaque
        // differentiable profile. Do not expand a high-degree composition.
        let value = foot.value.without_conditions();
        let shifted_value = shifted.without_conditions();
        let field = &self.dependent;
        let relation = Expr::add([foot.value, neg(shifted)]);
        // A noncharacteristic clock on the ambient space may become singular
        // identically on the datum u = profile(x), even for an implicit graph.
        let chart = Expr::integer(0).with_conditions(relation.domain_conditions().iter().cloned());
        let initial_point = HashMap::from([
            (time.clone(), Expr::integer(0)),
            (field.clone(), profile.clone()),
        ]);
        check_domain(&replace(&chart, &initial_point)?)?;
        let affine_test = if shifted_value.contains_symbol(field) {
            relation.without_conditions()
        } else {
            value
        };
        let transverse = derivative(&affine_test, field)?;
        if zero(&transverse) {
            return Err(PdeAnalysisError::VerificationFailed(
                "implicit graph is not transverse",
            ));
        }
        if transverse.without_conditions().contains_symbol(field) {
            let implicit = relation.with_domain_condition(DomainCondition::NonZero(transverse));
            check_domain(&implicit)?;
            return Ok(CharacteristicSolution::Implicit(implicit));
        }

        let origin = HashMap::from([(field.clone(), Expr::integer(0))]);
        let intercept = replace(&affine_test, &origin)?;
        let linear = Expr::mul([transverse.clone(), Expr::symbol(field.name())]);
        let difference = residual(Expr::add([affine_test, neg(intercept), neg(linear)]))?;
        require_zero(&difference, "affine characteristic relation")?;
        let offset = replace(&relation.without_conditions(), &origin)?;
        let candidate = compact_exponential_product(Expr::mul([
            neg(offset),
            reciprocal_exponential(transverse.without_conditions())?,
        ]))?;
        let guards = Expr::integer(0).with_conditions(
            relation
                .domain_conditions()
                .iter()
                .chain(transverse.domain_conditions())
                .chain(difference.domain_conditions())
                .cloned(),
        );
        let guards = replace(
            &guards,
            &HashMap::from([(field.clone(), candidate.clone())]),
        )?;
        let explicit = candidate.with_conditions(guards.domain_conditions().iter().cloned());
        check_domain(&explicit)?;
        Ok(CharacteristicSolution::Explicit(explicit))
    }
}

impl CharacteristicFoot {
    /// First integrals equal to the independent coordinates at `time = 0`,
    /// in input order with the clock omitted.
    #[must_use]
    pub fn initial_positions(&self) -> &[Expr] {
        &self.positions
    }

    /// First integral equal to the dependent coordinate at `time = 0`.
    #[must_use]
    pub fn initial_value(&self) -> &Expr {
        &self.value
    }
}

// The state symbols also name their initial labels in the forward maps.
// Simultaneous substitution is essential: a map must not rewrite its own labels.
fn triangular_flow(
    states: &[(&Symbol, Expr)],
    time: &Symbol,
) -> Result<CharacteristicFoot, PdeAnalysisError> {
    let index: BTreeMap<_, _> = states
        .iter()
        .enumerate()
        .map(|(i, (z, _))| (*z, i))
        .collect();
    let mut successors = vec![Vec::new(); states.len()];
    let mut indegree = vec![0; states.len()];
    let mut ready = Vec::new();
    for (i, (_, speed)) in states.iter().enumerate() {
        check_cancelled()?;
        let dependencies: BTreeSet<_> = speed
            .free_symbols_iter()
            .filter_map(|s| index.get(s).copied())
            .filter(|&j| j != i)
            .collect();
        indegree[i] = dependencies.len();
        if dependencies.is_empty() {
            ready.push(i);
        }
        for j in dependencies {
            successors[j].push(i);
        }
    }

    let mut forward = HashMap::new();
    let mut backward = HashMap::new();
    while let Some(i) = ready.pop() {
        check_cancelled()?;
        let (axis, speed) = &states[i];
        let along_flow = substitute_flow(speed, &forward)?;
        let (path, label) = scalar_flow(axis, &along_flow, time)?;
        let initial = substitute_flow(&label, &backward)?;
        forward.insert((*axis).clone(), path);
        backward.insert((*axis).clone(), initial);
        for &j in &successors[i] {
            indegree[j] -= 1;
            if indegree[j] == 0 {
                ready.push(j);
            }
        }
    }
    if backward.len() != states.len() {
        return Err(PdeAnalysisError::Unsupported(
            "coupled characteristics require supplied first integrals",
        ));
    }
    let mut positions: Vec<_> = states.iter().map(|(z, _)| backward[*z].clone()).collect();
    let value = positions.pop().expect("the field is always the last state");
    Ok(CharacteristicFoot { positions, value })
}

// Building the substitution mask from all prior coordinates at every step
// would make even independent advections quadratic in the dimension.
fn substitute_flow(
    expression: &Expr,
    known: &HashMap<Symbol, Expr>,
) -> Result<Expr, PdeAnalysisError> {
    let mut relevant = HashMap::new();
    for axis in expression.free_symbols_iter() {
        check_cancelled()?;
        if let Some(value) = known.get(axis) {
            relevant.insert(axis.clone(), value.clone());
        }
    }
    replace(expression, &relevant)
}

fn scalar_flow(
    axis: &Symbol,
    speed: &Expr,
    time: &Symbol,
) -> Result<(Expr, Expr), PdeAnalysisError> {
    let z = Expr::symbol(axis.name());
    let (rate, drive, reciprocal) = if let Some((rate, drive)) = affine_parts(speed, axis)? {
        (rate, drive, false)
    } else {
        // For z′ = p z + q z² the reciprocal solves w′ = −p w − q.
        // Extract the polynomial coefficients algebraically, then build the
        // Möbius map directly so the regular equilibrium z = 0 is not excluded.
        let quotient = normal_form(Expr::mul([speed.clone(), Expr::pow(z.clone(), -1)?]))?
            .without_conditions();
        let Some((quadratic, linear)) = affine_parts(&quotient, axis)? else {
            return Err(PdeAnalysisError::Unsupported(
                "nonlinear characteristic ODE",
            ));
        };
        (neg(linear), neg(quadratic), true)
    };
    let exponent = quadrature(&rate, time)?;
    let decay = exponential(neg(exponent.clone()));
    let shift = quadrature(&Expr::mul([drive, decay.clone()]), time)?;
    if reciprocal {
        // Use the same exponential atom in both maps. The inverse then
        // verifies by a rational identity without assuming exp(P)exp(−P) = 1.
        let shift_z = Expr::mul([z.clone(), shift]);
        let path = Expr::mul([
            decay.clone(),
            z.clone(),
            Expr::pow(Expr::add([Expr::integer(1), shift_z.clone()]), -1)?,
        ]);
        let label = Expr::mul([z, Expr::pow(Expr::add([decay, neg(shift_z)]), -1)?]);
        return Ok((path, label));
    }
    Ok((
        Expr::mul([exponential(exponent), Expr::add([z.clone(), shift.clone()])]),
        Expr::add([Expr::mul([decay, z]), neg(shift)]),
    ))
}

fn affine_parts(speed: &Expr, axis: &Symbol) -> Result<Option<(Expr, Expr)>, PdeAnalysisError> {
    if !speed.contains_symbol(axis) {
        return Ok(Some((Expr::integer(0), speed.clone())));
    }
    let slope = derivative(speed, axis)?;
    if slope.contains_symbol(axis) {
        return Ok(None);
    }
    let offset = replace(speed, &HashMap::from([(axis.clone(), Expr::integer(0))]))?;
    Ok(Some((slope, offset)))
}

fn quadrature(integrand: &Expr, time: &Symbol) -> Result<Expr, PdeAnalysisError> {
    check_cancelled()?;
    if !integrand.contains_symbol(time) {
        return Ok(Expr::mul([integrand.clone(), Expr::symbol(time.name())]));
    }
    let primitive = match cert::integrate_formal(integrand, time) {
        Ok(proof) => proof.into_expression(),
        Err(cert::ObstructionWitness::Cancelled(error)) => return Err(error.into()),
        Err(_) => {
            check_cancelled()?;
            return Err(PdeAnalysisError::Unsupported(
                "characteristic quadrature not certified",
            ));
        }
    };
    let initial = replace(
        &primitive,
        &HashMap::from([(time.clone(), Expr::integer(0))]),
    )?;
    Ok(Expr::add([primitive, neg(initial)]))
}

fn replace(expression: &Expr, values: &HashMap<Symbol, Expr>) -> Result<Expr, PdeAnalysisError> {
    Ok(substitute_symbols(expression, values, |name, args| {
        if name == "exp"
            && let [argument] = args.as_slice()
            && zero(argument)
        {
            return Ok(exponential(argument.clone()));
        }
        Ok(Expr::apply(name, args))
    })?)
}

fn check_domain(expression: &Expr) -> Result<(), PdeAnalysisError> {
    if expression
        .domain_conditions()
        .iter()
        .any(|guard| matches!(guard, DomainCondition::NonZero(v) if zero(v)))
    {
        return Err(PdeAnalysisError::VerificationFailed(
            "empty characteristic chart",
        ));
    }
    Ok(())
}

fn residual(expression: Expr) -> Result<Expr, PdeAnalysisError> {
    let value = normal_form(expression)?;
    if zero(&value) || value.is_unguarded_polynomial() {
        Ok(value)
    } else if crate::math::simplify::field_bridge::prove_opaque_zero(&value) {
        Ok(Expr::integer(0).with_conditions(value.domain_conditions().iter().cloned()))
    } else {
        elementary_normal_form(value)
    }
}

fn require_zero(expression: &Expr, label: &'static str) -> Result<(), PdeAnalysisError> {
    if !zero(expression) {
        return Err(PdeAnalysisError::VerificationFailed(label));
    }
    Ok(())
}

fn exponential(argument: Expr) -> Expr {
    if zero(&argument) {
        Expr::integer(1).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        Expr::apply("exp", [argument])
    }
}

fn reciprocal_exponential(ratio: Expr) -> Result<Expr, PdeAnalysisError> {
    match ratio.view() {
        ExprView::Function {
            function,
            args: [argument],
        } if function.name() == "exp" => Ok(exponential(neg(argument.clone()))
            .with_conditions(ratio.domain_conditions().iter().cloned())),
        _ => Ok(Expr::pow(ratio, -1)?),
    }
}

fn compact_exponential_product(value: Expr) -> Result<Expr, PdeAnalysisError> {
    let ExprView::Mul(factors) = value.view() else {
        return Ok(value);
    };
    let (exponentials, others): (Vec<_>, Vec<_>) = factors.iter().cloned().partition(|factor|
        matches!(factor.view(), ExprView::Function { function, args: [_] } if function.name() == "exp"));
    if exponentials.len() < 2 {
        return Ok(value);
    }
    let exponential = elementary_normal_form(Expr::mul(exponentials))?;
    Ok(Expr::mul(others.into_iter().chain([exponential]))
        .with_conditions(value.domain_conditions().iter().cloned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::{CancellationToken, with_cancellation};

    #[test]
    fn permuted_cascade_transports_forcing_along_the_whole_path() {
        // x′ = z², y′ = t, z′ = 1, u′ = x + y. In particular z is not
        // constant when x is integrated and x is not constant in the source.
        let [x, y, z, t] = ["x", "y", "z", "t"].map(Expr::symbol);
        let time = Symbol::new("t");
        let pde = system(
            ["x", "y", "t", "z"],
            [square(&z), t.clone(), one(), one()],
            Expr::add([x.clone(), y.clone()]),
        );
        let foot = pde.curves(&time).unwrap();
        let positions = foot.initial_positions();
        assert_eq!(positions.len(), 3);
        let expected = Expr::add([
            x.clone(),
            neg(Expr::mul([square(&z), t.clone()])),
            Expr::mul([z.clone(), square(&t)]),
            Expr::mul([
                Expr::rational(-1, 3).unwrap(),
                Expr::pow(t.clone(), 3).unwrap(),
            ]),
        ]);
        assert_zero(Expr::add([positions[0].clone(), neg(expected)]));
        let profile = Expr::add([x, y, z]);
        let CharacteristicSolution::Explicit(solution) = pde.solve(&time, &profile).unwrap() else {
            panic!("expected a graph")
        };
        assert_zero(pde.explicit_residual(&solution).unwrap());
        assert_zero(Expr::add([initial(&solution), neg(profile)]));
        assert_eq!(
            pde.explicit_residual(&Expr::add([solution, t])).unwrap(),
            one()
        );
    }

    #[test]
    fn multidimensional_burgers_graph_is_local_and_transverse() {
        let [x, y, z, u] = ["x", "y", "z", "u"].map(Expr::symbol);
        let pde = system(
            ["t", "x", "y", "z"],
            [one(), u.clone(), square(&u), neg(u.clone())],
            Expr::integer(0),
        );
        let profile = Expr::add([square(&x), y, z]);
        let CharacteristicSolution::Implicit(relation) =
            pde.solve(&Symbol::new("t"), &profile).unwrap()
        else {
            panic!("expected an implicit graph")
        };
        assert_zero(pde.invariant_residual(&relation).unwrap());
        assert_zero(Expr::add([initial(&relation), neg(u), profile]));
        let transverse = derivative(&relation.without_conditions(), &Symbol::new("u")).unwrap();
        let guards = DomainCondition::canonical_nonzero(&transverse);
        assert!(!guards.is_empty());
        for guard in guards {
            assert!(relation.domain_conditions().contains(&guard));
        }
    }

    #[test]
    fn nonconstant_field_changes_the_transport_speed() {
        let [x, y, t, u] = ["x", "y", "t", "u"].map(Expr::symbol);
        let pde = system(["x", "y", "t"], [u, Expr::integer(2), one()], one());
        let profile = Expr::add([x, y]);
        let CharacteristicSolution::Explicit(solution) =
            pde.solve(&Symbol::new("t"), &profile).unwrap()
        else {
            panic!("expected an explicit graph")
        };
        assert!(
            solution
                .domain_conditions()
                .contains(&DomainCondition::NonZero(Expr::add([one(), t])))
        );
        assert_zero(pde.explicit_residual(&solution).unwrap());
        assert_zero(Expr::add([initial(&solution), neg(profile)]));
    }

    #[test]
    fn quadratic_source_preserves_the_zero_equilibrium() {
        let [x, u] = ["x", "u"].map(Expr::symbol);
        let pde = system(["x", "y", "t"], [one(), one(), one()], square(&u));
        let CharacteristicSolution::Implicit(relation) = pde.solve(&Symbol::new("t"), &x).unwrap()
        else {
            panic!("expected a fractional-linear invariant")
        };
        assert_zero(pde.invariant_residual(&relation).unwrap());
        assert!(
            !relation
                .domain_conditions()
                .contains(&DomainCondition::NonZero(u.clone()))
        );
        assert_zero(Expr::add([initial(&relation), neg(u), x]));
    }

    #[test]
    fn logistic_reaction_along_time_dependent_drift_is_an_exact_invariant() {
        let [x, u, t] = ["x", "u", "t"].map(Expr::symbol);
        let source = Expr::add([u.clone(), neg(square(&u))]);
        let pde = system(["x", "t"], [Expr::mul([t, x.clone()]), one()], source);
        let CharacteristicSolution::Implicit(relation) = pde.solve(&Symbol::new("t"), &x).unwrap()
        else {
            panic!("expected a fractional-linear invariant")
        };
        assert_zero(pde.invariant_residual(&relation).unwrap());
        assert_zero(Expr::add([initial(&relation), neg(u), x]));
    }

    #[test]
    fn affine_drift_and_reaction_match_the_inverse_ou_flow() {
        let [x, y, t, u] = ["x", "y", "t", "u"].map(Expr::symbol);
        let drift_x = Expr::add([Expr::integer(4), Expr::mul([Expr::integer(-2), x.clone()])]);
        let drift_y = Expr::add([y.clone(), Expr::integer(-3)]);
        let pde = system(["x", "t", "y"], [drift_x, one(), drift_y], u);
        let time = Symbol::new("t");
        let foot = pde.curves(&time).unwrap();
        let expected = Expr::add([
            Expr::integer(2),
            Expr::mul([
                Expr::add([x.clone(), Expr::integer(-2)]),
                Expr::apply("exp", [Expr::mul([Expr::integer(2), t])]),
            ]),
        ]);
        assert_zero(Expr::add([
            foot.initial_positions()[0].clone(),
            neg(expected),
        ]));
        let profile = Expr::add([x, y]);
        let CharacteristicSolution::Explicit(solution) = pde.solve(&time, &profile).unwrap() else {
            panic!("expected a graph")
        };
        assert_zero(pde.explicit_residual(&solution).unwrap());
        assert_zero(Expr::add([initial(&solution), neg(profile)]));
    }

    #[test]
    fn nonconstant_clock_and_initial_guard_are_pulled_back_to_the_graph() {
        let [x, y, t, u] = ["x", "y", "t", "u"].map(Expr::symbol);
        let a = Expr::add([one(), u.clone()]);
        let speed = Expr::mul([Expr::integer(2), a.clone()])
            .with_domain_condition(DomainCondition::NonZero(x.clone()));
        let pde = system(["x", "y", "t"], [speed, a.clone(), a], Expr::integer(0));
        let profile = Expr::add([x.clone(), y]);
        let CharacteristicSolution::Explicit(solution) =
            pde.solve(&Symbol::new("t"), &profile).unwrap()
        else {
            panic!("expected graph")
        };
        assert!(!solution.contains_symbol(&Symbol::new("u")));
        let x0 = Expr::add([x.clone(), Expr::mul([Expr::integer(-2), t])]);
        for guard in [x, x0, Expr::add([one(), solution.without_conditions()])] {
            let expected = DomainCondition::canonical_nonzero(&guard);
            assert!(!expected.is_empty());
            for atom in expected {
                assert!(
                    solution.domain_conditions().contains(&atom),
                    "missing {atom:?}"
                );
            }
        }
        assert_zero(pde.explicit_residual(&solution).unwrap());
        assert!(pde.solve(&Symbol::new("t"), &Expr::integer(-1)).is_err());
    }

    #[test]
    fn characteristic_initial_profile_is_not_a_valid_implicit_branch() {
        let profile = square(&Expr::symbol("x"));
        let field = Expr::symbol("u");
        let clock = Expr::add([field.clone(), neg(profile.clone())]);
        let pde = system(
            ["x", "t"],
            [Expr::mul([clock.clone(), field]), clock],
            Expr::integer(0),
        );
        let time = Symbol::new("t");
        assert!(pde.curves(&time).is_ok());
        assert!(matches!(
            pde.solve(&time, &profile),
            Err(PdeAnalysisError::VerificationFailed(_))
        ));
    }

    #[test]
    fn coupled_rotation_accepts_only_invariants_with_the_correct_trace() {
        let [x, y, t, u] = ["x", "y", "t", "u"].map(Expr::symbol);
        let time = Symbol::new("t");
        let pde = system(
            ["x", "y", "t"],
            [y.clone(), neg(x.clone()), one()],
            Expr::integer(0),
        );
        assert!(matches!(
            pde.curves(&time),
            Err(PdeAnalysisError::Unsupported(_))
        ));
        let cos = Expr::apply("cos", [t.clone()]);
        let sin = Expr::apply("sin", [t.clone()]);
        let x0 = Expr::add([
            Expr::mul([x.clone(), cos.clone()]),
            neg(Expr::mul([y.clone(), sin.clone()])),
        ]);
        let y0 = Expr::add([Expr::mul([x.clone(), sin]), Expr::mul([y, cos])]);
        let solve = |position, value| {
            pde.solve_with_invariants(&time, &x, vec![position, y0.clone()], value)
        };
        assert_eq!(
            solve(x0.clone(), u.clone()).unwrap(),
            CharacteristicSolution::Explicit(x0.clone())
        );
        assert!(matches!(
            solve(x0.clone(), Expr::add([u.clone(), t])),
            Err(PdeAnalysisError::VerificationFailed(_))
        ));
        assert!(matches!(
            solve(Expr::add([x0, one()]), u),
            Err(PdeAnalysisError::VerificationFailed(_))
        ));
    }

    #[test]
    fn rejects_bad_charts_profiles_and_dimensions() {
        let [t, x, u] = ["t", "x", "u"].map(Symbol::new);
        let invalid = PdeAnalysisError::InvalidCoordinates;
        assert_eq!(
            QuasilinearPde::new([t.clone(), x], u.clone(), [one()], one()),
            Err(invalid.clone())
        );
        assert_eq!(
            QuasilinearPde::new([u.clone()], u.clone(), [one()], one()),
            Err(invalid.clone())
        );
        let pde = system(["t"], [Expr::symbol("t")], one());
        assert!(matches!(
            pde.solve(&t, &one()),
            Err(PdeAnalysisError::Unsupported(_))
        ));
        assert_eq!(pde.curves(&u), Err(invalid.clone()));
        assert_eq!(pde.solve(&t, &Expr::symbol("t")), Err(invalid.clone()));
        let bad = one().with_domain_condition(DomainCondition::NonZero(Expr::symbol("u")));
        assert_eq!(pde.explicit_residual(&bad), Err(invalid));
    }

    #[test]
    fn sparse_flow_scales_beyond_fixed_dimension_and_degree_limits() {
        let time = Symbol::new("t");
        let mut axes: Vec<_> = (0..256).map(|i| Symbol::new(format!("x{i}"))).collect();
        let profile = Expr::add(axes.iter().map(|x| Expr::symbol(x.name())));
        axes.push(time.clone());
        let speeds = (1..=256)
            .map(Expr::integer)
            .chain([one()])
            .collect::<Vec<_>>();
        let pde = QuasilinearPde::new(axes, Symbol::new("u"), speeds, Expr::integer(0)).unwrap();
        assert_eq!(pde.equations().count(), 258);
        let CharacteristicSolution::Explicit(solution) = pde.solve(&time, &profile).unwrap() else {
            panic!("expected a graph")
        };
        assert_zero(pde.explicit_residual(&solution).unwrap());
        assert_eq!(initial(&solution), profile);
        let high = Expr::pow(Expr::symbol("x0"), 4097).unwrap();
        let CharacteristicSolution::Explicit(solution) = pde.solve(&time, &high).unwrap() else {
            panic!("expected a graph")
        };
        assert_eq!(
            solution,
            Expr::pow(
                Expr::add([Expr::symbol("x0"), neg(Expr::symbol("t"))]),
                4097
            )
            .unwrap()
        );
    }

    #[test]
    fn cancellation_interrupts_the_flow_before_quadrature() {
        let pde = system(["x", "t"], [Expr::symbol("t"), one()], one());
        let token = CancellationToken::new();
        token.cancel();
        let result = with_cancellation(&token, || pde.curves(&Symbol::new("t")));
        assert!(matches!(result, Err(PdeAnalysisError::Cancelled(_))));
    }

    fn system<const N: usize>(names: [&str; N], speeds: [Expr; N], source: Expr) -> QuasilinearPde {
        QuasilinearPde::new(names.map(Symbol::new), Symbol::new("u"), speeds, source).unwrap()
    }

    fn initial(expression: &Expr) -> Expr {
        crate::substitute(
            expression,
            &HashMap::from([(Expr::symbol("t"), Expr::integer(0))]),
        )
        .unwrap()
        .without_conditions()
    }

    fn assert_zero(expression: Expr) {
        let result = elementary_normal_form(expression).unwrap();
        assert!(result.is_zero(), "residual: {result}");
    }

    fn square(x: &Expr) -> Expr {
        Expr::pow(x.clone(), 2).unwrap()
    }

    fn one() -> Expr {
        Expr::integer(1)
    }
}
