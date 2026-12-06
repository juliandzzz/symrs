//! Recursive structural causal models with exact polynomial mechanisms.
//!
//! Endogenous variables, exogenous inputs, and fixed coefficient symbols have
//! disjoint roles. The model describes responses at a given exogenous state;
//! it does not specify a distribution or identify effects from observational data.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use num_traits::{One, Signed};
use symrs::{Expr, ExprExt, ExprView, Polynomial, PolynomialError, Symbol, diff, free_symbols};
use thiserror::Error;

/// Values keyed by the variables they assign.
pub type Assignment = BTreeMap<Symbol, Expr>;

/// Values keyed by `(source, target)` for directed edge interventions.
pub type EdgeInterventions = BTreeMap<(Symbol, Symbol), Expr>;

/// Acyclic assignments with rational polynomial mechanisms and named coefficient parameters.
#[derive(Clone, Debug)]
pub struct StructuralCausalModel {
    equations: BTreeMap<Symbol, Equation>,
    exogenous: BTreeSet<Symbol>,
    coefficients: BTreeSet<Symbol>,
    order: Vec<Symbol>,
}

/// A role, mechanism, or query outside the supported SCM contract.
#[derive(Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScmError {
    #[error("symbol {0} has more than one SCM role")]
    RoleConflict(String),
    #[error("equation for {variable} is not a plain polynomial: {source}")]
    InvalidEquation {
        variable: String,
        #[source]
        source: PolynomialError,
    },
    #[error("equation for {variable} uses undeclared symbol {symbol}")]
    UndeclaredSymbol { variable: String, symbol: String },
    #[error("endogenous dependencies contain a directed cycle")]
    Cycle,
    #[error("unknown endogenous variable {0}")]
    UnknownEndogenous(String),
    #[error("unknown exogenous variable {0}")]
    UnknownExogenous(String),
    #[error("missing exogenous value for {0}")]
    MissingExogenous(String),
    #[error("missing factual observation of {0}")]
    MissingObservation(String),
    #[error("value for {0} is not a total real polynomial")]
    InvalidValue(String),
    #[error("value for {variable} uses {symbol}, which is not a coefficient parameter")]
    NonParameterValue { variable: String, symbol: String },
    #[error("there is no directed edge from {from} to {to}")]
    MissingEdge { from: String, to: String },
    #[error("a directed path needs at least two vertices")]
    PathTooShort,
    #[error("equation for {0} is not affine in its endogenous parents with fixed coefficients")]
    NonAffine(String),
    #[error("equation for {0} does not have exactly one unit-coefficient additive noise")]
    NonAdditiveNoise(String),
    #[error("additive noise {0} is shared between equations")]
    SharedNoise(String),
    #[error("exogenous noise {0} is unused and cannot be recovered")]
    UnusedNoise(String),
}

impl StructuralCausalModel {
    /// Builds a model from its assignments, keyed by their endogenous targets.
    ///
    /// Each RHS is normalized in the exact rational polynomial ring. Only
    /// endogenous symbols with nonzero polynomial support induce incoming edges;
    /// coefficient symbols are free real parameters, not graph vertices.
    ///
    /// # Errors
    /// Rejects overlapping roles, undeclared RHS symbols, unsupported or
    /// domain-restricted RHSs, and cyclic endogenous dependencies.
    pub fn new(
        equations: Assignment,
        exogenous: BTreeSet<Symbol>,
        coefficients: BTreeSet<Symbol>,
    ) -> Result<Self, ScmError> {
        let endogenous: BTreeSet<_> = equations.keys().cloned().collect();
        let conflict = endogenous
            .intersection(&exogenous)
            .chain(endogenous.intersection(&coefficients))
            .chain(exogenous.intersection(&coefficients))
            .next();
        if let Some(symbol) = conflict {
            return Err(ScmError::RoleConflict(symbol.name().to_owned()));
        }
        let equations = equations
            .into_iter()
            .map(|(target, rhs)| {
                let equation =
                    Equation::new(&target, &rhs, &endogenous, &exogenous, &coefficients)?;
                Ok((target, equation))
            })
            .collect::<Result<_, _>>()?;
        let order = topological_order(&equations)?;
        Ok(Self {
            equations,
            exogenous,
            coefficients,
            order,
        })
    }

    /// Returns the inferred incoming endogenous parents of `target`, in symbol order.
    #[must_use]
    pub fn parents(&self, target: &Symbol) -> Option<&[Symbol]> {
        self.equations.get(target).map(Equation::parents)
    }

    /// Evaluates every endogenous variable at one complete exogenous assignment.
    ///
    /// Assigned values may be exact rational constants or total polynomials in
    /// the declared coefficient symbols. Coefficient parameters remain symbolic.
    ///
    /// # Errors
    /// Rejects missing or unexpected exogenous keys and invalid assigned values.
    pub fn evaluate(&self, exogenous: &Assignment) -> Result<Assignment, ScmError> {
        self.validate_exogenous(exogenous)?;
        Ok(self.solve(exogenous, &Assignment::new(), &EdgeInterventions::new()))
    }

    /// Replaces the targeted endogenous equations with hard intervention values.
    ///
    /// Descendants receive the replaced variables normally; all replacements
    /// are applied together. Values obey the same contract as in [`Self::evaluate`].
    ///
    /// # Errors
    /// Rejects invalid exogenous assignments, intervention values, or targets.
    pub fn intervene(
        &self,
        exogenous: &Assignment,
        hard: &Assignment,
    ) -> Result<Assignment, ScmError> {
        self.validate_exogenous(exogenous)?;
        self.validate_endogenous_values(hard)?;
        Ok(self.solve(exogenous, hard, &EdgeInterventions::new()))
    }

    /// Evaluates a simultaneous intervention on directed endogenous edges.
    ///
    /// For an intervened edge `A -> B`, every occurrence of `A` in `B`'s RHS
    /// receives the assigned value instead of `A`'s solved value. All other
    /// edges carry their sources' solved values. The equations for the sources
    /// are not replaced. Values obey the contract of [`Self::evaluate`].
    ///
    /// # Errors
    /// Rejects invalid exogenous assignments, replacement values, or edges.
    pub fn edge_intervene(
        &self,
        exogenous: &Assignment,
        edges: &EdgeInterventions,
    ) -> Result<Assignment, ScmError> {
        self.validate_exogenous(exogenous)?;
        for ((from, to), value) in edges {
            self.equation_for_edge(from, to)?;
            self.validate_value(to, value)?;
        }
        Ok(self.solve(exogenous, &Assignment::new(), edges))
    }

    /// Returns `(factual, counterfactual)` worlds at the same exogenous assignment.
    ///
    /// Only the second world applies the hard interventions. This is a unit-level
    /// contrast at a supplied exogenous state; it does not infer a state from
    /// incomplete observations or resample the unit's noise.
    ///
    /// # Errors
    /// Rejects invalid exogenous assignments, intervention values, or targets.
    pub fn counterfactual(
        &self,
        exogenous: &Assignment,
        hard: &Assignment,
    ) -> Result<(Assignment, Assignment), ScmError> {
        self.validate_exogenous(exogenous)?;
        self.validate_endogenous_values(hard)?;
        let edges = EdgeInterventions::new();
        Ok((
            self.solve(exogenous, &Assignment::new(), &edges),
            self.solve(exogenous, hard, &edges),
        ))
    }

    /// Recovers unit noise from a complete, non-intervened factual assignment.
    ///
    /// This is restricted to `X_i = f_i(parents_i, coefficients) + U_i`, with
    /// exactly one distinct declared `U_i` per equation and no other declared
    /// noises. The unique solution is the exact residual at the observed parents.
    /// Observation values obey the same contract as in [`Self::evaluate`].
    ///
    /// # Errors
    /// Rejects incomplete or invalid observations, non-unit/additive equations,
    /// and shared or unused noises.
    pub fn abduce_additive(&self, observed: &Assignment) -> Result<Assignment, ScmError> {
        self.validate_endogenous_values(observed)?;
        if let Some(target) = self
            .equations
            .keys()
            .find(|target| !observed.contains_key(*target))
        {
            return Err(ScmError::MissingObservation(target.name().to_owned()));
        }
        let mut exogenous = Assignment::new();
        for (target, equation) in &self.equations {
            let (noise, residual) = equation.additive_residual(target, observed)?;
            if exogenous.insert(noise.clone(), residual).is_some() {
                return Err(ScmError::SharedNoise(noise.name().to_owned()));
            }
        }
        if let Some(unused) = self
            .exogenous
            .iter()
            .find(|noise| !exogenous.contains_key(*noise))
        {
            return Err(ScmError::UnusedNoise(unused.name().to_owned()));
        }
        Ok(exogenous)
    }

    /// Returns `(baseline, path_response)` at the endpoint of one directed path.
    ///
    /// First evaluate the world with the path source set to `baseline`. Starting
    /// from `active` at the source, propagate each changed value along the next
    /// path edge. At every path target, the other parent values are fixed to
    /// their values in the baseline world, and both worlds share exogenous inputs.
    /// This defines a single-path nested counterfactual for polynomial mechanisms,
    /// not an observational identification result or a multi-path decomposition.
    ///
    /// # Errors
    /// Rejects invalid exogenous or source values and paths with fewer than two
    /// vertices or missing directed edges.
    pub fn path_intervene(
        &self,
        exogenous: &Assignment,
        path: &[Symbol],
        baseline: &Expr,
        active: &Expr,
    ) -> Result<(Expr, Expr), ScmError> {
        if path.len() < 2 {
            return Err(ScmError::PathTooShort);
        }
        let edges = path
            .windows(2)
            .map(|edge| Ok((&edge[0], self.equation_for_edge(&edge[0], &edge[1])?)))
            .collect::<Result<Vec<_>, ScmError>>()?;
        self.validate_value(&path[0], active)?;
        let fixed = self.intervene(
            exogenous,
            &Assignment::from([(path[0].clone(), baseline.clone())]),
        )?;
        let response = edges
            .into_iter()
            .fold(active.clone(), |current, (source, equation)| {
                equation.resolve(
                    |parent| {
                        if parent == source {
                            &current
                        } else {
                            &fixed[parent]
                        }
                    },
                    |noise| &exogenous[noise],
                )
            });
        Ok((fixed[&path[path.len() - 1]].clone(), response))
    }

    /// Returns the per-unit coefficient along a specified directed linear path.
    ///
    /// For `X_0 -> ... -> X_k`, this is the product of the `k` edge
    /// coefficients, not a sum over other paths. Every target on the path must
    /// be affine in its endogenous parents, with parent coefficients depending
    /// only on fixed coefficient parameters (not noise). Other equations need
    /// not be affine. This is a model coefficient, not a nonlinear path
    /// intervention or an observational identification result.
    ///
    /// # Errors
    /// Rejects paths with fewer than two vertices, missing edges, or non-affine
    /// target equations.
    pub fn linear_path_coefficient(&self, path: &[Symbol]) -> Result<Expr, ScmError> {
        if path.len() < 2 {
            return Err(ScmError::PathTooShort);
        }
        let mut coefficients = Vec::with_capacity(path.len() - 1);
        for edge in path.windows(2) {
            let (from, to) = (&edge[0], &edge[1]);
            let coefficient = self
                .equation_for_edge(from, to)?
                .linear_coefficient(from)
                .ok_or_else(|| ScmError::NonAffine(to.name().to_owned()))?;
            coefficients.push(coefficient);
        }
        Ok(Expr::mul(coefficients))
    }

    fn validate_exogenous(&self, exogenous: &Assignment) -> Result<(), ScmError> {
        for (noise, value) in exogenous {
            if !self.exogenous.contains(noise) {
                return Err(ScmError::UnknownExogenous(noise.name().to_owned()));
            }
            self.validate_value(noise, value)?;
        }
        if let Some(missing) = self
            .exogenous
            .iter()
            .find(|noise| !exogenous.contains_key(*noise))
        {
            return Err(ScmError::MissingExogenous(missing.name().to_owned()));
        }
        Ok(())
    }

    fn validate_endogenous_values(&self, values: &Assignment) -> Result<(), ScmError> {
        for (target, value) in values {
            self.equation(target)?;
            self.validate_value(target, value)?;
        }
        Ok(())
    }

    fn validate_value(&self, variable: &Symbol, value: &Expr) -> Result<(), ScmError> {
        let invalid = || ScmError::InvalidValue(variable.name().to_owned());
        if !value.domain_conditions().is_empty() {
            return Err(invalid());
        }
        // Unlike mechanism construction, substitution inputs need not expand into monomials.
        let mut result = Ok(());
        value.visit_unique(|node| {
            if result.is_err() {
                return;
            }
            result = match node.view() {
                ExprView::Rational(_) | ExprView::Add(_) | ExprView::Mul(_) => Ok(()),
                ExprView::Pow { exponent, .. } if exponent.is_positive() => Ok(()),
                ExprView::Symbol(symbol) if self.coefficients.contains(symbol) => Ok(()),
                ExprView::Symbol(symbol) => Err(ScmError::NonParameterValue {
                    variable: variable.name().to_owned(),
                    symbol: symbol.name().to_owned(),
                }),
                ExprView::Pow { .. } | ExprView::RationalPow { .. } | ExprView::Function { .. } => {
                    Err(invalid())
                }
            };
        });
        result
    }

    fn solve(
        &self,
        exogenous: &Assignment,
        hard: &Assignment,
        edges: &EdgeInterventions,
    ) -> Assignment {
        let mut world = Assignment::new();
        for target in &self.order {
            let value = if let Some(replacement) = hard.get(target) {
                replacement.clone()
            } else {
                self.equations[target].resolve(
                    |parent| {
                        edges
                            .get(&(parent.clone(), target.clone()))
                            .unwrap_or_else(|| &world[parent])
                    },
                    |noise| &exogenous[noise],
                )
            };
            world.insert(target.clone(), value);
        }
        world
    }

    fn equation_for_edge(&self, from: &Symbol, to: &Symbol) -> Result<&Equation, ScmError> {
        self.equation(from)?;
        let equation = self.equation(to)?;
        if !equation.has_parent(from) {
            return Err(ScmError::MissingEdge {
                from: from.name().to_owned(),
                to: to.name().to_owned(),
            });
        }
        Ok(equation)
    }

    fn equation(&self, target: &Symbol) -> Result<&Equation, ScmError> {
        self.equations
            .get(target)
            .ok_or_else(|| ScmError::UnknownEndogenous(target.name().to_owned()))
    }
}

#[derive(Clone, Debug)]
struct Equation {
    rhs: Expr,
    parents: Vec<Symbol>,
    noises: NoiseInputs,
    affine_in_parents: bool,
}

#[derive(Clone, Debug)]
enum NoiseInputs {
    UnitAdditive(Symbol),
    General(Vec<Symbol>),
}

impl Equation {
    fn new(
        target: &Symbol,
        rhs: &Expr,
        endogenous: &BTreeSet<Symbol>,
        exogenous: &BTreeSet<Symbol>,
        coefficients: &BTreeSet<Symbol>,
    ) -> Result<Self, ScmError> {
        let polynomial =
            Polynomial::from_expr(rhs).map_err(|source| ScmError::InvalidEquation {
                variable: target.name().to_owned(),
                source,
            })?;
        for symbol in polynomial.variables() {
            if !endogenous.contains(symbol)
                && !exogenous.contains(symbol)
                && !coefficients.contains(symbol)
            {
                return Err(ScmError::UndeclaredSymbol {
                    variable: target.name().to_owned(),
                    symbol: symbol.name().to_owned(),
                });
            }
        }
        let rhs = polynomial.to_expr();
        let support = free_symbols(&rhs);
        let parents = support.intersection(endogenous).cloned().collect();
        let noises: Vec<_> = support.intersection(exogenous).cloned().collect();
        let noises = match noises.as_slice() {
            [noise] if has_unit_additive_noise(&polynomial, noise) => {
                NoiseInputs::UnitAdditive(noise.clone())
            }
            _ => NoiseInputs::General(noises),
        };
        Ok(Self {
            rhs,
            parents,
            noises,
            affine_in_parents: is_affine(&polynomial, endogenous, exogenous),
        })
    }

    fn parents(&self) -> &[Symbol] {
        &self.parents
    }

    fn has_parent(&self, parent: &Symbol) -> bool {
        self.parents.binary_search(parent).is_ok()
    }

    fn resolve<'a>(
        &self,
        mut parent_value: impl FnMut(&Symbol) -> &'a Expr,
        mut noise_value: impl FnMut(&Symbol) -> &'a Expr,
    ) -> Expr {
        let noise_symbols = match &self.noises {
            NoiseInputs::UnitAdditive(noise) => std::slice::from_ref(noise),
            NoiseInputs::General(noises) => noises.as_slice(),
        };
        let parents = self
            .parents
            .iter()
            .map(|symbol| (symbol, parent_value(symbol)));
        let noises = noise_symbols
            .iter()
            .map(|symbol| (symbol, noise_value(symbol)));
        self.rhs
            .subs(
                parents
                    .chain(noises)
                    .map(|(symbol, value)| (Expr::symbol(symbol.name()), value)),
            )
            .expect("total polynomial substitution is defined")
    }

    fn additive_residual(
        &self,
        target: &Symbol,
        observed: &Assignment,
    ) -> Result<(&Symbol, Expr), ScmError> {
        let NoiseInputs::UnitAdditive(noise) = &self.noises else {
            return Err(ScmError::NonAdditiveNoise(target.name().to_owned()));
        };
        let zero = Expr::integer(0);
        let baseline = self.resolve(|parent| &observed[parent], |_| &zero);
        let residual = Expr::add([
            observed[target].clone(),
            Expr::mul([Expr::integer(-1), baseline]),
        ]);
        Ok((noise, residual))
    }

    fn linear_coefficient(&self, parent: &Symbol) -> Option<Expr> {
        self.affine_in_parents
            .then(|| diff(&self.rhs, parent).expect("total polynomials differentiate"))
    }
}

fn topological_order(equations: &BTreeMap<Symbol, Equation>) -> Result<Vec<Symbol>, ScmError> {
    let mut incoming = BTreeMap::new();
    let mut children = BTreeMap::<_, Vec<_>>::new();
    let mut ready = VecDeque::new();
    for (target, equation) in equations {
        let parents = equation.parents();
        incoming.insert(target, parents.len());
        if parents.is_empty() {
            ready.push_back(target);
        }
        for parent in parents {
            children.entry(parent).or_default().push(target);
        }
    }
    let mut order = Vec::with_capacity(equations.len());
    while let Some(node) = ready.pop_front() {
        order.push(node.clone());
        for child in children.get(node).into_iter().flatten() {
            let remaining = incoming
                .get_mut(child)
                .expect("all targets have a parent count");
            *remaining -= 1;
            if *remaining == 0 {
                ready.push_back(child);
            }
        }
    }
    if order.len() == equations.len() {
        Ok(order)
    } else {
        Err(ScmError::Cycle)
    }
}

fn is_affine(
    polynomial: &Polynomial,
    endogenous: &BTreeSet<Symbol>,
    exogenous: &BTreeSet<Symbol>,
) -> bool {
    polynomial.terms().all(|(powers, _)| {
        let mut support = polynomial
            .variables()
            .iter()
            .zip(powers)
            .filter(|(_, power)| **power != 0);
        let mut parents = support
            .clone()
            .filter(|(symbol, _)| endogenous.contains(*symbol));
        let Some((_, power)) = parents.next() else {
            return true;
        };
        *power == 1
            && parents.next().is_none()
            && !support.any(|(symbol, _)| exogenous.contains(symbol))
    })
}

fn has_unit_additive_noise(polynomial: &Polynomial, noise: &Symbol) -> bool {
    let index = polynomial
        .variables()
        .binary_search(noise)
        .expect("noise is in polynomial support");
    let mut terms = polynomial.terms().filter(|(powers, _)| powers[index] != 0);
    terms.next().is_some_and(|(powers, coefficient)| {
        coefficient.is_one()
            && powers[index] == 1
            && powers.iter().filter(|power| **power != 0).count() == 1
    }) && terms.next().is_none()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbols<const N: usize>(names: [&str; N]) -> [Symbol; N] {
        names.map(Symbol::new)
    }

    fn var(symbol: &Symbol) -> Expr {
        Expr::symbol(symbol.name())
    }

    fn rat(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).unwrap()
    }

    fn square(value: Expr) -> Expr {
        Expr::pow(value, 2).unwrap()
    }

    fn assignment<const N: usize>(values: [(&Symbol, Expr); N]) -> Assignment {
        values
            .into_iter()
            .map(|(key, value)| (key.clone(), value))
            .collect()
    }

    #[test]
    fn factual_hard_interventional_and_abduced_worlds_are_exact() {
        let [x, m, y, ux, um, uy] = symbols(["x", "m", "a_outcome", "ux", "um", "uy"]);
        let model = StructuralCausalModel::new(
            assignment([
                (&x, Expr::add([var(&ux), rat(1, 2)])),
                (&m, Expr::add([square(var(&x)), var(&um)])),
                (
                    &y,
                    Expr::add([Expr::mul([Expr::integer(2), var(&m)]), var(&x), var(&uy)]),
                ),
            ]),
            BTreeSet::from([ux.clone(), um.clone(), uy.clone()]),
            BTreeSet::new(),
        )
        .unwrap();
        let noise = assignment([(&ux, Expr::integer(1)), (&um, rat(-1, 4)), (&uy, rat(1, 3))]);
        let hard = assignment([(&x, rat(1, 2))]);
        let (factual, counterfactual) = model.counterfactual(&noise, &hard).unwrap();
        assert_eq!(
            factual,
            assignment([(&x, rat(3, 2)), (&m, Expr::integer(2)), (&y, rat(35, 6))])
        );
        assert_eq!(
            counterfactual,
            assignment([(&x, rat(1, 2)), (&m, Expr::integer(0)), (&y, rat(5, 6))])
        );
        assert_eq!(model.evaluate(&noise).unwrap(), factual);
        assert_eq!(model.abduce_additive(&factual).unwrap(), noise);
        assert_eq!(model.intervene(&noise, &hard).unwrap(), counterfactual);
        assert_eq!(
            model
                .intervene(&noise, &assignment([(&x, rat(1, 2)), (&m, rat(5, 4))]))
                .unwrap(),
            assignment([(&x, rat(1, 2)), (&m, rat(5, 4)), (&y, rat(10, 3))]),
        );
    }

    #[test]
    fn simultaneous_edge_overrides_are_local_and_feed_unmodified_descendants() {
        let [x, m, t, y, u] = symbols(["x", "m", "t", "y", "u"]);
        let model = StructuralCausalModel::new(
            assignment([
                (&x, var(&u)),
                (&m, square(var(&x))),
                (&t, Expr::mul([Expr::integer(3), var(&x)])),
                (&y, Expr::add([Expr::mul([var(&m), var(&x)]), var(&t)])),
            ]),
            BTreeSet::from([u.clone()]),
            BTreeSet::new(),
        )
        .unwrap();
        let noise = assignment([(&u, rat(3, 2))]);
        assert_eq!(model.evaluate(&noise).unwrap()[&y], rat(63, 8));
        let mut edges = EdgeInterventions::from([
            ((x.clone(), m.clone()), rat(1, 2)),
            ((x.clone(), y.clone()), Expr::integer(2)),
        ]);
        assert_eq!(
            model.edge_intervene(&noise, &edges).unwrap(),
            assignment([
                (&x, rat(3, 2)),
                (&m, rat(1, 4)),
                (&t, rat(9, 2)),
                (&y, Expr::integer(5))
            ]),
        );
        edges.insert((m.clone(), y.clone()), rat(3, 4));
        assert_eq!(
            model.edge_intervene(&noise, &edges).unwrap()[&y],
            Expr::integer(6)
        );
        assert_eq!(
            model.edge_intervene(
                &noise,
                &EdgeInterventions::from([((m, t), Expr::integer(2))])
            ),
            Err(ScmError::MissingEdge {
                from: "m".into(),
                to: "t".into()
            }),
        );
    }

    #[test]
    fn nonlinear_path_keeps_shortcut_parents_in_the_baseline_world() {
        let [x, m, y, u] = symbols(["x", "m", "y", "u"]);
        let model = StructuralCausalModel::new(
            assignment([
                (&x, var(&u)),
                (&m, square(var(&x))),
                (&y, var(&x) * var(&m) + 3 * var(&m) + 5 * var(&x) + var(&u)),
            ]),
            BTreeSet::from([u.clone()]),
            BTreeSet::new(),
        )
        .unwrap();
        let noise = assignment([(&u, rat(1, 2))]);
        let path = [x.clone(), m, y.clone()];
        let (baseline, isolated) = model
            .path_intervene(&noise, &path, &1.into(), &2.into())
            .unwrap();
        assert_eq!(baseline, rat(19, 2));
        assert_eq!(isolated, rat(43, 2));
        assert_eq!(
            model
                .intervene(&noise, &assignment([(&x, 2.into())]))
                .unwrap()[&y],
            rat(61, 2)
        );
    }

    #[test]
    fn linear_path_is_one_exact_product_not_the_total_effect() {
        let [x, m, y, n, u, a] = symbols(["x", "m", "y", "n", "u", "a"]);
        let model = StructuralCausalModel::new(
            assignment([
                (&x, var(&u)),
                (
                    &m,
                    Expr::add([Expr::mul([rat(1, 2), var(&a), var(&x)]), square(var(&u))]),
                ),
                (
                    &y,
                    Expr::add([
                        Expr::mul([rat(-3, 5), var(&m)]),
                        Expr::mul([rat(7, 4), var(&x)]),
                    ]),
                ),
                (&n, square(var(&x))),
            ]),
            BTreeSet::from([u]),
            BTreeSet::from([a.clone()]),
        )
        .unwrap();
        assert_eq!(
            model
                .linear_path_coefficient(&[x.clone(), m.clone(), y.clone()])
                .unwrap(),
            Expr::mul([rat(-3, 10), var(&a)]),
        );
        assert_eq!(
            model
                .linear_path_coefficient(&[x.clone(), y.clone()])
                .unwrap(),
            rat(7, 4)
        );
        assert_eq!(
            model.linear_path_coefficient(&[x.clone(), n]),
            Err(ScmError::NonAffine("n".into()))
        );
        assert_eq!(
            model.linear_path_coefficient(&[y, m]),
            Err(ScmError::MissingEdge {
                from: "y".into(),
                to: "m".into()
            }),
        );
        assert_eq!(
            model.linear_path_coefficient(&[x]),
            Err(ScmError::PathTooShort)
        );
    }

    #[test]
    fn fixed_linear_products_exclude_noisy_slopes_and_parent_interactions() {
        let [x, y, z, u] = symbols(["x", "y", "z", "u"]);
        for mechanism in [Expr::mul([var(&u), var(&x)]), Expr::mul([var(&z), var(&x)])] {
            let model = StructuralCausalModel::new(
                assignment([(&x, var(&u)), (&z, Expr::integer(1)), (&y, mechanism)]),
                BTreeSet::from([u.clone()]),
                BTreeSet::new(),
            )
            .unwrap();
            assert_eq!(
                model.linear_path_coefficient(&[x.clone(), y.clone()]),
                Err(ScmError::NonAffine("y".into())),
            );
        }
    }

    #[test]
    fn only_nonzero_polynomial_support_induces_endogenous_edges() {
        let [a, b, c] = symbols(["a", "b", "c"]);
        let cancellation = Expr::add([
            Expr::mul([Expr::add([var(&a), var(&b)]), var(&c)]),
            Expr::mul([Expr::integer(-1), var(&a), var(&c)]),
            Expr::mul([Expr::integer(-1), var(&b), var(&c)]),
            rat(1, 3),
        ]);
        let model = StructuralCausalModel::new(
            assignment([(&a, cancellation), (&b, Expr::integer(1)), (&c, var(&a))]),
            BTreeSet::new(),
            BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(model.parents(&a), Some([].as_slice()));
        assert_eq!(model.parents(&c), Some(std::slice::from_ref(&a)));
        assert_eq!(model.evaluate(&Assignment::new()).unwrap()[&c], rat(1, 3));
        assert_eq!(
            model.linear_path_coefficient(&[b, a]),
            Err(ScmError::MissingEdge {
                from: "b".into(),
                to: "a".into()
            }),
        );
    }

    #[test]
    fn construction_rejects_cycles_role_collisions_and_unknown_symbols() {
        let [x, y, u] = symbols(["x", "y", "u"]);
        for equations in [
            assignment([(&x, var(&x))]),
            assignment([(&x, var(&y)), (&y, var(&x))]),
        ] {
            assert!(matches!(
                StructuralCausalModel::new(equations, BTreeSet::new(), BTreeSet::new()),
                Err(ScmError::Cycle)
            ));
        }
        for (noises, coefficients) in [
            (BTreeSet::from([x.clone()]), BTreeSet::new()),
            (BTreeSet::new(), BTreeSet::from([x.clone()])),
            (BTreeSet::from([u.clone()]), BTreeSet::from([u.clone()])),
        ] {
            assert!(matches!(
                StructuralCausalModel::new(assignment([(&x, Expr::integer(0))]), noises, coefficients),
                Err(ScmError::RoleConflict(name)) if name == "x" || name == "u"
            ));
        }
        assert!(matches!(
            StructuralCausalModel::new(assignment([(&x, var(&u))]), BTreeSet::new(), BTreeSet::new()),
            Err(ScmError::UndeclaredSymbol { variable, symbol }) if variable == "x" && symbol == "u"
        ));
    }

    #[test]
    fn polynomial_construction_cannot_discard_domain_restrictions() {
        let [x, u] = symbols(["x", "u"]);
        let guarded_one = Expr::mul([var(&u), Expr::pow(var(&u), -1).unwrap()]);
        assert!(!guarded_one.domain_conditions().is_empty());
        assert!(matches!(
            StructuralCausalModel::new(
                assignment([(&x, guarded_one)]),
                BTreeSet::from([u.clone()]),
                BTreeSet::new()
            ),
            Err(ScmError::InvalidEquation {
                source: PolynomialError::DomainRestricted,
                ..
            }),
        ));
        assert!(matches!(
            StructuralCausalModel::new(
                assignment([(&x, Expr::apply("sin", [var(&u)]))]),
                BTreeSet::from([u.clone()]),
                BTreeSet::new(),
            ),
            Err(ScmError::InvalidEquation {
                source: PolynomialError::UnsupportedExpression(_),
                ..
            }),
        ));
        assert!(matches!(
            StructuralCausalModel::new(
                assignment([(&x, Expr::pow(var(&u), u64::from(u32::MAX) + 1).unwrap())]),
                BTreeSet::from([u]),
                BTreeSet::new(),
            ),
            Err(ScmError::InvalidEquation {
                source: PolynomialError::ExponentOverflow,
                ..
            }),
        ));
    }

    #[test]
    fn external_values_are_total_polynomials_in_fixed_parameters() {
        let [x, u, a, miss] = symbols(["x", "u", "a", "miss"]);
        let model = StructuralCausalModel::new(
            assignment([(&x, Expr::add([var(&u), var(&a)]))]),
            BTreeSet::from([u.clone()]),
            BTreeSet::from([a.clone()]),
        )
        .unwrap();
        let factual = assignment([(&x, Expr::mul([Expr::integer(2), var(&a)]))]);
        let noise = model.abduce_additive(&factual).unwrap();
        assert_eq!(noise, assignment([(&u, var(&a))]));
        assert_eq!(model.evaluate(&noise).unwrap(), factual);
        let large_power = Expr::pow(var(&a), u64::from(u32::MAX) + 1).unwrap();
        let hard = assignment([(&x, large_power)]);
        assert_eq!(
            model.counterfactual(&noise, &hard).unwrap(),
            (factual, hard)
        );
        assert_eq!(
            model.evaluate(&Assignment::new()),
            Err(ScmError::MissingExogenous("u".into()))
        );
        assert_eq!(
            model.evaluate(&assignment([(&miss, rat(1, 2))])),
            Err(ScmError::UnknownExogenous("miss".into()))
        );
        assert_eq!(
            model.intervene(&noise, &assignment([(&u, rat(1, 2))])),
            Err(ScmError::UnknownEndogenous("u".into()))
        );
        assert_eq!(
            model.evaluate(&assignment([(&u, var(&x))])),
            Err(ScmError::NonParameterValue {
                variable: "u".into(),
                symbol: "x".into()
            }),
        );
        for invalid in [Expr::pow(var(&a), -1).unwrap(), Expr::apply("f", [var(&a)])] {
            assert_eq!(
                model.intervene(&noise, &assignment([(&x, invalid)])),
                Err(ScmError::InvalidValue("x".into()))
            );
        }
    }

    #[test]
    fn abduction_does_not_guess_missing_shared_scaled_or_unused_noise() {
        let [x, y, u, v] = symbols(["x", "y", "u", "v"]);
        let observed = assignment([(&x, Expr::integer(2)), (&y, Expr::integer(3))]);
        let shared = StructuralCausalModel::new(
            assignment([(&x, var(&u)), (&y, Expr::add([var(&x), var(&u)]))]),
            BTreeSet::from([u.clone()]),
            BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(
            shared.abduce_additive(&observed),
            Err(ScmError::SharedNoise("u".into()))
        );
        assert_eq!(
            shared.abduce_additive(&assignment([(&x, Expr::integer(2))])),
            Err(ScmError::MissingObservation("y".into())),
        );
        for rhs in [
            Expr::integer(0),
            Expr::mul([Expr::integer(2), var(&u)]),
            Expr::add([var(&u), square(var(&u))]),
        ] {
            let non_unit = StructuralCausalModel::new(
                assignment([(&x, rhs)]),
                BTreeSet::from([u.clone()]),
                BTreeSet::new(),
            )
            .unwrap();
            assert_eq!(
                non_unit.abduce_additive(&assignment([(&x, rat(2, 3))])),
                Err(ScmError::NonAdditiveNoise("x".into())),
            );
        }
        let unused = StructuralCausalModel::new(
            assignment([(&x, var(&u))]),
            BTreeSet::from([u, v]),
            BTreeSet::new(),
        )
        .unwrap();
        assert_eq!(
            unused.abduce_additive(&assignment([(&x, rat(2, 3))])),
            Err(ScmError::UnusedNoise("v".into())),
        );
    }
}
