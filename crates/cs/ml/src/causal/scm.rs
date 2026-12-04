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
#[path = "scm/tests.rs"]
mod tests;
