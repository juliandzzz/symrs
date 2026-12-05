//! Fubini subset search for linearly reducible polynomial alphabets.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::rc::Rc;

use num_bigint::{BigInt, Sign};
use num_traits::{Signed, Zero};
use symrs_algebra::{Monomial, Polynomial};
use symrs_core::{Expr, Symbol};

use super::rationalize::{RationalizationError, RationalizationHint, obstruction_hint};
use super::reduction::{Alphabet, CompatibilityGraph, Factorizer};
use crate::graph::{ExternalLeg, FeynmanGraph, SymanzikPolynomials};

pub use super::reduction::{LinearReducibilityError, LinearReducibilityOptions};

/// Outcome of an exact polynomial reduction search in the given coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LinearOrder {
    Reducible {
        order: Vec<Symbol>,
        /// Irreducible polynomial alphabet before each corresponding integration.
        /// The zero endpoint letter is implicit; other finite letters are roots
        /// in that stage’s integration variable.
        stage_alphabets: Vec<Vec<Polynomial>>,
    },
    /// No order passed this sufficient criterion. This does not rule out more
    /// refined singularity analysis or a change of integration variables.
    Obstructed {
        best_prefix: Vec<Symbol>,
        remaining_variables: Vec<Symbol>,
        /// Distinct irreducibles nonlinear in at least one remaining variable.
        obstructing_polynomials: Vec<Polynomial>,
    },
}

impl LinearOrder {
    /// Examines the reported nonlinear factors for one remaining variable.
    ///
    /// Quadratic hints contain candidates for individual covers, not a simultaneous
    /// substitution, a branch choice on the integration contour, or a new order
    /// certificate. Parametrizing a cover does not split the original obstruction
    /// into affine factors; rerun compatibility and fibration checks after a change.
    /// Higher-degree factors are unresolved, not certified elliptic.
    /// Returns no hints for a reducible order or a variable outside the obstruction.
    ///
    /// # Errors
    /// Invalid polynomial or parameter input, exact arithmetic failures, and
    /// point-discovery work limits are reported rather than classified as obstructions.
    pub fn rationalization_hints(
        &self,
        variable: &Symbol,
        parameter: &Symbol,
    ) -> Result<Vec<RationalizationHint<'_>>, RationalizationError> {
        let Self::Obstructed {
            remaining_variables,
            obstructing_polynomials,
            ..
        } = self
        else {
            return Ok(Vec::new());
        };
        if !remaining_variables.contains(variable) {
            return Ok(Vec::new());
        }
        let mut hints = Vec::new();
        for polynomial in obstructing_polynomials {
            if let Some(hint) = obstruction_hint(polynomial, variable, parameter)? {
                hints.push(hint);
            }
        }
        Ok(hints)
    }
}

/// A completed search with its witness or deepest obstruction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinearReducibilityReport {
    pub order: LinearOrder,
    /// Distinct subset reductions examined in the reported chart, including the root.
    pub explored_states: usize,
}

/// Searches by bounded one-step estimates of degree growth and new factors.
/// Ties fall back to the caller’s variable order.
///
/// This certifies affine irreducible singularity factors, not convergence,
/// absence of contour poles, or the absence of algebraic letters in every
/// specialization. Use the certificate with convergent parametric integrals
/// in a common domain for the interchange of orders. Zero polynomials and
/// rational units do not define alphabet entries.
///
/// # Errors
/// Returns an error for duplicate variables, an exhausted work limit, or
/// failed exact arithmetic. An incomplete search is never an obstruction.
pub fn find_linear_integration_order(
    polynomials: &[Polynomial],
    variables: &[Symbol],
    options: &LinearReducibilityOptions,
) -> Result<LinearReducibilityReport, LinearReducibilityError> {
    let mut distinct = BTreeSet::new();
    if let Some(duplicate) = variables
        .iter()
        .find(|variable| !distinct.insert(*variable))
    {
        return Err(LinearReducibilityError::DuplicateVariable(
            duplicate.clone(),
        ));
    }

    Search::new(polynomials, variables, *options)?.find_order()
}

/// Analyzes `U` and `F` on Cheng–Wu charts with one internal parameter set to one.
/// Tries the last parameter first, then the others in edge-ID order if obstructed.
/// Work limits apply per chart. Multi-leg cuts use distinct formal symbols.
///
/// # Errors
/// Returns an error if graph polynomial construction, projection, or the exact
/// polynomial reduction search cannot be completed.
pub fn analyze_graph_linear_reducibility(
    graph: &FeynmanGraph,
    options: &LinearReducibilityOptions,
) -> Result<LinearReducibilityReport, LinearReducibilityError> {
    analyze_graph_linear_reducibility_with_kinematics(graph, symbolic_cut_invariant, options)
}

/// Analyzes the same Cheng–Wu charts with user-supplied multi-leg cut invariants.
/// Single-leg and empty cuts use the graph’s existing Symanzik conventions.
///
/// # Errors
/// Returns an error if graph polynomial construction, projection, or the exact
/// polynomial reduction search cannot be completed.
pub fn analyze_graph_linear_reducibility_with_kinematics(
    graph: &FeynmanGraph,
    cut_invariant: impl Fn(&[&ExternalLeg]) -> Expr,
    options: &LinearReducibilityOptions,
) -> Result<LinearReducibilityReport, LinearReducibilityError> {
    let symanzik = graph.symanzik(cut_invariant)?;
    analyze_projective_linear_reducibility(&symanzik, options)
}

/// Analyzes Cheng–Wu charts directly from precomputed Symanzik polynomials.
///
/// # Errors
/// Returns an error if projection or the exact polynomial reduction search cannot complete.
pub fn analyze_projective_linear_reducibility(
    symanzik: &SymanzikPolynomials,
    options: &LinearReducibilityOptions,
) -> Result<LinearReducibilityReport, LinearReducibilityError> {
    let (report, _) = symanzik.reduce_hyperlog_charts(None, options)?;
    Ok(report)
}

pub(super) fn analyze_projective_power_product(
    symanzik: &SymanzikPolynomials,
    exponents: [BigInt; 2],
    options: &LinearReducibilityOptions,
) -> Result<(LinearReducibilityReport, Expr), LinearReducibilityError> {
    let (report, components) = symanzik.reduce_hyperlog_charts(Some(&exponents), options)?;
    let mut factors = Vec::new();
    for (component, exponent) in components.into_iter().zip(exponents) {
        if !exponent.is_zero() {
            factors.push(Expr::pow(component.to_expr(), exponent)?);
        }
    }
    Ok((report, Expr::mul(factors)))
}

/// The homogeneous power product is absolutely integrable in every positive chart.
pub(super) struct PositiveSectorCertificate(());

/// Proves absolute convergence of the specified numeric projective kernel.
/// `None` leaves convergence unknown; it is not evidence of divergence.
pub(super) fn graph_period_convergence(
    symanzik: &SymanzikPolynomials,
    exponents: &[BigInt; 2],
) -> Option<PositiveSectorCertificate> {
    symanzik.certify_positive_sectors(exponents)
}

impl SymanzikPolynomials {
    fn certify_positive_sectors(
        &self,
        exponents: &[BigInt; 2],
    ) -> Option<PositiveSectorCertificate> {
        let parameters = self.parameters();
        if !(1..=MAX_PARAMETERS).contains(&parameters.len()) {
            return None;
        }
        certify(
            [self.u(), self.f()],
            &parameters.collect::<Vec<_>>(),
            exponents,
        )
    }

    fn reduce_hyperlog_charts(
        &self,
        exponents: Option<&[BigInt; 2]>,
        options: &LinearReducibilityOptions,
    ) -> Result<(LinearReducibilityReport, [Polynomial; 2]), LinearReducibilityError> {
        let components = [self.u(), self.f()];
        let include = if let Some(exponents) = exponents {
            let [u, f] = components;
            if u.is_zero() || !exponents[1].is_zero() && f.is_zero() {
                return Err(LinearReducibilityError::VanishingGraphPolynomial);
            }
            exponents.each_ref().map(Signed::is_negative)
        } else {
            [true; 2]
        };
        let parameters = self.parameters().collect::<Vec<_>>();
        reduce_projective_charts(components, &parameters, include, options)
    }
}

fn reduce_projective_charts(
    components: [&Polynomial; 2],
    parameters: &[&Symbol],
    include: [bool; 2],
    options: &LinearReducibilityOptions,
) -> Result<(LinearReducibilityReport, [Polynomial; 2]), LinearReducibilityError> {
    let (last, rest) = parameters
        .split_last()
        .ok_or(LinearReducibilityError::EmptyProjection)?;
    let mut best = None;
    for &projective in std::iter::once(last).chain(rest) {
        let variables = parameters
            .iter()
            .copied()
            .filter(|&parameter| parameter != projective)
            .cloned()
            .collect::<Vec<_>>();
        let projected = components.map(|polynomial| project_to_one(polynomial, projective));
        let alphabet = projected
            .iter()
            .zip(include)
            .filter_map(|(p, included)| included.then_some(p));
        let report = Search::new(alphabet, &variables, *options)?.find_order()?;
        let LinearOrder::Obstructed { best_prefix, .. } = &report.order else {
            return Ok((report, projected));
        };
        let depth = best_prefix.len();
        if best.as_ref().is_none_or(|(previous, _)| depth > *previous) {
            best = Some((depth, (report, projected)));
        }
    }
    Ok(best
        .expect("a nonempty chart list has a deepest obstruction")
        .1)
}

fn project_to_one(polynomial: &Polynomial, projective: &Symbol) -> Polynomial {
    let Ok(index) = polynomial.variables().binary_search(projective) else {
        return polynomial.clone();
    };
    let mut variables = polynomial.variables().to_vec();
    variables.remove(index);
    let mut terms = BTreeMap::new();
    for (powers, coefficient) in polynomial.terms() {
        let remaining = powers[..index]
            .iter()
            .chain(&powers[index + 1..])
            .copied()
            .collect();
        *terms
            .entry(Monomial(remaining))
            .or_insert_with(num_rational::BigRational::zero) += coefficient;
    }
    terms.retain(|_, coefficient| !coefficient.is_zero());
    Polynomial { variables, terms }
}

pub(super) fn symbolic_cut_invariant(legs: &[&ExternalLeg]) -> Expr {
    let mut labels = legs
        .iter()
        .map(|leg| leg.momentum_name())
        .collect::<Vec<_>>();
    labels.sort_unstable();
    let mut name = String::from("__hyperlog_cut");
    for label in labels {
        write!(name, "_{}:{label}", label.len()).expect("writing to String is infallible");
    }
    Expr::symbol(name)
}

type Route = Rc<CompatibilityGraph>;
type Routes = BTreeSet<Route>;

struct Search<'a> {
    variables: &'a [Symbol],
    options: LinearReducibilityOptions,
    factorizer: Factorizer,
    explored_states: usize,
    projections: usize,
    transitions: BTreeMap<(Route, usize), Route>,
    subsets: BTreeMap<Vec<usize>, Option<Rc<ReductionState>>>,
    dead_subsets: BTreeSet<Vec<usize>>,
    best_obstruction: Option<(usize, LinearOrder)>,
}

impl<'a> Search<'a> {
    fn new<'p>(
        polynomials: impl IntoIterator<Item = &'p Polynomial>,
        variables: &'a [Symbol],
        options: LinearReducibilityOptions,
    ) -> Result<Self, LinearReducibilityError> {
        if options.max_search_states == 0 {
            return Err(LinearReducibilityError::SearchBudgetExhausted { limit: 0 });
        }
        let mut factorizer = Factorizer::new(options.factorization_limits);
        let graph = if variables.is_empty() {
            CompatibilityGraph::default()
        } else {
            factorizer.complete_graph(polynomials)?
        };
        let root = ReductionState::new(BTreeSet::from([Rc::new(graph)]))
            .expect("a root graph always admits the empty prefix");
        Ok(Self {
            variables,
            options,
            factorizer,
            explored_states: 1,
            projections: 0,
            transitions: BTreeMap::new(),
            subsets: BTreeMap::from([(Vec::new(), Some(Rc::new(root)))]),
            dead_subsets: BTreeSet::new(),
            best_obstruction: None,
        })
    }

    fn find_order(mut self) -> Result<LinearReducibilityReport, LinearReducibilityError> {
        let mut stages = Vec::new();
        let order = if self.visit(&[], &mut stages)? {
            let (order, stage_alphabets) = stages
                .into_iter()
                .map(|(index, state)| (self.variables[index].clone(), state.alphabet.polynomials()))
                .unzip();
            LinearOrder::Reducible {
                order,
                stage_alphabets,
            }
        } else {
            self.best_obstruction
                .expect("a failed search has a blocked prefix")
                .1
        };
        Ok(LinearReducibilityReport {
            order,
            explored_states: self.explored_states,
        })
    }

    fn visit(
        &mut self,
        subset: &[usize],
        stages: &mut Vec<(usize, Rc<ReductionState>)>,
    ) -> Result<bool, LinearReducibilityError> {
        if subset.len() == self.variables.len() {
            return Ok(true);
        }
        if self.dead_subsets.contains(subset) {
            return Ok(false);
        }
        let state = self
            .lookup_subset(subset)?
            .expect("visited subsets have an admitted route");
        if state.alphabet.is_empty() {
            // Projecting an empty bound stays empty in every remaining order.
            stages.extend(
                (0..self.variables.len())
                    .filter(|index| subset.binary_search(index).is_err())
                    .map(|index| (index, Rc::clone(&state))),
            );
            return Ok(true);
        }
        let candidates = self.ranked_candidates(subset, &state)?;
        for &index in &candidates {
            let position = subset.partition_point(|&previous| previous < index);
            let mut next = subset.to_vec();
            next.insert(position, index);
            stages.push((index, Rc::clone(&state)));
            if self.visit(&next, stages)? {
                return Ok(true);
            }
            stages.pop();
        }

        if candidates.is_empty()
            && self
                .best_obstruction
                .as_ref()
                .is_none_or(|(depth, _)| subset.len() > *depth)
        {
            let remaining_variables = self
                .variables
                .iter()
                .enumerate()
                .filter(|(index, _)| subset.binary_search(index).is_err())
                .map(|(_, variable)| variable.clone())
                .collect::<Vec<_>>();
            let obstructing_polynomials = state.alphabet.obstructions(&remaining_variables);
            let best_prefix = stages
                .iter()
                .map(|(index, _)| self.variables[*index].clone())
                .collect();
            self.best_obstruction = Some((
                subset.len(),
                LinearOrder::Obstructed {
                    best_prefix,
                    remaining_variables,
                    obstructing_polynomials,
                },
            ));
        }
        self.dead_subsets.insert(subset.to_vec());
        Ok(false)
    }

    fn ranked_candidates(
        &mut self,
        subset: &[usize],
        state: &ReductionState,
    ) -> Result<Vec<usize>, LinearReducibilityError> {
        let remaining = (0..self.variables.len())
            .filter(|index| subset.binary_search(index).is_err())
            .collect::<Vec<_>>();
        let candidates = remaining
            .iter()
            .copied()
            .filter(|&index| state.alphabet.is_affine_in(&self.variables[index]))
            .collect::<Vec<_>>();
        // Bounded lookahead is optional. Do not spend the last projection of a
        // tight budget on ordering preferences.
        let lookahead = candidates.len().min(8);
        if lookahead < 2
            || self.explored_states == self.options.max_search_states
            || self.options.max_graph_projections - self.projections <= lookahead
        {
            return Ok(candidates);
        }
        let mut scores = Vec::new();
        for (position, index) in candidates.into_iter().enumerate() {
            let score = if position < lookahead {
                let variable = &self.variables[index];
                let witness = state
                    .routes
                    .iter()
                    .filter(|route| route.is_affine_in(variable))
                    .min_by_key(|route| (route.polynomials().len(), route.edges().len()))
                    .expect("an affine alphabet has an affine graph witness");
                match self.project(witness, index) {
                    Ok(projected) => Some(
                        projected.score_transition(
                            &state.alphabet,
                            remaining
                                .iter()
                                .copied()
                                .filter(|&other| other != index)
                                .map(|other| &self.variables[other]),
                        ),
                    ),
                    Err(LinearReducibilityError::FactorizationBudgetExhausted { .. }) => None,
                    Err(error) => return Err(error),
                }
            } else {
                None
            };
            scores.push((index, score));
        }
        scores.sort_unstable_by_key(|&(index, score)| (score.is_none(), score, index));
        Ok(scores.into_iter().map(|(index, _)| index).collect())
    }

    fn lookup_subset(
        &mut self,
        subset: &[usize],
    ) -> Result<Option<Rc<ReductionState>>, LinearReducibilityError> {
        if let Some(state) = self.subsets.get(subset) {
            return Ok(state.clone());
        }
        if self.explored_states == self.options.max_search_states {
            return Err(LinearReducibilityError::SearchBudgetExhausted {
                limit: self.options.max_search_states,
            });
        }
        self.explored_states += 1;
        let mut routes = BTreeSet::new();
        'predecessors: for (position, &index) in subset.iter().enumerate() {
            let predecessor = subset[..position]
                .iter()
                .chain(&subset[position + 1..])
                .copied()
                .collect::<Vec<_>>();
            let Some(previous) = self.lookup_subset(&predecessor)? else {
                continue;
            };
            let variable = &self.variables[index];
            for graph in &previous.routes {
                if graph.is_affine_in(variable) {
                    let projected = self.project(graph, index)?;
                    let empty = projected.is_empty();
                    insert_minimal(&mut routes, projected);
                    if empty {
                        break 'predecessors;
                    }
                }
            }
        }
        let state = ReductionState::new(routes).map(Rc::new);
        self.subsets.insert(subset.to_vec(), state.clone());
        Ok(state)
    }

    fn project(&mut self, graph: &Route, index: usize) -> Result<Route, LinearReducibilityError> {
        let key = (Rc::clone(graph), index);
        if let Some(result) = self.transitions.get(&key) {
            return Ok(Rc::clone(result));
        }
        if self.projections == self.options.max_graph_projections {
            return Err(LinearReducibilityError::ProjectionBudgetExhausted {
                limit: self.options.max_graph_projections,
            });
        }
        self.projections += 1;
        let result = Rc::new(graph.project_affine(&self.variables[index], &mut self.factorizer)?);
        self.transitions.insert(key, Rc::clone(&result));
        Ok(result)
    }
}

struct ReductionState {
    alphabet: Alphabet,
    routes: Routes,
}

impl ReductionState {
    fn new(mut routes: Routes) -> Option<Self> {
        let alphabet = CompatibilityGraph::common_alphabet(routes.iter().map(Rc::as_ref))?;
        // Fubini intersects independently obtained alphabets. Projecting an
        // intersection of their edges is not generally justified (Panzer,
        // arXiv:1506.07243, §3.6.6); a complete graph on the common alphabet is.
        insert_minimal(&mut routes, Rc::new(alphabet.complete_graph()));
        Some(Self { alphabet, routes })
    }
}

fn insert_minimal(routes: &mut Routes, graph: Route) {
    // The affine projection is monotone under joint vertex/edge inclusion.
    if !routes.iter().any(|route| graph.subsumes(route)) {
        routes.retain(|route| !route.subsumes(&graph));
        routes.insert(graph);
    }
}

const MAX_PARAMETERS: usize = 6;
const MAX_TERMS_PER_FACTOR: usize = 256;
const MAX_MONOMIAL_TUPLES: usize = 500_000;

fn certify(
    components: [&Polynomial; 2],
    parameters: &[&Symbol],
    exponents: &[BigInt; 2],
) -> Option<PositiveSectorCertificate> {
    let factors = components
        .into_iter()
        .zip(exponents)
        .filter(|(_, exponent)| !exponent.is_zero())
        .map(|(polynomial, exponent)| PositiveFactor::new(polynomial, parameters, exponent))
        .collect::<Option<Vec<_>>>()?;
    let projective_degree = factors
        .iter()
        .map(|factor| factor.exponent * factor.degree)
        .sum::<BigInt>();
    if projective_degree != -BigInt::from(parameters.len()) {
        return None;
    }

    let mut order = (0..parameters.len()).collect::<Vec<_>>();
    let mut tuples_left = MAX_MONOMIAL_TUPLES;
    every_sector(&mut order, 0, &mut |sector| {
        sector_is_integrable(sector, &factors, &mut tuples_left)
    })
    .then_some(PositiveSectorCertificate(()))
}

struct PositiveFactor<'a> {
    monomials: Vec<Vec<u32>>,
    degree: u64,
    exponent: &'a BigInt,
}

impl<'a> PositiveFactor<'a> {
    fn new(polynomial: &Polynomial, parameters: &[&Symbol], exponent: &'a BigInt) -> Option<Self> {
        if polynomial.term_count() > MAX_TERMS_PER_FACTOR {
            return None;
        }
        let slots = polynomial
            .variables()
            .iter()
            .map(|variable| {
                parameters
                    .iter()
                    .position(|&parameter| parameter == variable)
            })
            .collect::<Vec<_>>();
        let mut monomials = Vec::new();
        let mut degree = None;
        for (powers, coefficient) in polynomial.terms() {
            if !coefficient.is_positive() {
                return None;
            }
            let mut parameter_powers = vec![0; parameters.len()];
            for (&power, slot) in powers.iter().zip(&slots) {
                if power > 0 {
                    parameter_powers[(*slot)?] = power;
                }
            }
            let total = parameter_powers.iter().copied().map(u64::from).sum();
            if degree.is_some_and(|expected| expected != total) {
                return None;
            }
            degree = Some(total);
            monomials.push(parameter_powers);
        }
        Some(Self {
            monomials,
            degree: degree?,
            exponent,
        })
    }
}

fn every_sector(
    order: &mut [usize],
    fixed: usize,
    check: &mut impl FnMut(&[usize]) -> bool,
) -> bool {
    if fixed == order.len() {
        return check(order);
    }
    for next in fixed..order.len() {
        order.swap(fixed, next);
        let passes = every_sector(order, fixed + 1, check);
        order.swap(fixed, next);
        if !passes {
            return false;
        }
    }
    true
}

fn sector_is_integrable(
    order: &[usize],
    factors: &[PositiveFactor<'_>],
    tuples_left: &mut usize,
) -> bool {
    // Set x[order[0]] = 1 and x[order[j]] = t[1]⋯t[j], with 0 < t[j] < 1.
    // A suffix of length r contributes t[j]^(r−1) to the Jacobian. Every
    // numerator monomial is bounded above by the product of suffix minima,
    // whereas a denominator lower bound uses one actual monomial throughout.
    let tails = order.len() - 1;
    let mut limits = (1..=tails).rev().map(BigInt::from).collect::<Vec<_>>();
    let mut denominators: Vec<Vec<Vec<BigInt>>> = Vec::new();
    for factor in factors {
        let profiles = factor
            .monomials
            .iter()
            .map(|powers| suffix_degrees(powers, order));
        match factor.exponent.sign() {
            Sign::Plus => {
                let minima = profiles
                    .reduce(|mut minima, profile| {
                        for (minimum, degree) in minima.iter_mut().zip(profile) {
                            *minimum = (*minimum).min(degree);
                        }
                        minima
                    })
                    .expect("a positive factor has nonempty support");
                for (limit, minimum) in limits.iter_mut().zip(minima) {
                    *limit += factor.exponent * minimum;
                }
            }
            Sign::Minus => {
                let power = -factor.exponent;
                denominators.push(
                    profiles
                        .map(|profile| profile.into_iter().map(|degree| &power * degree).collect())
                        .collect(),
                );
            }
            Sign::NoSign => unreachable!("zero powers are omitted"),
        }
    }

    let unit = [vec![BigInt::zero(); tails]];
    let u_profiles = denominators.first().map_or(unit.as_slice(), Vec::as_slice);
    let f_profiles = denominators.get(1).map_or(unit.as_slice(), Vec::as_slice);
    for u_profile in u_profiles {
        for f_profile in f_profiles {
            let Some(remaining) = tuples_left.checked_sub(1) else {
                return false;
            };
            *tuples_left = remaining;
            if u_profile
                .iter()
                .zip(f_profile)
                .zip(&limits)
                .all(|((u, f), limit)| u + f < *limit)
            {
                return true;
            }
        }
    }
    false
}

fn suffix_degrees(powers: &[u32], order: &[usize]) -> Vec<u64> {
    let mut degrees = vec![0; order.len() - 1];
    let mut suffix = 0;
    for (degree, &variable) in degrees.iter_mut().zip(&order[1..]).rev() {
        suffix += u64::from(powers[variable]);
        *degree = suffix;
    }
    degrees
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookahead_prefers_fewer_new_factors_and_honors_ties() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let x_plus_y = Expr::add([x.clone(), y]);
        let input = [
            polynomial(Expr::mul([
                Expr::add([x.clone(), Expr::integer(1)]),
                Expr::add([x, Expr::integer(2)]),
            ])),
            polynomial(x_plus_y.clone()),
            polynomial(Expr::add([x_plus_y, Expr::integer(1)])),
        ];
        let variables = ["x", "y"].map(Symbol::new);
        let first = |input: &[Polynomial]| {
            let report = find_linear_integration_order(
                input,
                &variables,
                &LinearReducibilityOptions::default(),
            )
            .unwrap();
            let LinearOrder::Reducible { order, .. } = report.order else {
                panic!("expected a linear order")
            };
            order[0].clone()
        };
        assert_eq!(first(&input), variables[1]);
        assert_eq!(first(&input[1..2]), variables[0]);
    }

    #[test]
    fn panzer_example_changes_order_and_splits_resultant() {
        // Panzer, arXiv:1403.3385, Eq. (4.2).
        let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
        let x_plus_one = Expr::add([x.clone(), Expr::integer(1)]);
        let input = [
            polynomial(Expr::add([
                Expr::pow(x_plus_one.clone(), 2).unwrap(),
                y.clone(),
            ])),
            polynomial(Expr::add([y, Expr::pow(z.clone(), 2).unwrap()])),
        ];
        let variables = ["x", "y"].map(Symbol::new);
        let report = find_linear_integration_order(
            &input,
            &variables,
            &LinearReducibilityOptions::default(),
        )
        .unwrap();
        let LinearOrder::Reducible {
            order,
            stage_alphabets,
        } = report.order
        else {
            panic!("expected a linear order")
        };
        assert_eq!(order, [variables[1].clone(), variables[0].clone()]);
        assert_eq!(stage_alphabets.len(), 2);
        assert_eq!(stage_alphabets[1].len(), 4);
        for factor in [
            x_plus_one.clone(),
            z.clone(),
            Expr::add([x_plus_one.clone(), z.clone()]),
            Expr::add([x_plus_one, Expr::mul([Expr::integer(-1), z])]),
        ] {
            assert!(stage_alphabets[1].contains(&polynomial(factor)));
        }
    }

    #[test]
    fn obstruction_is_exact_and_distinct_from_each_work_limit() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let nonlinear = Expr::add([Expr::pow(x, 2).unwrap(), Expr::integer(1)]);
        let input = [polynomial(Expr::add([nonlinear.clone(), y]))];
        let [x, y] = ["x", "y"].map(Symbol::new);
        let variables = [x.clone(), y.clone()];
        let mut options = LinearReducibilityOptions::default();
        let report = find_linear_integration_order(&input, &variables, &options).unwrap();
        assert_eq!(
            report.order,
            LinearOrder::Obstructed {
                best_prefix: vec![y],
                remaining_variables: vec![x],
                obstructing_polynomials: vec![polynomial(nonlinear)],
            }
        );
        options.max_graph_projections = 0;
        let failure = find_linear_integration_order(&input, &variables, &options).unwrap_err();
        assert!(matches!(
            failure,
            LinearReducibilityError::ProjectionBudgetExhausted { limit: 0 }
        ));
        options.max_search_states = 1;
        let failure = find_linear_integration_order(&input, &variables, &options).unwrap_err();
        assert!(matches!(
            failure,
            LinearReducibilityError::SearchBudgetExhausted { limit: 1 }
        ));
        options.max_search_states = 2;
        options.max_graph_projections = 1;
        options.factorization_limits.univariate.max_degree = 1;
        let failure = find_linear_integration_order(&input, &variables, &options).unwrap_err();
        assert!(matches!(
            failure,
            LinearReducibilityError::FactorizationBudgetExhausted { .. }
        ));
    }

    #[test]
    fn fubini_intersects_vertices_without_intersecting_edge_certificates() {
        let [x, y, a, b] = ["x", "y", "a", "b"].map(|name| polynomial(Expr::symbol(name)));
        let options = LinearReducibilityOptions::default();
        let left = CompatibilityGraph::complete(&[x.clone(), y.clone(), a], &options).unwrap();
        let right = CompatibilityGraph::complete(&[x.clone(), y.clone(), b], &options).unwrap();
        let common = CompatibilityGraph::complete(&[x, y], &options).unwrap();
        let state = ReductionState::new(BTreeSet::from([Rc::new(left), Rc::new(right)])).unwrap();
        assert_eq!(
            state.alphabet.polynomials(),
            common.polynomials().cloned().collect::<Vec<_>>()
        );
        assert_eq!(state.routes, BTreeSet::from([Rc::new(common)]));
    }
    #[test]
    fn empty_bounds_do_not_consume_exponential_subset_work() {
        let variables = (0..20)
            .map(|i| Symbol::new(format!("x{i}")))
            .collect::<Vec<_>>();
        let options = LinearReducibilityOptions {
            max_search_states: 1,
            max_graph_projections: 0,
            ..Default::default()
        };
        let report = find_linear_integration_order(&[], &variables, &options).unwrap();
        assert_eq!(report.explored_states, 1);
        assert_eq!(
            report.order,
            LinearOrder::Reducible {
                order: variables,
                stage_alphabets: vec![Vec::new(); 20]
            }
        );
    }

    #[test]
    fn projective_search_tries_another_chart_after_an_exact_obstruction() {
        let [x, y] = ["x1", "x2"].map(Expr::symbol);
        let p = polynomial(Expr::add([Expr::pow(x, 2).unwrap(), y.clone()]));
        let one = Polynomial::one();
        let parameters = [Symbol::new("x1"), Symbol::new("x2")];
        let (report, components) = reduce_projective_charts(
            [&p, &one],
            &[&parameters[0], &parameters[1]],
            [true, false],
            &LinearReducibilityOptions::default(),
        )
        .unwrap();
        assert_eq!(components[0], polynomial(Expr::add([Expr::integer(1), y])));
        let LinearOrder::Reducible { order, .. } = report.order else {
            panic!("expected a linear alternative chart")
        };
        assert_eq!(order, [Symbol::new("x2")]);
    }

    #[test]
    fn power_product_only_requires_second_symanzik_when_used() {
        let graph = FeynmanGraph::tadpole(Expr::integer(0));
        let symanzik = graph.symanzik(symbolic_cut_invariant).unwrap();
        let options = LinearReducibilityOptions::default();
        let (_, expression) =
            analyze_projective_power_product(&symanzik, [-1, 0].map(BigInt::from), &options)
                .unwrap();
        assert_eq!(expression, Expr::integer(1));
        assert!(matches!(
            analyze_projective_power_product(&symanzik, [-1, -1].map(BigInt::from), &options),
            Err(LinearReducibilityError::VanishingGraphPolynomial)
        ));
    }

    #[test]
    fn graph_projection_omits_gauge_and_reports_quadratic_sunrise() {
        let options = LinearReducibilityOptions::default();
        let triangle = FeynmanGraph::massless_triangle(Expr::integer(-1));
        let report = analyze_graph_linear_reducibility(&triangle, &options).unwrap();
        let LinearOrder::Reducible {
            order,
            stage_alphabets,
        } = report.order
        else {
            panic!("expected reducible triangle")
        };
        assert_eq!(order, ["x1", "x2"].map(Symbol::new));
        assert!(
            stage_alphabets
                .iter()
                .flatten()
                .all(|polynomial| !polynomial.variables().contains(&Symbol::new("x3")))
        );
        let sunrise = FeynmanGraph::massive_sunrise(Expr::integer(1), Expr::integer(-1));
        let report = analyze_graph_linear_reducibility(&sunrise, &options).unwrap();
        let LinearOrder::Obstructed {
            best_prefix,
            remaining_variables,
            obstructing_polynomials,
        } = report.order
        else {
            panic!("expected an obstruction for massive sunrise")
        };
        assert!(best_prefix.is_empty());
        assert_eq!(remaining_variables, ["x1", "x2"].map(Symbol::new));
        assert_eq!(obstructing_polynomials.len(), 1);
    }

    #[test]
    fn projective_substitution_merges_and_cancels_equal_monomials() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let p = polynomial(Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::mul([x, y.clone()]),
            Expr::mul([Expr::integer(-1), y]),
        ]));
        assert_eq!(
            project_to_one(&p, &Symbol::new("x")).to_expr(),
            Expr::integer(1)
        );
    }

    #[test]
    fn symbolic_cut_labels_are_order_independent_and_unambiguous() {
        let mut graph = FeynmanGraph::new();
        let vertex = graph.add_vertex();
        let [a, b, c, d] =
            ["a", "b_c", "a_b", "c"].map(|name| ExternalLeg::new(vertex, name, Expr::integer(0)));
        assert_eq!(
            symbolic_cut_invariant(&[&a, &b]),
            symbolic_cut_invariant(&[&b, &a])
        );
        assert_ne!(
            symbolic_cut_invariant(&[&a, &b]),
            symbolic_cut_invariant(&[&c, &d])
        );
    }

    #[test]
    fn obstruction_hints_distinguish_candidates_from_unresolved_degree() {
        use crate::hyperlog::rationalize::QuadraticDiscovery;
        use symrs_algebra::RationalFunction;

        let x = Symbol::new("x");
        let t = Symbol::new("t");
        let square = Expr::pow(Expr::symbol("x"), 2).unwrap();
        let cubic = Expr::pow(Expr::symbol("x"), 3).unwrap();
        let input = [
            polynomial(Expr::add([square.clone(), Expr::integer(2)])),
            polynomial(Expr::add([square, Expr::integer(3)])),
            polynomial(Expr::add([cubic, Expr::symbol("x"), Expr::integer(1)])),
        ];
        let report = find_linear_integration_order(
            &input,
            std::slice::from_ref(&x),
            &LinearReducibilityOptions::default(),
        )
        .unwrap();
        let hints = report.order.rationalization_hints(&x, &t).unwrap();
        assert_eq!(hints.len(), 3);
        for hint in hints {
            match hint {
                RationalizationHint::Quadratic {
                    polynomial,
                    discriminant,
                    discovery,
                } => {
                    let QuadraticDiscovery::Parametrized(candidate) = discovery else {
                        panic!("expected a candidate for a monic quadratic");
                    };
                    let expected = if polynomial == &input[0] { -8 } else { -12 };
                    assert_eq!(
                        discriminant.as_rational().unwrap().to_integer(),
                        BigInt::from(expected)
                    );
                    assert_eq!(
                        candidate.radicand(),
                        &RationalFunction::from_polynomial(polynomial.clone())
                    );
                    assert_eq!(
                        candidate.pullback(candidate.radicand()).unwrap(),
                        candidate.root_map().pow(2).unwrap()
                    );
                }
                RationalizationHint::HigherDegree { polynomial, degree } => {
                    assert_eq!(polynomial, &input[2]);
                    assert_eq!(degree, 3);
                }
            }
        }
        assert!(
            report
                .order
                .rationalization_hints(&t, &Symbol::new("u"))
                .unwrap()
                .is_empty()
        );
    }

    fn polynomial(expr: Expr) -> Polynomial {
        Polynomial::from_expr(&expr).unwrap()
    }
}

#[cfg(test)]
mod convergence_tests {
    use super::*;

    #[test]
    fn certifies_massless_and_massive_euclidean_kites() {
        let exponents = [-1, -1].map(BigInt::from);
        for mass in [0, 1, 3] {
            let kite = FeynmanGraph::massive_kite(Expr::integer(mass), Expr::integer(-2));
            let symanzik = kite.symanzik(symbolic_cut_invariant).unwrap();
            assert!(graph_period_convergence(&symanzik, &exponents).is_some());
        }
    }

    #[test]
    fn does_not_certify_log_divergence_or_symbolic_and_wrong_sign_coefficients() {
        let sunrise = FeynmanGraph::massless_sunrise(Expr::integer(-1));
        let symanzik = sunrise.symanzik(symbolic_cut_invariant).unwrap();
        assert!(graph_period_convergence(&symanzik, &[0, -1].map(BigInt::from)).is_none());
        for invariant in [Expr::symbol("s"), Expr::integer(2)] {
            let kite = FeynmanGraph::massive_kite(Expr::integer(0), invariant);
            let symanzik = kite.symanzik(symbolic_cut_invariant).unwrap();
            assert!(graph_period_convergence(&symanzik, &[-1, -1].map(BigInt::from)).is_none());
        }
    }

    #[test]
    fn only_a_homogeneous_bound_in_every_sector_is_accepted() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let numerator = Expr::mul([x.clone(), y.clone()]);
        let denominator = Expr::mul([numerator.clone(), Expr::pow(Expr::add([x, y]), 2).unwrap()]);
        let [u, f] = [numerator, denominator].map(|p| Polynomial::from_expr(&p).unwrap());
        let [x, y] = ["x", "y"].map(Symbol::new);
        assert!(certify([&u, &f], &[&x, &y], &[1, -1].map(BigInt::from)).is_some());
        assert!(certify([&u, &f], &[&x, &y], &[0, -1].map(BigInt::from)).is_none());
    }
}
