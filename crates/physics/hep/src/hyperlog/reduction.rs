//! Exact linear compatibility-graph projections over the rationals.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use num_traits::One;
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationLimits,
    MultivariateFactorizationOutcome, MultivariateFactorizationResource,
    MultivariateFactorizationResourceLimit, factor_multivariate_polynomial_with_limits,
};
use symrs_algebra::{CompactPoly, Monomial, Polynomial, PolynomialError};
use symrs_core::{ExprError, Symbol};
use thiserror::Error;

use crate::graph::GraphError;

/// Deterministic work limits for reduction over a specified set of variables.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearReducibilityOptions {
    /// Maximum number of distinct variable subsets examined (including the root).
    pub max_search_states: usize,
    /// Maximum number of uncached graph projection attempts during the search.
    pub max_graph_projections: usize,
    /// Limits for irreducible factorization when no affine Gauss split applies.
    pub factorization_limits: MultivariateFactorizationLimits,
}

impl Default for LinearReducibilityOptions {
    fn default() -> Self {
        Self {
            max_search_states: 4_096,
            max_graph_projections: 32_768,
            factorization_limits: MultivariateFactorizationLimits::default(),
        }
    }
}

impl LinearReducibilityOptions {
    /// Searches without subset, projection or polynomial factorization budgets.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_search_states: usize::MAX,
            max_graph_projections: usize::MAX,
            factorization_limits: MultivariateFactorizationLimits::unbounded(),
        }
    }
}

/// Failure to complete a linear-reduction analysis, distinct from an obstruction.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum LinearReducibilityError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("duplicate integration variable {}", .0.name())]
    DuplicateVariable(Symbol),
    #[error("Cheng–Wu projection needs at least one internal edge")]
    EmptyProjection,
    #[error("a required Symanzik polynomial is identically zero")]
    VanishingGraphPolynomial,
    #[error(transparent)]
    Expr(#[from] ExprError),
    #[error("linear reducibility search reached its limit of {limit} subset states")]
    SearchBudgetExhausted { limit: usize },
    #[error("linear reducibility search reached its limit of {limit} graph projections")]
    ProjectionBudgetExhausted { limit: usize },
    #[error("irreducible factorization was not certified for {}: {limit:?}", polynomial.to_expr())]
    FactorizationBudgetExhausted {
        polynomial: Box<Polynomial>,
        limit: MultivariateFactorizationResourceLimit,
    },
    #[error(transparent)]
    Factorization(#[from] MultivariateFactorizationError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Graph(#[from] GraphError),
}

/// An alphabet of monic irreducible polynomials with undirected compatibility edges.
///
/// Integration endpoints are implicit, compatible with every vertex. The graph
/// describes algebraic singularity bounds, not convergence or branch choices.
#[derive(Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct CompatibilityGraph {
    vertices: BTreeSet<Factor>,
    edges: BTreeSet<(Factor, Factor)>,
}

impl CompatibilityGraph {
    /// Makes the complete graph on the distinct nonconstant irreducible factors.
    ///
    /// # Errors
    /// Returns an error if irreducible factorization cannot be certified.
    pub fn complete(
        polynomials: &[Polynomial],
        options: &LinearReducibilityOptions,
    ) -> Result<Self, LinearReducibilityError> {
        Factorizer::new(options.factorization_limits).complete_graph(polynomials)
    }

    /// Returns the canonical polynomial vertices in deterministic order.
    pub fn polynomials(&self) -> impl ExactSizeIterator<Item = &Polynomial> {
        self.vertices.iter().map(Factor::polynomial)
    }

    /// Returns each undirected edge once, with its endpoints in vertex order.
    pub fn edges(&self) -> impl ExactSizeIterator<Item = (&Polynomial, &Polynomial)> {
        self.edges
            .iter()
            .map(|(left, right)| (left.polynomial(), right.polynomial()))
    }

    /// Intersects vertices and edges, as in Brown (arXiv:0910.0114, Def. 74).
    ///
    /// Recursively projecting this edge intersection is not a generally established
    /// singularity certificate. The Fubini search instead keeps separate certified
    /// graphs and intersects only their polynomial bounds.
    #[must_use]
    pub fn intersection(&self, other: &Self) -> Self {
        Self {
            vertices: self
                .vertices
                .intersection(&other.vertices)
                .cloned()
                .collect(),
            edges: self.edges.intersection(&other.edges).cloned().collect(),
        }
    }

    /// Projects a graph by Panzer’s mutually compatible triples rule.
    /// Returns `None` if any vertex has degree greater than one in `variable`.
    ///
    /// # Errors
    /// Returns an error if exact arithmetic or factorization cannot be certified.
    pub fn project(
        &self,
        variable: &Symbol,
        options: &LinearReducibilityOptions,
    ) -> Result<Option<Self>, LinearReducibilityError> {
        symrs_core::check_cancelled()?;
        if !self.is_affine_in(variable) {
            return Ok(None);
        }
        let mut factorizer = Factorizer::new(options.factorization_limits);
        self.project_affine(variable, &mut factorizer).map(Some)
    }

    fn from_vertices(vertices: BTreeSet<Factor>) -> Self {
        let mut graph = Self {
            vertices,
            edges: BTreeSet::new(),
        };
        add_clique(&mut graph.edges, &graph.vertices);
        graph
    }

    pub(super) fn common_alphabet<'a>(
        mut graphs: impl Iterator<Item = &'a Self>,
    ) -> Option<Alphabet> {
        let mut common = graphs.next()?.vertices.clone();
        for graph in graphs {
            common.retain(|factor| graph.vertices.contains(factor));
        }
        Some(Alphabet(common))
    }

    pub(super) fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    pub(super) fn score_transition<'a>(
        &self,
        previous: &Alphabet,
        remaining: impl Iterator<Item = &'a Symbol>,
    ) -> TransitionScore {
        let mut score = TransitionScore {
            degree_growth: 0,
            max_degree: 0,
            new_factors: self.vertices.difference(&previous.0).count(),
            // Sparse support size is a cheap leaf-count proxy (arXiv:2604.20954, §3).
            terms: self.polynomials().map(Polynomial::term_count).sum(),
        };
        for variable in remaining {
            let max_degree = |factors: &BTreeSet<Factor>| {
                factors
                    .iter()
                    .map(|factor| factor.degree_in(variable))
                    .max()
                    .unwrap_or(0)
            };
            let next_degree = max_degree(&self.vertices);
            score.degree_growth = score
                .degree_growth
                .max(next_degree.saturating_sub(max_degree(&previous.0)));
            score.max_degree = score.max_degree.max(next_degree);
        }
        score
    }

    pub(super) fn is_affine_in(&self, variable: &Symbol) -> bool {
        self.vertices
            .iter()
            .all(|factor| factor.is_affine_in(variable))
    }

    pub(super) fn subsumes(&self, other: &Self) -> bool {
        other.vertices.is_subset(&self.vertices) && other.edges.is_subset(&self.edges)
    }

    pub(super) fn project_affine(
        &self,
        variable: &Symbol,
        factorizer: &mut Factorizer,
    ) -> Result<Self, LinearReducibilityError> {
        // Indices 0 and 1 are the boundary divisors at zero and infinity.
        let mut origins = BTreeMap::from([((0, 1), Vec::new())]);
        let mut coefficients = BTreeMap::new();
        for (index, factor) in self.vertices.iter().enumerate() {
            symrs_core::check_cancelled()?;
            let (constant, linear) = affine_coefficients(factor.polynomial(), variable);
            let leading = if linear.is_zero() { &constant } else { &linear };
            let node = index + 2;
            origins.insert((0, node), factorizer.factors(&constant)?);
            origins.insert((1, node), factorizer.factors(leading)?);
            coefficients.insert(factor, (node, constant, linear));
        }
        for (left, right) in &self.edges {
            symrs_core::check_cancelled()?;
            let (i, ref a, ref b) = coefficients[left];
            let (j, ref c, ref d) = coefficients[right];
            let resultant = subtract(b.mul(c)?, d.mul(a)?);
            origins.insert((i, j), factorizer.factors(&resultant)?);
        }

        let vertices = origins.values().flatten().cloned().collect();
        let mut edges = BTreeSet::new();
        // Panzer, arXiv:1506.07243, Def. 3.6.12: a common parent alone
        // is not enough; the three parents must form a triangle.
        let mut successors = vec![BTreeSet::new(); self.vertices.len() + 2];
        for &(i, j) in origins.keys() {
            successors[i].insert(j);
        }
        for (&(i, j), ij) in &origins {
            for &k in successors[i].intersection(&successors[j]) {
                symrs_core::check_cancelled()?;
                let factors = ij.iter().chain(&origins[&(j, k)]).chain(&origins[&(i, k)]);
                add_clique(&mut edges, &factors.cloned().collect());
            }
        }
        Ok(Self { vertices, edges })
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct TransitionScore {
    degree_growth: u32,
    max_degree: u32,
    new_factors: usize,
    terms: usize,
}

pub(super) struct Alphabet(BTreeSet<Factor>);

impl Alphabet {
    pub(super) fn complete_graph(&self) -> CompatibilityGraph {
        CompatibilityGraph::from_vertices(self.0.clone())
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn is_affine_in(&self, variable: &Symbol) -> bool {
        self.0.iter().all(|factor| factor.is_affine_in(variable))
    }

    pub(super) fn polynomials(&self) -> Vec<Polynomial> {
        self.0
            .iter()
            .map(|factor| factor.polynomial().clone())
            .collect()
    }

    pub(super) fn obstructions(&self, variables: &[Symbol]) -> Vec<Polynomial> {
        self.0
            .iter()
            .filter(|factor| {
                variables
                    .iter()
                    .any(|variable| !factor.is_affine_in(variable))
            })
            .map(|factor| factor.polynomial().clone())
            .collect()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Factor(Arc<Polynomial>);

impl Factor {
    fn polynomial(&self) -> &Polynomial {
        &self.0
    }

    fn is_affine_in(&self, variable: &Symbol) -> bool {
        self.0
            .variables()
            .binary_search(variable)
            .map_or(true, |index| {
                self.0.terms().all(|(powers, _)| powers[index] <= 1)
            })
    }

    fn degree_in(&self, variable: &Symbol) -> u32 {
        self.0
            .variables()
            .binary_search(variable)
            .map_or(0, |index| {
                self.0
                    .terms()
                    .map(|(powers, _)| powers[index])
                    .max()
                    .unwrap_or(0)
            })
    }
}

impl Ord for Factor {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .variables()
            .cmp(other.0.variables())
            .then_with(|| self.0.terms.cmp(&other.0.terms))
    }
}

impl PartialOrd for Factor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub(super) struct Factorizer {
    limits: MultivariateFactorizationLimits,
    cache: HashMap<Polynomial, Vec<Factor>>,
}

impl Factorizer {
    pub(super) fn new(limits: MultivariateFactorizationLimits) -> Self {
        Self {
            limits,
            cache: HashMap::new(),
        }
    }

    pub(super) fn complete_graph<'a>(
        &mut self,
        polynomials: impl IntoIterator<Item = &'a Polynomial>,
    ) -> Result<CompatibilityGraph, LinearReducibilityError> {
        symrs_core::check_cancelled()?;
        let mut vertices = BTreeSet::new();
        for polynomial in polynomials {
            vertices.extend(self.factors(polynomial)?);
        }
        Ok(CompatibilityGraph::from_vertices(vertices))
    }

    fn factors(&mut self, polynomial: &Polynomial) -> Result<Vec<Factor>, LinearReducibilityError> {
        symrs_core::check_cancelled()?;
        let polynomial = canonical(polynomial);
        if polynomial.variables().is_empty() {
            return Ok(Vec::new());
        }
        if let Some(factors) = self.cache.get(&polynomial) {
            return Ok(factors.clone());
        }
        let mut factors = self.factor(&polynomial)?;
        factors.sort_unstable();
        factors.dedup();
        self.cache.insert(polynomial, factors.clone());
        Ok(factors)
    }

    fn factor(&mut self, polynomial: &Polynomial) -> Result<Vec<Factor>, LinearReducibilityError> {
        if polynomial.term_count() == 1 {
            return Ok(polynomial.variables().iter().map(coordinate).collect());
        }
        if let Some(variable) = (0..polynomial.variables().len())
            .find(|&index| polynomial.terms().all(|(powers, _)| powers[index] <= 1))
        {
            return self.factor_affine(polynomial, &polynomial.variables()[variable]);
        }
        match factor_multivariate_polynomial_with_limits(polynomial, self.limits)? {
            MultivariateFactorizationOutcome::Complete(result) => Ok(result
                .factors()
                .iter()
                .map(|factor| Factor(Arc::new(factor.polynomial().clone())))
                .collect()),
            MultivariateFactorizationOutcome::ResourceExhausted(limit) => {
                // The general factorizer bounds the image before taking a
                // square-free decomposition. An exact split can shrink that image.
                if limit.resource == MultivariateFactorizationResource::ImageDegree
                    && let Some((gcd, quotient)) = split_with_derivative(polynomial)?
                {
                    let mut factors = self.factors(&gcd)?;
                    factors.extend(self.factors(&quotient)?);
                    return Ok(factors);
                }
                Err(LinearReducibilityError::FactorizationBudgetExhausted {
                    polynomial: Box::new(polynomial.clone()),
                    limit,
                })
            }
            MultivariateFactorizationOutcome::Zero => {
                unreachable!("factored canonical nonzero polynomial")
            }
        }
    }

    fn factor_affine(
        &mut self,
        polynomial: &Polynomial,
        variable: &Symbol,
    ) -> Result<Vec<Factor>, LinearReducibilityError> {
        let (constant, linear) = affine_coefficients(polynomial, variable);
        if constant.is_zero() {
            let mut factors = self.factors(&linear)?;
            factors.push(coordinate(variable));
            return Ok(factors);
        }
        // Gauss: after dividing out gcd(a, b), primitive a*x + b is irreducible.
        let integer = |p| CompactPoly::from_polynomial(p).0.primitive_part();
        let content = integer(&constant)
            .gcd_zp64(&integer(&linear))?
            .primitive_part();
        let content_polynomial = content.to_polynomial();
        if is_constant(&content_polynomial) {
            return Ok(vec![Factor(Arc::new(polynomial.clone()))]);
        }
        let primitive = integer(polynomial).div_exact(&content)?.ok_or(
            MultivariateFactorizationError::Invariant("affine content must divide polynomial"),
        )?;
        let mut factors = self.factors(&content_polynomial)?;
        factors.push(Factor(Arc::new(canonical(&primitive.to_polynomial()))));
        Ok(factors)
    }
}

fn split_with_derivative(
    polynomial: &Polynomial,
) -> Result<Option<(Polynomial, Polynomial)>, LinearReducibilityError> {
    // The first active variable always gives a nonzero partial derivative.
    let derivative = Polynomial {
        variables: polynomial.variables().to_vec(),
        terms: polynomial
            .terms()
            .filter(|(powers, _)| powers[0] != 0)
            .map(|(powers, coefficient)| {
                let mut derivative_powers: Box<[u32]> = powers.into();
                derivative_powers[0] -= 1;
                (
                    Monomial(derivative_powers),
                    coefficient * num_bigint::BigInt::from(powers[0]),
                )
            })
            .collect(),
    };
    let dividend = CompactPoly::from_polynomial(polynomial).0.primitive_part();
    let derivative = CompactPoly::from_polynomial(&derivative).0.primitive_part();
    let divisor = dividend.gcd_zp64(&derivative)?.primitive_part();
    let gcd = divisor.to_polynomial();
    if is_constant(&gcd) {
        return Ok(None);
    }
    let quotient =
        dividend
            .div_exact(&divisor)?
            .ok_or(MultivariateFactorizationError::Invariant(
                "partial derivative GCD must divide polynomial",
            ))?;
    Ok(Some((gcd, quotient.to_polynomial())))
}

fn is_constant(polynomial: &Polynomial) -> bool {
    polynomial
        .terms()
        .all(|(powers, _)| powers.iter().all(|&degree| degree == 0))
}

fn add_clique(edges: &mut BTreeSet<(Factor, Factor)>, factors: &BTreeSet<Factor>) {
    for (index, left) in factors.iter().enumerate() {
        for right in factors.iter().skip(index + 1) {
            edges.insert((left.clone(), right.clone()));
        }
    }
}

fn canonical(polynomial: &Polynomial) -> Polynomial {
    let Some(leading) = polynomial.terms.values().next_back() else {
        return Polynomial::zero();
    };
    let mut active = vec![false; polynomial.variables().len()];
    for (powers, _) in polynomial.terms() {
        for (used, &power) in active.iter_mut().zip(powers) {
            *used |= power != 0;
        }
    }
    let active = active
        .iter()
        .enumerate()
        .filter_map(|(i, &used)| used.then_some(i))
        .collect::<Vec<_>>();
    let variables = active
        .iter()
        .map(|&i| polynomial.variables()[i].clone())
        .collect();
    let terms = polynomial
        .terms()
        .map(|(powers, coefficient)| {
            (
                Monomial(active.iter().map(|&i| powers[i]).collect()),
                coefficient / leading,
            )
        })
        .collect();
    Polynomial { variables, terms }
}

fn coordinate(variable: &Symbol) -> Factor {
    Factor(Arc::new(Polynomial {
        variables: vec![variable.clone()],
        terms: BTreeMap::from([(Monomial(Box::new([1])), num_rational::BigRational::one())]),
    }))
}

fn affine_coefficients(polynomial: &Polynomial, variable: &Symbol) -> (Polynomial, Polynomial) {
    let Ok(index) = polynomial.variables().binary_search(variable) else {
        return (polynomial.clone(), Polynomial::zero());
    };
    let mut variables = polynomial.variables().to_vec();
    variables.remove(index);
    let mut terms = [BTreeMap::new(), BTreeMap::new()];
    for (powers, coefficient) in polynomial.terms() {
        let remaining = powers[..index]
            .iter()
            .chain(&powers[index + 1..])
            .copied()
            .collect();
        terms[powers[index] as usize].insert(Monomial(remaining), coefficient.clone());
    }
    let [constant, linear] = terms;
    (
        Polynomial {
            variables: variables.clone(),
            terms: constant,
        },
        Polynomial {
            variables,
            terms: linear,
        },
    )
}

fn subtract(left: Polynomial, mut right: Polynomial) -> Polynomial {
    for value in right.terms.values_mut() {
        *value = -&*value;
    }
    left.add(&right)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::Expr;

    #[test]
    fn shared_parent_without_a_triangle_does_not_make_an_edge() {
        let [a, b, c, x] = ["a", "b", "c", "x"].map(Expr::symbol);
        let input = [&a, &b, &c].map(|p| polynomial(Expr::add([x.clone(), p.clone()])));
        let options = LinearReducibilityOptions::default();
        let complete = CompatibilityGraph::complete(&input, &options).unwrap();
        let [f, _, h] = complete
            .vertices
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut path = complete.clone();
        assert!(path.edges.remove(&(f, h)));
        assert_eq!(path, complete.intersection(&path));

        let x = Symbol::new("x");
        let path = path.project(&x, &options).unwrap().unwrap();
        let triangle = complete.project(&x, &options).unwrap().unwrap();
        let ab = polynomial(Expr::add([a.clone(), neg(&b)]));
        let bc = polynomial(Expr::add([b.clone(), neg(&c)]));
        assert!(path.polynomials().any(|factor| factor == &ab));
        assert!(path.polynomials().any(|factor| factor == &bc));
        assert!(has_edge(&path, &ab, &polynomial(b)));
        assert!(!has_edge(&path, &ab, &bc));
        assert!(has_edge(&triangle, &ab, &bc));
    }

    #[test]
    fn content_and_primitive_part_are_canonical_distinct_factors() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let x_plus_y = Expr::add([x.clone(), y.clone()]);
        let y_plus_one = Expr::add([y.clone(), Expr::integer(1)]);
        let factored = polynomial(Expr::mul([
            Expr::integer(-2),
            x_plus_y.clone(),
            y_plus_one.clone(),
        ]));
        let redundant = polynomial(Expr::pow(y_plus_one.clone(), 2).unwrap());
        let graph = CompatibilityGraph::complete(
            &[factored, redundant],
            &LinearReducibilityOptions::default(),
        )
        .unwrap();
        assert_eq!(
            graph.polynomials().cloned().collect::<Vec<_>>(),
            [polynomial(x_plus_y), polynomial(y_plus_one)]
        );
        assert_eq!(graph.edges().len(), 1);
    }

    #[test]
    fn derivative_gcd_splits_powers_above_the_kronecker_degree_bound() {
        let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
        let sum = Expr::add([x, y, z]);
        let a = Expr::add([sum.clone(), Expr::integer(1)]);
        let b = Expr::add([sum, Expr::integer(2)]);
        let input = polynomial(Expr::mul([
            Expr::pow(a.clone(), 2).unwrap(),
            Expr::pow(b.clone(), 3).unwrap(),
        ]));
        let mut options = LinearReducibilityOptions::default();
        options.factorization_limits.max_image_degree = 4;
        assert!(matches!(
            factor_multivariate_polynomial_with_limits(&input, options.factorization_limits)
                .unwrap(),
            MultivariateFactorizationOutcome::ResourceExhausted(
                MultivariateFactorizationResourceLimit {
                    resource: MultivariateFactorizationResource::ImageDegree,
                    ..
                }
            )
        ));
        let graph = CompatibilityGraph::complete(&[input], &options).unwrap();
        assert_eq!(
            graph.polynomials().cloned().collect::<Vec<_>>(),
            [polynomial(a), polynomial(b)]
        );
    }

    #[test]
    fn distinct_factors_of_one_leading_coefficient_are_compatible() {
        let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
        let a = Expr::add([y, Expr::integer(1)]);
        let b = Expr::add([z, Expr::integer(1)]);
        let input = polynomial(Expr::add([
            Expr::mul([x, a.clone(), b.clone()]),
            Expr::integer(1),
        ]));
        let options = LinearReducibilityOptions::default();
        let reduced = CompatibilityGraph::complete(&[input], &options)
            .unwrap()
            .project(&Symbol::new("x"), &options)
            .unwrap()
            .unwrap();
        assert_eq!(reduced.polynomials().len(), 2);
        assert!(has_edge(&reduced, &polynomial(a), &polynomial(b)));
    }

    fn neg(expr: &Expr) -> Expr {
        Expr::mul([Expr::integer(-1), expr.clone()])
    }

    fn polynomial(expr: Expr) -> Polynomial {
        Polynomial::from_expr(&expr).unwrap()
    }

    fn has_edge(graph: &CompatibilityGraph, a: &Polynomial, b: &Polynomial) -> bool {
        graph
            .edges()
            .any(|(l, r)| (l == a && r == b) || (l == b && r == a))
    }
}
