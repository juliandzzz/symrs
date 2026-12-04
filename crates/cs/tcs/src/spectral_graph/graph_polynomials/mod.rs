//! Exact unweighted invariants of an undirected edge multiset.
//!
//! Every edge occurrence in [`WeightedGraph`] is used independently of its
//! weight, including edges of zero or negative weight. Parallel edges remain
//! distinct. The treatment of self-loops depends on the invariant.

use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{Monomial, Polynomial, UniPolynomial};
use symrs_core::Symbol;

use super::WeightedGraph;
use crate::{TcsError, TcsLimits};

/// Computes the Tutte polynomial in the ordered ambient ring `Q[x, y]`.
///
/// Uses memoized deletion–contraction, with an `x` factor for a bridge, a `y`
/// factor for a loop, and a product over connected components.
///
/// # Errors
/// Returns [`TcsError::LimitExceeded`] when the state or work budget is exceeded
/// or when the edge count cannot be represented in polynomial exponents.
pub fn tutte_polynomial(graph: &WeightedGraph, limits: TcsLimits) -> Result<Polynomial, TcsError> {
    let mut budget = Budget::new(limits);
    let minor = Minor::from_graph(graph, &mut budget)?;
    tutte_minor(minor, &mut budget)
}

/// Computes the polynomial counting proper vertex colorings with `q` colors.
///
/// A loop makes the result zero. Otherwise the result is
/// `(-1)^rank q^components T(1-q, 0)`, with `rank = |V| - components`.
///
/// # Errors
/// Returns [`TcsError::LimitExceeded`] when the graph or polynomial computations
/// exceed the state, work, or representation limits.
pub fn chromatic_polynomial(
    graph: &WeightedGraph,
    limits: TcsLimits,
) -> Result<UniPolynomial, TcsError> {
    let mut budget = Budget::new(limits);
    budget.charge(graph.edges().len())?;
    if graph.edges().iter().any(|&(u, v, _)| u == v) {
        return Ok(UniPolynomial::zero());
    }
    let minor = Minor::from_graph(graph, &mut budget)?;
    let components = minor.component_count(&mut budget)?;
    let rank = minor.order - components;
    let tutte = tutte_minor(minor, &mut budget)?;
    let coefficients = project(&tutte, rank, |x, y| (y == 0).then_some(x), &mut budget)?;
    at_one_minus_variable(
        coefficients,
        components,
        !rank.is_multiple_of(2),
        &mut budget,
    )
}

/// Computes the polynomial counting nowhere-zero flows over a finite abelian
/// group of order `q`, independently of the chosen edge orientations.
///
/// Its value is `(-1)^nullity T(0, 1-q)`, where
/// `nullity = |E| - (|V| - components)`. A bridge makes the result zero;
/// each loop multiplies the count by `q-1`.
///
/// # Errors
/// Returns [`TcsError::LimitExceeded`] when the graph or polynomial computations
/// exceed the state, work, or representation limits.
pub fn flow_polynomial(
    graph: &WeightedGraph,
    limits: TcsLimits,
) -> Result<UniPolynomial, TcsError> {
    let mut budget = Budget::new(limits);
    let minor = Minor::from_graph(graph, &mut budget)?;
    let rank = minor.order - minor.component_count(&mut budget)?;
    let nullity = minor.edges.len() - rank;
    let tutte = tutte_minor(minor, &mut budget)?;
    let coefficients = project(&tutte, nullity, |x, y| (x == 0).then_some(y), &mut budget)?;
    at_one_minus_variable(coefficients, 0, !nullity.is_multiple_of(2), &mut budget)
}

/// Computes the probability that the retained edges connect all vertices when
/// each edge is independently retained with the same probability `p`.
///
/// Loops cannot affect connectivity. A disconnected graph has reliability zero;
/// graphs with zero or one vertex have reliability one.
///
/// # Errors
/// Returns [`TcsError::LimitExceeded`] when the graph or polynomial computations
/// exceed the state, work, or representation limits.
pub fn all_terminal_reliability_polynomial(
    graph: &WeightedGraph,
    limits: TcsLimits,
) -> Result<UniPolynomial, TcsError> {
    if graph.order() <= 1 {
        return Ok(UniPolynomial::one());
    }
    let mut budget = Budget::new(limits);
    let mut minor = Minor::from_graph(graph, &mut budget)?;
    budget.charge(minor.edges.len())?;
    minor.edges.retain(|(u, v)| u != v);
    if minor.component_count(&mut budget)? != 1 {
        return Ok(UniPolynomial::zero());
    }
    let rank = minor.order - 1;
    let nullity = minor.edges.len() - rank;
    let tutte = tutte_minor(minor, &mut budget)?;
    // For connected G, R(p) = p^rank sum_j [y^j]T(1,y) (1-p)^(nullity-j).
    let coefficients = project(&tutte, nullity, |_, y| Some(nullity - y), &mut budget)?;
    at_one_minus_variable(coefficients, rank, false, &mut budget)
}

/// Computes `sum_k (-1)^k m_k x^(|V|-2k)`, where `m_k` counts size-`k` matchings.
///
/// Loops are not eligible for matchings; each parallel edge is a distinct
/// choice. Isolated vertices still contribute to `|V|`.
///
/// # Errors
/// Returns [`TcsError::LimitExceeded`] when matching enumeration or allocation
/// exceeds the state, work, or representation limits.
pub fn matching_polynomial(
    graph: &WeightedGraph,
    limits: TcsLimits,
) -> Result<UniPolynomial, TcsError> {
    let mut budget = Budget::new(limits);
    let minor = Minor::from_graph(graph, &mut budget)?;
    let order = minor.order;
    let width = size(order.checked_add(1))?;
    budget.allocate::<BigRational>(width)?;
    let counts = matching_counts(&minor, &mut budget)?;
    let mut coefficients = vec![BigRational::zero(); width];
    for (k, count) in counts.into_iter().enumerate() {
        let coefficient = if k.is_multiple_of(2) { count } else { -count };
        coefficients[order - 2 * k] = BigRational::from_integer(coefficient);
    }
    Ok(UniPolynomial::from_coefficients(coefficients))
}

fn tutte_minor(minor: Minor, budget: &mut Budget) -> Result<Polynomial, TcsError> {
    // Every minor has at most as many edges, bounding every Tutte exponent.
    u32::try_from(minor.edges.len()).map_err(|_| TcsError::LimitExceeded("Tutte exponents"))?;
    let root = Rc::new(minor);
    let mut memo = HashMap::new();
    // Child minors have fewer edges, or fewer vertices after stripping isolates.
    let mut stack = vec![(Rc::clone(&root), None)];
    while let Some((minor, pending)) = stack.pop() {
        let (rule, visited_children) = match pending {
            None => {
                budget.charge(minor.edges.len())?;
                if memo.contains_key(&minor) {
                    continue;
                }
                budget.visit()?;
                (minor.reduce(budget)?, 0)
            }
            Some(pending) => pending,
        };
        if let Some(child) = rule.children().get(visited_children).cloned() {
            stack.push((minor, Some((rule, visited_children + 1))));
            stack.push((child, None));
        } else {
            let polynomial = rule.evaluate(&memo, budget)?;
            budget.charge(minor.edges.len())?;
            memo.insert(minor, polynomial);
        }
    }
    budget.charge(root.edges.len())?;
    Ok(memo
        .remove(&root)
        .expect("the root minor has been evaluated"))
}

enum Reduction {
    Monomial(u32, u32),
    TimesMonomial(Rc<Minor>, u32, u32),
    Sum([Rc<Minor>; 2]),
    Product(Vec<Rc<Minor>>),
}

impl Reduction {
    fn children(&self) -> &[Rc<Minor>] {
        match self {
            Self::Monomial(..) => &[],
            Self::TimesMonomial(child, ..) => std::slice::from_ref(child),
            Self::Sum(children) => children,
            Self::Product(children) => children,
        }
    }

    fn evaluate(
        self,
        memo: &HashMap<Rc<Minor>, Polynomial>,
        budget: &mut Budget,
    ) -> Result<Polynomial, TcsError> {
        for child in self.children() {
            budget.charge(child.edges.len())?;
        }
        match self {
            Self::Monomial(x, y) => Ok(tutte_monomial(x, y)),
            Self::TimesMonomial(child, x, y) => {
                multiply(&memo[&child], &tutte_monomial(x, y), budget)
            }
            Self::Sum([delete, contract]) => {
                let (delete, contract) = (&memo[&delete], &memo[&contract]);
                budget.charge(delete.term_count())?;
                budget.charge(contract.term_count())?;
                Ok(delete.add(contract))
            }
            Self::Product(children) => children
                .iter()
                .try_fold(tutte_monomial(0, 0), |acc, child| {
                    multiply(&acc, &memo[child], budget)
                }),
        }
    }
}

fn tutte_monomial(x: u32, y: u32) -> Polynomial {
    Polynomial {
        variables: vec![Symbol::new("x"), Symbol::new("y")],
        terms: BTreeMap::from([(Monomial(Box::new([x, y])), BigRational::one())]),
    }
}

fn multiply(
    left: &Polynomial,
    right: &Polynomial,
    budget: &mut Budget,
) -> Result<Polynomial, TcsError> {
    budget.charge_product(left.term_count(), right.term_count())?;
    left.mul(right)
        .map_err(|_| TcsError::LimitExceeded("Tutte exponents"))
}

fn project(
    tutte: &Polynomial,
    max_degree: usize,
    target: impl Fn(usize, usize) -> Option<usize>,
    budget: &mut Budget,
) -> Result<Vec<BigRational>, TcsError> {
    let width = size(max_degree.checked_add(1))?;
    budget.allocate::<BigRational>(width)?;
    budget.charge(tutte.term_count())?;
    let mut coefficients = vec![BigRational::zero(); width];
    for (exponents, coefficient) in tutte.terms() {
        if let Some(degree) = target(exponents[0] as usize, exponents[1] as usize) {
            coefficients[degree] += coefficient;
        }
    }
    Ok(coefficients)
}

fn at_one_minus_variable(
    coefficients: Vec<BigRational>,
    shift: usize,
    negate: bool,
    budget: &mut Budget,
) -> Result<UniPolynomial, TcsError> {
    let base = UniPolynomial::from_coefficients([BigRational::one(), -BigRational::one()]);
    let mut result = UniPolynomial::zero();
    for coefficient in coefficients.into_iter().rev().skip_while(Zero::is_zero) {
        let width = size(result.coefficients().len().checked_add(1))?;
        budget.charge_product(3, width)?;
        result = result.mul(&base).add(&UniPolynomial::constant(coefficient));
    }
    if result.is_zero() {
        return Ok(result);
    }
    let width = size(shift.checked_add(result.coefficients().len()))?;
    budget.allocate::<BigRational>(width)?;
    Ok(UniPolynomial::from_coefficients(
        std::iter::repeat_n(BigRational::zero(), shift).chain(result.coefficients().iter().map(
            |c| {
                if negate { -c } else { c.clone() }
            },
        )),
    ))
}

fn matching_counts(minor: &Minor, budget: &mut Budget) -> Result<Vec<BigInt>, TcsError> {
    budget.allocate::<(usize, usize, usize)>(minor.edges.len())?;
    let edges: Vec<_> = minor
        .edges
        .chunk_by(|a, b| a == b)
        .filter_map(|parallel| {
            let (u, v) = parallel[0];
            (u != v).then_some((u, v, parallel.len()))
        })
        .collect();
    let width = (minor.order / 2).min(edges.len()) + 1;
    budget.allocate::<BigInt>(width)?;
    budget.allocate::<bool>(minor.order)?;
    budget.visit()?;
    let mut counts = vec![BigInt::zero(); width];
    counts[0] = BigInt::one();
    let mut used = vec![false; minor.order];
    let mut chosen: Vec<(usize, BigInt)> = Vec::new();
    let mut next = 0;
    // Visit each set of disjoint endpoint pairs in increasing edge-index order.
    loop {
        let Some(&(u, v, multiplicity)) = edges.get(next) else {
            let Some((previous, _)) = chosen.pop() else {
                break;
            };
            let (u, v, _) = edges[previous];
            used[u] = false;
            used[v] = false;
            next = previous + 1;
            continue;
        };
        budget.charge(1)?;
        if !used[u] && !used[v] {
            budget.visit()?;
            let weight = match chosen.last() {
                None => BigInt::from(multiplicity),
                Some((_, parent)) => parent * BigInt::from(multiplicity),
            };
            used[u] = true;
            used[v] = true;
            counts[chosen.len() + 1] += &weight;
            chosen.push((next, weight));
        }
        next += 1;
    }
    Ok(counts)
}

#[derive(Eq, Hash, PartialEq)]
struct Minor {
    order: usize,
    edges: Vec<(usize, usize)>,
}

impl Minor {
    fn from_graph(graph: &WeightedGraph, budget: &mut Budget) -> Result<Self, TcsError> {
        budget.sort(graph.edges().len())?;
        let mut edges: Vec<_> = graph
            .edges()
            .iter()
            .map(|&(u, v, _)| (u.min(v), u.max(v)))
            .collect();
        edges.sort_unstable();
        Ok(Self {
            order: graph.order(),
            edges,
        })
    }

    fn component_count(&self, budget: &mut Budget) -> Result<usize, TcsError> {
        if self.edges.is_empty() {
            return Ok(self.order);
        }
        let mut components = Components::new(self.order, budget)?;
        budget.charge(self.edges.len())?;
        for &(u, v) in &self.edges {
            components.join(u, v);
        }
        Ok(components.count)
    }

    fn reduce(&self, budget: &mut Budget) -> Result<Reduction, TcsError> {
        let Some((&(u, v), tail)) = self.edges.split_first() else {
            return Ok(Reduction::Monomial(0, 0));
        };
        budget.charge(self.edges.len())?;
        let loops = self.edges.iter().filter(|(a, b)| a == b).count();
        if loops != 0 {
            budget.charge(self.edges.len())?;
            let nonloops = self.edges.iter().copied().filter(|(a, b)| a != b).collect();
            let child = Rc::new(Self {
                order: self.order,
                edges: nonloops,
            });
            return Ok(Reduction::TimesMonomial(child, 0, loops as u32));
        }
        let mut components = Components::new(self.order, budget)?;
        budget.charge(tail.len())?;
        for &(a, b) in tail {
            components.join(a, b);
        }
        let bridge = components.join(u, v);
        if components.count > 1 {
            return Ok(Reduction::Product(self.split(components, budget)?));
        }
        if self.edges.len() == self.order - 1 {
            return Ok(Reduction::Monomial(self.edges.len() as u32, 0));
        }
        let contract = Rc::new(self.contract_first(u, v, tail, budget)?);
        if bridge {
            Ok(Reduction::TimesMonomial(contract, 1, 0))
        } else {
            budget.charge(tail.len())?;
            let delete = Rc::new(Self {
                order: self.order,
                edges: tail.to_vec(),
            });
            Ok(Reduction::Sum([delete, contract]))
        }
    }

    fn split(
        &self,
        mut components: Components,
        budget: &mut Budget,
    ) -> Result<Vec<Rc<Self>>, TcsError> {
        budget.allocate::<Self>(self.order)?;
        budget.allocate::<(usize, usize)>(self.order)?;
        budget.charge(self.edges.len())?;
        let mut parts: Vec<_> = (0..self.order)
            .map(|_| Self {
                order: 0,
                edges: Vec::new(),
            })
            .collect();
        let labels: Vec<_> = (0..self.order)
            .map(|vertex| {
                let root = components.root(vertex);
                let local = parts[root].order;
                parts[root].order += 1;
                (root, local)
            })
            .collect();
        for &(u, v) in &self.edges {
            let (root, a) = labels[u];
            parts[root].edges.push((a, labels[v].1));
        }
        Ok(parts
            .into_iter()
            .filter(|part| !part.edges.is_empty())
            .map(Rc::new)
            .collect())
    }

    fn contract_first(
        &self,
        u: usize,
        v: usize,
        tail: &[(usize, usize)],
        budget: &mut Budget,
    ) -> Result<Self, TcsError> {
        budget.sort(tail.len())?;
        let identify = |vertex| {
            if vertex == v {
                u
            } else {
                vertex - usize::from(vertex > v)
            }
        };
        let mut edges: Vec<_> = tail
            .iter()
            .map(|&(a, b)| {
                let (a, b) = (identify(a), identify(b));
                (a.min(b), a.max(b))
            })
            .collect();
        edges.sort_unstable();
        Ok(Self {
            order: self.order - 1,
            edges,
        })
    }
}

struct Components {
    parent: Vec<usize>,
    sizes: Vec<usize>,
    count: usize,
}

impl Components {
    fn new(order: usize, budget: &mut Budget) -> Result<Self, TcsError> {
        budget.allocate::<usize>(order)?;
        budget.allocate::<usize>(order)?;
        Ok(Self {
            parent: (0..order).collect(),
            sizes: vec![1; order],
            count: order,
        })
    }

    fn join(&mut self, u: usize, v: usize) -> bool {
        let (mut a, mut b) = (self.root(u), self.root(v));
        if a == b {
            return false;
        }
        if self.sizes[a] < self.sizes[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.parent[b] = a;
        self.sizes[a] += self.sizes[b];
        self.count -= 1;
        true
    }

    fn root(&mut self, mut vertex: usize) -> usize {
        while self.parent[vertex] != vertex {
            self.parent[vertex] = self.parent[self.parent[vertex]];
            vertex = self.parent[vertex];
        }
        vertex
    }
}

struct Budget {
    limits: TcsLimits,
    states: usize,
    work: usize,
}

impl Budget {
    fn new(limits: TcsLimits) -> Self {
        Self {
            limits,
            states: 0,
            work: 0,
        }
    }

    fn visit(&mut self) -> Result<(), TcsError> {
        self.states = size(self.states.checked_add(1))?;
        self.limits.require_states(self.states)
    }

    fn charge(&mut self, work: usize) -> Result<(), TcsError> {
        self.work = size(self.work.checked_add(work))?;
        self.limits.require_work(self.work)
    }

    fn charge_product(&mut self, a: usize, b: usize) -> Result<(), TcsError> {
        self.charge(size(a.checked_mul(b))?)
    }

    fn allocate<T>(&mut self, len: usize) -> Result<(), TcsError> {
        let bytes = size(len.checked_mul(std::mem::size_of::<T>()))?;
        if bytes > isize::MAX as usize {
            return Err(TcsError::LimitExceeded("graph polynomial allocation"));
        }
        self.charge(len)
    }

    fn sort(&mut self, len: usize) -> Result<(), TcsError> {
        self.charge_product(len, len.max(1).ilog2() as usize + 1)
    }
}

fn size(value: Option<usize>) -> Result<usize, TcsError> {
    value.ok_or(TcsError::LimitExceeded("graph polynomial size"))
}

#[cfg(test)]
mod tests;
