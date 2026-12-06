use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::{Polynomial, RationalFunction};
use symrs_core::{Expr, Symbol};
use symrs_hep::{ExternalLeg, FeynmanGraph, InternalEdge};

pub(crate) fn build_topology(
    vertex_count: usize,
    edges: &[(usize, usize, Expr)],
    legs: &[(usize, &str, Expr)],
    vertex_permutation: &[usize],
) -> FeynmanGraph {
    assert_eq!(vertex_permutation.len(), vertex_count);
    let mut graph = FeynmanGraph::new();
    let vertices = (0..vertex_count)
        .map(|_| graph.add_vertex())
        .collect::<Vec<_>>();
    let at = |vertex: usize| vertices[vertex_permutation[vertex]];
    for (index, (from, to, mass)) in edges.iter().enumerate() {
        let (from, to) = (at(*from), at(*to));
        let edge = if index % 2 == 0 {
            InternalEdge::new(from, to, mass.clone())
        } else {
            InternalEdge::new(to, from, mass.clone())
        };
        graph.add_internal_edge(edge).unwrap();
    }
    for (vertex, label, mass) in legs.iter().rev() {
        graph
            .attach_external_leg(ExternalLeg::new(at(*vertex), *label, mass.clone()))
            .unwrap();
    }
    graph
}

pub(crate) fn assert_relabel_invariance(
    original: FeynmanGraph,
    relabeled: FeynmanGraph,
    cut: fn(&[&ExternalLeg]) -> Expr,
) {
    assert!(original.is_isomorphic(&relabeled));
    assert_eq!(original.symmetry_factor(), relabeled.symmetry_factor());
    let expected = original.symanzik(cut).unwrap();
    let actual = relabeled.symanzik(cut).unwrap();
    assert_poly(actual.u(), expected.u().to_expr());
    assert_poly(actual.f(), expected.f().to_expr());
    assert_eq!(
        actual.parameters().map(Symbol::name).collect::<Vec<_>>(),
        expected.parameters().map(Symbol::name).collect::<Vec<_>>(),
    );
}

pub(crate) fn assert_homogeneous(polynomial: &Polynomial, degree: u32) {
    let parameter_indices = polynomial
        .variables()
        .iter()
        .enumerate()
        .filter(|(_, symbol)| is_schwinger_parameter(symbol))
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    assert!(!parameter_indices.is_empty());
    for (exponents, coefficient) in polynomial.terms() {
        let total = parameter_indices
            .iter()
            .map(|&index| exponents[index])
            .sum::<u32>();
        assert_eq!(
            total, degree,
            "monomial {exponents:?} has weight {total}, expected {degree} (coefficient {coefficient})"
        );
    }
}

pub(crate) fn is_schwinger_parameter(symbol: &Symbol) -> bool {
    symbol.name().strip_prefix('x').is_some_and(|suffix| {
        !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit())
    })
}

pub(crate) fn assert_tree_count(polynomial: &Polynomial, expected: u64) {
    let values = polynomial
        .variables()
        .iter()
        .map(|symbol| (symbol.clone(), BigInt::from(1)))
        .collect::<HashMap<_, _>>();
    assert_eq!(
        polynomial.evaluate(&values).unwrap(),
        BigRational::from_integer(expected.into())
    );
}

pub(crate) fn simple_graph(count: usize, edges: &[(usize, usize)]) -> FeynmanGraph {
    let mut graph = FeynmanGraph::new();
    let vertices: Vec<_> = (0..count).map(|_| graph.add_vertex()).collect();
    for &(u, v) in edges {
        graph
            .add_internal_edge(InternalEdge::new(vertices[u], vertices[v], z()))
            .unwrap();
    }
    graph
}

pub(crate) fn no_multi_leg(_: &[&ExternalLeg]) -> Expr {
    panic!("no multi-leg cut invariant needed in this graph")
}

pub(crate) fn four_point_square(legs: &[&ExternalLeg]) -> Expr {
    let [a, b] = legs else {
        panic!("expected a pair of legs")
    };
    sym(match (a.momentum_name(), b.momentum_name()) {
        ("p1", "p2") => "s",
        ("p1", "p3") => "t",
        ("p1", "p4") => "u",
        unexpected => panic!("unexpected pair: {unexpected:?}"),
    })
}

pub(crate) fn z() -> Expr {
    Expr::integer(0)
}
pub(crate) fn sym(name: &str) -> Expr {
    Expr::symbol(name)
}
pub(crate) fn product<const N: usize>(factors: [Expr; N]) -> Expr {
    Expr::mul(factors)
}
pub(crate) fn neg(expr: Expr) -> Expr {
    product([Expr::integer(-1), expr])
}
pub(crate) fn parameters<const N: usize>() -> [Expr; N] {
    std::array::from_fn(|i| sym(&format!("x{}", i + 1)))
}
pub(crate) fn rf(expr: &Expr) -> RationalFunction {
    RationalFunction::from_expr_algebraic(expr).unwrap()
}
pub(crate) fn assert_poly(actual: &Polynomial, expected: Expr) {
    let expected = Polynomial::from_expr(&expected).unwrap();
    assert_eq!(actual.to_expr(), expected.to_expr());
}
