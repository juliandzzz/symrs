//! Symbolic reduction of the full two-loop hyperbolic Laplacian.
//!
//! The graph `C_{a,b,c}` sums the product of three factors
//! `(Im(τ)/(π |p_j|²))^a_j` over `p_j ∈ Z + τ Z`, with each `p_j ≠ 0`
//! and `p_1 + p_2 + p_3 = 0`. We apply the momentum-conservation edge shifts
//! of D’Hoker and Duke, [*Fourier series of modular graph functions*](https://arxiv.org/abs/1708.07998),
//! equations (5.1)–(5.2). This calculation involves the full modular functions,
//! not a projection to the cusp.
//!
//! Degenerate edges are reduced formally: `C_{a,b,0} = E_a E_b - E_{a+b}`
//! and `C_{a,b,-1} = E_{a-1} E_b + E_a E_{b-1}`. Individual reductions
//! can involve the divergent `E_1`; assigning it a value or dropping it in
//! individual terms would not justify the full identities. We keep it as
//! a formal label until collecting like terms, where its coefficient cancels.

use std::collections::BTreeMap;

/// A supported two-loop modular graph, symmetric in its three edge exponents.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct TwoLoopGraph([i32; 3]);

impl TwoLoopGraph {
    /// Three propagators of exponent one.
    pub const C111: Self = Self([1, 1, 1]);

    /// Two propagators of exponent one and one of exponent two.
    pub const C211: Self = Self([1, 1, 2]);
}

/// Basis functions in the lattice Laplace reduction.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum LaplaceTerm {
    /// An ordinary two-loop graph function.
    Graph(TwoLoopGraph),
    /// A nonholomorphic Eisenstein series of the given weight.
    Eisenstein(i32),
    /// A product of two Eisenstein series, with weights in ascending order.
    EisensteinProduct(i32, i32),
}

/// Return the nonzero integer coefficients of `Δ graph` in the full modular-function basis.
///
/// Iteration is ordered by [`LaplaceTerm`]. The operator is
/// `Δ = 4 Im(τ)^2 ∂_τ ∂_{τ̄}`, in the same normalization as the cusp algebra.
pub fn laplace_reduction(graph: TwoLoopGraph) -> impl ExactSizeIterator<Item = (LaplaceTerm, i32)> {
    let [a, b, c] = graph.0;
    let diagonal = graph.0.into_iter().map(|edge| edge * (edge - 1)).sum();
    let mut terms = BTreeMap::from([(LaplaceTerm::Graph(graph), diagonal)]);
    for (a, b, c) in [(a, b, c), (a, c, b), (b, c, a)] {
        let shifts = [
            ([a - 1, b + 1, c], 1),
            ([a + 1, b - 1, c], 1),
            ([a + 1, b + 1, c - 2], 1),
            ([a, b + 1, c - 1], -2),
            ([a + 1, b, c - 1], -2),
        ];
        for (edges, coefficient) in shifts {
            add_reduced_graph(&mut terms, edges, a * b * coefficient);
        }
    }
    terms.retain(|_, coefficient| *coefficient != 0);
    terms.into_iter()
}

fn add_reduced_graph(
    terms: &mut BTreeMap<LaplaceTerm, i32>,
    mut edges: [i32; 3],
    coefficient: i32,
) {
    edges.sort_unstable();
    let term = match edges {
        [-1, a, b] => {
            *terms.entry(eisenstein_product(a - 1, b)).or_default() += coefficient;
            eisenstein_product(a, b - 1)
        }
        [0, a, b] => {
            *terms.entry(LaplaceTerm::Eisenstein(a + b)).or_default() -= coefficient;
            eisenstein_product(a, b)
        }
        _ => {
            debug_assert!(edges[0] > 0);
            LaplaceTerm::Graph(TwoLoopGraph(edges))
        }
    };
    *terms.entry(term).or_default() += coefficient;
}

fn eisenstein_product(a: i32, b: i32) -> LaplaceTerm {
    LaplaceTerm::EisensteinProduct(a.min(b), a.max(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn divergent_e1_survives_degenerate_reduction_until_terms_cancel() {
        let e1_e2 = LaplaceTerm::EisensteinProduct(1, 2);
        let mut terms = BTreeMap::new();
        add_reduced_graph(&mut terms, [2, 0, 1], -2);
        assert_eq!(
            terms,
            BTreeMap::from([(e1_e2, -2), (LaplaceTerm::Eisenstein(3), 2)])
        );
        add_reduced_graph(&mut terms, [2, 2, -1], 1);
        assert_eq!(
            terms,
            BTreeMap::from([(e1_e2, 0), (LaplaceTerm::Eisenstein(3), 2)])
        );
    }
}
