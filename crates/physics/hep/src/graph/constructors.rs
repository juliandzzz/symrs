//! Predefined benchmark graph constructors.

use symrs_core::Expr;

use super::{ExternalLeg, FeynmanGraph, InternalEdge, VertexId};

impl FeynmanGraph {
    /// One-loop vacuum tadpole with the given internal mass squared.
    pub fn tadpole(mass_squared: Expr) -> Self {
        Self::benchmark(1, [(0, 0, mass_squared)], [])
    }

    pub fn bubble(masses_squared: [Expr; 2], external_invariant: Expr) -> Self {
        let [first, second] = masses_squared;
        Self::benchmark(
            2,
            [(1, 0, first), (0, 1, second)],
            [(0, external_invariant.clone()), (1, external_invariant)],
        )
    }

    pub fn massless_bubble(external_invariant: Expr) -> Self {
        Self::equal_mass_bubble(Expr::integer(0), external_invariant)
    }

    pub fn equal_mass_bubble(mass_squared: Expr, external_invariant: Expr) -> Self {
        Self::bubble([mass_squared.clone(), mass_squared], external_invariant)
    }

    /// Internal lines and legs `p2`, `p3` are massless; `p1^2 = off_shell`.
    pub fn massless_triangle(off_shell: Expr) -> Self {
        Self::benchmark(
            3,
            massless_edges([(0, 1), (1, 2), (2, 0)]),
            [(1, off_shell), (2, Expr::integer(0)), (0, Expr::integer(0))],
        )
    }

    /// One-loop box with external legs in cyclic order `p3,p1,p2,p4`.
    pub fn massless_box() -> Self {
        Self::benchmark(
            4,
            massless_edges([(0, 1), (1, 2), (2, 3), (3, 0)]),
            massless_legs([1, 2, 0, 3]),
        )
    }

    /// One-loop box with four equal internal masses and massless external legs.
    /// It has four spanning trees.
    pub fn massive_box(mass_squared: Expr) -> Self {
        let ends = [(0, 1), (1, 2), (2, 3), (3, 0)];
        Self::benchmark(
            4,
            ends.map(|(from, to)| (from, to, mass_squared.clone())),
            massless_legs([1, 2, 0, 3]),
        )
    }

    /// Two-loop triangle ladder: a theta graph with path lengths 1, 2, and 3.
    ///
    /// The direct rung joins the two degree-3 vertices. `p1` attaches to the
    /// internal vertex of the upper 2-edge path with `p1^2 = off_shell`; `p2`
    /// and `p3` attach masslessly to the two internal vertices of the lower
    /// 3-edge path. All internal lines are massless.
    /// The theta graph has 11 spanning trees.
    pub fn massless_planar_triangle(off_shell: Expr) -> Self {
        let ends = [(0, 1), (0, 2), (2, 1), (0, 3), (3, 4), (4, 1)];
        Self::benchmark(
            5,
            massless_edges(ends),
            [(2, off_shell), (3, Expr::integer(0)), (4, Expr::integer(0))],
        )
    }

    /// Two-loop sunrise (sunset) with independent internal mass-squared labels.
    ///
    /// Accepts unequal masses; [`Self::massive_sunrise`] is the equal-mass
    /// specialization. Both external legs carry the declared squared
    /// momentum `external_invariant`.
    pub fn sunrise(masses_squared: [Expr; 3], external_invariant: Expr) -> Self {
        let [first, second, third] = masses_squared;
        Self::benchmark(
            2,
            [(1, 0, first), (1, 0, second), (0, 1, third)],
            [(0, external_invariant.clone()), (1, external_invariant)],
        )
    }

    pub fn massless_sunrise(external_invariant: Expr) -> Self {
        Self::massive_sunrise(Expr::integer(0), external_invariant)
    }

    /// Equal-mass sunrise (also called a sunset).
    pub fn massive_sunrise(mass_squared: Expr, external_invariant: Expr) -> Self {
        Self::sunrise(
            [mass_squared.clone(), mass_squared.clone(), mass_squared],
            external_invariant,
        )
    }

    /// Equal-mass kite: the diagonal joins the two vertices without external legs.
    pub fn massive_kite(mass_squared: Expr, external_invariant: Expr) -> Self {
        let ends = [(0, 1), (1, 2), (2, 3), (3, 0), (1, 3)];
        Self::benchmark(
            4,
            ends.map(|(from, to)| (from, to, mass_squared.clone())),
            [(0, external_invariant.clone()), (2, external_invariant)],
        )
    }

    /// Two massless boxes sharing an edge, with legs in cyclic order `p1,p3,p4,p2`.
    pub fn planar_double_box() -> Self {
        let ends = [(0, 1), (1, 2), (2, 5), (5, 4), (4, 3), (3, 0), (1, 4)];
        Self::benchmark(6, massless_edges(ends), massless_legs([0, 3, 2, 5]))
    }

    /// Two-loop crossed double box with massless lines and legs.
    ///
    /// The internal theta graph with path lengths 2, 2, and 3 is abstractly
    /// planar; the "crossed" (or non-planar) name fixes the external-leg
    /// ordering used for four-point amplitudes. It has 16 spanning trees.
    /// Legs `p1` and `p2` attach to the two 2-edge paths; the 3-edge path
    /// carries `p3` and `p4` in the crossed ordering.
    pub fn crossed_double_box() -> Self {
        let ends = [(0, 2), (0, 3), (0, 4), (4, 5), (5, 1), (2, 1), (3, 1)];
        Self::benchmark(6, massless_edges(ends), massless_legs([2, 3, 5, 4]))
    }
    fn benchmark(
        count: usize,
        edges: impl IntoIterator<Item = (usize, usize, Expr)>,
        legs: impl IntoIterator<Item = (usize, Expr)>,
    ) -> Self {
        let mut graph = Self::new();
        for _ in 0..count {
            graph.add_vertex();
        }
        for (from, to, mass) in edges {
            graph
                .add_internal_edge(InternalEdge::new(
                    VertexId::from_index(from),
                    VertexId::from_index(to),
                    mass,
                ))
                .expect("benchmark edge endpoints exist");
        }
        for (index, (vertex, mass)) in legs.into_iter().enumerate() {
            graph
                .attach_external_leg(ExternalLeg::new(
                    VertexId::from_index(vertex),
                    format!("p{}", index + 1),
                    mass,
                ))
                .expect("benchmark external leg is valid");
        }
        graph
    }
}

fn massless_edges<const N: usize>(ends: [(usize, usize); N]) -> [(usize, usize, Expr); N] {
    ends.map(|(from, to)| (from, to, Expr::integer(0)))
}

fn massless_legs<const N: usize>(vertices: [usize; N]) -> [(usize, Expr); N] {
    vertices.map(|vertex| (vertex, Expr::integer(0)))
}
