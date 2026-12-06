use symrs_core::{Expr, Symbol};
use symrs_hep::{FeynmanGraph, InternalEdge};

use super::support::*;

#[test]
fn closed_form_symanzik_for_one_loop_topologies() {
    let [a, b, c, d] = parameters();
    let [s, t, m, n] = ["s", "t", "m2", "n2"].map(sym);
    let tadpole = FeynmanGraph::tadpole(m.clone())
        .symanzik(no_multi_leg)
        .unwrap();
    assert_poly(tadpole.u(), a.clone());
    assert_poly(tadpole.f(), product([m.clone(), a.clone(), a.clone()]));

    let bubble = FeynmanGraph::bubble([m.clone(), n.clone()], s.clone())
        .symanzik(no_multi_leg)
        .unwrap();
    let ub = Expr::add([a.clone(), b.clone()]);
    assert_poly(bubble.u(), ub.clone());
    assert_poly(
        bubble.f(),
        Expr::add([
            neg(product([s.clone(), a.clone(), b.clone()])),
            product([
                ub,
                Expr::add([product([m, a.clone()]), product([n, b.clone()])]),
            ]),
        ]),
    );

    let triangle = FeynmanGraph::massless_triangle(s.clone())
        .symanzik(no_multi_leg)
        .unwrap();
    assert_poly(triangle.u(), Expr::add([a.clone(), b.clone(), c.clone()]));
    assert_poly(
        triangle.f(),
        neg(product([s.clone(), a.clone(), b.clone()])),
    );

    let box_graph = FeynmanGraph::massless_box()
        .symanzik(four_point_square)
        .unwrap();
    assert_poly(
        box_graph.u(),
        Expr::add([a.clone(), b.clone(), c.clone(), d.clone()]),
    );
    assert_poly(
        box_graph.f(),
        neg(Expr::add([product([s, a, c]), product([t, b, d])])),
    );
    assert_eq!(
        box_graph.parameters().map(Symbol::name).collect::<Vec<_>>(),
        ["x1", "x2", "x3", "x4"]
    );
}

#[test]
fn closed_form_symanzik_for_sunrise_and_kite() {
    let [a, b, c, d, e] = parameters();
    let (s, m) = (sym("s"), sym("m2"));
    let us = Expr::add([
        product([a.clone(), b.clone()]),
        product([b.clone(), c.clone()]),
        product([c.clone(), a.clone()]),
    ]);
    let f0 = neg(product([s.clone(), a.clone(), b.clone(), c.clone()]));
    let sunrise = FeynmanGraph::massless_sunrise(s.clone())
        .symanzik(no_multi_leg)
        .unwrap();
    assert_poly(sunrise.u(), us.clone());
    assert_poly(sunrise.f(), f0.clone());
    let massive = FeynmanGraph::massive_sunrise(m.clone(), s.clone())
        .symanzik(no_multi_leg)
        .unwrap();
    assert_poly(
        massive.f(),
        Expr::add([
            f0,
            product([m.clone(), us, Expr::add([a.clone(), b.clone(), c.clone()])]),
        ]),
    );

    let kite = FeynmanGraph::massive_kite(m.clone(), s.clone())
        .symanzik(no_multi_leg)
        .unwrap();
    let top = Expr::add([a.clone(), d.clone()]);
    let bottom = Expr::add([b.clone(), c.clone()]);
    let paths = product([top.clone(), bottom.clone()]);
    let uk = Expr::add([
        paths.clone(),
        product([e.clone(), Expr::add([top.clone(), bottom.clone()])]),
    ]);
    assert_poly(kite.u(), uk.clone());
    assert_eq!(kite.u().term_count(), 8);
    let at_upper = Expr::add([a.clone(), b.clone()]);
    let at_lower = Expr::add([c.clone(), d.clone()]);
    let fk = neg(product([
        s,
        Expr::add([
            product([e.clone(), at_upper.clone(), at_lower.clone()]),
            product([c, d, at_upper]),
            product([a, b, at_lower]),
        ]),
    ]));
    assert_poly(
        kite.f(),
        Expr::add([fk, product([m, uk, Expr::add([top, bottom, e])])]),
    );
}

#[test]
fn closed_form_symanzik_for_planar_double_box() {
    let [a, b, c, d, e, f, g] = parameters();
    let left = Expr::add([a.clone(), e.clone(), f.clone()]);
    let right = Expr::add([b.clone(), c.clone(), d.clone()]);
    let u = Expr::add([
        product([left.clone(), right.clone()]),
        product([g.clone(), Expr::add([left.clone(), right.clone()])]),
    ]);
    let s_channel = Expr::add([
        product([b.clone(), d.clone(), Expr::add([left, g.clone()])]),
        product([a.clone(), e.clone(), Expr::add([right, g.clone()])]),
        product([g.clone(), Expr::add([product([b, e]), product([a, d])])]),
    ]);
    let f_poly = neg(Expr::add([
        product([sym("s"), s_channel]),
        product([sym("t"), c, f, g]),
    ]));
    let double_box = FeynmanGraph::planar_double_box()
        .symanzik(four_point_square)
        .unwrap();
    assert_poly(double_box.u(), u);
    assert_eq!(double_box.u().term_count(), 15);
    assert_poly(double_box.f(), f_poly);
}

#[test]
fn scalelessness_requires_nonzero_homogeneity_weight() {
    let s = sym("s");
    for (graph, expected) in [
        (FeynmanGraph::tadpole(z()), true),
        (FeynmanGraph::tadpole(sym("m2")), false),
        (FeynmanGraph::massless_bubble(z()), true),
        (FeynmanGraph::massless_bubble(s.clone()), false),
        (FeynmanGraph::massless_sunrise(z()), true),
        (FeynmanGraph::massless_sunrise(s.clone()), false),
        (simple_graph(2, &[]), true),
    ] {
        assert_eq!(
            graph.symanzik(no_multi_leg).unwrap().is_scaleless(),
            expected
        );
    }

    // The bridge is invisible in U and F. Scaling only its parameter does
    // not rescale U+F and cannot be mistaken for a nonzero common weight.
    let mut bridge = FeynmanGraph::massless_bubble(s);
    let a = bridge.vertices().next().unwrap();
    let b = bridge.add_vertex();
    bridge
        .add_internal_edge(InternalEdge::new(a, b, z()))
        .unwrap();
    assert!(!bridge.symanzik(no_multi_leg).unwrap().is_scaleless());

    // Both polynomials are nonzero, but a massless loop can be rescaled
    // to nonzero weight. More than 64 parameters also exercises wide support.
    let mut vacuum = FeynmanGraph::tadpole(sym("m2"));
    let v = vacuum.vertices().next().unwrap();
    for _ in 1..70 {
        vacuum
            .add_internal_edge(InternalEdge::new(v, v, z()))
            .unwrap();
    }
    let polynomials = vacuum.symanzik(no_multi_leg).unwrap();
    assert_eq!(polynomials.parameters().len(), 70);
    assert!(!polynomials.u().is_zero());
    assert!(!polynomials.f().is_zero());
    assert!(polynomials.is_scaleless());
}

#[test]
fn crossed_double_box_matches_non_planar_symanzik_fixture() {
    let [a, b, c, d, e, f, g] = parameters();
    let [s, t, u] = ["s", "t", "u"].map(sym);
    let graph = FeynmanGraph::crossed_double_box();
    let polynomials = graph.symanzik(four_point_square).unwrap();
    assert_poly(
        polynomials.u(),
        Expr::add([
            product([
                Expr::add([a.clone(), f.clone()]),
                Expr::add([b.clone(), g.clone()]),
            ]),
            product([
                Expr::add([c.clone(), d.clone(), e.clone()]),
                Expr::add([a.clone(), b.clone(), f.clone(), g.clone()]),
            ]),
        ]),
    );
    assert_eq!(polynomials.u().term_count(), 16);
    assert_tree_count(polynomials.u(), 16);
    assert_poly(
        polynomials.f(),
        neg(Expr::add([
            product([t, a.clone(), d.clone(), g.clone()]),
            product([u, b.clone(), d.clone(), f.clone()]),
            product([s.clone(), a.clone(), b.clone(), e.clone()]),
            product([s.clone(), c.clone(), f.clone(), g.clone()]),
            product([s, c, e, Expr::add([a, b, f, g])]),
        ])),
    );
    assert_homogeneous(polynomials.u(), 2);
    assert_homogeneous(polynomials.f(), 3);
    assert_eq!(graph.symmetry_factor(), 1);
}

#[test]
fn massless_planar_triangle_has_triangle_ladder_symanzik() {
    let [a, b, c, d, e, f] = parameters();
    let off_shell = sym("off_shell");
    let graph = FeynmanGraph::massless_planar_triangle(off_shell.clone());
    let polynomials = graph.symanzik(no_multi_leg).unwrap();
    assert_poly(
        polynomials.u(),
        Expr::add([
            product([
                a.clone(),
                Expr::add([b.clone(), c.clone(), d.clone(), e.clone(), f.clone()]),
            ]),
            product([
                Expr::add([b.clone(), c.clone()]),
                Expr::add([d.clone(), e.clone(), f.clone()]),
            ]),
        ]),
    );
    assert_eq!(polynomials.u().term_count(), 11);
    assert_tree_count(polynomials.u(), 11);
    assert_poly(
        polynomials.f(),
        neg(product([
            off_shell,
            Expr::add([
                product([a.clone(), b.clone(), c.clone()]),
                product([a.clone(), b.clone(), f.clone()]),
                product([a.clone(), c.clone(), d.clone()]),
                product([a.clone(), d.clone(), f.clone()]),
                product([b.clone(), c.clone(), d.clone()]),
                product([b.clone(), c.clone(), e.clone()]),
                product([b.clone(), c.clone(), f.clone()]),
                product([b.clone(), d.clone(), f.clone()]),
                product([c.clone(), d.clone(), f.clone()]),
            ]),
        ])),
    );
    assert_homogeneous(polynomials.u(), 2);
    assert_homogeneous(polynomials.f(), 3);
    assert_eq!(graph.symmetry_factor(), 1);
}

#[test]
fn massive_box_symanzik_matches_equal_mass_box() {
    let [a, b, c, d] = parameters();
    let (mass, s, t) = (sym("m2"), sym("s"), sym("t"));
    let graph = FeynmanGraph::massive_box(mass.clone());
    let polynomials = graph.symanzik(four_point_square).unwrap();
    let u = Expr::add([a.clone(), b.clone(), c.clone(), d.clone()]);
    assert_poly(polynomials.u(), u.clone());
    assert_eq!(polynomials.u().term_count(), 4);
    assert_tree_count(polynomials.u(), 4);
    assert_poly(
        polynomials.f(),
        Expr::add([
            product([mass, u.clone(), u]),
            neg(product([s, a.clone(), c.clone()])),
            neg(product([t, b, d])),
        ]),
    );
    assert_homogeneous(polynomials.u(), 1);
    assert_homogeneous(polynomials.f(), 2);
    assert_eq!(graph.symmetry_factor(), 1);
}

#[test]
fn unequal_mass_sunrise_uses_existing_triple_mass_api() {
    let [a, b, c] = parameters();
    let [m1, m2, m3] = ["m1", "m2", "m3"].map(sym);
    let s = sym("s");
    let graph = FeynmanGraph::sunrise([m1.clone(), m2.clone(), m3.clone()], s.clone());
    assert_eq!(
        graph
            .internal_edges()
            .map(|(_, edge)| edge.mass_squared().clone())
            .collect::<Vec<_>>(),
        [m1.clone(), m2.clone(), m3.clone()],
    );
    let polynomials = graph.symanzik(no_multi_leg).unwrap();
    let u = Expr::add([
        product([a.clone(), b.clone()]),
        product([b.clone(), c.clone()]),
        product([c.clone(), a.clone()]),
    ]);
    assert_poly(polynomials.u(), u.clone());
    assert_eq!(polynomials.u().term_count(), 3);
    assert_tree_count(polynomials.u(), 3);
    assert_poly(
        polynomials.f(),
        Expr::add([
            product([
                u,
                Expr::add([
                    product([m1, a.clone()]),
                    product([m2, b.clone()]),
                    product([m3, c.clone()]),
                ]),
            ]),
            neg(product([s, a, b, c])),
        ]),
    );
    assert_homogeneous(polynomials.u(), 2);
    assert_homogeneous(polynomials.f(), 3);
    assert_eq!(graph.symmetry_factor(), 1);
}
