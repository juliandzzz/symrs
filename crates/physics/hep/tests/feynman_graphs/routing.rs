use symrs_core::Expr;
use symrs_hep::ibp::ScalarProduct;
use symrs_hep::{FeynmanGraph, GraphError, IbpSystem, IntegralFamily, SeedBounds};

use super::support::*;
#[test]
fn bubble_routing_reproduces_ibp_family_and_master() {
    let graph = FeynmanGraph::massless_bubble(sym("s"));
    let routing = graph.route_momenta().unwrap();
    assert_eq!(routing.external_momenta().collect::<Vec<_>>(), ["p1"]);
    assert_eq!(
        routing
            .edges()
            .map(|edge| (edge.loop_coefficients(), edge.external_coefficients()))
            .collect::<Vec<_>>(),
        [(&[1][..], &[0][..]), (&[1][..], &[1][..])]
    );
    let mut builder = IntegralFamily::builder(1, vec![vec![rf(&sym("s"))]]);
    for line in routing.to_propagators().unwrap() {
        builder = builder.base_propagator(line);
    }
    let family = builder.build().unwrap();
    let expected = IntegralFamily::massless_bubble(rf(&sym("s"))).unwrap();
    for product in [
        ScalarProduct::loop_loop(0, 0),
        ScalarProduct::loop_external(0, 0),
    ] {
        assert_eq!(
            family.scalar_product_expansion(product),
            expected.scalar_product_expansion(product)
        );
    }
    let master = family.integral(&[1, 1]).unwrap();
    let target = family.integral(&[2, 1]).unwrap();
    let system = IbpSystem::generate(
        &family,
        std::slice::from_ref(&target),
        SeedBounds::new(2, 0),
    )
    .unwrap();
    let reduced = system.reduce_direct(std::slice::from_ref(&target)).unwrap();
    assert_eq!(reduced.masters, std::slice::from_ref(&master));
    let coefficient = rf(&product([
        Expr::add([Expr::integer(3), neg(sym("d"))]),
        Expr::pow(sym("s"), -1).unwrap(),
    ]));
    assert!(
        reduced.solutions[&target][&master]
            .sub(&coefficient)
            .unwrap()
            .is_zero()
    );
}

#[test]
fn sunrise_routing_reproduces_ibp_family_and_master() {
    let scale = Expr::rational(7, 5).unwrap();
    let graph = FeynmanGraph::massless_sunrise(scale.clone());
    let routing = graph.route_momenta().unwrap();
    assert!(graph.conserves_momentum(&routing));
    let mut builder = IntegralFamily::builder(2, vec![vec![rf(&scale)]]);
    for line in routing.to_propagators().unwrap() {
        builder = builder.base_propagator(line);
    }
    let irreducibles = [
        ScalarProduct::loop_loop(0, 1),
        ScalarProduct::loop_external(0, 0),
    ];
    for sector in 1..0b111 {
        builder = builder.zero_sector(sector);
    }
    for sp in irreducibles {
        builder = builder.base_scalar_product(sp);
    }
    let family = builder.build().unwrap();
    let expected = IntegralFamily::massless_sunrise(rf(&scale)).unwrap();
    for sp in irreducibles.into_iter().chain([
        ScalarProduct::loop_loop(0, 0),
        ScalarProduct::loop_loop(1, 1),
        ScalarProduct::loop_external(1, 0),
    ]) {
        assert_eq!(
            family.scalar_product_expansion(sp),
            expected.scalar_product_expansion(sp)
        );
    }
    let master = family.integral(&[1, 1, 1, 0, 0]).unwrap();
    let target = family.integral(&[2, 1, 1, 0, 0]).unwrap();
    let system = IbpSystem::generate(
        &family,
        std::slice::from_ref(&target),
        SeedBounds::new(2, 1),
    )
    .unwrap();
    let reduced = system
        .reduce_modular(std::slice::from_ref(&target), &Default::default(), 3)
        .unwrap();
    assert_eq!(reduced.masters, std::slice::from_ref(&master));
    let d = sym("d");
    let denominator = product([scale, Expr::add([d.clone(), Expr::integer(-4)])]);
    let coefficient = rf(&neg(product([
        Expr::add([d.clone(), Expr::integer(-3)]),
        Expr::add([product([Expr::integer(3), d]), Expr::integer(-8)]),
        Expr::pow(denominator, -1).unwrap(),
    ])));
    assert!(
        reduced.solutions[&target][&master]
            .sub(&coefficient)
            .unwrap()
            .is_zero()
    );
}

#[test]
fn conversion_rejects_non_rational_ibp_masses_and_parameter_aliases() {
    let graph = FeynmanGraph::tadpole(Expr::apply("sin", [sym("m")]));
    assert!(matches!(
        graph.route_momenta().unwrap().to_propagators(),
        Err(GraphError::PropagatorMass { edge: 0, .. })
    ));
    assert!(matches!(
        graph.symanzik(no_multi_leg),
        Err(GraphError::Polynomial(_))
    ));
    assert!(matches!(
        FeynmanGraph::tadpole(sym("x1")).symanzik(no_multi_leg),
        Err(GraphError::ParameterCollision(_))
    ));
}
