use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_algebra::Polynomial;
use symrs_core::{Expr, ExprView, Symbol};
use symrs_hep::hyperlog::algebra::{HyperlogExpr, HyperlogWord};
use symrs_hep::hyperlog::integrate::{
    IntegrationError, IntegrationOptions, RationalKernelError, integrate_parametric,
    integrate_zero_to_infinity,
};
use symrs_hep::hyperlog::kite::kite_period;
use symrs_hep::hyperlog::numeric::{Complex64, evaluate_real, polylog, zeta_real};
use symrs_hep::{ExternalLeg, FeynmanGraph, InternalEdge};

#[test]
fn repeated_poles_and_endpoint_powers_cancel_exactly() {
    let x = Expr::symbol("x");
    let u = sum([Expr::integer(1), x.clone()]);
    let log = Expr::apply("G", [Expr::integer(-1), x.clone()]);
    let integrands = [
        product([log.clone(), Expr::pow(u.clone(), -2).unwrap()]),
        product([
            sum([log, product([Expr::integer(-1), quotient(x.clone(), u)])]),
            Expr::pow(x.clone(), -2).unwrap(),
        ]),
    ];
    for integrand in integrands {
        let value = integrate_zero_to_infinity(
            &integrand,
            x.as_symbol().unwrap(),
            &IntegrationOptions::default(),
        )
        .unwrap();
        assert_eq!(value, Expr::integer(1));
    }
}

#[test]
fn endpoint_and_alphabet_errors_are_explicit() {
    let x = Expr::symbol("x");
    let var = x.as_symbol().unwrap();
    let options = IntegrationOptions::default();
    let integrate = |input: Expr| integrate_zero_to_infinity(&input, var, &options);
    let inv_x = Expr::pow(x.clone(), -1).unwrap();
    assert!(matches!(
        integrate(inv_x.clone()),
        Err(IntegrationError::Divergence {
            endpoint: "zero",
            power: 0,
            log_power: 1,
            ..
        })
    ));
    assert!(matches!(
        integrate(quotient(
            Expr::integer(1),
            sum([x.clone(), Expr::integer(1)])
        )),
        Err(IntegrationError::Divergence {
            endpoint: "infinity",
            ..
        })
    ));
    assert!(matches!(
        integrate(quotient(
            Expr::integer(1),
            sum([x.clone(), Expr::integer(-1)])
        )),
        Err(IntegrationError::InteriorPole(_))
    ));
    assert!(matches!(
        integrate(quotient(
            Expr::integer(1),
            sum([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(1)])
        )),
        Err(IntegrationError::Kernel(RationalKernelError::Nonlinear(_)))
    ));
    assert_eq!(
        integrate_zero_to_infinity(
            &inv_x,
            var,
            &IntegrationOptions {
                check_divergences: false
            }
        )
        .unwrap(),
        Expr::integer(0)
    );
}

#[test]
fn bubble_gauge_and_ordered_massive_triangle() {
    let bubble = FeynmanGraph::bubble([Expr::integer(0), Expr::integer(1)], Expr::integer(-2));
    let bubble = bubble.symanzik(|_| Expr::integer(0)).unwrap();
    let integrand = quotient(
        Expr::integer(1),
        product([bubble.u().to_expr(), bubble.f().to_expr()]),
    );
    let variables = bubble.parameters().cloned().collect::<Vec<_>>();
    let exact_bubble =
        integrate_parametric(&integrand, &variables, &IntegrationOptions::default()).unwrap();
    assert_eq!(
        exact_bubble,
        product([
            Expr::rational(1, 2).unwrap(),
            Expr::apply("Log", [Expr::integer(3)])
        ]),
    );

    let mut triangle = FeynmanGraph::new();
    let [a, b, c] = std::array::from_fn(|_| triangle.add_vertex());
    for (from, to, m2) in [(a, b, 0), (b, c, 1), (c, a, 1)] {
        triangle
            .add_internal_edge(InternalEdge::new(from, to, Expr::integer(m2)))
            .unwrap();
    }
    for (vertex, name, p2) in [
        (a, "p1", Expr::integer(0)),
        (b, "p2", Expr::integer(0)),
        (c, "p3", Expr::rational(-1, 2).unwrap()),
    ] {
        triangle
            .attach_external_leg(ExternalLeg::new(vertex, name, p2))
            .unwrap();
    }
    let triangle = triangle.symanzik(|_| Expr::integer(0)).unwrap();
    let integrand = quotient(
        Expr::integer(1),
        product([triangle.u().to_expr(), triangle.f().to_expr()]),
    );
    let variables = triangle.parameters().cloned().collect::<Vec<_>>();
    let exact_triangle =
        integrate_parametric(&integrand, &variables, &IntegrationOptions::default()).unwrap();
    // After x1 integration this is 2∫ ln[(y+2)(y+1/2)/(y+1)^2] dy/y.
    assert_near(real(&exact_triangle), 2.0 * 2_f64.ln().powi(2), 1e-11);
}

#[test]
fn moving_dilogarithm_rebases_from_its_finite_limit() {
    let x = Expr::symbol("x");
    let u = sum([Expr::integer(1), x.clone()]);
    let moving = HyperlogWord::new([Expr::integer(0), product([Expr::integer(-1), u.clone()])]);
    let mut expression = HyperlogExpr::new();
    expression
        .add_term(moving, Expr::pow(u, -2).unwrap())
        .unwrap();
    let expr = expression.to_formal_expr(&Expr::integer(1));
    let exact = integrate_zero_to_infinity(
        &expr,
        x.as_symbol().unwrap(),
        &IntegrationOptions::default(),
    )
    .unwrap();
    assert_near(
        real(&exact),
        std::f64::consts::PI.powi(2) / 12.0 - 2.0 * 2_f64.ln() + 1.0,
        1e-11,
    );
}

#[test]
fn cheng_wu_projection_integrates_three_ordered_parameters() {
    let variables = ["w", "x", "y", "z"].map(Symbol::new);
    let u = sum(variables.clone().map(|name| Expr::symbol(name.name())));
    let integrand = Expr::pow(u, -4).unwrap();
    let result =
        integrate_parametric(&integrand, &variables, &IntegrationOptions::default()).unwrap();
    assert_eq!(result, Expr::rational(1, 6).unwrap());
}

#[test]
fn kite_normalization_and_massive_period_match_independent_quadrature() {
    let zero = rational(0, 1);
    let one = rational(1, 1);
    let two = rational(2, 1);
    let three = rational(3, 1);
    let massless = FeynmanGraph::massive_kite(Expr::integer(0), Expr::integer(-2));
    let mut massive = FeynmanGraph::new();
    let [a, b, c, d] = std::array::from_fn(|_| massive.add_vertex());
    for (from, to, m2) in [(a, b, 1), (b, c, 3), (c, d, 0), (d, a, 0), (b, d, 0)] {
        massive
            .add_internal_edge(InternalEdge::new(from, to, Expr::integer(m2)))
            .unwrap();
    }
    for (vertex, name) in [(a, "p1"), (c, "p2")] {
        massive
            .attach_external_leg(ExternalLeg::new(vertex, name, Expr::integer(-2)))
            .unwrap();
    }
    check_gaussian_polynomials(&massless, [0, 0]);
    check_gaussian_polynomials(&massive, [1, 3]);

    let massless = kite_period(&two, [&zero, &zero]).unwrap();
    assert_eq!(
        massless,
        product([Expr::integer(3), Expr::apply("Zeta", [Expr::integer(3)])])
    );
    assert_near(real(&massless), schwinger_quadrature(0.0, 0.0, 2.0), 1e-10);
    let exact = kite_period(&two, [&one, &three]).unwrap();
    assert_near(real(&exact), schwinger_quadrature(1.0, 3.0, 2.0), 1e-10);
    // Independent two-dimensional Schwinger quadrature with x2=1.
    assert_near(real(&exact), 1.069_892_251_674_597, 1e-10);
    for (first, second, a, b) in [(&one, &one, 1.0, 1.0), (&zero, &three, 0.0, 3.0)] {
        let exact = kite_period(&two, [first, second]).unwrap();
        assert_near(real(&exact), schwinger_quadrature(a, b, 2.0), 1e-10);
    }
}

fn check_gaussian_polynomials(graph: &FeynmanGraph, masses_squared: [i64; 2]) {
    let polys = graph.symanzik(|_| Expr::integer(0)).unwrap();
    let vars: Vec<_> = polys
        .parameters()
        .map(|name| Expr::symbol(name.name()))
        .collect();
    let [a, b, c, d, e] = &vars[..] else {
        panic!("expected five Schwinger parameters")
    };
    let top = sum([a.clone(), d.clone(), e.clone()]);
    let bottom = sum([b.clone(), c.clone(), e.clone()]);
    let u = sum([
        product([top.clone(), bottom.clone()]),
        product([Expr::integer(-1), e.clone(), e.clone()]),
    ]);
    let quad = sum([
        product([d.clone(), bottom, d.clone()]),
        product([Expr::integer(2), e.clone(), d.clone(), c.clone()]),
        product([c.clone(), top, c.clone()]),
    ]);
    let mass = sum([
        product([Expr::integer(masses_squared[0]), a.clone()]),
        product([Expr::integer(masses_squared[1]), b.clone()]),
    ]);
    let f = sum([
        product([u.clone(), mass]),
        product([Expr::integer(2), u.clone(), sum([d.clone(), c.clone()])]),
        product([Expr::integer(-2), quad]),
    ]);
    assert_eq!(polys.u(), &Polynomial::from_expr(&u).unwrap());
    assert_eq!(polys.f(), &Polynomial::from_expr(&f).unwrap());
}

fn schwinger_quadrature(a: f64, b: f64, rho: f64) -> f64 {
    // Cheng–Wu x2=1. Integrate the linear factors in x3, then use
    // x4/(q+x4) as the integration coordinate for the remaining logarithms.
    let nodes = (-90..=90)
        .map(|k| {
            let u = f64::from(k) * 0.05;
            let half_pi = std::f64::consts::FRAC_PI_2;
            let x = (half_pi * u.sinh()).exp();
            (x, 0.05 * half_pi * u.cosh() * x)
        })
        .collect::<Vec<_>>();
    let mut total = 0.0;
    for &(x1, w1) in &nodes {
        for &(x5, w5) in &nodes {
            let mass = a * x1 + b;
            let q = x1 * x5 + x5 + x1;
            let p = rho * (x5 * (1.0 + x1) + x1);
            let logarithms = log_moment(1.0 + x5, 1.0)
                + log_moment(rho * (1.0 + x1) + mass, (p + mass * (x1 + x5)) / q)
                - log_moment(1.0, (x1 + x5) / q)
                - log_moment(p + mass * (1.0 + x5), mass);
            total += w1 * w5 * logarithms / (rho * q);
        }
    }
    total
}

fn log_moment(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        return a.ln();
    }
    let ratio = (a - b) / b;
    a.ln()
        + if ratio == 0.0 {
            1.0
        } else if ratio.abs() < 0.5 {
            ratio.ln_1p() / ratio
        } else {
            (a.ln() - b.ln()) / ratio
        }
}

fn sum<const N: usize>(terms: [Expr; N]) -> Expr {
    Expr::add(terms)
}

fn product<const N: usize>(factors: [Expr; N]) -> Expr {
    Expr::mul(factors)
}

fn quotient(numerator: Expr, denominator: Expr) -> Expr {
    product([numerator, Expr::pow(denominator, -1).unwrap()])
}

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn assert_near(value: f64, expected: f64, tolerance: f64) {
    assert!(
        (value - expected).abs() < tolerance,
        "got {value:.16}, expected {expected:.16}, error {:.2e}",
        (value - expected).abs()
    );
}

fn real(expression: &Expr) -> f64 {
    match expression.view() {
        ExprView::Rational(r) => r.to_f64().unwrap(),
        ExprView::Symbol(symbol) if symbol.name() == "Pi" => std::f64::consts::PI,
        ExprView::Add(terms) => terms.iter().map(real).sum(),
        ExprView::Mul(factors) => factors.iter().map(real).product(),
        ExprView::Pow { base, exponent } => real(base).powi(exponent.to_i32().unwrap()),
        ExprView::Function { function, args } => match (function.name(), args) {
            ("Pi", []) => std::f64::consts::PI,
            ("Log", [arg]) => real(arg).ln(),
            ("PolyLog", [order, arg]) => {
                polylog(
                    order.as_rational().unwrap().to_u32().unwrap(),
                    Complex64::from_real(real(arg)),
                )
                .unwrap()
                .value
                .re
            }
            ("Zeta", [order]) => zeta_real(real(order)).unwrap().value.re,
            ("G", _) => {
                let (point, letters) = args.split_last().unwrap();
                let letters = letters.iter().map(real).collect::<Vec<_>>();
                let estimate = evaluate_real(&letters, real(point))
                    .unwrap_or_else(|error| panic!("{expression}: {error}"));
                assert!(estimate.value.im.abs() < 1e-12);
                estimate.value.re
            }
            _ => panic!("cannot evaluate {expression}"),
        },
        _ => panic!("cannot evaluate {expression}"),
    }
}
