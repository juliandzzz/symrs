use std::time::Instant;

use symrs::{
    DomainCondition, Expr, ParseMode, ParseOptions, RationalFunction, Symbol, parse_expr_with,
};
use symrs_diffgeom::{Chart, Curvature, MetricTensor, Signature};

#[test]
fn static_weyl_bilinears_reproduce_quartics_in_five_to_seven_dimensions() {
    // Coefficients of (M/r^(d-1))^4 in Z:Z, X:X, X×X, X×Y, Y:Y and Y×Y.
    for (d, expected) in [
        (5, [1344, 1440, 720, 24, 888, 360]),
        (6, [17100, 21480, 10740, 480, 10545, 4755]),
        (7, [118080, 162720, 81360, 3960, 68760, 33480]),
    ] {
        let metric = tangherlini(d);
        let w = metric.curvature().unwrap().weyl().unwrap();
        let start = Instant::now();
        let w1 = w.raise_index(0, &metric).unwrap();
        let w2 = w1.raise_index(1, &metric).unwrap();
        let w02 = w1.raise_index(2, &metric).unwrap();
        let w3 = w2.raise_index(2, &metric).unwrap();
        let w4 = w3.raise_index(3, &metric).unwrap();
        let raises = start.elapsed();

        // Raising original slot 2 moves it before the remaining lower slots in w02.
        let start = Instant::now();
        let x = w.contract_with(&w2, &[(0, 0), (1, 1)]).unwrap();
        let y = w.contract_with(&w02, &[(0, 0), (2, 1)]).unwrap();
        let z = w.contract_with(&w3, &[(0, 0), (1, 1), (2, 2)]).unwrap();
        let xu = w2.contract_with(&w4, &[(2, 0), (3, 1)]).unwrap();
        let yu = w02.contract_with(&w4, &[(2, 0), (3, 2)]).unwrap();
        let zu = w1.contract_with(&w4, &[(1, 1), (2, 2), (3, 3)]).unwrap();
        eprintln!(
            "{d}D: five raises {raises:?}, six joins {:?}",
            start.elapsed()
        );

        let full = &[(0, 0), (1, 1), (2, 2), (3, 3)];
        let cross = &[(0, 0), (1, 2), (2, 1), (3, 3)];
        let quartics = [
            z.contract_with(&zu, &[(0, 0), (1, 1)]),
            x.contract_with(&xu, full),
            x.contract_with(&xu, cross),
            x.contract_with(&yu, cross),
            y.contract_with(&yu, full),
            y.contract_with(&yu, cross),
        ];
        for (result, coefficient) in quartics.into_iter().zip(expected) {
            let scalar = result.unwrap();
            let value = scalar.component(&[]).unwrap();
            let target = expr(&format!("{coefficient}*M^4/r^{}", 4 * (d - 1)));
            assert_eq!(
                RationalFunction::from_expr_algebraic(value).unwrap(),
                RationalFunction::from_expr_algebraic(&target).unwrap(),
                "{d}D: expected {target}"
            );
            assert!(!value.domain_conditions().is_empty());
        }
    }
}

#[test]
fn boulware_deser_curvature_matches_the_sectional_curvatures() {
    let lapse = expr("1+r^2/(4*a)*(1-(1+8*a*M/r^4+4*a*L/3)^(1/2))");
    let metric = spherical(5, lapse);
    let curvature = metric.curvature().unwrap();
    let [scalar, square, k, gb] = curvature_invariants(&metric, &curvature);
    let trace = expr("a") * &gb + 3 * &scalar - expr("10*L");
    assert!(cancel(&trace).is_zero());

    // Trade M for the branch coordinate S. Compare in Q(S,r,a,L), independently
    // of radical simplification. Sectional curvatures are -f''/2, -f'/(2r), (1-f)/r².
    let m = expr("(S^2-1-4*a*L/3)/(8*a)");
    let h = expr("(S-1)/(4*a)");
    let q = &h - expr("2/S") * &m;
    let p = &h + expr("2/S") * &m - expr("32*a/S^3") * &m * &m;
    let squared = |x: Expr| Expr::pow(x, 2).unwrap();
    let expected = [
        2 * (&p + 6 * &q + 3 * &h),
        2 * squared(&p + 3 * &q) + 12 * squared(&q + &h),
        4 * (squared(p.clone()) + 6 * squared(q.clone()) + 3 * squared(h.clone())),
        24 * (2 * squared(q.clone()) + h * (p + 2 * q)),
    ];
    for (actual, expected) in [scalar, square, k, gb].iter().zip(expected) {
        let mut branch = std::collections::HashMap::from([(expr("M"), expr("r^4") * &m)]);
        for node in actual.subexprs() {
            if let symrs::ExprView::RationalPow { base, exponent } = node.view() {
                assert_eq!(exponent.denom(), &2.into());
                assert_eq!(
                    RationalFunction::from_expr_algebraic(base).unwrap(),
                    RationalFunction::from_expr_algebraic(&expr("1+8*a*M/r^4+4*a*L/3")).unwrap()
                );
                branch.insert(
                    node.clone(),
                    Expr::pow(expr("S"), exponent.numer().clone()).unwrap(),
                );
            }
        }
        let rational = symrs::substitute(actual, &branch).unwrap();
        assert_eq!(
            RationalFunction::from_expr_algebraic(&rational).unwrap(),
            RationalFunction::from_expr_algebraic(&expected).unwrap()
        );
    }
}

#[test]
fn boulware_deser_nested_radicand_matches_distributed_geometry() {
    compare_nested_geometry("alpha");
}

#[test]
fn boulware_deser_additive_coupling_matches_distributed_geometry() {
    compare_nested_geometry("a+b");
}

#[test]
fn boulware_deser_product_coupling_matches_distributed_geometry() {
    compare_nested_geometry("(a+b)*(c+d)");
}

fn compare_nested_geometry(coupling: &str) {
    let alpha = expr(coupling);
    let nested = expr(&format!("1+4*({coupling})*(2*M/r^4+Lambda/6)"));
    let distributed = symrs::expand(&nested).unwrap();
    assert_ne!(
        nested.without_conditions(),
        distributed.without_conditions()
    );
    assert_eq!(
        boulware_deser_geometry(&alpha, nested),
        boulware_deser_geometry(&alpha, distributed)
    );
}

fn boulware_deser_geometry(alpha: &Expr, radicand: Expr) -> [Expr; 7] {
    let chart = Chart::new(["t", "r", "theta", "phi", "psi"].map(Symbol::new).into()).unwrap();
    let root =
        Expr::pow_rational(radicand, num_rational::BigRational::new(1.into(), 2.into())).unwrap();
    let lapse = 1 + (expr("r^2") * (1 - root)).div(&(2 * alpha)).unwrap();
    let diagonal = [
        -lapse.clone(),
        Expr::pow(lapse, -1).unwrap(),
        expr("r^2"),
        expr("r^2*sin[theta]^2"),
        expr("r^2*sin[theta]^2*sin[phi]^2"),
    ];
    let mut rows = vec![vec![Expr::integer(0); 5]; 5];
    for (i, entry) in diagonal.into_iter().enumerate() {
        rows[i][i] = entry;
    }
    let metric = MetricTensor::new(chart, rows).unwrap();
    for guard in DomainCondition::canonical_nonzero(&(alpha * expr("r"))) {
        assert!(metric.domain_conditions().contains(&guard));
    }
    let connection = metric.connection().unwrap();
    let curvature = connection.curvature().unwrap();
    let weyl = curvature.weyl().unwrap();
    let [scalar, square, k, gb] = curvature_invariants(&metric, &curvature);
    let trace = alpha * &gb + 6 * &scalar - expr("20*Lambda");
    assert!(cancel(&trace).is_zero());
    [
        connection
            .christoffel_second()
            .component(&[1, 0, 0])
            .unwrap()
            .without_conditions(),
        curvature
            .riemann()
            .component(&[0, 1, 0, 1])
            .unwrap()
            .without_conditions(),
        weyl.component(&[0, 1, 0, 1]).unwrap().without_conditions(),
        scalar,
        square,
        k,
        gb,
    ]
}

fn curvature_invariants(metric: &MetricTensor, curvature: &Curvature) -> [Expr; 4] {
    let scalar = curvature.ricci_scalar().without_conditions();
    let ricci = curvature.ricci();
    let up = ricci
        .raise_index(0, metric)
        .unwrap()
        .raise_index(1, metric)
        .unwrap();
    let square = ricci
        .contract_with(&up, &[(0, 0), (1, 1)])
        .unwrap()
        .component(&[])
        .unwrap()
        .without_conditions();
    let k = curvature.kretschmann().unwrap().without_conditions();
    let gb = Expr::pow(scalar.clone(), 2).unwrap() - 4 * &square + &k;
    [scalar, square, k, cancel(&gb)]
}

fn cancel(value: &Expr) -> Expr {
    let opts = symrs::math::simplify::BridgeOptions {
        quadratic_radicals: true,
        preserve_conditions: false,
        ..Default::default()
    };
    symrs::math::simplify::together_expr(value, opts).unwrap()
}

fn tangherlini(d: usize) -> MetricTensor {
    spherical(
        d,
        expr(&format!("1-M/r^{}-2*L*r^2/{}", d - 3, (d - 1) * (d - 2))),
    )
}

fn spherical(d: usize, f: Expr) -> MetricTensor {
    let angles = &["x", "y", "z", "v"][..d - 3];
    let axes = ["t", "r"]
        .into_iter()
        .chain(angles.iter().copied())
        .chain(["phi"]);
    let chart = Chart::new(axes.map(Symbol::new).collect()).unwrap();

    let mut diagonal = vec![
        Expr::mul([Expr::integer(-1), f.clone()]),
        Expr::pow(f, -1).unwrap(),
    ];
    let mut radius_squared = expr("r^2");
    for angle in angles {
        let weight = expr(&format!("1-{angle}^2"));
        diagonal.push(Expr::mul([
            radius_squared.clone(),
            Expr::pow(weight.clone(), -1).unwrap(),
        ]));
        radius_squared = Expr::mul([radius_squared, weight]);
    }
    diagonal.push(radius_squared);
    let mut rows = vec![vec![Expr::integer(0); d]; d];
    for (i, entry) in diagonal.into_iter().enumerate() {
        rows[i][i] = entry;
    }
    MetricTensor::with_signature(chart, rows, Signature::new(d - 1, 1)).unwrap()
}

fn expr(s: &str) -> Expr {
    parse_expr_with(
        s,
        ParseOptions::new().with_mode(ParseMode::MathematicaRealRationalPowers),
    )
    .unwrap()
}
