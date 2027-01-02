use num_rational::BigRational;
use num_traits::One;
use symrs_core::Expr;

use super::*;

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn fibration<A: Into<RF>>(
    x: &Expr,
    y: &Expr,
    factors: Vec<(Expr, A)>,
) -> (CoupledTwist2D, GaussManinFibration) {
    let symbol = |e: &Expr| Polynomial::from_expr(e).unwrap().variables()[0].clone();
    let factors = factors
        .into_iter()
        .map(|(p, a)| (Polynomial::from_expr(&p).unwrap(), a))
        .collect();
    let twist = CoupledTwist2D::new(symbol(x), symbol(y), factors).unwrap();
    let engine = GaussManinFibration::new(&twist).unwrap();
    (twist, engine)
}

fn rf(e: &Expr) -> RF {
    RF::from_expr_algebraic(e).unwrap()
}

fn ratio(numerator: &Expr, denominator: &Expr) -> RF {
    rf(numerator).div(&rf(denominator)).unwrap()
}
#[test]
fn general_fibration_reproduces_product_and_moving_beta() {
    let x = Expr::from(Symbol::new("x"));
    let y = Expr::from(Symbol::new("y"));
    let one = Expr::from(1);
    let two = Expr::from(2);
    let dy = &y - &two;
    let (_, product) = fibration(
        &x,
        &y,
        vec![
            (x.clone(), q(1, 2)),
            (&x - &one, q(1, 3)),
            (y.clone(), q(1, 2)),
            (&y - &one, q(1, 3)),
        ],
    );
    let beta = ratio(&one, &(&x * (&x - &one) * &y * (&y - &one)));
    assert_eq!(product.fiber_rank(), 1);
    assert_eq!(
        product.intersection_number(&beta, &beta).unwrap(),
        RF::from(q(25, 1))
    );
    let (_, moving) = fibration(
        &x,
        &y,
        vec![
            (x.clone(), q(1, 2)),
            (&x - &dy, q(1, 3)),
            (y.clone(), q(1, 7)),
            (&y - &one, q(1, 5)),
        ],
    );
    let moving_beta = ratio(&two, &(&x * (&x - &dy) * &y));
    assert_eq!(
        moving
            .intersection_number(&moving_beta, &moving_beta)
            .unwrap(),
        RF::from(q(41, 1))
    );
}

#[test]
fn appell_pairing_matches_the_boundary_flags_of_the_square() {
    let x = Expr::from(Symbol::new("x"));
    let y = Expr::from(Symbol::new("y"));
    let one = Expr::from(1);
    let [a, b, c, d, e] = [q(1, 2), q(1, 3), q(1, 7), q(1, 5), q(1, 11)];
    let factors = vec![
        (x.clone(), a.clone()),
        (&x - &one, b.clone()),
        (y.clone(), c.clone()),
        (&y - &one, d.clone()),
        (&x - &y, e.clone()),
    ];
    let (twist, engine) = fibration(&x, &y, factors);
    let square = ratio(&one, &(&x * (&x - &one) * &y * (&y - &one)));
    let triangle = ratio(&one, &(&x * (&x - &y) * (&y - &one)));
    assert_eq!(engine.fiber_rank(), 2);
    assert!(!engine.gauss_manin_connection()[(0, 1)].is_zero());
    assert!(engine.verify_connection_compatibility().unwrap());
    assert!(
        !engine
            .fiber_intersection_matrix()
            .determinant()
            .unwrap()
            .is_zero()
    );
    // The diagonal requires blowing up (0,0) and (1,1); the exceptional
    // divisors have exponents a+c+e and b+d+e, respectively.
    let expected = (a.recip() + c.recip()) / (&a + &c + &e)
        + (b.recip() + d.recip()) / (&b + &d + &e)
        + (&a * &d).recip()
        + (&b * &c).recip();
    assert_eq!(
        engine.intersection_number(&square, &square).unwrap(),
        RF::from(expected)
    );
    let dual = GaussManinFibration::new(&twist.dual()).unwrap();
    let mixed = engine.intersection_number(&square, &triangle).unwrap();
    let expected_mixed =
        (&a * (&a + &c + &e)).recip() + (&d * (&b + &d + &e)).recip() + (&a * &d).recip();
    assert_eq!(mixed, RF::from(expected_mixed));
    assert_eq!(dual.intersection_number(&triangle, &square).unwrap(), mixed);
    // ∇(dx/x) = -ω₂ dx∧dy/x, a transverse coboundary.
    let omega_y = ratio(&one, &y)
        .mul(&RF::from(c))
        .unwrap()
        .add(&ratio(&one, &(&y - &one)).mul(&RF::from(d)).unwrap())
        .unwrap()
        .sub(&ratio(&one, &(&x - &y)).mul(&RF::from(e)).unwrap())
        .unwrap();
    let exact = omega_y.mul(&ratio(&one, &x)).unwrap().neg();
    assert_eq!(
        engine
            .intersection_number(&square.add(&exact).unwrap(), &triangle)
            .unwrap(),
        mixed
    );
}

#[test]
fn irreducible_fiber_and_base_residues_survive_a_nonlogarithmic_frame() {
    let x = Expr::from(Symbol::new("x"));
    let y = Expr::from(Symbol::new("y"));
    let one = Expr::from(1);
    let x_shifted = &x + &y;
    let polynomial = &x_shifted * &x_shifted - &y;
    let quadratic = &y * &y + &one;
    let (a, b, g, h) = (q(1, 7), q(1, 5), q(1, 11), q(1, 13));
    let (_, engine) = fibration(
        &x,
        &y,
        vec![
            (x_shifted.clone(), a.clone()),
            (polynomial, b.clone()),
            (y.clone(), g),
            (quadratic.clone(), h.clone()),
        ],
    );
    assert_eq!(engine.fiber_rank(), 2);
    assert!(
        engine
            .gauss_manin_connection()
            .entries()
            .iter()
            .any(|entry| {
                match (
                    Poly::from_polynomial(entry.numerator(), &engine.base_coordinate)
                        .unwrap()
                        .degree(),
                    Poly::from_polynomial(entry.denominator(), &engine.base_coordinate)
                        .unwrap()
                        .degree(),
                ) {
                    (Some(p), Some(q)) => p >= q,
                    _ => false,
                }
            })
    );
    let form = ratio(&one, &(&x_shifted * &quadratic));
    // Over the two-sheeted cover t=(x+y)/sqrt(y), the pairing factors:
    // dt/t has residues 1 and -1; dy/(y²+1) has residue square -1/4 at both roots.
    let expected = (a.recip() - (a + q(2, 1) * b).recip()) * (-BigRational::one() / (q(2, 1) * h));
    assert_eq!(
        engine.intersection_number(&form, &form).unwrap(),
        RF::from(expected)
    );
}

#[test]
fn resonant_base_requires_both_projected_forms_to_be_locally_exact() {
    let x = Expr::from(Symbol::new("x"));
    let y = Expr::from(Symbol::new("y"));
    let one = Expr::from(1);
    let (_, engine) = fibration(&x, &y, vec![(x.clone(), q(1, 2)), (&x - &one, q(1, 3))]);
    let logarithmic = ratio(&one, &(&x * &y));
    let exact = ratio(&one, &(&x * &y * &y));
    assert_eq!(
        engine.intersection_number(&exact, &exact).unwrap(),
        RF::zero()
    );
    assert!(matches!(
        engine.intersection_number(&exact, &logarithmic),
        Err(PositiveGeometryError::BaseResonance)
    ));
    assert!(matches!(
        engine.intersection_number(&logarithmic, &exact),
        Err(PositiveGeometryError::BaseResonance)
    ));
}

#[test]
fn overlapping_factors_with_nonconstant_fiber_leading_coefficient() {
    let x = Expr::from(Symbol::new("x"));
    let y = Expr::from(Symbol::new("y"));
    let one = Expr::from(1);
    let moving = &x * &y - &one;
    let (a, b, c, d) = (q(1, 2), q(1, 3), q(1, 7), q(1, 5));
    let (_, engine) = fibration(
        &x,
        &y,
        vec![
            (&x * &x * &moving, q(1, 4)),
            (moving.clone(), q(1, 12)),
            (y.clone(), c.clone()),
            (&y - &one, d.clone()),
        ],
    );
    let form = ratio(&one, &(&x * &y * &moving * (&y - &one)));
    let expected = (a.recip() + b.recip()) * ((c - a).recip() + d.recip());
    assert_eq!(engine.fiber_rank(), 1);
    assert_eq!(
        engine.intersection_number(&form, &form).unwrap(),
        RF::from(expected)
    );
}

#[test]
fn regulated_triangle_over_kinematic_field() {
    let [w, z, s, eps] = ["w", "z", "s", "eps"].map(|name| Expr::from(Symbol::new(name)));
    let one = Expr::from(1);
    let two = Expr::from(2);
    let regulated = &Expr::from(-1) - &eps;
    for (scale, alpha) in [
        (one.clone(), rf(&regulated)),
        (s.clone(), RF::from(q(1, 7))),
        (s.clone(), rf(&regulated)),
    ] {
        let gap = &z - &scale;
        let factor = &z * &w * (&w + &gap);
        let (_, engine) = fibration(&w, &z, vec![(factor.clone(), alpha.clone())]);
        assert_eq!(engine.fiber_rank(), 1);
        assert!(engine.verify_connection_compatibility().unwrap());
        // Scaling w=(s-z)t leaves the beta pairing and the logarithmic derivative
        // of z^α (s-z)^(2α-1) in the monomial basis.
        let pairing = ratio(&two, &(&gap * &gap)).div(&alpha).unwrap();
        assert_eq!(engine.fiber_intersection_matrix()[(0, 0)], pairing);
        let exponent = alpha.mul(&rf(&two)).unwrap().sub(&RF::one()).unwrap();
        let connection = alpha
            .div(&rf(&z))
            .unwrap()
            .add(&exponent.div(&rf(&gap)).unwrap())
            .unwrap();
        assert_eq!(engine.gauss_manin_connection()[(0, 0)], connection);
        let form = ratio(&scale, &factor);
        let expected = RF::from(q(3, 1)).div(&alpha.pow(2).unwrap()).unwrap();
        assert_eq!(engine.intersection_number(&form, &form).unwrap(), expected);
    }
}

#[test]
fn quadratic_base_poles_use_trace_over_parameters() {
    let [x, y, s, eps] = ["x", "y", "s", "eps"].map(|name| Expr::from(Symbol::new(name)));
    let one = Expr::from(1);
    let fiber = &x * (&x - &one);
    let base = &y * &y - &s;
    let exponent = ratio(&eps, &(&eps + &one));
    let (_, engine) = fibration(
        &x,
        &y,
        vec![
            (fiber.clone(), RF::from(q(1, 7))),
            (base.clone(), exponent.clone()),
        ],
    );
    let form = ratio(&one, &(&fiber * &base));
    // The two roots of y²-s contribute residue squares 1/(4s) each.
    let expected = ratio(&Expr::from(7), &s).div(&exponent).unwrap();
    assert_eq!(engine.intersection_number(&form, &form).unwrap(), expected);
}

#[test]
fn coordinate_weights_and_integral_residue_sums_are_rejected() {
    let [x, y, eps] = ["x", "y", "eps"].map(Symbol::new);
    let factor = Polynomial::from_expr(&Expr::from(x.clone())).unwrap();
    for exponent in [
        RF::variable(x.clone()),
        RF::variable(y.clone()).reciprocal().unwrap(),
    ] {
        assert!(matches!(
            CoupledTwist2D::new(x.clone(), y.clone(), vec![(factor.clone(), exponent)]),
            Err(PositiveGeometryError::CoordinateExponent)
        ));
    }
    let weight = RF::variable(eps);
    let twist = CoupledTwist2D::new(
        x,
        y,
        vec![
            (factor.clone(), weight.clone()),
            (factor, RF::one().sub(&weight).unwrap()),
        ],
    )
    .unwrap();
    assert!(matches!(
        GaussManinFibration::new(&twist),
        Err(PositiveGeometryError::FiberResonance)
    ));
}

#[test]
fn cancelled_fiber_analysis_is_not_a_resonance() {
    let x = Symbol::new("x");
    let factor = Polynomial::from_expr(&Expr::from(x.clone())).unwrap();
    let twist = CoupledTwist2D::new(x, Symbol::new("y"), vec![(factor, q(1, 2))]).unwrap();
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    assert!(matches!(
        symrs_core::with_cancellation(&token, || GaussManinFibration::new(&twist)),
        Err(PositiveGeometryError::Cancelled(_))
    ));
}
