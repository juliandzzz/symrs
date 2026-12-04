use super::*;
use symrs_core::expand;

#[test]
fn riccati_bessel_recurrence_and_derivatives_are_exact() {
    let z = Expr::symbol("z");
    let order_zero = riccati_bessel(0, &z).unwrap();
    assert_eq!(order_zero.regular(), (&sin(&z), &cos(&z)));
    assert_eq!(order_zero.irregular(), (&neg(&cos(&z)), &sin(&z)));
    let order_one = riccati_bessel(1, &z).unwrap();
    let inv_z = Expr::pow(z.clone(), -1).unwrap();
    assert_eq!(
        *order_one.regular().0,
        Expr::add([Expr::mul([inv_z.clone(), sin(&z)]), neg(&cos(&z))])
    );
    assert_eq!(
        *order_one.irregular().0,
        Expr::add([neg(&Expr::mul([inv_z.clone(), cos(&z)])), neg(&sin(&z))])
    );
    for n in 1..=5 {
        let previous = riccati_bessel(n - 1, &z).unwrap();
        let current = riccati_bessel(n, &z).unwrap();
        let next = riccati_bessel(n + 1, &z).unwrap();
        for (prev, (value, derivative), following) in [
            (previous.regular().0, current.regular(), next.regular().0),
            (
                previous.irregular().0,
                current.irregular(),
                next.irregular().0,
            ),
        ] {
            let recurrence = Expr::add([
                Expr::mul([Expr::integer(2 * n + 1), inv_z.clone(), value.clone()]),
                neg(prev),
            ]);
            assert_exact_equal(&recurrence, following);
            assert_exact_equal(&symrs::diff(value, "z").unwrap(), derivative);
        }
    }
}

#[test]
fn no_material_contrast_gives_zero_multipoles() {
    let x = Expr::symbol("x");
    let one = Expr::integer(1);
    for n in [1, 2, 5] {
        let m = mie_multipole(n, &x, &one, &one).unwrap();
        assert!(m.electric().unwrap().is_zero());
        assert!(m.magnetic().unwrap().is_zero());
    }
    let certificate = lossless_optical_theorem(8, &x, &one, &one).unwrap();
    assert!(certificate.efficiency().is_zero());
    assert!(certificate.forward_amplitude().iter().all(Expr::is_zero));
    assert_eq!(
        mie_multipole(0, &x, &one, &one),
        Err(MieError::ZeroMultipole)
    );
    assert_eq!(riccati_bessel(129, &x), Err(MieError::OrderLimit(129)));
    assert!(matches!(
        riccati_bessel(1, &Expr::integer(0)),
        Err(MieError::Expression(_))
    ));
}

#[test]
fn rayleigh_expansion_recovers_known_coefficients_and_full_mie_limit() {
    let x = Expr::symbol("x");
    let m = Expr::integer(2);
    let mu = Expr::integer(1);
    let result = rayleigh_dipoles(&x, &m, &mu).unwrap();
    let x_power = |power| Expr::pow(x.clone(), power).unwrap();
    let expected_e = Expr::mul([fraction(-1, 3), imaginary_unit(), x_power(3)]);
    let expected_b = Expr::mul([fraction(-1, 15), imaginary_unit(), x_power(5)]);
    assert_eq!(result.electric(), &expected_e);
    assert_eq!(result.magnetic(), &expected_b);
    assert_eq!(
        rayleigh_scattering_efficiency(&x, &m, &mu)
            .unwrap()
            .without_conditions(),
        Expr::mul([fraction(2, 3), x_power(4)]),
    );
    for mu in [1, 2] {
        let mode = mie_multipole(1, &x, &m, &Expr::integer(mu)).unwrap();
        let x_small = 0.04_f64;
        let [_, electric_im] = unitary_parts(&mode.electric).unwrap();
        assert!(
            (evaluate(&electric_im, x_small) / x_small.powi(3)
                + if mu == 1 { 1.0 / 3.0 } else { 1.0 / 6.0 })
            .abs()
                < 5e-4
        );
        let [_, magnetic_im] = unitary_parts(&mode.magnetic).unwrap();
        let (power, coefficient) = if mu == 1 {
            (5, -1.0 / 15.0)
        } else {
            (3, -1.0 / 6.0)
        };
        assert!((evaluate(&magnetic_im, x_small) / x_small.powi(power) - coefficient).abs() < 5e-4);
    }
}

#[test]
fn optical_theorem_is_guarded_and_agrees_with_independent_dipole_scattering() {
    let x = Expr::symbol("x");
    let m = 1.5_f64;
    let x_val = 0.8_f64;
    let cert = lossless_optical_theorem(1, &x, &fraction(3, 2), &Expr::integer(1)).unwrap();
    assert!(cert.efficiency().domain_conditions().iter().any(|guard| {
        guard == &DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [x.clone()])
    }));
    let [re, im] = cert.forward_amplitude();
    let re = evaluate(re, x_val);
    let im = evaluate(im, x_val);
    let psi = |z: f64| z.sin() / z - z.cos();
    let eta = |z: f64| -z.cos() / z - z.sin();
    let psi_derivative = |z: f64| z.sin() - psi(z) / z;
    let eta_derivative = |z: f64| -z.cos() - eta(z) / z;
    let inner = m * x_val;
    let (a, b) = (
        m * psi(inner) * psi_derivative(x_val) - psi_derivative(inner) * psi(x_val),
        m * psi(inner) * eta_derivative(x_val) - psi_derivative(inner) * eta(x_val),
    );
    let (c, d) = (
        psi(inner) * psi_derivative(x_val) - m * psi_derivative(inner) * psi(x_val),
        psi(inner) * eta_derivative(x_val) - m * psi_derivative(inner) * eta(x_val),
    );
    let scattering = 6.0 / x_val.powi(2) * ((a / a.hypot(b)).powi(2) + (c / c.hypot(d)).powi(2));
    assert!((evaluate(cert.efficiency(), x_val) - scattering).abs() < 1e-14);
    assert!((4.0 * re / x_val.powi(2) - scattering).abs() < 1e-14);
    assert!((im + 1.5 * (a * b / (a * a + b * b) + c * d / (c * c + d * d))).abs() < 1e-14);
    assert_eq!(
        lossless_optical_theorem(1, &Expr::integer(-1), &fraction(3, 2), &Expr::integer(1)),
        Err(MieError::InvalidLosslessParameters),
    );
}

#[test]
fn optical_theorem_reduction_is_an_exact_polynomial_identity() {
    let [a, b] = ["A", "B"].map(Expr::symbol);
    let channel = Channel {
        numerator: a.clone(),
        irregular: b.clone(),
    };
    let [real, imaginary] = unitary_parts(&channel).unwrap();
    let determinant = Expr::add([square(&a).unwrap(), square(&b).unwrap()]);
    assert!(
        real.domain_conditions()
            .contains(&DomainCondition::NonZero(determinant.clone()))
    );
    let real_scaled = Expr::mul([real.clone(), determinant.clone()]);
    let imaginary_scaled = Expr::mul([imaginary, determinant.clone()]);
    assert_exact_equal(&real_scaled, &square(&a).unwrap());
    let norm_scaled = Expr::add([
        square(&real_scaled).unwrap(),
        square(&imaginary_scaled).unwrap(),
    ]);
    let residual = Expr::add([norm_scaled, neg(&Expr::mul([real_scaled, determinant]))]);
    // The cross-multiplied identity is polynomial on the certified nonzero domain.
    assert!(
        symrs_algebra::Polynomial::from_expr(&residual.without_conditions())
            .unwrap()
            .is_zero()
    );
}

#[test]
fn absorbing_sphere_has_nonzero_absorption_and_exact_efficiency_balance() {
    let x = Expr::integer(1);
    let index = complex(&fraction(3, 2), &fraction(1, 10));
    let efficiencies = mie_efficiencies(1, &x, &index, &Expr::integer(1)).unwrap();
    assert_exact_equal(
        efficiencies.extinction(),
        &Expr::add([
            efficiencies.scattering().clone(),
            efficiencies.absorption().clone(),
        ]),
    );
    assert_exact_equal(
        efficiencies.extinction(),
        &Expr::mul([
            Expr::integer(4),
            efficiencies.forward_amplitude()[0].clone(),
        ]),
    );

    let (a, b) = (1.5_f64, 0.1_f64);
    let replacements = [
        ("Re", sin(&index), a.sin() * b.cosh()),
        ("Im", sin(&index), a.cos() * b.sinh()),
        ("Re", cos(&index), a.cos() * b.cosh()),
        ("Im", cos(&index), -a.sin() * b.sinh()),
    ]
    .map(|(head, argument, value)| {
        (
            Expr::apply(head, [argument]),
            Expr::from_normalized_rational(BigRational::from_float(value).unwrap()),
        )
    });
    let numeric = symrs_core::AlgebraicRewrite
        .rewrite(
            efficiencies.absorption(),
            &CartesianTrigFixture(replacements),
        )
        .unwrap();
    let absorption = symrs::compile(&numeric, [] as [&str; 0])
        .unwrap()
        .eval_point_f64(&[])
        .unwrap();
    assert!(absorption > 0.1 && absorption < 1.0, "Qabs = {absorption}");
}

fn assert_exact_equal(left: &Expr, right: &Expr) {
    let difference = expand(&Expr::add([left.clone(), neg(right)])).unwrap();
    assert!(difference.is_zero(), "exact residual: {difference}");
}

struct CartesianTrigFixture([(Expr, Expr); 4]);

impl symrs_core::RewriteRule for CartesianTrigFixture {
    fn apply(&self, expr: &Expr) -> Option<Expr> {
        self.0
            .iter()
            .find(|(old, _)| old == expr)
            .map(|(_, new)| new.clone())
    }
}

fn evaluate(expression: &Expr, x: f64) -> f64 {
    symrs::compile(&expression.without_conditions(), ["x"])
        .unwrap()
        .eval_point_f64(&[x])
        .unwrap()
}
