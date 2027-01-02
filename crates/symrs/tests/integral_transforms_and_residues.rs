//! Public API tests for integral transforms, exact residues, and formal series.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::integral_transforms::{
    ConvergenceStrip, dirac_delta, dirac_delta_support, evaluate_root_sum, fourier_transform,
    heaviside, inverse_fourier_transform, inverse_laplace_transform_extended,
    inverse_mellin_transform, inverse_mellin_transform_with_strip, laplace_transform_extended,
    mellin_transform, root_sum, sift_dirac_delta,
};
use symrs::math::multivariate_series::{AsymptoticSeries, BigO, multivariate_taylor};
use symrs::math::residue::{residue, residue_at_infinity};
use symrs::math::{BinaryPrecision, HighPrecisionReal};
use symrs::{
    Expr, ExprView, Polynomial, RationalFunction, Symbol, UniPolynomial, differentiate, parse_expr,
    substitute,
};

#[test]
fn affine_delta_sifting_uses_the_absolute_jacobian() {
    let x = Symbol::new("x");
    assert_eq!(dirac_delta(expr("-2")), expr("0"));
    assert_eq!(dirac_delta(expr("0")), expr("DiracDelta(0)"));
    assert_eq!(heaviside(expr("-2")), expr("0"));
    assert_eq!(heaviside(expr("0")), expr("1/2"));
    assert_eq!(heaviside(expr("2")), expr("1"));
    let argument = expr("6-3*x");
    assert_eq!(
        dirac_delta_support(&argument, &x),
        Some((expr("2"), expr("1/3")))
    );
    assert_eq!(
        sift_dirac_delta(&expr("x^2+1"), &argument, &x),
        Some(expr("5/3"))
    );
    assert!(sift_dirac_delta(&expr("(x-2)^-1"), &argument, &x).is_none());
    assert!(sift_dirac_delta(&expr("(x-2)*(x-2)^-1"), &argument, &x).is_none());
    assert_eq!(
        sift_dirac_delta(&expr("(x-2)^0"), &argument, &x),
        Some(expr("1/3"))
    );
    assert!(dirac_delta_support(&expr("x^2-1"), &x).is_none());
    assert!(dirac_delta_support(&expr("I()*x-1"), &x).is_none());
    assert!(dirac_delta_support(&expr("0"), &x).is_none());
}

#[test]
fn ordinary_frequency_gaussian_normalization_and_round_trip() {
    let (x, k) = (Symbol::new("x"), Symbol::new("k"));
    let gaussian = expr("exp(-x^2)");
    let spectrum = fourier_transform(&gaussian, &x, &k).expect("Gaussian");
    assert_formula(
        &spectrum,
        &expr("rational_power(Pi(),1/2)*exp(-Pi()^2*k^2)"),
    );
    assert_formula(
        &inverse_fourier_transform(&spectrum, &k, &x).unwrap(),
        &gaussian,
    );
    let first_moment = fourier_transform(&expr("x*exp(-x^2)"), &x, &k).unwrap();
    assert_formula(&first_moment, &Expr::mul([expr("-I()*Pi()*k"), spectrum]));
    let derivative = fourier_transform(&expr("Derivative(exp(-x^2),x)"), &x, &k).unwrap();
    assert_formula(
        &derivative,
        &expr("2*I()*Pi()*k*rational_power(Pi(),1/2)*exp(-Pi()^2*k^2)"),
    );
}

#[test]
fn fourier_distribution_shift_and_tone_are_exact() {
    let (x, k) = (Symbol::new("x"), Symbol::new("k"));
    let shifted_delta = dirac_delta(expr("2*x-4"));
    let spectrum = fourier_transform(&shifted_delta, &x, &k).unwrap();
    assert_formula(&spectrum, &expr("1/2*exp(-4*Pi()*I()*k)"));
    assert_formula(
        &inverse_fourier_transform(&spectrum, &k, &x).unwrap(),
        &expr("1/2*DiracDelta(x-2)"),
    );
    let tone = fourier_transform(&expr("cos(2*Pi()*x)"), &x, &k).unwrap();
    let scaled_sum = fourier_transform(&expr("2*(cos(2*Pi()*x)+1)"), &x, &k).unwrap();
    assert_formula(
        &scaled_sum,
        &expr("2*(1/2*DiracDelta(k-1)+1/2*DiracDelta(k+1)+DiracDelta(k))"),
    );
    assert_formula(&tone, &expr("1/2*DiracDelta(k-1)+1/2*DiracDelta(k+1)"));
}

#[test]
fn fourier_modulation_translates_the_spectrum() {
    let (x, k) = (Symbol::new("x"), Symbol::new("k"));
    let input = expr("exp(4*Pi()*I()*x)*exp(-x^2)");
    let shifted = fourier_transform(&input, &x, &k).unwrap();
    assert_formula(
        &shifted,
        &expr("rational_power(Pi(),1/2)*exp(-Pi()^2*(k-2)^2)"),
    );
}

#[test]
fn fourier_rect_sinc_duality_and_step_distributions() {
    let (x, k) = (Symbol::new("x"), Symbol::new("k"));
    let spectrum = fourier_transform(&expr("rect(x)"), &x, &k).unwrap();
    assert_formula(&spectrum, &expr("sinc(Pi()*k)"));
    assert_formula(
        &inverse_fourier_transform(&spectrum, &k, &x).unwrap(),
        &expr("rect(x)"),
    );
    let step = fourier_transform(&expr("Heaviside(x)"), &x, &k).unwrap();
    assert_formula(
        &step,
        &expr("1/2*DiracDelta(k)-1/2*I()*Pi()^-1*PrincipalValueReciprocal(k)"),
    );
    assert!(step.domain_conditions().iter().all(|guard| match guard {
        symrs::DomainCondition::NonZero(argument) => !argument.contains_symbol(&k),
        symrs::DomainCondition::Predicate { .. } => true,
    }));
}

#[test]
fn fourier_absolute_exponential_and_lorentzian_pairs() {
    let (x, k) = (Symbol::new("x"), Symbol::new("k"));
    assert_formula(
        &fourier_transform(&expr("exp(-2*abs(x))"), &x, &k).unwrap(),
        &expr("4*(4+4*Pi()^2*k^2)^-1"),
    );
    assert_formula(
        &fourier_transform(&expr("(1+x^2)^-1"), &x, &k).unwrap(),
        &expr("Pi()*exp(-2*Pi()*abs(k))"),
    );
}

#[test]
fn mellin_gamma_and_beta_pairs_round_trip() {
    let (x, s) = (Symbol::new("x"), Symbol::new("s"));
    let gamma_input = expr("x^2*exp(-x^2)");
    let (gamma, gamma_strip) = mellin_transform(&gamma_input, &x, &s).unwrap();
    assert_eq!(gamma_strip.lower_bound(), Some(&expr("-2")));
    assert_eq!(gamma_strip.upper_bound(), None);
    assert_formula(&gamma, &expr("1/2*Gamma(1/2*(s+2))"));
    assert_formula(
        &inverse_mellin_transform(&gamma, &s, &x).unwrap(),
        &gamma_input,
    );
    let beta_input = expr("(1+x)^-1");
    let (beta, beta_strip) = mellin_transform(&beta_input, &x, &s).unwrap();
    assert_eq!(beta_strip.lower_bound(), Some(&expr("0")));
    assert_eq!(beta_strip.upper_bound(), Some(&expr("1")));
    assert_formula(&beta, &expr("Gamma(s)*Gamma(1-s)"));
    assert_formula(
        &inverse_mellin_transform(&beta, &s, &x).unwrap(),
        &beta_input,
    );
}

#[test]
fn mellin_cutoff_and_log_moment() {
    let (x, s) = (Symbol::new("x"), Symbol::new("s"));
    let cutoff = expr("x^2*Heaviside(1-x)");
    let (image, _) = mellin_transform(&cutoff, &x, &s).unwrap();
    assert_rational_formula(&image, &expr("(s+2)^-1"));
    assert_formula(&inverse_mellin_transform(&image, &s, &x).unwrap(), &cutoff);
    let (moment, _) = mellin_transform(&expr("log(x)*exp(-x)"), &x, &s).unwrap();
    assert_formula(&moment, &expr("Gamma(s)*PolyGamma(0,s)"));
}

#[test]
fn mellin_oscillatory_integrals_report_conditional_convergence() {
    let (x, s) = (Symbol::new("x"), Symbol::new("s"));
    let (sin, sine_strip) = mellin_transform(&expr("sin(x)"), &x, &s).unwrap();
    assert_eq!(sine_strip.lower_bound(), Some(&expr("-1")));
    assert_eq!(sine_strip.upper_bound(), Some(&expr("1")));
    assert_formula(
        &sin,
        &expr("Power(2,s-1)*rational_power(Pi(),1/2)*Gamma(1/2+1/2*s)*Gamma(1-1/2*s)^-1"),
    );
    let (cos, cosine_strip) = mellin_transform(&expr("cos(x)"), &x, &s).unwrap();
    assert_eq!(cosine_strip.lower_bound(), Some(&expr("0")));
    assert_eq!(cosine_strip.upper_bound(), Some(&expr("1")));
    assert_formula(&cos, &expr("Gamma(s)*cos(1/2*Pi()*s)"));
}

#[test]
fn inverse_mellin_rational_poles_depend_on_the_contour_strip() {
    let (x, s) = (Symbol::new("x"), Symbol::new("s"));
    let image = expr("s^-2");
    let left = ConvergenceStrip::new(None, Some(expr("0"))).unwrap();
    assert_formula(
        &inverse_mellin_transform_with_strip(&image, &s, &x, &left).unwrap(),
        &expr("log(x)*Heaviside(x-1)"),
    );
    let above = ConvergenceStrip::new(Some(expr("-1")), Some(expr("1"))).unwrap();
    assert!(inverse_mellin_transform_with_strip(&image, &s, &x, &above).is_none());
}

#[test]
fn one_sided_laplace_transforms_sift_and_delay() {
    let (t, s) = (Symbol::new("t"), Symbol::new("s"));
    let delta = laplace_transform_extended(&expr("DiracDelta(2*t-4)"), &t, &s).unwrap();
    assert_formula(&delta, &expr("1/2*exp(-2*s)"));
    assert_formula(
        &inverse_laplace_transform_extended(&delta, &s, &t)
            .unwrap()
            .unwrap(),
        &expr("1/2*DiracDelta(t-2)"),
    );
    let input = expr("Heaviside(t-2)*(t-2)^2");
    let image = laplace_transform_extended(&input, &t, &s).unwrap();
    assert_formula(&image, &expr("2*exp(-2*s)*s^-3"));
    assert_formula(
        &inverse_laplace_transform_extended(&image, &s, &t)
            .unwrap()
            .unwrap(),
        &input,
    );
}

#[test]
fn laplace_time_multiplication_differentiates_the_shifted_frequency() {
    let (t, s) = (Symbol::new("t"), Symbol::new("s"));
    let image = laplace_transform_extended(&expr("t*exp(2*t)*sin(3*t)"), &t, &s).unwrap();
    assert_rational_formula(&image, &expr("6*(s-2)*((s-2)^2+9)^-2"));
    assert!(
        !image.domain_conditions().is_empty(),
        "Laplace convergence is not unconditional"
    );
}

#[test]
fn laplace_partial_fractions_round_trip_for_mixed_poles() {
    let (t, s) = (Symbol::new("t"), Symbol::new("s"));
    let rational = expr("(s+1)^-1*(s+2)^-1");
    let inverse = inverse_laplace_transform_extended(&rational, &s, &t)
        .unwrap()
        .unwrap();
    assert_formula(&inverse, &expr("exp(-t)-exp(-2*t)"));
    assert_rational_formula(
        &laplace_transform_extended(&inverse, &t, &s).unwrap(),
        &rational,
    );
    let repeated_quadratic = expr("(s^2+1)^-2");
    let inverse = inverse_laplace_transform_extended(&repeated_quadratic, &s, &t)
        .unwrap()
        .unwrap();
    assert_formula(&inverse, &expr("1/2*(sin(t)-t*cos(t))"));
    assert_rational_formula(
        &laplace_transform_extended(&inverse, &t, &s).unwrap(),
        &repeated_quadratic,
    );
    let mixed = expr("(3*s^3+1)*(s+1)^-2*(s^2+2*s+5)^-2");
    let inverse = inverse_laplace_transform_extended(&mixed, &s, &t)
        .unwrap()
        .unwrap();
    assert_rational_formula(
        &laplace_transform_extended(&inverse, &t, &s).unwrap(),
        &mixed,
    );
}

#[test]
fn laplace_root_sums_satisfy_their_exact_odes_and_laurent_initial_values() {
    let (s, t) = (Symbol::new("s"), Symbol::new("t"));
    for (input, coefficients, multiplicity, initial) in [
        ("(s^3+s+1)^-1", &[1, 1, 0, 1][..], 1, &[0, 0, 1][..]),
        ("(s^2+1)*(s^4+s+1)^-1", &[1, 1, 0, 0, 1], 1, &[0, 1, 0, 1]),
        ("(s^5-s-1)^-1", &[-1, -1, 0, 0, 0, 1], 1, &[0, 0, 0, 0, 1]),
        ("(s^3+s+1)^-2", &[1, 1, 0, 1], 2, &[0, 0, 0, 0, 0, 1]),
        (
            "(s^7+2*s^2+3)*(s^3+s+1)^-3",
            &[1, 1, 0, 1],
            3,
            &[0, 1, 0, -3, -3, 6, 14, -4, -33],
        ),
    ] {
        let inverse = inverse_laplace_transform_extended(&expr(input), &s, &t)
            .unwrap()
            .unwrap();
        let base = uni(coefficients);
        let operator = (0..multiplicity).fold(UniPolynomial::one(), |acc, _| acc.mul(&base));
        assert_root_sum_ode(&inverse, &t, &base, &operator, multiplicity, initial);
    }
}

#[test]
fn laplace_cubic_root_sums_agree_with_high_precision_taylor_references() {
    let (s, t) = (Symbol::new("s"), Symbol::new("t"));
    let base = uni(&[1, 1, 0, 1]);
    for (input, operator, initial) in [
        ("(s^3+s+1)^-1", base.clone(), &[0, 0, 1][..]),
        ("(s^3+s+1)^-2", base.mul(&base), &[0, 0, 0, 0, 0, 1]),
    ] {
        let inverse = inverse_laplace_transform_extended(&expr(input), &s, &t)
            .unwrap()
            .unwrap();
        assert_root_sum_value(&inverse, &t, &operator, initial);
    }
}

#[test]
fn laplace_mixed_poles_share_one_delay_and_do_not_capture_time_or_frequency() {
    let (s, t) = (Symbol::new("r0"), Symbol::new("r"));
    let input = expr(concat!(
        "exp(-2*r0)*((r0^2+1)*(r0^3+r0+1)+(r0+1)*(r0^3+r0+1)+(r0+1)*(r0^2+1))",
        "*((r0+1)*(r0^2+1)*(r0^3+r0+1))^-1"
    ));
    let inverse = inverse_laplace_transform_extended(&input, &s, &t)
        .unwrap()
        .unwrap();
    let dummy = Symbol::new("r1");
    let shifted_cubic = root_sum(
        &uni(&[1, 1, 0, 1]),
        &dummy,
        expr("(4/31-9/31*r1+6/31*r1^2)*exp(r1*(r-2))"),
    );
    let expected = Expr::mul([
        heaviside(expr("r-2")),
        Expr::add([expr("exp(-(r-2))"), expr("sin(r-2)"), shifted_cubic.clone()]),
    ]);
    assert_formula(&inverse, &expected);
    let precision = BinaryPrecision::new(104).unwrap();
    let at = |value| {
        BTreeMap::from([(
            t.clone(),
            HighPrecisionReal::from_f64(value, precision).unwrap(),
        )])
    };
    let shifted_value = evaluate_root_sum(&shifted_cubic, &at(3.0), precision).unwrap();
    let unshifted = inverse_laplace_transform_extended(&expr("(r0^3+r0+1)^-1"), &s, &t)
        .unwrap()
        .unwrap();
    assert_eq!(
        shifted_value,
        evaluate_root_sum(&unshifted, &at(1.0), precision).unwrap()
    );
    assert!(evaluate_root_sum(&unshifted, &at(-1.0), precision).is_none());
}

#[test]
fn root_sum_evaluation_accepts_polynomial_bodies_but_rejects_reducible_definitions() {
    let r = Symbol::new("r");
    let precision = BinaryPrecision::new(88).unwrap();
    let values = BTreeMap::new();
    let trace = root_sum(&uni(&[1, 1, 0, 1]), &r, expr("r^2"));
    let expected = HighPrecisionReal::from_f64(-2.0, precision).unwrap();
    let actual = evaluate_root_sum(&trace, &values, precision).unwrap();
    assert!(
        (actual.to_rational() - expected.to_rational()).abs()
            < BigRational::new(1.into(), BigInt::one() << 72)
    );
    let reducible = root_sum(&uni(&[-1, 0, 1]), &r, expr("r^2"));
    assert!(evaluate_root_sum(&reducible, &values, precision).is_none());
    let captured = BTreeMap::from([(r, expected)]);
    assert!(evaluate_root_sum(&trace, &captured, precision).is_none());
}

#[test]
fn residues_at_rational_transcendental_and_complex_poles() {
    let z = Symbol::new("z");
    for (f, point, expected) in [
        ("exp(z)*z^-3", "0", "1/2"),
        ("cot(z)", "0", "1"),
        ("cot(z)", "Pi()", "1"),
        ("Gamma(z)", "-2", "1/2"),
        ("log(1+z)*z^-2", "0", "1"),
        ("log(2+z)*z^-2", "0", "1/2"),
        ("(1+z^2)^-2", "I()", "-1/4*I()"),
        ("(1+z^2)^-2", "-I()", "1/4*I()"),
        ("exp(z)", "0", "0"),
    ] {
        let actual =
            residue(&expr(f), &z, &expr(point)).unwrap_or_else(|e| panic!("{f} at {point}: {e}"));
        assert_formula(&actual, &expr(expected));
    }
}

#[test]
fn residue_theorem_includes_infinity_with_the_correct_orientation() {
    let z = Symbol::new("z");
    let function = expr("(2*z+1)*z^-1*(z-1)^-1");
    let zero = residue(&function, &z, &expr("0")).unwrap();
    let one = residue(&function, &z, &expr("1")).unwrap();
    let infinity = residue_at_infinity(&function, &z).unwrap();
    assert_formula(&zero, &expr("-1"));
    assert_formula(&one, &expr("3"));
    assert_formula(&infinity, &expr("-2"));
    assert_formula(&Expr::add([zero, one, infinity]), &expr("0"));
}

#[test]
fn multivariate_total_degree_matches_mixed_partials() {
    let (x, y) = (Symbol::new("x"), Symbol::new("y"));
    let point = [(x.clone(), expr("1")), (y.clone(), expr("-1"))];
    let input = expr("exp((x-1)*(y+1))");
    let series = multivariate_taylor(&input, &point, 4).unwrap();
    assert_eq!(series.point(), point.as_slice());
    assert_eq!(series.remainder_order(), 5);
    let polynomial = series.to_expr();
    assert_rational_formula(&polynomial, &expr("1+(x-1)*(y+1)+1/2*(x-1)^2*(y+1)^2"));
    for derivative in [&[&x, &y][..], &[&x, &x, &y], &[&x, &x, &y, &y]] {
        let mixed_at_center = |f: Expr| {
            let partial = derivative
                .iter()
                .fold(f, |v, w| differentiate(&v, w).unwrap());
            substitute(
                &partial,
                &[(expr("x"), expr("1")), (expr("y"), expr("-1"))].into(),
            )
            .unwrap()
        };
        assert_formula(
            &mixed_at_center(polynomial.clone()),
            &mixed_at_center(input.clone()),
        );
    }
}

#[test]
fn big_o_arithmetic_tracks_valuation_and_precision() {
    let x = Symbol::new("x");
    let a = series(&x, &[(1, 1, 1), (2, 2, 1)], 4);
    let b = series(&x, &[(1, 1, 1), (2, -1, 1)], 3);
    assert_eq!(a.add(&b).unwrap(), series(&x, &[(1, 2, 1), (2, 1, 1)], 3));
    assert_eq!(a.sub(&b).unwrap(), series(&x, &[(2, 3, 1)], 3));
    assert_eq!(a.mul(&b).unwrap(), series(&x, &[(2, 1, 1), (3, 1, 1)], 4));
    assert_eq!(a.div(&b).unwrap(), series(&x, &[(0, 1, 1), (1, 3, 1)], 2));
    assert_eq!(
        a.pow(2).unwrap(),
        series(&x, &[(2, 1, 1), (3, 4, 1), (4, 4, 1)], 5)
    );
    assert_eq!(
        a.differentiate().unwrap(),
        series(&x, &[(0, 1, 1), (1, 4, 1)], 3)
    );
    assert_eq!(
        a.integrate().unwrap(),
        series(&x, &[(2, 1, 2), (3, 2, 3)], 5)
    );
}

#[test]
fn big_o_composition_respects_uncertainty_of_the_inner_series() {
    let x = Symbol::new("x");
    let outer = series(&x, &[(0, 1, 1), (1, 1, 1), (2, 1, 1)], 5);
    let inner = series(&x, &[(2, 1, 1)], 4);
    let composition = outer.compose(&inner).unwrap();
    assert_eq!(composition, series(&x, &[(0, 1, 1), (2, 1, 1)], 4));
    assert_formula(&composition.remove_o().to_expr(), &expr("1+x^2"));
    assert_formula(&composition.to_expr(), &expr("1+x^2+O(x^4)"));
    assert!(series(&x, &[(-1, 1, 1)], 1).integrate().is_err());
}

fn assert_root_sum_ode(
    expression: &Expr,
    time: &Symbol,
    base: &UniPolynomial,
    operator: &UniPolynomial,
    multiplicity: usize,
    initial: &[i64],
) {
    let ExprView::Function {
        function,
        args: [q, r, body],
    } = expression.view()
    else {
        panic!("expected a RootSum, got {expression}");
    };
    assert_eq!(function.name(), "RootSum");
    let ExprView::Symbol(dummy) = r.view() else {
        panic!("expected a bound root symbol");
    };
    assert_ne!(dummy, time);
    assert_eq!(*q, base.to_polynomial(dummy).to_expr());
    let ExprView::Mul(factors) = body.view() else {
        panic!("expected an exponential times a polynomial, got {body}");
    };
    let exponential = Expr::apply("exp", [Expr::mul([r.clone(), Expr::symbol(time.name())])]);
    assert!(factors.contains(&exponential));
    let weight = Expr::mul(factors.iter().filter(|term| **term != exponential).cloned());
    let weight = Polynomial::from_expr(&weight).unwrap();
    assert!(
        weight
            .variables()
            .iter()
            .all(|symbol| symbol == dummy || symbol == time)
    );
    let degree = base.degree().unwrap();
    let mut coefficients = vec![vec![BigRational::zero(); degree]; multiplicity];
    for (degrees, coefficient) in weight.terms() {
        let exponent = |symbol| {
            weight
                .variables()
                .iter()
                .position(|v| v == symbol)
                .map_or(0, |index| degrees[index] as usize)
        };
        // These indices enforce deg_r < deg(Q) and deg_t < multiplicity.
        coefficients[exponent(time)][exponent(dummy)] = coefficient.clone();
    }
    let mut coefficients: Vec<_> = coefficients
        .into_iter()
        .map(UniPolynomial::from_coefficients)
        .collect();
    let powers = root_power_sums(base);
    let mut residual = vec![UniPolynomial::zero(); multiplicity];
    let order = operator.degree().unwrap();
    let root = UniPolynomial::monomial(1, BigRational::one());
    assert_eq!(order, initial.len());
    for k in 0..=order {
        if let Some(&expected) = initial.get(k) {
            let trace: BigRational = powers
                .iter()
                .enumerate()
                .map(|(i, power)| power * coefficients[0].coefficient(i))
                .sum();
            assert_eq!(
                trace,
                BigRational::from_integer(expected.into()),
                "derivative {k} at t=0"
            );
        }
        for (total, value) in residual.iter_mut().zip(&coefficients) {
            *total = total.sub(&value.scale(&-operator.coefficient(k)));
        }
        // After factoring e^(rt), D acts on the weight as D + r.
        for j in 0..multiplicity {
            let mut next = root.mul(&coefficients[j]);
            if let Some(higher) = coefficients.get(j + 1) {
                next = next.sub(&higher.scale(&BigRational::from_integer(-BigInt::from(j + 1))));
            }
            coefficients[j] = next.div_rem(base).unwrap().1;
        }
    }
    assert!(
        residual.iter().all(UniPolynomial::is_zero),
        "nonzero ODE residual for {expression}"
    );
}

fn root_power_sums(base: &UniPolynomial) -> Vec<BigRational> {
    let degree = base.degree().unwrap();
    let mut sum = vec![BigRational::from_integer(degree.into())];
    for k in 1..degree {
        let convolution: BigRational = (1..k)
            .map(|j| base.coefficient(degree - j) * &sum[k - j])
            .sum();
        sum.push(-base.coefficient(degree - k) * BigInt::from(k) - convolution);
    }
    sum
}

fn assert_root_sum_value(
    expression: &Expr,
    time: &Symbol,
    operator: &UniPolynomial,
    initial: &[i64],
) {
    let precision = BinaryPrecision::new(104).unwrap();
    let at_one = BTreeMap::from([(time.clone(), HighPrecisionReal::one(precision))]);
    let value = evaluate_root_sum(expression, &at_one, precision).unwrap();
    let mut derivatives: Vec<_> = initial
        .iter()
        .map(|&v| BigRational::from_integer(v.into()))
        .collect();
    let order = derivatives.len();
    let mut sum = BigRational::zero();
    let mut factorial = BigInt::one();
    // Independent Taylor reference at t=1, obtained from the scalar ODE recurrence.
    const TERMS: usize = 144;
    for n in 0..TERMS {
        if n >= order {
            let recurrence: BigRational = (0..order)
                .map(|k| operator.coefficient(k) * &derivatives[n - order + k])
                .sum();
            derivatives.push(-recurrence);
        }
        sum += &derivatives[n] / &factorial;
        factorial *= n + 1;
    }
    // The infinity norm of the last `order` derivatives grows by at most
    // `growth` each step. After division by n!, a geometric series bounds the tail.
    let growth = (0..order)
        .map(|k| operator.coefficient(k).abs())
        .sum::<BigRational>()
        .max(BigRational::one());
    let last = derivatives[TERMS - order..]
        .iter()
        .map(Signed::abs)
        .max()
        .unwrap();
    let ratio = &growth / BigInt::from(TERMS + 1);
    assert!(ratio < BigRational::one());
    let tail = last * growth / factorial / (BigRational::one() - ratio);
    let error = (value.to_rational() - sum).abs() + tail;
    assert!(
        error < BigRational::new(1.into(), BigInt::one() << 85),
        "{expression}: error bound {error}"
    );
}

fn uni(coefficients: &[i64]) -> UniPolynomial {
    UniPolynomial::from_coefficients(
        coefficients
            .iter()
            .map(|&v| BigRational::from_integer(v.into())),
    )
}

fn assert_formula(actual: &Expr, expected: &Expr) {
    use symrs::math::elementary_simplification::{EquivalenceOutcome, decide_equivalence};

    let a = actual.with_conditions(expected.domain_conditions().iter().cloned());
    let b = expected.with_conditions(actual.domain_conditions().iter().cloned());
    assert!(
        a == b || decide_equivalence(&a, &b) == EquivalenceOutcome::Equivalent,
        "{actual} != {expected}"
    );
}

fn assert_rational_formula(actual: &Expr, expected: &Expr) {
    assert_eq!(
        RationalFunction::from_expr_algebraic(actual).unwrap(),
        RationalFunction::from_expr_algebraic(expected).unwrap(),
        "{actual} != {expected}",
    );
}

fn expr(source: &str) -> Expr {
    parse_expr(source).unwrap_or_else(|error| panic!("{source}: {error}"))
}

fn series(variable: &Symbol, terms: &[(i32, i64, i64)], order: i32) -> AsymptoticSeries {
    AsymptoticSeries::new(
        variable.clone(),
        terms
            .iter()
            .map(|&(power, n, d)| (power, BigRational::new(n.into(), d.into()))),
        Some(BigO::new(order)),
    )
    .unwrap()
}
