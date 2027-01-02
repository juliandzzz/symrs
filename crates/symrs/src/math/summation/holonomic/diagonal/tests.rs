//! End-to-end rational periods and exact certificate replay.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::super::support::order;
use super::*;
use crate::{ParseOptions, differentiate, parse_expr_with};

fn rational(expression: &str) -> Rat {
    Rat::from_expr_algebraic(&parse_expr_with(expression, ParseOptions::mathematica()).unwrap())
        .unwrap()
}

fn certify<const N: usize>(expression: &str, names: [&str; N]) -> MultivariateDiagonalCertificate {
    let input = rational(expression);
    let variables = names.map(Symbol::new);
    let certificate =
        diagonal_multivariate_certificate(&input, &variables, HolonomicLimits::default()).unwrap();
    assert!(certificate.verify());
    assert_eq!(certificate.variables(), variables);
    assert_eq!(certificate.certificates().len(), N - 1);
    certificate
}

fn multinomial<const N: usize>(expression: &str, names: [&str; N], count: usize) {
    let certificate = certify(expression, names);
    assert_eq!(order(certificate.operator()).unwrap(), N - 1);
    let factorial = |n: usize| (1..=n).map(BigInt::from).product::<BigInt>();
    let expected: Vec<_> = (0..count)
        .map(|n| BigRational::new(factorial(n * N), factorial(n).pow(N as u32)))
        .collect();
    let function = certificate.function();
    assert_eq!(function.coefficients(count).unwrap(), expected);
    assert_eq!(
        function.to_recurrence().unwrap().terms(count).unwrap(),
        expected
    );
}

#[test]
fn unbounded_reconstruction_uses_lazy_solver_budgets() {
    let vars = ["x", "y", "z"].map(Symbol::new);
    let germ = rational("1/(1-x-y-z)");
    let certificate =
        diagonal_multivariate_certificate(&germ, &vars, HolonomicLimits::unbounded()).unwrap();
    // At pole 2 the two divergence blocks contribute 30 terms each,
    // and Q², zQ and 2z² contribute 10 + 4 + 1 more.
    assert_eq!(certificate.macaulay_entries(), 75);
    assert!(certificate.verify());
    assert_eq!(
        certificate.function().coefficients(2).unwrap()[1],
        BigRational::from_integer(6.into())
    );
}

#[test]
fn trinomial_period_to_n30() {
    multinomial("1/(1-x-y-z)", ["x", "y", "z"], 31);
}

#[test]
fn quadrinomial_period_to_n20() {
    multinomial("1/(1-x-y-z-w)", ["x", "y", "z", "w"], 21);
}

#[test]
fn five_axis_multinomial() {
    multinomial("1/(1-a-b-c-d-e)", ["a", "b", "c", "d", "e"], 16);
}

#[test]
fn compressed_torus_groups_do_not_require_an_eight_dimensional_box() {
    let certificate = certify(
        "1/(1-a*b*c*d-e*f*g*h)",
        ["a", "b", "c", "d", "e", "f", "g", "h"],
    );
    assert_eq!(order(certificate.operator()).unwrap(), 1);
    let values = certificate.function().coefficients(31).unwrap();
    assert_eq!(
        values[30],
        BigRational::from_integer(118264581564861424_i64.into())
    );
}

#[test]
fn unlucky_prime_and_large_rational_coefficients_lift_exactly() {
    let prime = symrs_algebra::large_primes(1).next().unwrap();
    let expression = format!("3/(2-{prime}*x-2*y-2*z)");
    let certificate = certify(&expression, ["x", "y", "z"]);
    let values = certificate.function().coefficients(21).unwrap();
    let factorial = |n: usize| (1..=n).map(BigInt::from).product::<BigInt>();
    assert_eq!(
        values[20],
        BigRational::new(
            3 * BigInt::from(prime).pow(20) * factorial(60),
            BigInt::from(2).pow(21) * factorial(20).pow(3),
        )
    );
}

#[test]
fn repeated_poles() {
    let certificate = certify("1/(1-x-y-z)^2", ["x", "y", "z"]);
    assert_eq!(
        certificate.function().coefficients(5).unwrap(),
        [1, 24, 630, 16800, 450450].map(|n| BigRational::from_integer(n.into()))
    );
}

#[test]
fn lattice_periods_and_nonconstant_numerator() {
    for (expression, prefix) in [
        (
            "1/(1-x-y-z+2*x*y*z)",
            [1, 4, 46, 652, 10186, 168304, 2884456, 50723824],
        ),
        (
            "1/(1-x-y-z-x*y-y*z-z*x)",
            [1, 12, 366, 13800, 574650, 25335072, 1159174464, 54435558672],
        ),
        (
            "(1+x)/(1-x-y-z)",
            [1, 8, 120, 2240, 46200, 1009008, 22870848, 532097280],
        ),
    ] {
        let certificate = certify(expression, ["z", "x", "y"]);
        assert_eq!(
            certificate.function().coefficients(prefix.len()).unwrap(),
            prefix.map(|x: i64| BigRational::from_integer(x.into()))
        );
    }
}

#[test]
fn apery_period() {
    let certificate = certify("1/((1-x-y)*(1-z-w)-x*y*z*w)", ["x", "y", "z", "w"]);
    assert_eq!(order(certificate.operator()).unwrap(), 3);
    let values = certificate
        .function()
        .to_recurrence()
        .unwrap()
        .terms(21)
        .unwrap();
    let binomial = |n: usize, k: usize| (1..=k).fold(BigInt::one(), |p, i| p * (n - k + i) / i);
    for (n, value) in values.iter().enumerate() {
        let expected = (0..=n)
            .map(|k| (binomial(n, k) * binomial(n + k, k)).pow(2))
            .sum();
        assert_eq!(*value, BigRational::from_integer(expected));
    }
}

#[test]
fn public_expressions_are_the_actual_residue_and_primitives() {
    let certificate = certify("1/(1-x-y-z)", ["y", "x", "z"]);
    let variables = certificate.variables();
    let t = &variables[2];
    let f = certificate.integrand();
    assert_eq!(
        Rat::from_expr_algebraic(&f).unwrap(),
        rational("1/(x*y*(1-x-y)-z)")
    );
    let lhs = Expr::add(certificate.operator().terms().map(|(i, j, c)| {
        let d = (0..j).fold(f.clone(), |value, _| differentiate(&value, t).unwrap());
        Expr::mul([
            Expr::from_normalized_rational(c.clone()),
            Expr::pow(t.clone().into(), i).unwrap(),
            d,
        ])
    }));
    let rhs = Expr::add(
        certificate
            .certificates()
            .iter()
            .zip(variables)
            .map(|(g, v)| differentiate(g, v).unwrap()),
    );
    assert_eq!(
        Rat::from_expr_algebraic(&lhs).unwrap(),
        Rat::from_expr_algebraic(&rhs).unwrap()
    );
}

#[test]
fn zero_and_polynomial_germs() {
    for (expression, prefix) in [
        ("0", [0, 0, 0, 0]),
        ("x+y", [0, 0, 0, 0]),
        ("1+(x*y*z)^2+x", [1, 0, 1, 0]),
    ] {
        let certificate = certify(expression, ["x", "y", "z"]);
        assert_eq!(
            certificate.function().coefficients(4).unwrap(),
            prefix.map(|n| BigRational::from_integer(n.into()))
        );
    }
}

#[test]
fn bivariate_route_and_variable_validation() {
    let limits = HolonomicLimits::default();
    let [x, y, z] = ["x", "y", "z"].map(Symbol::new);
    let f = rational("1/(1-x-y)");
    let diagonal = diagonal(&f, &x, &y, limits).unwrap();
    let pair = [x.clone(), y.clone()];
    let via_slice = diagonal_multivariate(&f, &pair, limits).unwrap();
    let certified = diagonal_multivariate_certificate(&f, &pair, limits).unwrap();
    assert_eq!(diagonal.annihilator(), via_slice.annihilator());
    assert_eq!(
        diagonal.coefficients(30).unwrap(),
        certified.function().coefficients(30).unwrap()
    );
    for vars in [
        vec![],
        vec![x.clone()],
        vec![x.clone(), x.clone(), y.clone()],
        vec![x.clone(), z.clone()],
    ] {
        assert!(matches!(
            diagonal_multivariate_certificate(&f, &vars, limits),
            Err(HolonomicError::InvalidDiagonalVariables)
        ));
    }
    let vars = [x, y, z];
    assert!(matches!(
        diagonal_multivariate_certificate(&rational("1/(x+y+z)"), &vars, limits),
        Err(HolonomicError::NonOrdinaryPoint)
    ));
    let input = rational("1/(1-x-y-z)");
    for budget in [
        limits.with_terms(12),
        limits.with_matrix_entries(15),
        limits.with_degree(1),
        limits.with_coefficient_bits(5),
    ] {
        assert!(matches!(
            diagonal_multivariate_certificate(&input, &vars, budget),
            Err(HolonomicError::ResourceLimit { .. })
        ));
    }
    assert!(
        diagonal_multivariate(&input, &vars, limits)
            .unwrap()
            .coefficients(31)
            .unwrap()
            .iter()
            .all(|v| !v.is_zero())
    );
}

#[test]
fn holonomic_limits_preserve_large_explicit_budgets() {
    let limits = HolonomicLimits::default()
        .with_terms(100_000)
        .with_degree(4096)
        .with_matrix_entries(50_000_000)
        .with_coefficient_bits(1_000_000);
    assert_eq!(limits.terms(), 100_000);
    assert_eq!(limits.degree(), 4096);
    assert_eq!(limits.matrix_entries(), 50_000_000);
    assert_eq!(limits.coefficient_bits(), 1_000_000);
    assert_eq!(
        HolonomicLimits::new(usize::MAX, usize::MAX, usize::MAX, u64::MAX),
        HolonomicLimits::unbounded()
    );
}

/// Set the last torus coordinate to one before homogenizing the diagonal.
fn banana<const N: usize>(last_mass_squared: usize) -> (Rat, [Symbol; N]) {
    let names: [String; N] = std::array::from_fn(|i| format!("u{i}"));
    let axes = &names[..N - 1];
    let dual = (0..N)
        .map(|skip| {
            axes.iter()
                .enumerate()
                .filter_map(|(i, name)| (skip != i).then_some(name.as_str()))
                .collect::<Vec<_>>()
                .join("*")
        })
        .collect::<Vec<_>>()
        .join("+");
    let linear = axes.join("+");
    let parameter = &names[N - 1];
    let germ = rational(&format!(
        "1/(1-{parameter}*({linear}+{last_mass_squared})*({dual}))"
    ));
    (germ, names.map(Symbol::new))
}

fn check_banana_timeout<const N: usize>(last_mass_squared: usize) {
    let (germ, variables) = banana::<N>(last_mass_squared);
    let limits = HolonomicLimits::default()
        .with_degree(128)
        .with_coefficient_bits(16_384)
        .with_matrix_entries(1 << 24);
    let result = crate::with_timeout(std::time::Duration::ZERO, || {
        diagonal_multivariate_certificate(&germ, &variables, limits)
    });
    assert!(
        matches!(result, Err(HolonomicError::Cancelled(e)) if e.is_timeout()),
        "{result:?}"
    );
}

#[test]
fn toric_diagonal_cancellation() {
    check_banana_timeout::<6>(1);
    check_banana_timeout::<5>(4);
}

#[test]
fn multivariate_diagonal_exceeds_65536_matrix_entries_with_explicit_budget() {
    let (germ, vars) = banana::<5>(1);
    // At pole order 4, CY3 exceeds the former 65,536 hard clamp.
    // Setting matrix_entries=100_000 must genuinely advance past 65,536
    // and only stop at 100,001 rather than silently clamping to 65,536.
    let raised = HolonomicLimits::default()
        .with_matrix_entries(100_000)
        .with_degree(4)
        .with_coefficient_bits(16_384);
    assert_eq!(raised.matrix_entries(), 100_000);
    assert!(matches!(
        diagonal_multivariate_certificate(&germ, &vars, raised),
        Err(HolonomicError::ResourceLimit {
            resource: "matrix entries",
            actual: 100_001,
            maximum: 100_000,
        })
    ));
}

#[test]
fn macaulay_count_includes_distinct_powers_of_the_parameter() {
    // The constant and diagonal terms have the same torus character. Count
    // both before specialization, but not the matrices at earlier poles.
    let (germ, variables) = banana::<3>(1);
    let cert =
        diagonal_multivariate_certificate(&germ, &variables, HolonomicLimits::default()).unwrap();
    assert_eq!(cert.macaulay_entries(), 240 + 72);
    let (germ, variables) = banana::<4>(1);
    let cert =
        diagonal_multivariate_certificate(&germ, &variables, HolonomicLimits::default()).unwrap();
    assert_eq!(cert.macaulay_entries(), 5_106 + 780);
}
