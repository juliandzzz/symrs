use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::{
    ParametricFactorizationOutcome, ParametricPolynomial, ParametricPolynomialError,
    PolynomialError, RationalFunction, RationalFunctionError,
};
use symrs_core::{DomainCondition, ExactConstant, Expr, Symbol, free_symbols};

use crate::math::primitives::complex_branch::principal_sqrt;

/// Solves an exact polynomial of degree one through four over the complex numbers.
///
/// Coefficients are in ascending degree order; trailing zero coefficients are ignored.
/// A constant, zero, unsupported degree, or undefined coefficient returns `None`.
/// Parameters are treated generically: specializing them can change the degree or
/// cause distinct roots to coincide. Input domain conditions and leading-coefficient
/// restrictions are retained. Output order is deterministic but not by root value.
/// For opaque coefficient heads, only identities exposed by Expr normalization
/// are used to detect coincident roots.
pub fn radical_roots(coefficients: &[Expr]) -> Option<Vec<(Expr, usize)>> {
    let coefficients: Vec<_> = coefficients.iter().map(normalize).collect::<Option<_>>()?;
    let degree = coefficients
        .iter()
        .rposition(|coefficient| !is_zero(coefficient))?;
    if !(1..=4).contains(&degree) {
        return None;
    }
    let leading = &coefficients[degree];
    let mut conditions: Vec<_> = coefficients
        .iter()
        .flat_map(|coefficient| coefficient.domain_conditions().iter().cloned())
        .collect();
    if leading.as_rational().is_none() {
        conditions.push(DomainCondition::NonZero(leading.clone()));
    }

    let coefficients = &coefficients[..=degree];
    let components = if degree >= 3 {
        factor_components(coefficients)?
    } else {
        vec![(monic_coefficients(coefficients), 1)]
    };
    let mut roots = Vec::with_capacity(degree);
    for (monic, multiplicity) in components {
        let roots_of_factor = solve_monic(&monic)?;
        roots.extend(roots_of_factor.into_iter().map(|(root, count)| {
            (
                root.with_conditions(conditions.iter().cloned()),
                count * multiplicity,
            )
        }));
    }
    Some(roots)
}

fn solve_monic(coefficients: &[Expr]) -> Option<Vec<(Expr, usize)>> {
    let zero_multiplicity = coefficients
        .iter()
        .take_while(|coefficient| is_zero(coefficient))
        .count();
    let mut roots = match &coefficients[zero_multiplicity..] {
        [_] => Vec::new(),
        [b, _] => vec![(scale(b, -1, 1), 1)],
        [c, b, _] => quadratic(b, c),
        [d, c, b, _] => cubic(b, c, d),
        [e, d, c, b, _] => quartic(b, c, d, e)?,
        _ => unreachable!("monic components have degree at most four"),
    };
    if zero_multiplicity != 0 {
        roots.push((Expr::integer(0), zero_multiplicity));
    }
    Some(roots)
}

fn quadratic(b: &Expr, c: &Expr) -> Vec<(Expr, usize)> {
    let center = scale(b, -1, 2);
    let radicand = reduced(Expr::add([square(&center), scale(c, -1, 1)]));
    roots_about(center, radicand)
}

fn roots_about(center: Expr, radicand: Expr) -> Vec<(Expr, usize)> {
    if is_zero(&radicand) {
        return vec![(center, 2)];
    }
    let offset = square_root(radicand);
    vec![
        (Expr::add([center.clone(), offset.clone()]), 1),
        (Expr::add([center, scale(&offset, -1, 1)]), 1),
    ]
}

fn cubic(b: &Expr, c: &Expr, d: &Expr) -> Vec<(Expr, usize)> {
    let shift = scale(b, -1, 3);
    let p = reduced(Expr::add([c.clone(), scale(&square(b), -1, 3)]));
    let q = reduced(Expr::add([
        scale(&cube(b), 2, 27),
        Expr::mul([shift.clone(), c.clone()]),
        d.clone(),
    ]));
    let roots = if is_zero(&q) {
        if is_zero(&p) {
            return vec![(shift, 3)];
        }
        let mut roots = roots_about(Expr::integer(0), scale(&p, -1, 1));
        roots.push((Expr::integer(0), 1));
        roots
    } else if is_zero(&p) {
        cardano_branches(cube_root(scale(&q, -1, 1), false), Expr::integer(0))
    } else {
        let m = scale(&p, -1, 3);
        let h = scale(&q, -1, 2);
        let discriminant = reduced(Expr::add([square(&h), scale(&cube(&m), -1, 1)]));
        if is_zero(&discriminant) {
            let u = reduced(Expr::mul([h, inverse(&m)]));
            vec![(scale(&u, 2, 1), 1), (scale(&u, -1, 1), 2)]
        } else {
            let real_cube_root = h.as_rational().is_some()
                && discriminant.as_rational().is_some_and(Signed::is_positive);
            let sign = if h.as_rational().is_some_and(Signed::is_negative) {
                -1
            } else {
                1
            };
            let radicand = Expr::add([h, scale(&square_root(discriminant), sign, 1)]);
            // The product of the two Cardano radicands is m³, so neither vanishes when m ≠ 0.
            let u = cube_root(radicand, real_cube_root);
            let v = Expr::mul([m, inverse(&u)]);
            cardano_branches(u, v)
        }
    };
    translate(roots, shift)
}

fn cardano_branches(u: Expr, v: Expr) -> Vec<(Expr, usize)> {
    let imaginary = Expr::mul([
        Expr::exact_constant(ExactConstant::ImaginaryUnit),
        square_root(Expr::integer(3)),
    ]);
    let omega = Expr::add([fraction(-1, 2), scale(&imaginary, 1, 2)]);
    let omega_squared = Expr::add([fraction(-1, 2), scale(&imaginary, -1, 2)]);
    vec![
        (Expr::add([u.clone(), v.clone()]), 1),
        (
            Expr::add([
                Expr::mul([omega.clone(), u.clone()]),
                Expr::mul([omega_squared.clone(), v.clone()]),
            ]),
            1,
        ),
        (
            Expr::add([Expr::mul([omega_squared, u]), Expr::mul([omega, v])]),
            1,
        ),
    ]
}

fn quartic(b: &Expr, c: &Expr, d: &Expr, e: &Expr) -> Option<Vec<(Expr, usize)>> {
    let shift = scale(b, -1, 4);
    let shift_squared = square(&shift);
    let p = reduced(Expr::add([c.clone(), scale(&shift_squared, -6, 1)]));
    let q = reduced(Expr::add([
        d.clone(),
        scale(&Expr::mul([c.clone(), shift.clone()]), 2, 1),
        scale(&cube(&shift), -8, 1),
    ]));
    let r = reduced(Expr::add([
        e.clone(),
        Expr::mul([d.clone(), shift.clone()]),
        Expr::mul([c.clone(), shift_squared.clone()]),
        scale(&square(&shift_squared), -3, 1),
    ]));
    let roots = if is_zero(&q) {
        quadratic(&p, &r)
            .into_iter()
            .flat_map(|(root, multiplicity)| {
                roots_about(Expr::integer(0), root)
                    .into_iter()
                    .map(move |(root, count)| (root, count * multiplicity))
            })
            .collect()
    } else if is_zero(&r) {
        let mut roots = cubic(&Expr::integer(0), &p, &q);
        roots.push((Expr::integer(0), 1));
        roots
    } else {
        ferrari(&p, &q, &r)?
    };
    Some(translate(roots, shift))
}

fn ferrari(p: &Expr, q: &Expr, r: &Expr) -> Option<Vec<(Expr, usize)>> {
    // A resolvent root z = s² splits the quartic into quadratics with linear terms ±s.
    let resolvent = [
        scale(&square(q), -1, 1),
        reduced(Expr::add([square(p), scale(r, -4, 1)])),
        scale(p, 2, 1),
        Expr::integer(1),
    ];
    let (component, _) = factor_components(&resolvent)?
        .into_iter()
        .min_by_key(|(factor, _)| factor.len())
        .expect("a cubic has at least one nonconstant component");
    let z = match component.as_slice() {
        [b, _] => scale(b, -1, 1),
        [c, b, _] => quadratic(b, c).remove(0).0,
        [d, c, b, _] => cubic(b, c, d).remove(0).0,
        _ => unreachable!("components of a cubic have degree one through three"),
    };
    // The nonzero constant term −q² implies z ≠ 0, irrespective of branch.
    let s = square_root(z.clone());
    let center = scale(&s, 1, 2);
    // (s/2)² is z/4; use it directly rather than squaring the radical again.
    let mean = Expr::add([scale(p, -1, 2), scale(&z, -1, 4)]);
    let difference = scale(&Expr::mul([q.clone(), inverse(&s)]), 1, 2);
    let first = reduced(Expr::add([mean.clone(), difference.clone()]));
    let second = reduced(Expr::add([mean, scale(&difference, -1, 1)]));
    let mut roots = roots_about(scale(&center, -1, 1), first);
    roots.extend(roots_about(center, second));
    Some(roots)
}

// The coefficient field factors over Q and finds multiplicities over Q(parameters).
// Other scalar Expr heads bypass that representation and use the radical formulas.
fn factor_components(coefficients: &[Expr]) -> Option<Vec<(Vec<Expr>, usize)>> {
    let symbols = coefficients
        .iter()
        .flat_map(free_symbols)
        .collect::<std::collections::BTreeSet<_>>();
    let variable = (0..)
        .map(|i| Symbol::new(format!("__radical_indeterminate_{i}")))
        .find(|candidate| !symbols.contains(candidate))
        .expect("finite coefficients use finitely many symbols");
    let expression = Expr::add(
        coefficients
            .iter()
            .enumerate()
            .map(|(degree, coefficient)| {
                if degree == 0 {
                    coefficient.clone()
                } else {
                    Expr::mul([
                        coefficient.clone(),
                        Expr::pow(Expr::symbol(variable.name()), degree)
                            .expect("positive integer power"),
                    ])
                }
            }),
    );
    let polynomial = match ParametricPolynomial::from_expr(&expression, &variable) {
        Ok(polynomial) => polynomial,
        Err(ParametricPolynomialError::Coefficient(
            RationalFunctionError::UnsupportedExpression(_),
        )) => return Some(vec![(monic_coefficients(coefficients), 1)]),
        Err(ParametricPolynomialError::Coefficient(
            RationalFunctionError::ExponentOverflow
            | RationalFunctionError::Polynomial(PolynomialError::ExponentOverflow)
            | RationalFunctionError::ZeroDenominator,
        )) => return None,
        Err(error) => panic!("dense coefficient encoding must yield a polynomial: {error}"),
    };
    let components = match polynomial.factor().expect("exact factorization invariant") {
        ParametricFactorizationOutcome::Complete(result) => result
            .factors
            .into_iter()
            .map(|factor| component(&factor.factor, factor.multiplicity))
            .collect(),
        ParametricFactorizationOutcome::Unsupported(_) => polynomial
            .square_free_factorization()
            .expect("exact square-free factorization invariant")
            .factors
            .into_iter()
            .map(|factor| component(&factor.factor, factor.multiplicity))
            .collect(),
        ParametricFactorizationOutcome::Zero => unreachable!("leading coefficient is nonzero"),
    };
    Some(components)
}

fn monic_coefficients(coefficients: &[Expr]) -> Vec<Expr> {
    let (leading, lower) = coefficients.split_last().expect("nonzero polynomial");
    let inverse_leading = inverse(leading);
    lower
        .iter()
        .map(|coefficient| reduced(Expr::mul([coefficient.clone(), inverse_leading.clone()])))
        .chain([Expr::integer(1)])
        .collect()
}

fn component(polynomial: &ParametricPolynomial, multiplicity: u32) -> (Vec<Expr>, usize) {
    let degree = polynomial.degree().expect("nonzero monic factor");
    let coefficients = (0..=degree)
        .map(|i| {
            polynomial
                .coefficient(i)
                .to_expr()
                .expect("exact coefficient expression")
        })
        .collect();
    (
        coefficients,
        usize::try_from(multiplicity).expect("multiplicity is at most four"),
    )
}

fn translate(roots: Vec<(Expr, usize)>, shift: Expr) -> Vec<(Expr, usize)> {
    roots
        .into_iter()
        .map(|(root, count)| (Expr::add([root, shift.clone()]), count))
        .collect()
}

fn normalize(expression: &Expr) -> Option<Expr> {
    match RationalFunction::simplify_expr_preserving_domain(expression) {
        Ok(value) => Some(value),
        Err(RationalFunctionError::UnsupportedExpression(_)) => Some(expression.clone()),
        Err(
            RationalFunctionError::ZeroDenominator
            | RationalFunctionError::ExponentOverflow
            | RationalFunctionError::Polynomial(PolynomialError::ExponentOverflow),
        ) => None,
        Err(error) => panic!("exact coefficient normalization invariant: {error}"),
    }
}

fn reduced(expression: Expr) -> Expr {
    normalize(&expression).expect("derived coefficients are defined in the exact field")
}

fn is_zero(expression: &Expr) -> bool {
    expression.as_rational().is_some_and(Zero::is_zero)
}

fn square_root(radicand: Expr) -> Expr {
    if radicand.as_rational().is_some() {
        return principal_sqrt(radicand).expect("square root exists for every rational");
    }
    // Use principal values, not the analytic domain restriction off the cut.
    Expr::apply("principal_power", [radicand, fraction(1, 2)])
}

fn cube_root(radicand: Expr, known_real: bool) -> Expr {
    if known_real || radicand.as_rational().is_some() {
        return Expr::pow_rational(radicand, BigRational::new(1.into(), 3.into()))
            .expect("real cube root exists for every real value");
    }
    Expr::apply("principal_power", [radicand, fraction(1, 3)])
}

fn inverse(expression: &Expr) -> Expr {
    Expr::pow(expression.clone(), -1).expect("invert nonzero expression")
}

fn square(expression: &Expr) -> Expr {
    Expr::pow(expression.clone(), 2).expect("square is always defined")
}

fn cube(expression: &Expr) -> Expr {
    Expr::pow(expression.clone(), 3).expect("cube is always defined")
}

fn scale(expression: &Expr, numerator: i64, denominator: i64) -> Expr {
    Expr::mul([fraction(numerator, denominator), expression.clone()])
}

fn fraction(numerator: i64, denominator: i64) -> Expr {
    Expr::rational(numerator, denominator).expect("literal nonzero denominator")
}
