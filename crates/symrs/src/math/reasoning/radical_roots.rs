//! Degree-four formulas, with real branches chosen before building the expression.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::{
    ParametricFactorizationOutcome, ParametricPolynomial, ParametricPolynomialError,
    PolynomialError, RationalFunction, RationalFunctionError, UniPolynomial,
    rational::univariate_prs::{IntUniPoly, count_real_roots_in_interval},
};
use symrs_core::{DomainCondition, ExactConstant, Expr, Symbol, free_symbols};

use crate::math::primitives::complex_branch::principal_sqrt;
use crate::math::{Assumptions, Predicate, PredicateDecision, real_arccos};

/// Solves an exact polynomial of degree one through four over the complex numbers.
///
/// Coefficients are in ascending degree order; trailing zero coefficients are ignored.
/// A constant, zero, unsupported degree, or undefined coefficient returns `None`.
/// Parameters are treated generically: specializing them can change the degree or
/// cause distinct roots to coincide. Input domain conditions and leading-coefficient
/// restrictions are retained. Output order is deterministic but not by root value.
/// For opaque coefficient heads, only identities exposed by Expr normalization
/// are used to detect coincident roots.
/// For three distinct real roots of an irreducible cubic, the presentation
/// uses real cosines rather than a pair of conjugate complex cube roots.
pub fn radical_roots(coefficients: &[Expr]) -> Option<Vec<(Expr, usize)>> {
    radical_roots_with_assumptions(coefficients, &Assumptions::new())
}

/// Like [`radical_roots`], using `assumptions` to select real branches when
/// the coefficients contain parameters. Unproved cases retain complex branches.
pub fn radical_roots_with_assumptions(
    coefficients: &[Expr],
    assumptions: &Assumptions,
) -> Option<Vec<(Expr, usize)>> {
    symrs_core::check_cancelled().ok()?;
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
    let rational = coefficients.iter().all(|c| c.as_rational().is_some());
    let mut roots = Vec::with_capacity(degree);
    for (monic, multiplicity) in components {
        let roots_of_factor = solve_monic(&monic, assumptions)?;
        roots.extend(roots_of_factor.into_iter().map(|(root, count)| {
            (
                // Over Q the branch and nonzero tests below discharge every
                // generated guard. Keep all original coefficient restrictions.
                if rational {
                    root.without_conditions()
                } else {
                    root
                }
                .with_conditions(conditions.iter().cloned()),
                count * multiplicity,
            )
        }));
    }
    Some(roots)
}

fn solve_monic(coefficients: &[Expr], assumptions: &Assumptions) -> Option<Vec<(Expr, usize)>> {
    let zero_multiplicity = coefficients
        .iter()
        .take_while(|coefficient| is_zero(coefficient))
        .count();
    let mut roots = match &coefficients[zero_multiplicity..] {
        [_] => Vec::new(),
        [b, _] => vec![(scale(b, -1, 1), 1)],
        [c, b, _] => quadratic(b, c),
        [d, c, b, _] => cubic(b, c, d, assumptions),
        [e, d, c, b, _] => quartic(b, c, d, e, assumptions)?,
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
    symmetric_pair(center, square_root(radicand))
}

fn symmetric_pair(center: Expr, offset: Expr) -> Vec<(Expr, usize)> {
    vec![
        (Expr::add([center.clone(), offset.clone()]), 1),
        (Expr::add([center, scale(&offset, -1, 1)]), 1),
    ]
}

fn cubic(b: &Expr, c: &Expr, d: &Expr, assumptions: &Assumptions) -> Vec<(Expr, usize)> {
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
        cardano_branches(
            cube_root(scale(&q, -1, 1), real(&q, assumptions)),
            Expr::integer(0),
        )
    } else {
        let m = scale(&p, -1, 3);
        let h = scale(&q, -1, 2);
        let discriminant = reduced(Expr::add([square(&h), scale(&cube(&m), -1, 1)]));
        if is_zero(&discriminant) {
            let u = reduced(Expr::mul([h, inverse(&m)]));
            vec![(scale(&u, 2, 1), 1), (scale(&u, -1, 1), 2)]
        } else if real(&m, assumptions)
            && real(&h, assumptions)
            && proved_negative(&discriminant, assumptions)
        {
            viete(m, h)
        } else if real(&m, assumptions)
            && real(&h, assumptions)
            && proved_positive(&discriminant, assumptions)
        {
            // The product of the radicands is m³. Real cube roots therefore
            // give uv=m without a reciprocal or a principal-complex branch.
            let delta = real_root(discriminant, 2);
            let u = real_root(Expr::add([h.clone(), delta.clone()]), 3);
            let v = real_root(Expr::add([h, scale(&delta, -1, 1)]), 3);
            cardano_branches(u, v)
        } else {
            // Complex principal roots need not multiply to m. Pair them explicitly.
            let u = cube_root(Expr::add([h, square_root(discriminant)]), false);
            let v = Expr::mul([m, inverse(&u)]);
            cardano_branches(u, v)
        }
    };
    translate(roots, shift)
}

fn real(value: &Expr, assumptions: &Assumptions) -> bool {
    value.as_rational().is_some()
        || assumptions.decide(&Predicate::Real(value.clone())) == PredicateDecision::True
}

fn proved_negative(value: &Expr, assumptions: &Assumptions) -> bool {
    value.as_rational().map_or_else(
        || assumptions.decide(&Predicate::Negative(value.clone())) == PredicateDecision::True,
        Signed::is_negative,
    )
}

fn proved_positive(value: &Expr, assumptions: &Assumptions) -> bool {
    value.as_rational().map_or_else(
        || assumptions.decide(&Predicate::Positive(value.clone())) == PredicateDecision::True,
        Signed::is_positive,
    )
}

fn viete(m: Expr, h: Expr) -> Vec<(Expr, usize)> {
    // y³ - 3my = 2h, h² < m³. Hence m>0 and |h sqrt(m)/m²|<1.
    // The principal angle lies in (0,π); k=0 gives the largest root.
    let radius = real_root(m.clone(), 2);
    let argument = Expr::mul([h, radius.clone(), inverse(&square(&m))]);
    let angle = real_arccos(argument);
    let pi = Expr::exact_constant(ExactConstant::Pi);
    (0..3)
        .map(|k| {
            let phase = Expr::add([scale(&angle, 1, 3), scale(&pi, -2 * k, 3)]);
            (
                Expr::mul([scale(&radius, 2, 1), Expr::apply("cos", [phase])]),
                1,
            )
        })
        .collect()
}

fn cardano_branches(u: Expr, v: Expr) -> Vec<(Expr, usize)> {
    let sum = Expr::add([u.clone(), v.clone()]);
    let offset = Expr::mul([
        Expr::exact_constant(ExactConstant::ImaginaryUnit),
        scale(&square_root(Expr::integer(3)), 1, 2),
        Expr::add([u, scale(&v, -1, 1)]),
    ]);
    let mut roots = vec![(sum.clone(), 1)];
    roots.extend(symmetric_pair(scale(&sum, -1, 2), offset));
    roots
}

fn quartic(
    b: &Expr,
    c: &Expr,
    d: &Expr,
    e: &Expr,
    assumptions: &Assumptions,
) -> Option<Vec<(Expr, usize)>> {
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
        biquadratic(&p, &r)
    } else if is_zero(&r) {
        let mut roots = cubic(&Expr::integer(0), &p, &q, assumptions);
        roots.push((Expr::integer(0), 1));
        roots
    } else {
        ferrari(&p, &q, &r, assumptions)?
    };
    Some(translate(roots, shift))
}

fn biquadratic(p: &Expr, r: &Expr) -> Vec<(Expr, usize)> {
    if let (Some(a), Some(b)) = (p.as_rational(), r.as_rational()) {
        // The real and imaginary parts of sqrt(-p/2 ± i sqrt(r-p²/4))
        // can both be computed using real square roots.
        if a * a < b * num_bigint::BigInt::from(4) {
            let half_norm = scale(&square_root(r.clone()), 1, 2);
            let re = real_root(Expr::add([half_norm.clone(), scale(p, -1, 4)]), 2);
            let im = imaginary_root(Expr::add([half_norm, scale(p, 1, 4)]));
            let mut roots = symmetric_pair(re.clone(), im.clone());
            roots.extend(symmetric_pair(scale(&re, -1, 1), im));
            return roots;
        }
        // An irreducible rational biquadratic has two distinct nonzero y² values.
        let mut values = quadratic(p, r).into_iter();
        let (upper, _) = values.next().expect("nonconstant quadratic");
        if let Some((lower, _)) = values.next()
            && !is_zero(&upper)
            && !is_zero(&lower)
        {
            let mut roots =
                signed_pair(Expr::integer(0), upper, a.is_negative() || b.is_negative());
            roots.extend(signed_pair(
                Expr::integer(0),
                lower,
                a.is_negative() && b.is_positive(),
            ));
            return roots;
        }
    }
    quadratic(p, r)
        .into_iter()
        .flat_map(|(root, multiplicity)| {
            roots_about(Expr::integer(0), root)
                .into_iter()
                .map(move |(root, count)| (root, count * multiplicity))
        })
        .collect()
}

fn ferrari(p: &Expr, q: &Expr, r: &Expr, assumptions: &Assumptions) -> Option<Vec<(Expr, usize)>> {
    // A resolvent root z = s² splits the quartic into quadratics with linear terms ±s.
    let resolvent = [
        scale(&square(q), -1, 1),
        reduced(Expr::add([square(p), scale(r, -4, 1)])),
        scale(p, 2, 1),
        Expr::integer(1),
    ];
    let rational = [p, q, r].iter().all(|x| x.as_rational().is_some());
    let (component, _) = factor_components(&resolvent)?
        .into_iter()
        .filter(|(factor, _)| {
            !rational
                || factor.len() != 2
                || factor[0].as_rational().is_some_and(Signed::is_negative)
        })
        .min_by_key(|(factor, _)| factor.len())?;
    // The resolvent is negative at zero. Prefer a positive linear root;
    // otherwise the largest real root of its nonlinear factor is positive.
    let z = solve_monic(&component, assumptions)?.into_iter().next()?.0;
    let s = if rational {
        real_root(z.clone(), 2)
    } else {
        square_root(z.clone())
    };
    let center = scale(&s, 1, 2);
    // (s/2)² is z/4; use it directly rather than squaring the radical again.
    let mean = Expr::add([scale(p, -1, 2), scale(&z, -1, 4)]);
    let difference = scale(&Expr::mul([q.clone(), inverse(&s)]), 1, 2);
    let first = reduced(Expr::add([mean.clone(), difference.clone()]));
    let second = reduced(Expr::add([mean, scale(&difference, -1, 1)]));
    let left = scale(&center, -1, 1);
    if let (Some(p), Some(q), Some(r)) = (p.as_rational(), q.as_rational(), r.as_rational()) {
        // Sturm counts the real roots without needing the sign of a nested
        // radical. With two real roots the larger offset square is positive.
        let quartic = UniPolynomial::from_coefficients([
            r.clone(),
            q.clone(),
            p.clone(),
            BigRational::zero(),
            BigRational::from_integer(1.into()),
        ]);
        let integer = IntUniPoly::try_from_uni_polynomial(&quartic).ok()?;
        let count = count_real_roots_in_interval(&integer, None, None).ok()?;
        let mut roots = signed_pair(left, first, count == 4 || (count == 2 && q.is_positive()));
        roots.extend(signed_pair(
            center,
            second,
            count == 4 || (count == 2 && q.is_negative()),
        ));
        return Some(roots);
    }
    let mut roots = roots_about(left, first);
    roots.extend(roots_about(center, second));
    Some(roots)
}

fn signed_pair(center: Expr, radicand: Expr, positive: bool) -> Vec<(Expr, usize)> {
    let offset = if positive {
        real_root(radicand, 2)
    } else {
        imaginary_root(scale(&radicand, -1, 1))
    };
    symmetric_pair(center, offset)
}

fn imaginary_root(magnitude_squared: Expr) -> Expr {
    Expr::mul([
        Expr::exact_constant(ExactConstant::ImaginaryUnit),
        real_root(magnitude_squared, 2),
    ])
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

fn real_root(radicand: Expr, order: i32) -> Expr {
    Expr::pow_rational(radicand, BigRational::new(1.into(), order.into()))
        .expect("a real odd root or a square root of a proved nonnegative radicand")
}

fn cube_root(radicand: Expr, known_real: bool) -> Expr {
    if known_real || radicand.as_rational().is_some() {
        return real_root(radicand, 3);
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

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::ExprView;

    fn has_head(expr: &Expr, head: &str) -> bool {
        expr.subexprs().any(
            |e| matches!(e.view(), ExprView::Function { function, .. } if function.name()==head),
        )
    }

    #[test]
    fn unknown_parameters_keep_complex_pairing_but_real_assumptions_select_cardano() {
        let t = Expr::symbol("t");
        let coefficients = [
            t.clone(),
            Expr::integer(1),
            Expr::integer(0),
            Expr::integer(1),
        ];
        let generic = radical_roots(&coefficients).unwrap();
        assert!(
            generic
                .iter()
                .all(|(root, _)| has_head(root, "principal_power"))
        );
        let facts = Assumptions::new()
            .with_assumption(Predicate::Real(t), true)
            .unwrap();
        let real = radical_roots_with_assumptions(&coefficients, &facts).unwrap();
        assert!(
            real.iter()
                .all(|(root, _)| !has_head(root, "principal_power"))
        );
        assert_eq!(
            real.iter().filter(|(root, _)| !has_head(root, "I")).count(),
            1
        );
    }

    #[test]
    fn three_real_roots_keep_source_guards_only() {
        let guard = DomainCondition::NonZero(Expr::symbol("a"));
        let mut coefficients = [1, -3, 0, 1].map(Expr::integer);
        coefficients[0] = coefficients[0].with_domain_condition(guard.clone());
        let roots = radical_roots(&coefficients).unwrap();
        assert_eq!(roots.len(), 3);
        for (root, _) in roots {
            assert!(has_head(&root, "ArcCos"));
            assert_eq!(root.domain_conditions(), std::slice::from_ref(&guard));
        }
    }
}
