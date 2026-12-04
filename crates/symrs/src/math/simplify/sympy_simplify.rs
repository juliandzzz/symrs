//! Exact, targeted symbolic simplifiers and bounded numerical recognition.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationOutcome,
    MultivariateFactorizationResourceLimit, factor_multivariate_polynomial,
};
use symrs_algebra::{
    MAX_PARTIAL_FRACTION_DEGREE, ParametricPolynomial, ParametricPolynomialError, Polynomial,
    RationalFunction, RationalFunctionError,
};
use symrs_core::ExactConstant;
use thiserror::Error;

use super::rewrite_bottom_up;
use crate::math::{
    Assumptions, BinaryPrecision, GuardResult, Predicate, REAL_GAMMA_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, SpecialFunctionRequest, evaluate_real,
    normalize_special_function, real_power,
};
use crate::{DomainCondition, Expr, ExprError, ExprView, Symbol, free_symbols, substitute};

/// Named constants eligible for bounded exact recognition.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum NamedConstant {
    One,
    Pi,
    E,
    Sqrt2,
    Sqrt3,
    Sqrt5,
    Ln2,
    PiSquared,
}

/// Failure to decompose a rational expression into partial fractions.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum ApartError {
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Polynomial(#[from] ParametricPolynomialError),
    #[error(transparent)]
    Factorization(#[from] MultivariateFactorizationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error("partial-fraction degree {degree} in {variable} exceeds the limit")]
    DegreeLimit { degree: u32, variable: String },
    #[error("partial-fraction factorization reached {0:?}")]
    FactorizationLimit(MultivariateFactorizationResourceLimit),
}

/// Simplifies Gamma and factorial products/quotients and bounded exact binomials.
pub fn combsimp(expression: &Expr) -> Expr {
    rewrite_bottom_up(expression, |node| simplify_gamma_node(node, true))
}

/// Simplifies exact Gamma values, shifts, and reflection/duplication products.
pub fn gammasimp(expression: &Expr) -> Expr {
    rewrite_bottom_up(expression, |node| simplify_gamma_node(node, false))
}

/// Denests nested powers and combines common exponents where the real branch is valid.
/// `force` treats bases of unknown sign as positive and records that restriction.
pub fn powdenest(expression: &Expr, assumptions: &Assumptions, force: bool) -> Expr {
    rewrite_bottom_up(expression, |node| denest_node(node, assumptions, force))
}

/// Extracts repeated structural value nodes in first-encounter postorder.
/// Bindings refer only to earlier bindings, and names are fresh across all inputs.
#[allow(clippy::mutable_key_type)] // Expr has only immutable value state and a hash cache.
pub fn cse_exprs(expressions: &[Expr], prefix: &str) -> (Vec<(Symbol, Expr)>, Vec<Expr>) {
    let (counts, postorder) = cse_postorder(expressions);
    let mut occupied: BTreeSet<_> = expressions.iter().flat_map(free_symbols).collect();
    let mut rewritten = HashMap::with_capacity(postorder.len());
    let mut bindings = Vec::new();
    let mut next = 0..;
    for node in postorder {
        let value = cse_rebuild(node, &rewritten);
        let value = if counts[node] > 1 {
            let symbol = loop {
                let symbol = Symbol::new(format!("{prefix}{}", next.next().unwrap()));
                if occupied.insert(symbol.clone()) {
                    break symbol;
                }
            };
            let replacement = Expr::symbol(symbol.name());
            bindings.push((symbol, value));
            replacement.with_conditions(node.domain_conditions().iter().cloned())
        } else {
            value
        };
        rewritten.insert(node, value);
    }
    let reduced = expressions
        .iter()
        .map(|node| rewritten[node].clone())
        .collect();
    (bindings, reduced)
}

/// Recognizes a bounded rational or rational linear combination of constants.
/// Tolerance is absolute and must be finite and strictly positive.
pub fn nsimplify(value: f64, tolerance: f64, constants: &[NamedConstant]) -> Option<Expr> {
    let target = BigRational::from_float(value)?;
    let tolerance_exact = BigRational::from_float(tolerance)?.abs();
    if tolerance <= 0.0 {
        return None;
    }
    let mut best = continued_fraction(&target, &tolerance_exact).map(|ratio| {
        let cost = ratio.numer().abs() + ratio.denom();
        (cost, Expr::from_normalized_rational(ratio))
    });
    let basis: Vec<_> = std::iter::once(NamedConstant::One)
        .chain(constants.iter().copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if basis.len() == 1
        || best
            .as_ref()
            .is_some_and(|(cost, _)| cost <= &BigInt::from(2))
    {
        return best.map(|(_, expression)| expression);
    }
    let precision = BinaryPrecision::new((64.0 - tolerance.log2()).clamp(128.0, 1200.0) as u32)
        .expect("verification precision is in range");
    let bindings = BTreeMap::new();
    let basis: Vec<_> = basis.into_iter().map(named_constant).collect();
    let mut samples = vec![value];
    for constant in &basis {
        samples.push(
            evaluate_real(constant, &bindings, precision)
                .ok()?
                .to_f64()?,
        );
    }
    let mut consider = |relation: &[i32], subset: &[Expr]| {
        let cost = BigInt::from(relation.iter().map(|c| c.unsigned_abs()).sum::<u32>());
        if best.as_ref().is_some_and(|(previous, _)| previous <= &cost) {
            return;
        }
        let expression = Expr::add(
            relation[1..]
                .iter()
                .zip(subset)
                .filter(|(c, _)| **c != 0)
                .map(|(c, constant)| {
                    Expr::mul([
                        Expr::rational(-c, relation[0]).expect("nonzero relation divisor"),
                        constant.clone(),
                    ])
                }),
        );
        if let Ok(approx) = evaluate_real(&expression, &bindings, precision)
            && (approx.to_rational() - &target).abs() <= tolerance_exact
        {
            best = Some((cost, expression));
        }
    };
    for index in 1..basis.len() {
        pslq(&[value, 1.0, samples[index + 1]], tolerance, |relation| {
            consider(relation, &[basis[0].clone(), basis[index].clone()]);
        });
    }
    if basis.len() > 2 {
        pslq(&samples, tolerance, |relation| consider(relation, &basis));
    }
    best.map(|(_, expression)| expression)
}

/// Decomposes over Q(other symbols), in the supplied variable order, term by term.
/// Preserves input guards. Mixed factors can introduce exceptional parameter loci
/// excluded by additional output guards; equality is in the rational-function field.
pub fn apart_multivariate(expression: &Expr, variables: &[Symbol]) -> Result<Expr, ApartError> {
    let original = RationalFunction::from_expr_algebraic(expression)?;
    if variables.is_empty() {
        return Ok(expression.clone());
    }
    let mut terms = apart_in(&original, &variables[0])?;
    let mut seen = BTreeSet::from([&variables[0]]);
    for var in &variables[1..] {
        if seen.insert(var) {
            let mut next = Vec::new();
            for term in &terms {
                next.extend(apart_in(
                    &RationalFunction::from_expr_algebraic(term)?,
                    var,
                )?);
            }
            terms = next;
        }
    }
    Ok(Expr::add(terms).with_conditions(expression.domain_conditions().iter().cloned()))
}

fn simplify_gamma_node(node: &Expr, combinatorial: bool) -> Option<Expr> {
    match node.view() {
        ExprView::Mul(factors) => {
            let mut product = factors.to_vec();
            while let Some((i, j, replacement)) = gamma_pair(&product, combinatorial) {
                product.remove(j);
                product[i] = replacement;
            }
            (product.len() < factors.len()).then(|| Expr::mul(product))
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("gamma" | "Gamma", [x]) if x.as_rational().is_some() => exact_gamma(x),
            ("Gamma", [x]) => Some(Expr::apply("gamma", [x.clone()])),
            ("factorial" | "Factorial", [x]) if combinatorial => {
                let n = x.as_rational()?.is_integer().then_some(x)?;
                exact_gamma(&Expr::add([n.clone(), Expr::integer(1)]))
            }
            ("binomial" | "Binomial", [n, k]) if combinatorial => simplify_binomial(n, k),
            _ => None,
        },
        _ => None,
    }
}

fn gamma_pair(factors: &[Expr], combinatorial: bool) -> Option<(usize, usize, Expr)> {
    let arguments: Vec<_> = factors
        .iter()
        .map(|x| gamma_factor(x, combinatorial))
        .collect();
    for (i, a) in arguments.iter().enumerate() {
        let Some((a, inverse_a, factorial_a)) = a else {
            continue;
        };
        for (j, b) in arguments.iter().enumerate().skip(i + 1) {
            let Some((b, inverse_b, factorial_b)) = b else {
                continue;
            };
            let replacement = if inverse_a != inverse_b {
                let (numerator, denominator) = if *inverse_a { (b, a) } else { (a, b) };
                gamma_shift(numerator, denominator)
            } else if !factorial_a && !factorial_b {
                gamma_product(a, b).and_then(|value| {
                    if *inverse_a {
                        Expr::pow(value, -1).ok()
                    } else {
                        Some(value)
                    }
                })
            } else {
                None
            };
            if let Some(value) = replacement {
                let guards = [a, b]
                    .into_iter()
                    .filter(|x| x.as_rational().is_none())
                    .map(|x| DomainCondition::predicate(REAL_GAMMA_DOMAIN_PREDICATE, [x.clone()]));
                return Some((i, j, value.with_conditions(guards)));
            }
        }
    }
    None
}

fn gamma_factor(factor: &Expr, combinatorial: bool) -> Option<(Expr, bool, bool)> {
    let (head, inverse) = match factor.view() {
        ExprView::Pow { base, exponent } if exponent == &BigInt::from(-1) => (base, true),
        _ => (factor, false),
    };
    let ExprView::Function {
        function,
        args: [argument],
    } = head.view()
    else {
        return None;
    };
    let factorial = match function.name() {
        "gamma" | "Gamma" => false,
        "factorial" | "Factorial" if combinatorial => true,
        _ => return None,
    };
    let argument = if factorial {
        Expr::add([argument.clone(), Expr::integer(1)])
    } else {
        argument.clone()
    };
    if argument
        .as_rational()
        .is_some_and(|x| x.is_integer() && !x.is_positive())
    {
        return None;
    }
    Some((argument, inverse, factorial))
}

fn gamma_shift(numerator: &Expr, denominator: &Expr) -> Option<Expr> {
    let distance = Expr::add([numerator.clone(), linear_scale(denominator, -1)]);
    let distance = distance.as_rational()?;
    if !distance.is_integer() {
        return None;
    }
    let distance = distance.numer().to_i32()?;
    // shortcut: bound recurrence expansion; larger symbolic products stay compact.
    if distance.unsigned_abs() > 512 {
        return None;
    }
    let start = if distance < 0 { numerator } else { denominator };
    let product = Expr::mul(
        (0..distance.unsigned_abs()).map(|i| Expr::add([start.clone(), Expr::integer(i)])),
    );
    if distance < 0 {
        Expr::pow(product, -1).ok()
    } else {
        Some(product)
    }
}

fn gamma_product(a: &Expr, b: &Expr) -> Option<Expr> {
    let sum = Expr::add([a.clone(), b.clone()]);
    if sum.as_rational().is_some_and(One::is_one) {
        let z = if a.node_count() <= b.node_count() {
            a
        } else {
            b
        };
        let sine = Expr::apply("sin", [Expr::mul([pi(), z.clone()])]);
        return Some(Expr::mul([
            pi(),
            Expr::pow(sine, -1).expect("symbolic sine is not literal zero"),
        ]));
    }
    let distance = Expr::add([b.clone(), linear_scale(a, -1)]);
    let half = BigRational::new(1.into(), 2.into());
    let distance = distance.as_rational()?;
    let z = if distance == &half {
        a
    } else if *distance == -half {
        b
    } else {
        return None;
    };
    let twice = linear_scale(z, 2);
    let exponent = Expr::add([Expr::integer(1), linear_scale(z, -2)]);
    let two = Expr::integer(2);
    let power = match exponent.as_rational() {
        Some(value) if !value.is_integer() || value.numer().bits() <= 9 => {
            Expr::pow_rational(two, value.clone()).expect("two has a positive base")
        }
        _ => real_power(two, exponent),
    };
    Some(Expr::mul([
        power,
        Expr::apply("sqrt", [pi()]),
        exact_gamma(&twice).unwrap_or_else(|| Expr::apply("gamma", [twice])),
    ]))
}

fn exact_gamma(argument: &Expr) -> Option<Expr> {
    let argument = Expr::from_normalized_rational(argument.as_rational()?.clone());
    let value = normalize_special_function(SpecialFunctionRequest::Gamma(argument)).ok()?;
    Some(
        substitute(&value, &HashMap::from([(Expr::symbol("pi"), pi())]))
            .expect("exact pi substitution preserves the Gamma value domain"),
    )
}

fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}

fn linear_scale(expression: &Expr, coefficient: i32) -> Expr {
    let scale = |term: &Expr| Expr::mul([Expr::integer(coefficient), term.clone()]);
    match expression.view() {
        ExprView::Add(terms) => Expr::add(terms.iter().map(scale)),
        _ => scale(expression),
    }
}

fn simplify_binomial(n: &Expr, k: &Expr) -> Option<Expr> {
    let k = k.as_rational()?;
    if !k.is_integer() {
        return None;
    }
    if k.is_negative()
        || n.as_rational()
            .is_some_and(|n| n.is_integer() && !n.is_negative() && n < k)
    {
        return Some(Expr::integer(0));
    }
    let k = k.numer().to_u32()?;
    // shortcut: bound expansion of the falling product, as for Gamma shifts.
    if k > 512 {
        return None;
    }
    let denominator: BigInt = (1..=k).map(BigInt::from).product();
    let factors = (0..k).map(|i| Expr::add([n.clone(), Expr::integer(-BigInt::from(i))]));
    let coefficient = Expr::from_normalized_rational(BigRational::new(1.into(), denominator));
    Some(Expr::mul(factors.chain([coefficient])))
}

#[allow(clippy::mutable_key_type)]
fn denest_node(node: &Expr, assumptions: &Assumptions, force: bool) -> Option<Expr> {
    if let Some((base, outer, head)) = power_parts(node) {
        let (inner_base, inner, inner_head) = power_parts(base)?;
        let mut guards = Vec::new();
        if !is_integer_power(head, &outer) {
            require_nonnegative(
                inner_base,
                positive_exponent(&outer) && positive_exponent(&inner),
                assumptions,
                force,
                &mut guards,
            )?;
        }
        let head = if head == "real_power" || inner_head == "real_power" {
            "real_power"
        } else {
            head
        };
        let exponent = Expr::mul([outer, inner]);
        return Some(build_power(inner_base.clone(), exponent, head)?.with_conditions(guards));
    }
    let ExprView::Mul(factors) = node.view() else {
        return None;
    };
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    let mut combined = Vec::new();
    for factor in factors {
        let Some((base, exponent, head)) = power_parts(factor) else {
            combined.push(factor.clone());
            continue;
        };
        let mut guards = Vec::new();
        if is_integer_power(head, &exponent)
            || require_nonnegative(
                base,
                positive_exponent(&exponent),
                assumptions,
                force,
                &mut guards,
            )
            .is_some()
        {
            groups
                .entry((head, exponent))
                .or_default()
                .push((base, factor, guards));
        } else {
            combined.push(factor.clone());
        }
    }
    for ((head, exponent), group) in groups {
        if group.len() == 1 {
            combined.push(group[0].1.clone());
        } else {
            let base = Expr::mul(group.iter().map(|(base, _, _)| (*base).clone()));
            let power = build_power(base, exponent, head)?;
            combined
                .push(power.with_conditions(group.into_iter().flat_map(|(_, _, guards)| guards)));
        }
    }
    (combined.len() < factors.len()).then(|| Expr::mul(combined))
}

fn is_integer_power(head: &str, exponent: &Expr) -> bool {
    head != "real_power" && exponent.as_rational().is_some_and(BigRational::is_integer)
}

fn positive_exponent(exponent: &Expr) -> bool {
    exponent.as_rational().is_some_and(Signed::is_positive)
}

fn build_power(base: Expr, exponent: Expr, head: &str) -> Option<Expr> {
    match exponent.as_rational() {
        Some(value) if head != "real_power" => Expr::pow_rational(base, value.clone()).ok(),
        _ if head == "real_power" => Some(real_power(base, exponent)),
        _ => Some(Expr::apply(head, [base, exponent])),
    }
}

fn power_parts(node: &Expr) -> Option<(&Expr, Expr, &str)> {
    match node.view() {
        ExprView::Pow { base, exponent } => Some((base, Expr::integer(exponent.clone()), "Power")),
        ExprView::RationalPow { base, exponent } => Some((
            base,
            Expr::from_normalized_rational(exponent.clone()),
            "Power",
        )),
        ExprView::Function {
            function,
            args: [base, exponent],
        } if matches!(function.name(), "real_power" | "Power" | "pow") => {
            Some((base, exponent.clone(), function.name()))
        }
        ExprView::Function {
            function,
            args: [base],
        } if matches!(function.name(), "sqrt" | "Sqrt") => Some((
            base,
            Expr::rational(1, 2).expect("nonzero denominator"),
            "Power",
        )),
        _ => None,
    }
}

fn require_nonnegative(
    base: &Expr,
    zero_allowed: bool,
    assumptions: &Assumptions,
    force: bool,
    guards: &mut Vec<DomainCondition>,
) -> Option<()> {
    match assumptions.decide_guard(&Predicate::positive(base.clone())) {
        GuardResult::True => Some(()),
        _ if zero_allowed
            && assumptions.decide_guard(&Predicate::nonnegative(base.clone()))
                == GuardResult::True =>
        {
            Some(())
        }
        GuardResult::Unknown if force => {
            guards.push(DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [base.clone()],
            ));
            Some(())
        }
        _ => None,
    }
}

#[allow(clippy::mutable_key_type)]
fn cse_postorder(expressions: &[Expr]) -> (HashMap<&Expr, usize>, Vec<&Expr>) {
    let mut counts = HashMap::new();
    let mut postorder = Vec::new();
    let mut pending: Vec<_> = expressions.iter().rev().map(|node| (node, false)).collect();
    while let Some((node, visited)) = pending.pop() {
        if visited {
            postorder.push(node);
        } else if !node.children().is_empty() {
            let count = counts.entry(node).or_insert(0);
            *count += 1;
            if *count == 1 {
                pending.push((node, true));
                pending.extend(node.children().iter().rev().map(|child| (child, false)));
            }
        } else if counts.insert(node, 1).is_none() {
            postorder.push(node);
        }
    }
    (counts, postorder)
}

#[allow(clippy::mutable_key_type)]
fn cse_rebuild(node: &Expr, rewritten: &HashMap<&Expr, Expr>) -> Expr {
    if node
        .children()
        .iter()
        .all(|child| rewritten[child] == *child)
    {
        return node.clone();
    }
    let child = |original: &Expr| rewritten[original].clone();
    match node.view() {
        ExprView::Add(terms) => Expr::add(terms.iter().map(child)),
        ExprView::Mul(factors) => Expr::mul(factors.iter().map(child)),
        ExprView::Pow { base, exponent } => Expr::pow(child(base), exponent.clone())
            .expect("CSE cannot replace a base with a literal zero"),
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(child(base), exponent.clone())
                .expect("CSE cannot replace a base with an invalid literal")
        }
        ExprView::Function { function, args } => {
            Expr::apply(function.name(), args.iter().map(child))
        }
        ExprView::Rational(_) | ExprView::Symbol(_) => unreachable!("leaves have no changed child"),
    }
    .with_conditions(node.domain_conditions().iter().cloned())
}

fn named_constant(constant: NamedConstant) -> Expr {
    match constant {
        NamedConstant::One => Expr::integer(1),
        NamedConstant::Pi => pi(),
        NamedConstant::E => Expr::apply("exp", [Expr::integer(1)]),
        NamedConstant::Sqrt2 => Expr::apply("sqrt", [Expr::integer(2)]),
        NamedConstant::Sqrt3 => Expr::apply("sqrt", [Expr::integer(3)]),
        NamedConstant::Sqrt5 => Expr::apply("sqrt", [Expr::integer(5)]),
        NamedConstant::Ln2 => Expr::apply("log", [Expr::integer(2)]),
        NamedConstant::PiSquared => Expr::pow(pi(), 2).expect("positive exponent"),
    }
}

fn continued_fraction(target: &BigRational, tolerance: &BigRational) -> Option<BigRational> {
    // shortcut: the search is for simple fractions, with denominators at most 10^6.
    let max_denominator = BigInt::from(1_000_000);
    let (mut n, mut d) = (target.numer().abs(), target.denom().clone());
    let (mut p0, mut p1, mut q0, mut q1) =
        (BigInt::zero(), BigInt::one(), BigInt::one(), BigInt::zero());
    while !d.is_zero() {
        let a = &n / &d;
        let p: BigInt = &a * &p1 + &p0;
        let q: BigInt = &a * &q1 + &q0;
        if q > max_denominator {
            let k = (&max_denominator - q0.clone()) / q1.clone();
            let ratio =
                BigRational::new(target.numer().signum() * (k.clone() * p1 + p0), k * q1 + q0);
            return ((&ratio - target).abs() <= *tolerance).then_some(ratio);
        }
        let ratio = BigRational::new(target.numer().signum() * &p, q.clone());
        if (&ratio - target).abs() <= *tolerance {
            return Some(ratio);
        }
        (p0, p1, q0, q1) = (p1, p, q1, q);
        let remainder = n % &d;
        (n, d) = (d, remainder);
    }
    None
}

fn pslq(samples: &[f64], tolerance: f64, mut accept: impl FnMut(&[i32])) {
    let n = samples.len();
    let norm = samples.iter().fold(0.0_f64, |norm, x| norm.hypot(*x));
    let x: Vec<_> = samples.iter().map(|sample| sample / norm).collect();
    let mut tail = vec![0.0_f64; n + 1];
    for i in (0..n).rev() {
        tail[i] = x[i].hypot(tail[i + 1]);
    }
    let mut h = vec![vec![0.0; n - 1]; n];
    let mut b = vec![vec![0_i32; n]; n];
    for (i, row) in h.iter_mut().enumerate() {
        b[i][i] = 1;
        for (j, cell) in row.iter_mut().enumerate().take(i + 1) {
            *cell = if i == j {
                tail[j + 1] / tail[j]
            } else {
                -x[i] * x[j] / (tail[j] * tail[j + 1])
            };
        }
    }
    let mut seen = BTreeSet::new();
    // shortcut: search for small relations in binary64, then verify the exact expression independently.
    for _ in 0..128 {
        if reduce_pslq(&mut h, &mut b).is_none() {
            break;
        }
        for column in 0..n {
            let relation: Vec<_> = b.iter().map(|row| row[column]).collect();
            if relation[0] == 0 || relation.iter().any(|c| c.unsigned_abs() > 10_000) {
                continue;
            }
            let (residual, magnitude) =
                relation
                    .iter()
                    .zip(samples)
                    .fold((0.0, 0.0), |(sum, magnitude), (c, x)| {
                        let term = f64::from(*c) * x;
                        (sum + term, magnitude + term.abs())
                    });
            if residual.abs()
                <= tolerance * f64::from(relation[0]).abs() + 16.0 * f64::EPSILON * magnitude
                && seen.insert(relation.clone())
            {
                accept(&relation);
            }
        }
        let pivot = (0..n - 1)
            .max_by(|&i, &j| {
                let weight = |k: usize| h[k][k].abs() * 1.2_f64.powi(k as i32);
                weight(i).total_cmp(&weight(j))
            })
            .expect("PSLQ has at least one pivot");
        h.swap(pivot, pivot + 1);
        for row in &mut b {
            row.swap(pivot, pivot + 1);
        }
        if pivot + 1 < n - 1 {
            let (u, v) = (h[pivot][pivot], h[pivot][pivot + 1]);
            let scale = u.hypot(v);
            if scale == 0.0 {
                break;
            }
            let (c, s) = (u / scale, v / scale);
            for row in &mut h[pivot..] {
                let (u, v) = (row[pivot], row[pivot + 1]);
                (row[pivot], row[pivot + 1]) = (c * u + s * v, c * v - s * u);
            }
        }
    }
}

fn reduce_pslq(h: &mut [Vec<f64>], b: &mut [Vec<i32>]) -> Option<()> {
    for i in 1..h.len() {
        let (previous, current) = h.split_at_mut(i);
        let row = &mut current[0];
        for (j, reference) in previous.iter().enumerate().rev() {
            let q = (row[j] / reference[j]).round().to_i32()?;
            if q != 0 {
                for (value, reference) in row.iter_mut().zip(reference).take(j + 1) {
                    *value -= f64::from(q) * reference;
                }
                for row in &mut *b {
                    row[j] = row[j].checked_add(q.checked_mul(row[i])?)?;
                }
            }
        }
    }
    Some(())
}

fn apart_in(function: &RationalFunction, variable: &Symbol) -> Result<Vec<Expr>, ApartError> {
    let denominator = function.denominator();
    if degree_in(denominator, variable) == 0 {
        return Ok(vec![function.to_expr()?]);
    }
    for polynomial in [function.numerator(), denominator] {
        let degree = degree_in(polynomial, variable);
        if degree as usize > MAX_PARTIAL_FRACTION_DEGREE {
            return Err(ApartError::DegreeLimit {
                degree,
                variable: variable.name().to_owned(),
            });
        }
    }
    let convert =
        |polynomial: &Polynomial| ParametricPolynomial::from_expr(&polynomial.to_expr(), variable);
    let den = convert(denominator)?;
    let (quotient, proper) = convert(function.numerator())?.div_rem(&den)?;
    let mut terms = vec![quotient.to_expr()?];
    if proper.is_zero() {
        return Ok(terms);
    }
    let factors = match factor_multivariate_polynomial(denominator)? {
        MultivariateFactorizationOutcome::Complete(factors) => factors,
        MultivariateFactorizationOutcome::ResourceExhausted(limit) => {
            return Err(ApartError::FactorizationLimit(limit));
        }
        MultivariateFactorizationOutcome::Zero => {
            unreachable!("rational functions have nonzero denominators")
        }
    };
    for factor in factors.factors() {
        if degree_in(factor.polynomial(), variable) == 0 {
            continue;
        }
        let base = convert(factor.polynomial())?;
        let mut power = ParametricPolynomial::one(variable.clone());
        for _ in 0..factor.multiplicity() {
            power = power.mul(&base)?;
        }
        let cofactor = den.exact_quotient(&power)?;
        let inverse = invert_modulo(&cofactor, &power)?;
        let (_, mut residue) = proper.mul(&inverse)?.div_rem(&power)?;
        for multiplicity in (1..=factor.multiplicity()).rev() {
            let (next, coefficient) = residue.div_rem(&base)?;
            if !coefficient.is_zero() {
                let reciprocal =
                    Expr::pow(factor.polynomial().to_expr(), -BigInt::from(multiplicity))?;
                terms.push(Expr::mul([coefficient.to_expr()?, reciprocal]));
            }
            residue = next;
        }
    }
    Ok(terms)
}

fn degree_in(polynomial: &Polynomial, variable: &Symbol) -> u32 {
    polynomial
        .variables()
        .binary_search(variable)
        .ok()
        .and_then(|index| polynomial.terms().map(|(degree, _)| degree[index]).max())
        .unwrap_or(0)
}

fn invert_modulo(
    value: &ParametricPolynomial,
    modulus: &ParametricPolynomial,
) -> Result<ParametricPolynomial, ApartError> {
    let mut previous = modulus.clone();
    let mut remainder = value.div_rem(modulus)?.1;
    let mut inverse = ParametricPolynomial::zero(modulus.variable().clone());
    let mut next = ParametricPolynomial::one(modulus.variable().clone());
    while !remainder.is_zero() {
        let (q, r) = previous.div_rem(&remainder)?;
        (previous, remainder) = (remainder, r);
        let update = inverse.sub(&q.mul(&next)?)?;
        (inverse, next) = (next, update);
    }
    assert_eq!(
        previous.degree(),
        Some(0),
        "distinct denominator factors are coprime"
    );
    Ok(inverse.scale_by(&previous.coefficient(0).reciprocal()?)?)
}
