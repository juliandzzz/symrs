use std::cmp::Ordering;
use std::collections::HashSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView, Symbol};

use crate::math::{REAL_ARCCOSH_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE};

use super::exact::{compare, divide, exp, is_zero, log, negate, product_power, sign, subtract};
use super::polynomial::{Affine, Polynomial};
use super::{
    Head, REALS, SetDomain, SolveResult, SymbolicSet, Term, Terms, TranscendentalSolveError,
    constant_solution, depends_on, domain_of_condition, real_radicals, require_nonzero,
    solve_affine, with_guards,
};

pub(super) fn solve_atom_polynomial(
    value: &Expr,
    var: &Symbol,
    param: &Symbol,
) -> Option<SolveResult> {
    let atoms = match collect_atoms(value, var) {
        Ok(atoms) => atoms,
        Err(error) => return Some(Err(error.into())),
    };
    let &(head, first) = atoms.first()?;
    let line = Affine::parse(first, var)?;
    let (line, polynomial) = if atoms
        .iter()
        .all(|(other, arg)| *other == head && *arg == first)
    {
        let polynomial = Polynomial::parse(value, var, &|node| {
            (Head::application(node) == Some((head, first)))
                .then(|| Polynomial::monomial(1, Expr::integer(1)))
        });
        (line, polynomial)
    } else if head == Head::Exp && atoms.iter().all(|(other, _)| *other == Head::Exp) {
        exponential_polynomial(value, var, &atoms)?
    } else {
        return None;
    };
    Some((|| {
        let polynomial = polynomial.ok_or(TranscendentalSolveError::UnsupportedPolynomial)?;
        require_nonzero(&line.slope)?;
        match polynomial.coefficients() {
            [] => atom_domain(head, first, &line, var, param),
            [constant] => match constant_solution(constant)? {
                SymbolicSet::Empty => Ok(SymbolicSet::Empty),
                _ => atom_domain(head, first, &line, var, param),
            },
            _ => Ok(real_radicals(&polynomial)?
                .into_iter()
                .fold(SymbolicSet::Empty, |result, root| {
                    result.union(invert(head, root, &line, param))
                })),
        }
    })())
}

pub(super) fn solve_trigonometric_combination(
    terms: &Terms<'_>,
    var: &Symbol,
    param: &Symbol,
) -> Option<SolveResult> {
    let [first, second] = terms.dependent.as_slice() else {
        return None;
    };
    let (sine, cosine) = if first.unary(Head::Sin).is_some() {
        (first, second)
    } else {
        (second, first)
    };
    let argument = sine.unary(Head::Sin)?;
    let other = cosine.unary(Head::Cos)?;
    let mut line = Affine::parse(argument, var)?;
    let other = Affine::parse(other, var)?;
    if line.slope != other.slope || line.offset != other.offset {
        if !is_zero(&terms.constant) {
            return None;
        }
        return solve_double_angle(sine, &line, cosine, &other, param);
    }
    Some((|| {
        require_nonzero(&line.slope)?;
        let amplitude_sq = Expr::add([
            product_power(sine.coefficient.clone(), 2),
            product_power(cosine.coefficient.clone(), 2),
        ]);
        if sign(&amplitude_sq) != Some(Ordering::Greater) {
            return Err(TranscendentalSolveError::UndeterminedDomain);
        }
        let value = negate(terms.constant.clone());
        let range = compare(&product_power(value.clone(), 2), &amplitude_sq);
        if range == Some(Ordering::Greater) {
            return Ok(SymbolicSet::Empty);
        }
        let normalized = if range == Some(Ordering::Equal) {
            match sign(&value) {
                Some(Ordering::Less) => Expr::integer(-1),
                Some(Ordering::Greater) => Expr::integer(1),
                _ => return Err(TranscendentalSolveError::UndeterminedDomain),
            }
        } else {
            Expr::mul([
                value,
                Expr::pow_rational(amplitude_sq, BigRational::new((-1).into(), 2.into()))
                    .expect("positive amplitude squared"),
            ])
        };
        let phase = Expr::apply(
            "atan2",
            [cosine.coefficient.clone(), sine.coefficient.clone()],
        );
        line.offset = Expr::add([line.offset, phase]);
        Ok(trigonometric(Head::Sin, normalized, &line, param, range))
    })())
}

fn solve_double_angle(
    sine: &Term<'_>,
    double: &Affine,
    cosine: &Term<'_>,
    line: &Affine,
    param: &Symbol,
) -> Option<SolveResult> {
    let two = Expr::integer(2);
    if double.slope != Expr::mul([two.clone(), line.slope.clone()])
        || double.offset != Expr::mul([two.clone(), line.offset.clone()])
    {
        return None;
    }
    Some((|| {
        require_nonzero(&line.slope)?;
        require_nonzero(&sine.coefficient)?;
        let sine_value = divide(
            negate(cosine.coefficient.clone()),
            &Expr::mul([two, sine.coefficient.clone()]),
        );
        // sin(2u) = 2 sin(u) cos(u); dividing by cos(u) would lose an entire family.
        let cosine_zero = invert(Head::Cos, Expr::integer(0), line, param);
        Ok(cosine_zero.union(invert(Head::Sin, sine_value, line, param)))
    })())
}

pub(super) fn solve_exponential_equality(terms: &Terms<'_>, var: &Symbol) -> Option<SolveResult> {
    match terms.dependent.as_slice() {
        [term] => {
            let exponent = term.exponential_exponent(var)?;
            Some((|| {
                let exponent = exponent?;
                require_nonzero(&term.coefficient)?;
                let value = divide(negate(terms.constant.clone()), &term.coefficient);
                let positive =
                    DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [value.clone()]);
                let Some(value) = with_guards(value, [positive]) else {
                    return Ok(SymbolicSet::Empty);
                };
                solve_exponent(exponent.subtract_constant(log(value)))
            })())
        }
        [first, second] if super::is_zero(&terms.constant) => {
            let lhs = first.exponential_exponent(var)?;
            let rhs = second.exponential_exponent(var)?;
            Some((|| {
                let lhs = lhs?;
                let rhs = rhs?;
                require_nonzero(&first.coefficient)?;
                require_nonzero(&second.coefficient)?;
                let ratio = divide(negate(second.coefficient.clone()), &first.coefficient);
                match sign(&ratio) {
                    Some(Ordering::Greater) => {}
                    Some(_) => return Ok(SymbolicSet::Empty),
                    None => return Err(TranscendentalSolveError::UndeterminedDomain),
                }
                solve_exponent(lhs.subtract(rhs).subtract_constant(log(ratio)))
            })())
        }
        _ => None,
    }
}

fn solve_exponent(exponent: Polynomial) -> SolveResult {
    match exponent.coefficients() {
        [] => Ok(REALS),
        [constant] => constant_solution(constant),
        [offset, slope] => solve_affine(&Affine {
            slope: slope.clone(),
            offset: offset.clone(),
        }),
        _ => Ok(SymbolicSet::finite(real_radicals(&exponent)?)),
    }
}

pub(super) fn invert(head: Head, value: Expr, line: &Affine, param: &Symbol) -> SymbolicSet {
    match head {
        Head::Exp => {
            let positive =
                DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [value.clone()]);
            SymbolicSet::finite(
                with_guards(value, [positive]).map(|value| line.preimage(log(value))),
            )
        }
        Head::Log => SymbolicSet::finite([line.preimage(exp(value))]),
        Head::Sin | Head::Cos | Head::Tan => {
            let range = compare(&product_power(value.clone(), 2), &Expr::integer(1));
            trigonometric(head, value, line, param, range)
        }
        Head::Sinh => {
            SymbolicSet::finite([line.preimage(if sign(&value) == Some(Ordering::Equal) {
                value
            } else {
                Expr::apply("ArcSinh", [value])
            })])
        }
        Head::Cosh => {
            match compare(&value, &Expr::integer(1)) {
                Some(Ordering::Less) => SymbolicSet::Empty,
                Some(Ordering::Equal) => SymbolicSet::finite([line.preimage(
                    Expr::integer(0).with_conditions(value.domain_conditions().iter().cloned()),
                )]),
                range => {
                    let inverse = Expr::apply("ArcCosh", [value.clone()]);
                    let guard = range.is_none().then(|| {
                        DomainCondition::predicate(REAL_ARCCOSH_DOMAIN_PREDICATE, [value])
                    });
                    SymbolicSet::finite(with_guards(inverse, guard).into_iter().flat_map(|angle| {
                        [line.preimage(angle.clone()), line.preimage(negate(angle))]
                    }))
                }
            }
        }
        Head::Tanh => match compare(&product_power(value.clone(), 2), &Expr::integer(1)) {
            Some(Ordering::Equal | Ordering::Greater) => SymbolicSet::Empty,
            Some(Ordering::Less) => {
                let one = Expr::integer(1);
                let angle = Expr::mul([
                    Expr::rational(1, 2).expect("fixed denominator"),
                    log(divide(
                        Expr::add([one.clone(), value.clone()]),
                        &subtract(one, value),
                    )),
                ]);
                SymbolicSet::finite([line.preimage(angle)])
            }
            None => SymbolicSet::finite([line.preimage(Expr::arctanh(value))]),
        },
    }
}

fn trigonometric(
    head: Head,
    value: Expr,
    line: &Affine,
    param: &Symbol,
    range: Option<Ordering>,
) -> SymbolicSet {
    let zero = Expr::integer(0);
    let direction = sign(&value);
    let known_angle =
        |angle: Expr| angle.with_conditions(value.domain_conditions().iter().cloned());
    let pi = pi();
    let half_pi = Expr::mul([Expr::rational(1, 2).expect("fixed denominator"), pi.clone()]);
    let period = Expr::mul([Expr::integer(2), pi.clone()]);
    if head == Head::Tan {
        let angle = if direction == Some(Ordering::Equal) {
            known_angle(zero)
        } else {
            Expr::arctan(value)
        };
        return image(line, angle, pi, param);
    }
    if range == Some(Ordering::Greater) {
        return SymbolicSet::Empty;
    }
    if direction == Some(Ordering::Equal) {
        return image(
            line,
            known_angle(if head == Head::Sin { zero } else { half_pi }),
            pi,
            param,
        );
    }
    if range == Some(Ordering::Equal) {
        let angle = match (head, direction) {
            (Head::Sin, Some(Ordering::Less)) => Some(negate(half_pi)),
            (Head::Sin, Some(Ordering::Greater)) => Some(half_pi),
            (Head::Cos, Some(Ordering::Less)) => Some(pi.clone()),
            (Head::Cos, Some(Ordering::Greater)) => Some(zero),
            _ => None,
        };
        if let Some(angle) = angle {
            return image(line, known_angle(angle), period, param);
        }
    }
    let inverse = match head {
        Head::Sin => "ArcSin",
        Head::Cos => "ArcCos",
        _ => unreachable!("trigonometric inverse"),
    };
    let guard = range.is_none().then(|| {
        DomainCondition::predicate(
            "real.nonnegative",
            [subtract(Expr::integer(1), product_power(value.clone(), 2))],
        )
    });
    let Some(angle) = with_guards(Expr::apply(inverse, [value]), guard) else {
        return SymbolicSet::Empty;
    };
    let other = if head == Head::Sin {
        subtract(pi, angle.clone())
    } else {
        negate(angle.clone())
    };
    image(line, angle, period.clone(), param).union(image(line, other, period, param))
}

fn image(line: &Affine, angle: Expr, period: Expr, param: &Symbol) -> SymbolicSet {
    let periodic = Expr::mul([period, Expr::symbol(param.name())]);
    SymbolicSet::ImageSet {
        param: param.clone(),
        expr: line.preimage(Expr::add([angle, periodic])),
        domain: SetDomain::Integers,
    }
}

fn atom_domain(
    head: Head,
    argument: &Expr,
    line: &Affine,
    var: &Symbol,
    param: &Symbol,
) -> SolveResult {
    match head {
        Head::Log => domain_of_condition(
            &DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument.clone()]),
            var,
        ),
        Head::Tan => Ok(tangent_domain(line, param)),
        _ => Ok(REALS),
    }
}

pub(super) fn tangent_domain(line: &Affine, param: &Symbol) -> SymbolicSet {
    let pi = pi();
    let half_pi = Expr::mul([Expr::rational(1, 2).expect("fixed denominator"), pi.clone()]);
    REALS.complement(image(line, half_pi, pi, param))
}

fn collect_atoms<'a>(
    value: &'a Expr,
    var: &Symbol,
) -> Result<Vec<(Head, &'a Expr)>, symrs_core::Cancelled> {
    let mut atoms = Vec::new();
    let mut seen = HashSet::new();
    let mut pending = vec![value];
    while let Some(node) = pending.pop() {
        symrs_core::check_cancelled()?;
        if node.shared_node_id().is_some_and(|id| !seen.insert(id)) || !depends_on(node, var) {
            continue;
        }
        if let Some((head, arg)) = Head::application(node) {
            if Affine::parse(arg, var).is_none() {
                return Ok(Vec::new());
            }
            atoms.push((head, arg));
            continue;
        }
        match node.view() {
            ExprView::Add(terms) | ExprView::Mul(terms) => pending.extend(terms.iter().rev()),
            ExprView::Pow { base, .. } => pending.push(base),
            _ => return Ok(Vec::new()),
        }
    }
    Ok(atoms)
}

fn exponential_polynomial(
    value: &Expr,
    var: &Symbol,
    atoms: &[(Head, &Expr)],
) -> Option<(Affine, Option<Polynomial>)> {
    let mut slopes = atoms
        .iter()
        .map(|(_, arg)| Affine::parse(arg, var)?.slope.as_rational().cloned());
    let first = slopes.next().expect("at least one exponential atom")?;
    if first.is_zero() {
        return None;
    }
    let step = slopes.try_fold(first.clone(), |step, slope| {
        let slope = slope?;
        if slope.is_zero() || slope.is_positive() != first.is_positive() {
            return None;
        }
        let left = step.numer() * slope.denom();
        let right = slope.numer() * step.denom();
        let gcd = integer_gcd(left.abs(), right.abs());
        Some(BigRational::new(
            if first.is_positive() { gcd } else { -gcd },
            step.denom() * slope.denom(),
        ))
    })?;
    let polynomial = Polynomial::parse(value, var, &|node| {
        let (Head::Exp, arg) = Head::application(node)? else {
            return None;
        };
        let affine = Affine::parse(arg, var)?;
        let power = affine.slope.as_rational()? / &step;
        assert!(power.is_integer(), "commensurate exponential slope");
        let degree = power.to_integer().to_usize().filter(|n| *n <= 4)?;
        Some(Polynomial::monomial(degree, exp(affine.offset)))
    });
    Some((
        Affine {
            slope: Expr::from_normalized_rational(step),
            offset: Expr::integer(0),
        },
        polynomial,
    ))
}

fn integer_gcd(mut a: BigInt, mut b: BigInt) -> BigInt {
    while !b.is_zero() {
        let remainder = a % &b;
        a = b;
        b = remainder;
    }
    a
}

fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}
