use std::cmp::Ordering;

use num_rational::BigRational;
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView, Symbol};

use crate::math::{REAL_POSITIVE_DOMAIN_PREDICATE, REAL_PRODUCT_LOG_DOMAIN_PREDICATE};

use super::exact::{compare, divide, exp, log, negate, sign, subtract};
use super::polynomial::Affine;
use super::{
    Head, SolveResult, SymbolicSet, Term, Terms, TranscendentalSolveError, general_power, is_zero,
    require_nonzero, with_guards,
};

/// Invert z exp(m z + b) on all finite ProductLog sheets.
pub(super) fn complex_product(
    terms: &Terms<'_>,
    var: &Symbol,
    param: &Symbol,
) -> Option<SolveResult> {
    let [term] = terms.dependent.as_slice() else {
        return None;
    };
    let [first, second] = term.factors.as_slice() else {
        return None;
    };
    let atom = if first.as_symbol() == Some(var) {
        second
    } else if second.as_symbol() == Some(var) {
        first
    } else {
        return None;
    };
    let (Head::Exp, operand) = Head::application(atom)? else {
        return None;
    };
    let argument = Affine::parse(operand, var)?;
    Some((|| {
        if super::exact::zero_test(&term.coefficient) != Some(false) {
            return Err(TranscendentalSolveError::UndeterminedDomain);
        }
        let rhs = Expr::mul([
            divide(negate(terms.constant.clone()), &term.coefficient),
            exp(negate(argument.offset)),
        ]);
        if super::exact::zero_test(&rhs) == Some(true) {
            return Ok(SymbolicSet::finite([Expr::integer(0)]));
        }
        match super::exact::zero_test(&argument.slope) {
            Some(true) => return Ok(SymbolicSet::finite([rhs])),
            None => return Err(TranscendentalSolveError::UndeterminedDomain),
            Some(false) => {}
        }
        let value = Expr::mul([argument.slope.clone(), rhs]);
        let k = Expr::symbol(param.name());
        let restriction = DomainCondition::predicate(
            crate::math::primitives::domain_predicates::LAMBERT_BRANCH,
            [k.clone(), value.clone()],
        );
        let w = Expr::apply("ProductLog", [k, value]);
        let root = divide(w, &argument.slope);
        Ok(
            with_guards(root, [restriction]).map_or(SymbolicSet::Empty, |root| {
                SymbolicSet::integer_image(vec![param.clone()], root)
            }),
        )
    })())
}

pub(super) fn solve(terms: &Terms<'_>, var: &Symbol) -> Option<SolveResult> {
    match terms.dependent.as_slice() {
        [term] => single_term(term, &terms.constant, var),
        [first, second] => {
            let (linear, other) = if bare_variable(first, var) {
                (first, second)
            } else if bare_variable(second, var) {
                (second, first)
            } else {
                if is_zero(&terms.constant) {
                    return solve_exponential_plus_square(first, second, var);
                }
                return None;
            };
            if let Some(argument) = other.unary(Head::Exp) {
                let argument = Affine::parse(argument, var)?;
                Some(exponential_plus_linear(
                    other,
                    &argument,
                    linear,
                    &terms.constant,
                ))
            } else if let Some(argument) = other.unary(Head::Log) {
                let argument = Affine::parse(argument, var)?;
                Some(logarithm_plus_linear(
                    other,
                    &argument,
                    linear,
                    &terms.constant,
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn single_term(term: &Term<'_>, constant: &Expr, var: &Symbol) -> Option<SolveResult> {
    match term.factors.as_slice() {
        [factor] => {
            let (base, exponent) = general_power(factor)?;
            if base.as_symbol() != Some(var) || exponent.as_symbol() != Some(var) {
                return None;
            }
            Some(target(term, constant).and_then(self_power))
        }
        [first, second] => {
            let atom = if first.as_symbol() == Some(var) {
                second
            } else if second.as_symbol() == Some(var) {
                first
            } else {
                return None;
            };
            let (head, operand) = Head::application(atom)?;
            match head {
                Head::Exp => {
                    let argument = Affine::parse(operand, var)?;
                    Some(
                        target(term, constant)
                            .and_then(|value| exponential_product(value, &argument))
                            .map(SymbolicSet::finite),
                    )
                }
                Head::Log if operand.as_symbol() == Some(var) => Some(
                    target(term, constant)
                        .map(|value| SymbolicSet::finite(real_w(value).into_iter().map(exp))),
                ),
                _ => None,
            }
        }
        _ => None,
    }
}

fn self_power(value: Expr) -> SolveResult {
    let positive = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [value.clone()]);
    let Some(value) = with_guards(value, [positive]) else {
        return Ok(SymbolicSet::Empty);
    };
    Ok(SymbolicSet::finite(real_w(log(value)).into_iter().map(exp)))
}

fn exponential_product(
    value: Expr,
    argument: &Affine,
) -> Result<Vec<Expr>, TranscendentalSolveError> {
    let rhs = Expr::mul([value, exp(negate(argument.offset.clone()))]);
    match sign(&argument.slope) {
        Some(Ordering::Equal) => Ok(vec![rhs]),
        Some(_) => {
            let w_arg = Expr::mul([argument.slope.clone(), rhs]);
            Ok(real_w(w_arg)
                .into_iter()
                .map(|w| divide(w, &argument.slope))
                .collect())
        }
        None => Err(TranscendentalSolveError::UndeterminedDomain),
    }
}

fn solve_exponential_plus_square(
    first: &Term<'_>,
    second: &Term<'_>,
    var: &Symbol,
) -> Option<SolveResult> {
    let (exponential, square, line) = if let Some(line) = affine_square(first, var) {
        (second, first, line)
    } else {
        (first, second, affine_square(second, var)?)
    };
    let exponent = match exponential.exponential_exponent(var)? {
        Ok(polynomial) => Affine::from_polynomial(polynomial)?,
        Err(error) => return Some(Err(error)),
    };
    Some(exponential_plus_square(
        exponential,
        &exponent,
        square,
        &line,
    ))
}

fn affine_square(term: &Term<'_>, var: &Symbol) -> Option<Affine> {
    let [factor] = term.factors.as_slice() else {
        return None;
    };
    let ExprView::Pow { base, exponent } = factor.view() else {
        return None;
    };
    if *exponent != 2.into() {
        return None;
    }
    Affine::parse(base, var)
}

fn exponential_plus_square(
    exponential: &Term<'_>,
    exponent: &Affine,
    square: &Term<'_>,
    line: &Affine,
) -> SolveResult {
    require_nonzero(&line.slope)?;
    require_nonzero(&exponential.coefficient)?;
    let ratio = divide(negate(square.coefficient.clone()), &exponential.coefficient);
    match sign(&ratio) {
        Some(Ordering::Greater) => {}
        Some(_) => return Ok(SymbolicSet::Empty),
        None => return Err(TranscendentalSolveError::UndeterminedDomain),
    }
    // For y = line(x), exp(exponent(x)) = ratio*y² is equivalent to
    // y*exp(-exponent(x)/2) = ±1/sqrt(ratio). The sign of each RHS fixes the sign of y.
    let slope = divide(exponent.slope.clone(), &line.slope);
    let offset = subtract(
        exponent.offset.clone(),
        Expr::mul([slope.clone(), line.offset.clone()]),
    );
    let negative_half = BigRational::new((-1).into(), 2.into());
    let scale = Expr::from(negative_half.clone());
    let argument = Affine {
        slope: Expr::mul([scale.clone(), slope]),
        offset: Expr::mul([scale, offset]),
    };
    let target = Expr::pow_rational(ratio, negative_half).expect("positive ratio");
    let mut roots = exponential_product(target.clone(), &argument)?;
    roots.extend(exponential_product(negate(target), &argument)?);
    Ok(SymbolicSet::finite(
        roots.into_iter().map(|root| line.preimage(root)),
    ))
}

fn exponential_plus_linear(
    exponential: &Term<'_>,
    argument: &Affine,
    linear: &Term<'_>,
    constant: &Expr,
) -> SolveResult {
    require_nonzero(&linear.coefficient)?;
    require_nonzero(&exponential.coefficient)?;
    let shift = divide(constant.clone(), &linear.coefficient);
    match sign(&argument.slope) {
        Some(Ordering::Equal) => Ok(SymbolicSet::finite([subtract(
            negate(shift),
            divide(
                Expr::mul([
                    exponential.coefficient.clone(),
                    exp(argument.offset.clone()),
                ]),
                &linear.coefficient,
            ),
        )])),
        Some(_) => {
            let z = Expr::mul([
                divide(
                    Expr::mul([exponential.coefficient.clone(), argument.slope.clone()]),
                    &linear.coefficient,
                ),
                exp(subtract(
                    argument.offset.clone(),
                    Expr::mul([argument.slope.clone(), shift.clone()]),
                )),
            ]);
            Ok(SymbolicSet::finite(real_w(z).into_iter().map(|w| {
                subtract(negate(shift.clone()), divide(w, &argument.slope))
            })))
        }
        None => Err(TranscendentalSolveError::UndeterminedDomain),
    }
}

fn logarithm_plus_linear(
    logarithm: &Term<'_>,
    argument: &Affine,
    linear: &Term<'_>,
    constant: &Expr,
) -> SolveResult {
    require_nonzero(&logarithm.coefficient)?;
    require_nonzero(&linear.coefficient)?;
    match sign(&argument.slope) {
        Some(Ordering::Equal) => {
            let positive = DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [argument.offset.clone()],
            );
            let Some(offset) = with_guards(argument.offset.clone(), [positive]) else {
                return Ok(SymbolicSet::Empty);
            };
            let residual = Expr::add([
                Expr::mul([logarithm.coefficient.clone(), log(offset)]),
                constant.clone(),
            ]);
            Ok(SymbolicSet::finite([divide(
                negate(residual),
                &linear.coefficient,
            )]))
        }
        Some(_) => {
            let d_over_b = divide(linear.coefficient.clone(), &argument.slope);
            let k = divide(d_over_b.clone(), &logarithm.coefficient);
            let level = divide(
                subtract(
                    Expr::mul([d_over_b, argument.offset.clone()]),
                    constant.clone(),
                ),
                &logarithm.coefficient,
            );
            let z = Expr::mul([k, exp(level.clone())]);
            // With u = b x + c, log(u) + k u = level. Writing
            // u = exp(level - W(z)) enforces u > 0 directly.
            Ok(SymbolicSet::finite(real_w(z).into_iter().map(|w| {
                argument.preimage(exp(subtract(level.clone(), w)))
            })))
        }
        None => Err(TranscendentalSolveError::UndeterminedDomain),
    }
}

fn real_w(argument: Expr) -> Vec<Expr> {
    let branch_point = negate(exp(Expr::integer(-1)));
    let inverse_e = negate(
        Expr::pow(Expr::exact_constant(ExactConstant::EulerNumber), -1)
            .expect("Euler constant is nonzero"),
    );
    let cut = if argument == inverse_e {
        Some(Ordering::Equal)
    } else {
        compare(&argument, &branch_point)
    };
    if cut == Some(Ordering::Less) {
        return Vec::new();
    }
    if cut == Some(Ordering::Equal) {
        return vec![
            Expr::integer(-1).with_conditions(argument.domain_conditions().iter().cloned()),
        ];
    }
    let direction = sign(&argument);
    if direction == Some(Ordering::Equal) {
        return vec![
            Expr::integer(0).with_conditions(argument.domain_conditions().iter().cloned()),
        ];
    }
    if argument == Expr::exact_constant(ExactConstant::EulerNumber) {
        return vec![Expr::integer(1)];
    }
    let mut principal = Expr::apply("ProductLog", [argument.clone()]);
    if cut.is_none() && direction != Some(Ordering::Greater) {
        principal = principal.with_domain_condition(DomainCondition::predicate(
            REAL_PRODUCT_LOG_DOMAIN_PREDICATE,
            [argument.clone()],
        ));
    }
    let mut roots = vec![principal];
    if direction != Some(Ordering::Greater) {
        let mut lower = Expr::apply("ProductLog", [Expr::integer(-1), argument.clone()]);
        if cut.is_none() {
            // The common value at the branch point is represented by the principal member only.
            lower = lower.with_domain_condition(DomainCondition::predicate(
                "real.positive",
                [subtract(argument.clone(), branch_point)],
            ));
        }
        if direction.is_none() {
            lower = lower
                .with_domain_condition(DomainCondition::predicate("real.negative", [argument]));
        }
        roots.push(lower);
    }
    roots
}

fn bare_variable(term: &Term<'_>, var: &Symbol) -> bool {
    matches!(term.factors.as_slice(), [factor] if factor.as_symbol() == Some(var))
}

fn target(term: &Term<'_>, constant: &Expr) -> Result<Expr, TranscendentalSolveError> {
    require_nonzero(&term.coefficient)?;
    Ok(divide(negate(constant.clone()), &term.coefficient))
}
