//! Finite Chebyshev reductions for C x^m (a + b x^n)^p. The same derivation
//! provides the leading term at +infinity on the positive real chart.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::{FormalPrimitive, ObstructionWitness};
use crate::math::{REAL_POSITIVE_DOMAIN_PREDICATE, combine_fractional_powers};
use crate::{DomainCondition, Expr, ExprView, Symbol, check_cancelled};

pub(in crate::math::integration) struct Chart {
    pub primitive: FormalPrimitive,
    pub base: Expr,
    pub offset: Expr,
    pub slope: Expr,
    pub degree: BigInt,
    pub inverse_moment: bool,
    tail: Tail,
}

enum Tail {
    Vanishing,
    Balanced {
        coefficient: Expr,
        exponent: BigRational,
    },
    Growing,
}

impl Chart {
    // A real local primitive need not extend to infinity (e.g. 1−x²).
    // Evaluate the limiting radical only after the caller proves b>0.
    pub(in crate::math::integration) fn positive_limit(
        &self,
    ) -> Result<Option<Expr>, crate::ExprError> {
        Ok(match &self.tail {
            Tail::Vanishing => Some(Expr::integer(0)),
            Tail::Balanced {
                coefficient,
                exponent,
            } => Some(coefficient * Expr::pow_rational(self.slope.clone(), exponent.clone())?),
            Tail::Growing => None,
        })
    }
}

pub(in crate::math::integration) fn reduce(
    source: &Expr,
    var: &Symbol,
) -> Result<Option<Chart>, ObstructionWitness> {
    if !source
        .subexprs()
        .any(|e| matches!(e.view(), ExprView::RationalPow { .. }))
    {
        return Ok(None);
    }
    let value = source.without_conditions();
    let value = if matches!(value.view(), ExprView::Add(_)) {
        // A differentiated primitive can arrive expanded into adjacent powers.
        combine_fractional_powers(&value, None).without_conditions()
    } else {
        value
    };
    let Some((radical, rest)) = split(&value, |factor| {
        radical_power(factor).is_some_and(|(base, _)| base.contains_symbol(var))
    }) else {
        return Ok(None);
    };
    let (base, exponent) = radical_power(radical).expect("selected a radical factor");
    if exponent.is_integer() {
        return Ok(None);
    }
    let p = &exponent;
    let ExprView::Add([first, second]) = base.view() else {
        return Ok(None);
    };
    let (a, term) = if first.contains_symbol(var) {
        (second, first)
    } else {
        (first, second)
    };
    let (Some((b, n)), Some((scale, m))) = (monomial(term, var), monomial(&rest, var)) else {
        return Ok(None);
    };
    let degree = m + 1u8;
    if a.contains_symbol(var) || !n.is_positive() || degree.is_negative() {
        return Ok(None);
    }
    let q = BigRational::new(degree.clone(), n.clone());
    let weight = &q + p;
    let (candidate, tail) = if q.is_zero()
        && a.as_rational().is_some_and(One::is_one)
        && p.is_negative()
        && p.denom() == &2.into()
    {
        (inverse_moment(base, p, &n, scale, term)?, Tail::Vanishing)
    } else if q.is_positive() && (q.is_integer() || (weight.is_integer() && weight.is_negative())) {
        let (factor, tail) = polynomial_factor(var, scale, degree, a, &b, &n, p)?;
        (
            factor * Expr::pow_rational(base.clone(), p + BigRational::one())?,
            tail,
        )
    } else {
        return Ok(None);
    };
    let primitive = FormalPrimitive::certify(source, var, candidate)?;
    Ok(Some(Chart {
        primitive,
        base: base.clone(),
        offset: a.clone(),
        slope: b,
        degree: n,
        inverse_moment: q.is_zero(),
        tail,
    }))
}

fn inverse_moment(
    base: &Expr,
    p: &BigRational,
    n: &BigInt,
    scale: Expr,
    term: &Expr,
) -> Result<Expr, ObstructionWitness> {
    // z = (1+b x^n)^(-1/2) sends dx/x to -2 dz/(n z (1-z²)).
    let z = Expr::pow_rational(base.clone(), BigRational::new((-1).into(), 2.into()))?;
    let mut terms = vec![Expr::arctanh(z.clone())];
    let mut odd = BigInt::one();
    let degree = -p.numer();
    while odd < degree {
        check_cancelled()?;
        terms.push(Expr::rational(-1, odd.clone())? * Expr::pow(z.clone(), odd.clone())?);
        odd += 2;
    }
    let value = scale * Expr::rational(-2, n.clone())? * Expr::add(terms);
    let guard = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [term.clone()]);
    Ok(value.with_domain_condition(guard))
}

// D(x^d B^(p+1)) = x^(d-1) B^p [a d + b (d+n(p+1)) x^n].
// For integral q, descend until d=0. For negative integral q+p,
// ascend until d+n(p+1)=0. Thus neither recurrence divides by zero
// on its local coefficient chart.
fn polynomial_factor(
    var: &Symbol,
    mut coefficient: Expr,
    degree: BigInt,
    a: &Expr,
    b: &Expr,
    n: &BigInt,
    p: &BigRational,
) -> Result<(Expr, Tail), ObstructionWitness> {
    let descend = (&degree % n).is_zero();
    let step = (p + BigRational::one()) * n;
    let mut d = if descend { degree - n } else { degree };
    let mut terms = Vec::new();
    let mut growing = false;
    loop {
        check_cancelled()?;
        let v = &step + &d;
        let low = a * Expr::integer(d.clone());
        let high = b * Expr::from_normalized_rational(v.clone());
        let (divisor, remainder) = if descend { (high, low) } else { (low, high) };
        coefficient = coefficient.div(&divisor)?;
        terms.push(if d.is_zero() {
            coefficient.clone()
        } else {
            &coefficient * Expr::pow(Expr::from(var), d.clone())?
        });
        growing |= v.is_positive();
        if remainder.is_zero() {
            // Each term grows like x^v. Only the ascending recurrence
            // ends with a constant; the preceding terms all vanish.
            let tail = if growing {
                Tail::Growing
            } else if descend {
                Tail::Vanishing
            } else {
                Tail::Balanced {
                    coefficient,
                    exponent: p + BigRational::one(),
                }
            };
            return Ok((Expr::add(terms), tail));
        }
        coefficient = -coefficient * remainder;
        if descend {
            d -= n;
        } else {
            d += n;
        }
    }
}

// Integer outer powers (in particular division) do not change the real sheet.
fn radical_power(factor: &Expr) -> Option<(&Expr, BigRational)> {
    match factor.view() {
        ExprView::RationalPow { base, exponent } => Some((base, exponent.clone())),
        ExprView::Pow { base, exponent } => match base.view() {
            ExprView::RationalPow {
                base,
                exponent: inner,
            } => Some((base, inner * exponent)),
            _ => None,
        },
        _ => None,
    }
}

fn split(value: &Expr, matches: impl Fn(&Expr) -> bool) -> Option<(&Expr, Expr)> {
    let factors = match value.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(value),
    };
    let index = factors.iter().position(matches)?;
    Some((
        &factors[index],
        Expr::mul(
            factors[..index]
                .iter()
                .chain(&factors[index + 1..])
                .cloned(),
        ),
    ))
}

fn monomial(value: &Expr, var: &Symbol) -> Option<(Expr, BigInt)> {
    let Some((power, coefficient)) = split(value, |factor| factor.contains_symbol(var)) else {
        return Some((value.clone(), BigInt::zero()));
    };
    if coefficient.contains_symbol(var) {
        return None;
    }
    let degree = match power.view() {
        ExprView::Symbol(symbol) if symbol == var => BigInt::one(),
        ExprView::Pow { base, exponent } if base.as_symbol() == Some(var) => exponent.clone(),
        _ => return None,
    };
    Some((coefficient, degree))
}
