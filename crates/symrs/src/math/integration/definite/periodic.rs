//! Real projective half-angle chart for rational trigonometric full turns.

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::math::{cert::FormalPrimitive, integrate_rational, real_roots};
use crate::{
    DomainCondition, ExactConstant, Expr, ExprView, RationalFunction, Symbol, UniPolynomial,
    substitute,
};

use super::domain::map_real_algebraic_error;
use super::work::{WorkMeter, map_integration_error};
use super::{DefiniteIntegralBound, DefiniteIntegralError, DefiniteIntegralUnsupported};
use DefiniteIntegralUnsupported::{Integrand, InvalidInterval, UncertifiedDomain};

pub(super) fn full_turns(
    integrand: &Expr,
    variable: &Symbol,
    lower: DefiniteIntegralBound<'_>,
    upper: DefiniteIntegralBound<'_>,
    guards: &[DomainCondition],
    meter: &mut WorkMeter,
) -> Result<Option<Expr>, DefiniteIntegralError> {
    let (Some(start), Some(stop)) = (pi_multiple(lower), pi_multiple(upper)) else {
        return Ok(None);
    };
    if !integrand.subexprs().any(|node| {
        matches!(node.view(),
            ExprView::Function { function, args: [argument] }
            if matches!(function.name(), "sin" | "cos") && argument.as_symbol() == Some(variable)
        )
    }) {
        return Ok(None);
    }
    let turns = (stop - start) / BigRational::from_integer(2.into());
    if !turns.is_positive() {
        return Err(InvalidInterval.into());
    }
    if !turns.is_integer() {
        return Ok(None);
    }
    let source = integrand.without_conditions();
    if source.free_symbols_iter().any(|symbol| symbol != variable) {
        return Err(Integrand.into());
    }
    let chart = HalfAngle::new(variable)?;
    let mut denominators = BTreeSet::new();
    for guard in guards {
        let DomainCondition::NonZero(expr) = guard else {
            return Err(UncertifiedDomain.into());
        };
        denominators.insert(expr.without_conditions());
    }
    for node in source.subexprs() {
        meter.step()?;
        if let ExprView::Pow { base, exponent } = node.view()
            && exponent.is_negative()
        {
            denominators.insert(base.clone());
        }
    }
    for denominator in denominators {
        meter.step()?;
        chart.require_nonzero(&denominator)?;
    }
    let differential = Expr::mul([
        chart.jacobian.clone(),
        substitute(&source, &chart.replacements)?,
    ]);
    let rational = RationalFunction::from_expr_algebraic(&differential).map_err(|_| Integrand)?;
    // A constant over a quadratic includes 1/(a+b cos(x)+c sin(x)).
    // Never infer the shape from a few sampled trigonometric values.
    if UniPolynomial::sparse_degree(rational.numerator(), &chart.t).map_err(|_| Integrand)?
        != Some(0)
        || UniPolynomial::sparse_degree(rational.denominator(), &chart.t).map_err(|_| Integrand)?
            != Some(2)
    {
        return Err(Integrand.into());
    }
    let primitive = integrate_rational(&rational, &chart.t).map_err(map_integration_error)?;
    let [angle] = primitive.arctangent_terms() else {
        return Err(UncertifiedDomain.into());
    };
    let coefficient = angle.coefficient().clone();
    FormalPrimitive::from_rational(&differential, &chart.t, primitive)
        .map_err(super::integral::map_formal_error)?;
    // The verified chart is C atan((t+h)/r), r>0. Each projective crossing
    // takes t from +∞ to −∞: its left-minus-right correction is Cπ. Count
    // complete turns algebraically even when they start on the cut.
    Ok(Some(Expr::mul([
        Expr::integer(turns.to_integer()),
        coefficient,
        Expr::exact_constant(ExactConstant::Pi),
    ])))
}

pub(super) fn pi_multiple(bound: DefiniteIntegralBound<'_>) -> Option<BigRational> {
    let DefiniteIntegralBound::Finite(value) = bound else {
        return None;
    };
    if !value.domain_conditions().is_empty() {
        return None;
    }
    let pi = Expr::exact_constant(ExactConstant::Pi);
    match value.view() {
        ExprView::Rational(r) if r.is_zero() => Some(BigRational::zero()),
        _ if value == &pi => Some(BigRational::one()),
        ExprView::Mul([a, b]) if b == &pi => a.as_rational().cloned(),
        ExprView::Mul([a, b]) if a == &pi => b.as_rational().cloned(),
        _ => None,
    }
}

struct HalfAngle {
    t: Symbol,
    replacements: HashMap<Expr, Expr>,
    jacobian: Expr,
}

impl HalfAngle {
    fn new(variable: &Symbol) -> Result<Self, DefiniteIntegralError> {
        let x = Expr::symbol(variable.name());
        let t = Symbol::new(format!("{}_half_angle", variable.name()));
        let u = Expr::symbol(t.name());
        let square = Expr::pow(u.clone(), 2)?;
        let inverse = Expr::pow(Expr::integer(1) + square.clone(), -1)?;
        let jacobian = Expr::mul([Expr::integer(2), inverse.clone()]);
        let replacements = HashMap::from([
            (Expr::apply("sin", [x.clone()]), u * jacobian.clone()),
            (
                Expr::apply("cos", [x]),
                (Expr::integer(1) - square) * inverse,
            ),
        ]);
        Ok(Self {
            t,
            replacements,
            jacobian,
        })
    }

    fn require_nonzero(&self, value: &Expr) -> Result<(), DefiniteIntegralError> {
        let image = substitute(value, &self.replacements)?;
        let f = RationalFunction::from_expr_algebraic(&image).map_err(|_| UncertifiedDomain)?;
        let degree = |p| UniPolynomial::sparse_degree(p, &self.t).map_err(|_| UncertifiedDomain);
        // Equal degrees certify a finite nonzero value at the missing point x=π.
        if degree(f.numerator())? != degree(f.denominator())? {
            return Err(UncertifiedDomain.into());
        }
        for p in [f.numerator(), f.denominator()] {
            if !real_roots(p).map_err(map_real_algebraic_error)?.is_empty() {
                return Err(UncertifiedDomain.into());
            }
        }
        Ok(())
    }
}
