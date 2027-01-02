//! Certify the ordinary smooth terms used by distributional operations.

use std::{cmp::Ordering, collections::HashSet};

use num_rational::BigRational;
use num_traits::Signed;

use crate::math::{
    PolynomialUtilityOutcome, PredicateDecision, is_exact_positive, polynomial_q_in_degree_at_most,
};
use crate::{
    Assumptions, DomainCondition, Expr, ExprExt, ExprView, Polynomial, RealAlgebraic, Symbol,
    real_roots, simplify_elementary,
};

use super::{DistributionError, rational};

const MAX_EXPRESSION_NODES: usize = 4_096;
const MAX_DOMAIN_POLYNOMIAL_DEGREE: u32 = 32;

#[derive(Clone, Copy)]
pub(super) enum Region<'a> {
    At(&'a BigRational),
    ClosedCell {
        lower: Option<&'a BigRational>,
        upper: Option<&'a BigRational>,
    },
}

impl Region<'_> {
    pub(super) const WHOLE_LINE: Self = Self::ClosedCell {
        lower: None,
        upper: None,
    };
}

pub(super) fn check_work(expression: &Expr) -> Result<(), DistributionError> {
    if expression.subexprs().nth(MAX_EXPRESSION_NODES).is_some() {
        return Err(DistributionError::ExpressionLimit {
            limit: MAX_EXPRESSION_NODES,
        });
    }
    Ok(())
}

pub(super) fn validate_smooth_value(expression: &Expr) -> Result<(), DistributionError> {
    let smooth = expression.subexprs().all(|node| match node.view() {
        ExprView::Rational(_)
        | ExprView::Symbol(_)
        | ExprView::Add(_)
        | ExprView::Mul(_)
        | ExprView::Pow { .. } => true,
        ExprView::RationalPow { base, .. } => is_exact_positive(base) == PredicateDecision::True,
        ExprView::Function { function, args } => matches!(
            (function.name(), args),
            ("Pi" | "E" | "I", [])
                | (
                    "sin"
                        | "Sin"
                        | "cos"
                        | "Cos"
                        | "exp"
                        | "Exp"
                        | "sinh"
                        | "Sinh"
                        | "cosh"
                        | "Cosh",
                    [_]
                )
        ),
    });
    if !smooth {
        return Err(DistributionError::NotSmooth);
    }
    Ok(())
}

pub(super) fn validate_domain(
    expression: &Expr,
    variable: &Symbol,
    region: Region<'_>,
) -> Result<(), DistributionError> {
    let mut seen = HashSet::new();
    let facts = Assumptions::new();
    for node in expression.subexprs() {
        for guard in node.domain_conditions() {
            if seen.insert(guard.clone()) {
                certify_guard(guard, variable, region, &facts)?;
            }
        }
        if let ExprView::Pow { base, exponent } = node.view()
            && !exponent.is_positive()
        {
            let guard = DomainCondition::NonZero(base.clone());
            if seen.insert(guard.clone()) {
                certify_guard(&guard, variable, region, &facts)?;
            }
        }
    }
    Ok(())
}

pub(super) fn evaluate_trace(
    expression: &Expr,
    variable: &Symbol,
    point: &BigRational,
) -> Result<Expr, DistributionError> {
    let value = expression.subs([(variable, rational(point.clone()))])?;
    // The branch/test function was certified smooth at the trace before differentiating.
    Ok(simplify_elementary(&value.without_conditions())?.without_conditions())
}

fn certify_guard(
    guard: &DomainCondition,
    variable: &Symbol,
    region: Region<'_>,
    facts: &Assumptions,
) -> Result<(), DistributionError> {
    if facts.decide_domain_condition(guard) == PredicateDecision::True {
        return Ok(());
    }
    let DomainCondition::NonZero(base) = guard else {
        return Err(DistributionError::NotSmooth);
    };
    match region {
        Region::At(point) => {
            let value = base.subs([(variable, rational(point.clone()))])?;
            let value = simplify_elementary(&value)?;
            if facts.decide_domain_condition(&DomainCondition::NonZero(value))
                != PredicateDecision::True
            {
                return Err(DistributionError::NotSmooth);
            }
        }
        Region::ClosedCell { lower, upper } => certify_no_roots(base, variable, lower, upper)?,
    }
    Ok(())
}

fn certify_no_roots(
    base: &Expr,
    variable: &Symbol,
    lower: Option<&BigRational>,
    upper: Option<&BigRational>,
) -> Result<(), DistributionError> {
    if base.free_symbols_iter().any(|symbol| symbol != variable)
        || polynomial_q_in_degree_at_most(base, variable, MAX_DOMAIN_POLYNOMIAL_DEGREE)
            != PolynomialUtilityOutcome::Value(true)
    {
        return Err(DistributionError::NotSmooth);
    }
    let polynomial = Polynomial::from_expr(base).map_err(|_| DistributionError::NotSmooth)?;
    if polynomial.is_zero() {
        return Err(DistributionError::NotSmooth);
    }
    let roots = real_roots(&polynomial)?;
    if !roots.is_empty() {
        let lower = lower
            .cloned()
            .map(RealAlgebraic::from_rational)
            .transpose()?;
        let upper = upper
            .cloned()
            .map(RealAlgebraic::from_rational)
            .transpose()?;
        for root in roots {
            if let Some(lower) = &lower
                && root.compare(lower)? == Ordering::Less
            {
                continue;
            }
            if let Some(upper) = &upper
                && root.compare(upper)? == Ordering::Greater
            {
                continue;
            }
            return Err(DistributionError::NotSmooth);
        }
    }
    Ok(())
}
